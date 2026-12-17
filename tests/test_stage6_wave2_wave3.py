"""Unit tests for Stage 6 Wave 2 (untied geometric output table) and Wave 3 (isolated diagnostics)."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace

import torch

from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from aro.qualify import (
    audit_pure_forward_ops,
    measure_causal_leakage,
    measure_matched_fp64_sim_diagnostic,
    measure_sim_invariance_breakdown,
)
from aro.train.scaling_runner import ScalingJobSpec, init_scaling_model


def _tiny_cfg(**overrides: object) -> AROLMConfig:
    base = AROLMConfig(
        vocab_size=32,
        max_seq_len=32,
        num_channels=4,
        spatial_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        emergent_frame_dim=8,
        emergent_frame_method="qr",
        attn_kernel="algebraic",
        attn_weight_norm="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        scalar_ffn_activation="algebraic",
        readout_mode="alg_gap",
        readout_log2_power=5,
        scalar_separate_qk=True,
        scalar_metric_head_dims=(8, 8),
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=2,
        witness_window=4,
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def _l2_norm(t: torch.Tensor) -> float:
    return float((t * t).sum().sqrt().item())


def _check_static_and_decode_fp64(model: AROLanguageModel, ids: torch.Tensor) -> None:
    m64 = copy.deepcopy(model).to(dtype=torch.float64)
    _ = m64.eval()
    with torch.no_grad():
        eager_p = m64.forward_pure_probs(ids)
        eager_lp = (
            m64.forward(ids)
            if m64.outputs_log_probs
            else torch.log_softmax(m64.forward(ids), dim=-1)
        )
        sess = StaticInferenceSession(m64)
        tail_p = sess.forward_tail_probs(ids, n_tail=6)
        tail_lp = sess.forward_tail_log_probs(ids, n_tail=6)
        assert float((eager_p[:, -6:] - tail_p).abs().max().item()) < 1e-12
        assert float((eager_lp[:, -6:] - tail_lp).abs().max().item()) < 1e-12

        p_last, st = sess.prefill(ids[:, :8], max_capacity=int(ids.shape[1]))
        steps = [p_last]
        for t in range(8, int(ids.shape[1])):
            steps.append(sess.decode_step_probs(ids[:, t : t + 1], st))
        inc_p = torch.stack(steps, dim=1)
        assert float((eager_p[:, 7:] - inc_p).abs().max().item()) < 1e-12


def test_wave2_exact_stage6_parameter_counts() -> None:
    """Verify exact instantiated total parameter counts from STAGE6_DESIGN.md §Wave 2."""

    def _l_cfg(**kw: object) -> AROLMConfig:
        base = AROLMConfig(
            vocab_size=4096,
            max_seq_len=128,
            num_channels=8,
            spatial_dim=64,
            n_layers=12,
            n_heads=4,
            scalar_dim=490,
            scalar_mult=4,
            time_ruler_mode="rational_subquad",
            use_bipolar_roles=True,
            use_spatial_frame=True,
            emergent_frame_dim=64,
            emergent_frame_method="qr",
            attn_kernel="algebraic",
            attn_weight_norm="algebraic",
            attn_log2_power=4,
            gate_mode="algebraic",
            scalar_ffn_activation="algebraic",
            readout_mode="alg_gap",
            readout_log2_power=5,
            scalar_separate_qk=True,
            scalar_metric_head_dims=(61,) * 12,
            use_witness=True,
            witness_hops=2,
            witness_heads=2,
            witness_match_channels=4,
            witness_window=4,
        )
        return replace(base, **kw)  # type: ignore[arg-type]

    def _m_cfg(**kw: object) -> AROLMConfig:
        base = AROLMConfig(
            vocab_size=4096,
            max_seq_len=128,
            num_channels=8,
            spatial_dim=64,
            n_layers=8,
            n_heads=4,
            scalar_dim=326,
            scalar_mult=4,
            time_ruler_mode="rational_subquad",
            use_bipolar_roles=True,
            use_spatial_frame=True,
            emergent_frame_dim=64,
            emergent_frame_method="qr",
            attn_kernel="algebraic",
            attn_weight_norm="algebraic",
            attn_log2_power=4,
            gate_mode="algebraic",
            scalar_ffn_activation="algebraic",
            readout_mode="alg_gap",
            readout_log2_power=5,
            scalar_separate_qk=True,
            scalar_metric_head_dims=(40, 41, 40, 41, 40, 41, 40, 41),
            use_witness=True,
            witness_hops=2,
            witness_heads=2,
            witness_match_channels=4,
            witness_window=4,
        )
        return replace(base, **kw)  # type: ignore[arg-type]

    def _count(cfg: AROLMConfig) -> int:
        m = AROLanguageModel(cfg)
        return sum(p.numel() for p in m.parameters())

    # L ladder cells
    assert _count(_l_cfg()) == 46_230_022  # Z
    assert (
        _count(_l_cfg(untie_output_emb=True, scalar_ffn_hidden_dims=(1840,) * 12)) == 46_210_374
    )  # U
    assert _count(_l_cfg(untie_output_emb=True)) == 48_327_174  # U-body
    assert _count(_l_cfg(scalar_ffn_hidden_dims=(1840,) * 12)) == 44_113_222  # Z-small
    assert _count(_l_cfg(num_channels=16, scalar_ffn_hidden_dims=(1792,) * 12)) == 46_269_718  # W

    # M replication cells
    assert _count(_m_cfg()) == 15_370_402  # Z
    assert (
        _count(_m_cfg(untie_output_emb=True, scalar_ffn_hidden_dims=(1036,) * 8)) == 15_370_722
    )  # U
    assert _count(_m_cfg(num_channels=16, scalar_ffn_hidden_dims=(972,) * 8)) == 15_389_522  # W

    # Wave 3 diagnostics must have identical parameter count to Z
    assert _count(_l_cfg(readout_mode="alg_exp")) == 46_230_022
    assert _count(_l_cfg(scalar_ffn_activation="silu")) == 46_230_022
    assert _count(_l_cfg(scalar_qk_rmsnorm=True)) == 46_230_022
    assert _count(_l_cfg(scalar_metric_mode="neg_two_dot")) == 46_230_022
    assert _count(_l_cfg(attn_weight_norm="softmax")) == 46_230_022


def test_untied_init_parity_and_independent_grads() -> None:
    """Verify initial tied/untied exact parity and independent token/output gradients."""
    cfg_tied = _tiny_cfg(untie_output_emb=False)
    cfg_untied = _tiny_cfg(untie_output_emb=True)

    spec_t = ScalingJobSpec(
        run_name="t", model_kind="aro", model_cfg=asdict(cfg_tied), corpus_subdir="c", seed=77
    )
    spec_u = ScalingJobSpec(
        run_name="u", model_kind="aro", model_cfg=asdict(cfg_untied), corpus_subdir="c", seed=77
    )
    m_t = init_scaling_model(spec_t)
    m_u = init_scaling_model(spec_u)
    assert isinstance(m_t, AROLanguageModel)
    assert isinstance(m_u, AROLanguageModel)
    assert m_t.output_emb is None
    assert m_u.output_emb is not None
    assert m_u.output_emb.data_ptr() != m_u.token_emb.data_ptr()
    assert torch.equal(m_u.token_emb, m_t.token_emb)
    assert torch.equal(m_u.output_emb, m_u.token_emb)

    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, 32, (2, 12), generator=g)
    tgts = torch.randint(0, 32, (2, 12), generator=g)
    _ = m_t.eval()
    _ = m_u.eval()
    with torch.no_grad():
        assert torch.equal(m_t.forward_pure_probs(ids), m_u.forward_pure_probs(ids))
        assert torch.equal(m_t.forward(ids), m_u.forward(ids))
        assert torch.equal(m_t.forward_loss(ids, tgts), m_u.forward_loss(ids, tgts))

    _ = m_u.train()
    backward_loss(m_u.forward_loss(ids, tgts))
    assert m_u.token_emb.grad is not None
    assert m_u.output_emb.grad is not None
    assert _l2_norm(m_u.token_emb.grad) > 0.0
    assert _l2_norm(m_u.output_emb.grad) > 0.0
    assert _l2_norm(m_u.token_emb.grad - m_u.output_emb.grad) > 1e-4


def test_untied_diverged_static_caching_sim_invariance_and_config_rt() -> None:
    """Verify diverged untied output_emb caching, joint Sim(N), zero transcendentals, and config RT."""
    cfg_untied = _tiny_cfg(untie_output_emb=True)
    seed_all(77)
    m_u = AROLanguageModel(cfg_untied)
    assert m_u.output_emb is not None
    g = torch.Generator().manual_seed(13)
    ids = torch.randint(0, 32, (2, 12), generator=g)
    with torch.no_grad():
        _ = m_u.output_emb.add_(torch.randn(m_u.output_emb.shape, generator=g) * 0.35)
    _ = m_u.eval()

    with torch.no_grad():
        p_untied = m_u.forward_pure_probs(ids)
        p_as_tied = m_u.forward_pure_probs(ids, output_emb_override=m_u.token_emb)
        assert float((p_untied - p_as_tied).abs().max().item()) > 1e-2

    _check_static_and_decode_fp64(m_u, ids)
    assert measure_causal_leakage(m_u, ids) < 1e-12

    _, op_audit = audit_pure_forward_ops(
        lambda: m_u.forward_pure_probs(ids), expected_dtype=torch.float32
    )
    assert op_audit.transcendental_ops == ()
    assert op_audit.unexpected_dtypes == ()

    m_u64 = copy.deepcopy(m_u).to(dtype=torch.float64)
    assert measure_sim_invariance_breakdown(m_u64, ids, seed=1234).max_error < 1e-12
    assert measure_matched_fp64_sim_diagnostic(m_u, ids, seed=1234).native_fp64_breakdown.max_error < 1e-12

    cfg_rt = AROLMConfig.from_dict(asdict(cfg_untied), strict=True)
    assert cfg_rt.untie_output_emb is True
    legacy = asdict(_tiny_cfg(untie_output_emb=False))
    del legacy["untie_output_emb"]
    del legacy["scalar_qk_rmsnorm"]
    del legacy["scalar_metric_mode"]
    cfg_leg = AROLMConfig.from_dict(legacy, strict=True)
    assert cfg_leg.untie_output_emb is False
    assert cfg_leg.scalar_qk_rmsnorm is False
    assert cfg_leg.scalar_metric_mode == "dist_sq"


def test_wave3_scalar_qk_rmsnorm_and_neg_two_dot() -> None:
    """Verify parameter-free scalar QK RMSNorm and signed -2 q^T k scalar metric across all paths."""
    g = torch.Generator().manual_seed(29)
    ids = torch.randint(0, 32, (2, 14), generator=g)
    tgts = torch.randint(0, 32, (2, 14), generator=g)

    for sep_qk in (True, False):
        for overrides in (
            {"scalar_separate_qk": sep_qk, "scalar_qk_rmsnorm": True},
            {"scalar_separate_qk": sep_qk, "scalar_metric_mode": "neg_two_dot"},
        ):
            cfg = _tiny_cfg(**overrides)
            seed_all(55)
            m = AROLanguageModel(cfg)
            _ = m.eval()

            probs, audit = audit_pure_forward_ops(
                lambda m=m: m.forward_pure_probs(ids), expected_dtype=torch.float32
            )
            assert audit.transcendental_ops == ()
            assert audit.unexpected_dtypes == ()
            assert bool(torch.isfinite(probs).all().item())
            assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

            assert measure_causal_leakage(m, ids) < 1e-12
            m64 = copy.deepcopy(m).to(dtype=torch.float64)
            assert measure_sim_invariance_breakdown(m64, ids, seed=1234).max_error < 1e-12
            _check_static_and_decode_fp64(m, ids)

            _ = m.train()
            loss_a = m.forward_loss(ids, tgts)
            backward_loss(loss_a)
            assert bool(torch.isfinite(loss_a).item())
            assert all(
                p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                for p in m.parameters()
            )

    # Confirm Wave 3 existing switches (`alg_exp`, `silu`, `attn_weight_norm=softmax`) static parity
    for overrides in (
        {"readout_mode": "alg_exp"},
        {"scalar_ffn_activation": "silu"},
        {"attn_weight_norm": "softmax"},
    ):
        seed_all(66)
        m = AROLanguageModel(_tiny_cfg(**overrides))
        _check_static_and_decode_fp64(m, ids)
        _ = m.train()
        loss = m.forward_loss(ids, tgts)
        backward_loss(loss)
        assert bool(torch.isfinite(loss).item())
