"""Tests for Stage 6 Wave 2 (untied geometric output table) and Wave 3 (isolated diagnostics)."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace

import pytest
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


def _ids(seed: int, length: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 32, (2, length), generator=g), torch.randint(
        0, 32, (2, length), generator=g
    )


def _n_params(model: AROLanguageModel) -> int:
    return sum(p.numel() for p in model.parameters())


def _max_abs(t: torch.Tensor) -> float:
    return float(t.abs().max().item())


def _check_static_and_decode_fp64(model: AROLanguageModel, ids: torch.Tensor) -> None:
    """Assert static tail and prefill + incremental decode match the eager forward in FP64."""
    m64 = copy.deepcopy(model).to(dtype=torch.float64)
    _ = m64.eval()
    with torch.no_grad():
        eager_p = m64.forward_pure_probs(ids)
        eager_out = m64.forward(ids)
        eager_lp = (
            eager_out if m64.outputs_log_probs else torch.log_softmax(eager_out, dim=-1)
        )
        sess = StaticInferenceSession(m64)
        assert (
            _max_abs(eager_p[:, -6:] - sess.forward_tail_probs(ids, n_tail=6)) < 1e-12
        )
        assert (
            _max_abs(eager_lp[:, -6:] - sess.forward_tail_log_probs(ids, n_tail=6))
            < 1e-12
        )

        p_last, st = sess.prefill(ids[:, :8], max_capacity=int(ids.shape[1]))
        steps = [p_last]
        steps.extend(
            sess.decode_step_probs(ids[:, t : t + 1], st)
            for t in range(8, int(ids.shape[1]))
        )
        assert _max_abs(eager_p[:, 7:] - torch.stack(steps, dim=1)) < 1e-12


def test_untied_output_table_adds_exactly_one_vocab_table() -> None:
    tied = AROLanguageModel(_tiny_cfg())
    untied = AROLanguageModel(_tiny_cfg(untie_output_emb=True))
    assert untied.output_emb is not None
    assert untied.output_emb.shape == untied.token_emb.shape
    assert _n_params(untied) - _n_params(tied) == untied.token_emb.numel()


@pytest.mark.parametrize(
    "overrides",
    [
        {"readout_mode": "alg_exp"},
        {"scalar_ffn_activation": "silu"},
        {"scalar_qk_rmsnorm": True},
        {"scalar_metric_mode": "neg_two_dot"},
        {"attn_weight_norm": "softmax"},
    ],
)
def test_wave3_diagnostic_switches_are_parameter_free(
    overrides: dict[str, object],
) -> None:
    assert _n_params(AROLanguageModel(_tiny_cfg(**overrides))) == _n_params(
        AROLanguageModel(_tiny_cfg())
    )


def test_untied_init_matches_tied_exactly_and_grads_are_independent() -> None:
    def _init(*, untie: bool) -> AROLanguageModel:
        spec = ScalingJobSpec(
            run_name="u" if untie else "t",
            model_kind="aro",
            model_cfg=asdict(_tiny_cfg(untie_output_emb=untie)),
            corpus_subdir="c",
            seed=77,
        )
        model = init_scaling_model(spec)
        assert isinstance(model, AROLanguageModel)
        return model

    m_t = _init(untie=False)
    m_u = _init(untie=True)
    assert m_u.output_emb is not None
    assert torch.equal(m_u.token_emb, m_t.token_emb)
    assert torch.equal(m_u.output_emb, m_u.token_emb)

    ids, tgts = _ids(11)
    _ = m_t.eval()
    _ = m_u.eval()
    with torch.no_grad():
        assert torch.equal(m_t.forward_pure_probs(ids), m_u.forward_pure_probs(ids))
        assert torch.equal(m_t.forward(ids), m_u.forward(ids))
        assert torch.equal(m_t.forward_loss(ids, tgts), m_u.forward_loss(ids, tgts))

    # The input and output tables are separate leaves: each receives its own nonzero gradient.
    _ = m_u.train()
    backward_loss(m_u.forward_loss(ids, tgts))
    assert m_u.token_emb.grad is not None
    assert m_u.output_emb.grad is not None
    assert _max_abs(m_u.token_emb.grad) > 0.0
    assert _max_abs(m_u.output_emb.grad) > 0.0
    assert _max_abs(m_u.token_emb.grad - m_u.output_emb.grad) > 1e-4
    with torch.no_grad():
        _ = m_u.output_emb.add_(1.0)
    assert torch.equal(m_u.token_emb, m_t.token_emb)


@pytest.fixture(scope="module")
def diverged_untied() -> AROLanguageModel:
    seed_all(77)
    model = AROLanguageModel(_tiny_cfg(untie_output_emb=True))
    assert model.output_emb is not None
    g = torch.Generator().manual_seed(13)
    with torch.no_grad():
        _ = model.output_emb.add_(
            torch.randn(model.output_emb.shape, generator=g) * 0.35
        )
    return model.eval()


def test_diverged_untied_output_table_drives_readout(
    diverged_untied: AROLanguageModel,
) -> None:
    ids, _ = _ids(13)
    with torch.no_grad():
        p_untied = diverged_untied.forward_pure_probs(ids)
        p_as_tied = diverged_untied.forward_pure_probs(
            ids, output_emb_override=diverged_untied.token_emb
        )
    assert _max_abs(p_untied - p_as_tied) > 1e-2
    _check_static_and_decode_fp64(diverged_untied, ids)


def test_diverged_untied_is_causal_pure_and_sim_invariant(
    diverged_untied: AROLanguageModel,
) -> None:
    ids, _ = _ids(13)
    assert measure_causal_leakage(diverged_untied, ids) < 1e-12
    _, op_audit = audit_pure_forward_ops(
        lambda: diverged_untied.forward_pure_probs(ids), expected_dtype=torch.float32
    )
    assert op_audit.transcendental_ops == ()
    assert op_audit.unexpected_dtypes == ()
    m64 = copy.deepcopy(diverged_untied).to(dtype=torch.float64)
    assert measure_sim_invariance_breakdown(m64, ids, seed=1234).max_error < 1e-12
    diag = measure_matched_fp64_sim_diagnostic(diverged_untied, ids, seed=1234)
    assert diag.native_fp64_breakdown.max_error < 1e-12


def test_stage6_config_roundtrip_and_legacy_defaults() -> None:
    cfg = _tiny_cfg(
        untie_output_emb=True, scalar_qk_rmsnorm=True, scalar_metric_mode="neg_two_dot"
    )
    assert AROLMConfig.from_dict(asdict(cfg), strict=True) == cfg

    legacy = asdict(_tiny_cfg())
    for key in ("untie_output_emb", "scalar_qk_rmsnorm", "scalar_metric_mode"):
        del legacy[key]
    assert AROLMConfig.from_dict(legacy, strict=True) == _tiny_cfg()


_WAVE3_SCALAR_VARIANTS = [
    {"scalar_separate_qk": sep_qk, **variant}
    for sep_qk in (True, False)
    for variant in ({"scalar_qk_rmsnorm": True}, {"scalar_metric_mode": "neg_two_dot"})
]


@pytest.mark.parametrize("overrides", _WAVE3_SCALAR_VARIANTS)
def test_wave3_scalar_metric_variants_are_pure_causal_invariant_and_static_exact(
    overrides: dict[str, object],
) -> None:
    ids, tgts = _ids(29)
    seed_all(55)
    m = AROLanguageModel(_tiny_cfg(**overrides)).eval()

    probs, audit = audit_pure_forward_ops(
        lambda: m.forward_pure_probs(ids), expected_dtype=torch.float32
    )
    assert audit.transcendental_ops == ()
    assert audit.unexpected_dtypes == ()
    assert _max_abs(probs.sum(dim=-1) - 1.0) < 1e-5

    assert measure_causal_leakage(m, ids) < 1e-12
    m64 = copy.deepcopy(m).to(dtype=torch.float64)
    assert measure_sim_invariance_breakdown(m64, ids, seed=1234).max_error < 1e-12
    _check_static_and_decode_fp64(m, ids)

    _ = m.train()
    loss = m.forward_loss(ids, tgts)
    backward_loss(loss)
    assert bool(torch.isfinite(loss).item())
    for p in m.parameters():
        assert p.grad is not None
        assert bool(torch.isfinite(p.grad).all().item())


@pytest.mark.parametrize(
    "overrides",
    [
        {"readout_mode": "alg_exp"},
        {"scalar_ffn_activation": "silu"},
        {"attn_weight_norm": "softmax"},
    ],
)
def test_wave3_transcendental_switches_keep_static_decode_exact(
    overrides: dict[str, object],
) -> None:
    ids, tgts = _ids(29)
    seed_all(66)
    m = AROLanguageModel(_tiny_cfg(**overrides))
    _check_static_and_decode_fp64(m, ids)
    _ = m.train()
    loss = m.forward_loss(ids, tgts)
    backward_loss(loss)
    assert bool(torch.isfinite(loss).item())
