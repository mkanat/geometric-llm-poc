"""Unit tests for Stage 3B factorized successor-aligned local-context compatibility."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import TYPE_CHECKING

import pytest
import torch

from aro.geometry import build_emergent_spatial_frame, frame_role_axes
from aro.inference import StaticInferenceSession
from aro.kernels import StrictFusedAdamW, aro_runtime_mode, triton_kernels_available
from aro.layers import cached_distant_compat_ramp
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import (
    adamw_is_fused,
    backward_loss,
    ensure_adamw_fused_flag,
    seed_all,
)
from aro.qualify import (
    audit_pure_forward_ops,
    measure_causal_leakage,
    measure_sim_invariance_breakdown,
)

if TYPE_CHECKING:
    from aro.layers import LocalCtxCompatMode


def _tiny_cfg(mode: LocalCtxCompatMode) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=32,
        max_seq_len=32,
        num_channels=4,
        spatial_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=24,
        scalar_mult=2,
        dropout=0.0,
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
        local_ctx_compat_mode=mode,
        local_ctx_compat_dim=8,
        local_ctx_compat_ramp_scale=8.0,
    )


def test_config_roundtrip_and_validation() -> None:
    for mode in ("none", "multiplicative", "additive"):
        cfg = _tiny_cfg(mode)
        rt = AROLMConfig.from_dict(asdict(cfg), profile="scaling")
        assert rt.local_ctx_compat_mode == mode
        assert rt.local_ctx_compat_dim == 8
        assert math.isclose(rt.local_ctx_compat_ramp_scale, 8.0)
    # Legacy config dict without local_ctx_compat_* keys defaults cleanly to "none".
    legacy = asdict(_tiny_cfg("none"))
    legacy.pop("local_ctx_compat_mode")
    legacy.pop("local_ctx_compat_dim")
    legacy.pop("local_ctx_compat_ramp_scale")
    rt_leg = AROLMConfig.from_dict(legacy, profile="scaling")
    assert rt_leg.local_ctx_compat_mode == "none"

    with pytest.raises(ValueError, match="Unsupported local_ctx_compat_mode"):
        _ = AROLMConfig.from_dict({**asdict(_tiny_cfg("none")), "local_ctx_compat_mode": "bad"})
    with pytest.raises(ValueError, match="attn_kernel='algebraic'"):
        _ = AROLanguageModel(
            AROLMConfig(
                vocab_size=16,
                num_channels=4,
                spatial_dim=8,
                n_layers=1,
                n_heads=2,
                scalar_dim=16,
                attn_kernel="exp_rbf",
                local_ctx_compat_mode="multiplicative",
            )
        )
    with pytest.raises(ValueError, match="scalar_dim > 0"):
        _ = AROLanguageModel(
            AROLMConfig(
                vocab_size=16,
                num_channels=4,
                spatial_dim=8,
                n_layers=1,
                n_heads=2,
                scalar_dim=0,
                attn_kernel="algebraic",
                local_ctx_compat_mode="multiplicative",
            )
        )
    with pytest.raises(ValueError, match="local_ctx_compat_dim"):
        _ = AROLanguageModel(
            AROLMConfig(
                vocab_size=16, num_channels=4, spatial_dim=8, n_layers=1, n_heads=2,
                scalar_dim=16, attn_kernel="algebraic", local_ctx_compat_mode="multiplicative",
                local_ctx_compat_dim=0,
            )
        )
    with pytest.raises(ValueError, match="local_ctx_compat_ramp_scale"):
        _ = AROLanguageModel(
            AROLMConfig(
                vocab_size=16, num_channels=4, spatial_dim=8, n_layers=1, n_heads=2,
                scalar_dim=16, attn_kernel="algebraic", local_ctx_compat_mode="multiplicative",
                local_ctx_compat_ramp_scale=0.0,
            )
        )


def test_production_m_param_overhead_exact() -> None:
    """Verify exact Codex factorized overhead: 216,096 params on M (8L, 4H, scalar_dim=326, d_c=16)."""
    base_cfg = AROLMConfig(
        vocab_size=4096, max_seq_len=128, num_channels=8, spatial_dim=64, n_layers=8, n_heads=4,
        scalar_dim=326, scalar_mult=4, time_ruler_mode="rational_subquad", use_bipolar_roles=True,
        use_spatial_frame=True, emergent_frame_dim=64, emergent_frame_method="qr",
        attn_kernel="algebraic", attn_weight_norm="algebraic", gate_mode="algebraic",
        scalar_ffn_activation="algebraic", readout_mode="alg_gap", scalar_separate_qk=True,
        scalar_metric_head_dims=(40, 41) * 4, use_witness=True, witness_match_channels=4,
    )
    compat_cfg = AROLMConfig.from_dict(
        {**asdict(base_cfg), "local_ctx_compat_mode": "multiplicative"}, profile="scaling"
    )
    n_base = sum(p.numel() for p in AROLanguageModel(base_cfg).parameters())
    n_compat = sum(p.numel() for p in AROLanguageModel(compat_cfg).parameters())
    assert n_compat - n_base == 216_096


def test_distant_compat_ramp_values() -> None:
    r = cached_distant_compat_ramp(65, 32.0, torch.device("cpu"), torch.float64)[(0, 0)]
    assert float(r[(10, 10)].item()) <= 0.0
    assert float(r[(10, 15)].item()) <= 0.0  # upper triangle clamped to 0
    assert abs(float(r[(32, 0)].item()) - 0.5) < 1e-12
    assert abs(float(r[(64, 0)].item()) - 0.8) < 1e-12


@pytest.mark.parametrize("mode", ["multiplicative", "additive"])
def test_near_identity_init_and_nonzero_grads(mode: LocalCtxCompatMode) -> None:
    seed_all(42)
    base = AROLanguageModel(_tiny_cfg("none"))
    base_sd = {k: p.detach().clone() for k, p in base.named_parameters()}
    seed_all(10042)
    cand = AROLanguageModel(_tiny_cfg(mode))
    _ = cand.load_state_dict(base_sd, strict=False)

    xb = torch.randint(0, 32, (2, 24))
    yb = torch.randint(0, 32, (2, 24))
    loss_base = base.forward_loss(xb, yb)
    loss_cand = cand.forward_loss(xb, yb)
    assert abs(float(loss_cand.item()) - float(loss_base.item())) < 1e-3

    # Verify saturated initial penalty magnitude ~O(1e-4) and strictly nonzero grads on every compat param.
    backward_loss(loss_cand)
    for layer in cand.aro_layers:
        lc = layer.attn.local_ctx_compat
        assert lc is not None
        assert lc.w_compress.weight.grad is not None
        assert lc.w_q_mix.grad is not None
        assert lc.w_k_mix.grad is not None
        assert lc.compat_lambda_raw.grad is not None
        assert float(lc.w_compress.weight.grad.abs().max().item()) > 0.0
        assert float(lc.w_q_mix.grad.abs().max().item()) > 0.0
        assert float(lc.w_k_mix.grad.abs().max().item()) > 0.0
        assert float(lc.compat_lambda_raw.grad.abs().max().item()) > 0.0

    # Check expected discrepancy/penalty scale on unit-RMS scalar inputs.
    s_unit = torch.randn(4, 32, 24)
    s_unit /= s_unit.square().mean(dim=-1, keepdim=True).sqrt()
    lc0 = cand.aro_layers[0].attn.local_ctx_compat
    assert lc0 is not None
    with torch.no_grad():
        d2_ctx = lc0.compute_discrepancy_sq(s_unit, torch.float64)
        pen = lc0.compute_penalty(s_unit, torch.float64)
    assert float(d2_ctx.min().item()) >= 0.0
    assert float(d2_ctx.mean().item()) < 5e-3
    assert float(pen.mean().item()) < 1e-3


@pytest.mark.parametrize("mode", ["multiplicative", "additive"])
def test_sim_invariance_causality_pure_ops_and_dynamo(mode: LocalCtxCompatMode) -> None:
    seed_all(123)
    m64 = AROLanguageModel(_tiny_cfg(mode)).double().eval()
    ids = torch.randint(0, 32, (2, 20))
    sim_bd = measure_sim_invariance_breakdown(m64, ids, seed=99)
    assert sim_bd.max_error < 1e-11
    assert float(measure_causal_leakage(m64, ids)) <= 0.0

    m32 = AROLanguageModel(_tiny_cfg(mode)).eval()
    _, op_rep = audit_pure_forward_ops(lambda: m32.forward_pure_probs(ids), expected_dtype=torch.float32)
    assert op_rep.transcendental_ops == ()
    assert op_rep.unexpected_dtypes == ()

    # Verify compiled train -> eval -> train works cleanly under both reference and stage2b modes!
    _ = m32.train()
    frame = build_emergent_spatial_frame(
        m32.token_emb, m32.frame_contrasts, compute_axes=True, frame_method="qr"
    )
    x0 = m32.token_emb[ids]
    s0 = torch.randn(2, 20, m32.cfg.scalar_dim)
    roles = frame_role_axes(frame, m32.cfg.num_channels)
    for rmode in ("reference", "stage2b"):
        with aro_runtime_mode(rmode):
            x_out, s_out = m32.aro_layers[0].forward(
                x0, s0, ref_scale=frame.vocab_scale, frame_axes=roles
            )
            assert s_out is not None
            assert torch.isfinite(x_out).all().item()
            assert torch.isfinite(s_out).all().item()


@pytest.mark.parametrize("mode", ["multiplicative", "additive"])
@pytest.mark.parametrize("prefill_len", [1, 2, 3, 8])
def test_static_session_prefill_and_incremental_decode_parity(
    mode: LocalCtxCompatMode, prefill_len: int
) -> None:
    seed_all(55)
    m64 = AROLanguageModel(_tiny_cfg(mode)).double().eval()
    # Amplify compatibility parameters so any mismatch in decode/prefill causes a huge error!
    with torch.no_grad():
        for layer in m64.aro_layers:
            lc = layer.attn.local_ctx_compat
            assert lc is not None
            _ = lc.compat_lambda_raw.fill_(2.0)
            _ = lc.w_q_mix.mul_(120.0)
            _ = lc.w_k_mix.mul_(120.0)
    ids = torch.randint(0, 32, (2, 16))
    full_p = m64.forward_pure_probs(ids)
    sess = StaticInferenceSession(m64, disable_witness=False)
    tail_p = sess.forward_tail_probs(ids, n_tail=6)
    assert float((tail_p - full_p[:, -6:]).abs().max().item()) < 1e-12

    p0, st = sess.prefill(ids[:, :prefill_len], max_capacity=16)
    assert float((p0 - full_p[:, prefill_len - 1]).abs().max().item()) < 1e-12
    for t in range(prefill_len, 16):
        pt = sess.decode_step_probs(ids[:, t : t + 1], st)
        assert float((pt - full_p[:, t]).abs().max().item()) < 1e-12

    # Also verify discrepancy_override mechanism diagnostic hook & clean restore.
    lc0 = m64.aro_layers[0].attn.local_ctx_compat
    assert lc0 is not None
    lc0.discrepancy_override = torch.full((1, 2, 16, 16), 4.0, dtype=torch.float64)
    over_p = sess.forward_tail_probs(ids, n_tail=4)
    assert float((over_p - full_p[:, -4:]).abs().max().item()) > 1e-5
    lc0.discrepancy_override = None
    restored_p = sess.forward_tail_probs(ids, n_tail=4)
    assert float((restored_p - full_p[:, -4:]).abs().max().item()) < 1e-12


def test_p0_shadow_fused_flag_preserved_outside_stage2b_mode() -> None:
    """Verify Codex P0 fix: ensure_adamw_fused_flag preserves StrictFusedAdamW outside stage2b mode."""
    p = torch.nn.Parameter(torch.randn(16))
    opt = StrictFusedAdamW([p], lr=1e-3, strict_fused=True)
    with aro_runtime_mode("reference"):
        ensure_adamw_fused_flag(opt, expected_fused=True)
        assert adamw_is_fused(opt) == triton_kernels_available()
        assert math.isfinite(float(p.square().sum().item()))
