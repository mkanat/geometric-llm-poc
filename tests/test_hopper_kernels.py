"""Comprehensive verification tests for Hopper pure-geometric optimizations and Triton kernels."""

from __future__ import annotations

import ast
import copy
import inspect
import os
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro import _triton_ops, kernels, layers  # noqa: PLC2701
from aro.data import phase3_corpus
from aro.geometry import (
    alg_gap_weights_and_min,
    causal_prefix_mean_dist_sq_ref,
    causal_prefix_rms_scale,
    channel_pairwise_dist_sq,
    pairwise_rms_scale,
    random_orthogonal,
    safe_sqrt,
)
from aro.kernels import (
    StrictFusedAdamW,
    aro_runtime_mode,
    audit_stage2b_forward_kernels,
    bf16_attn_sv_mode,
    compute_grad_clip_scale,
    exact_pairwise_dist_sq,
    exact_pairwise_dist_sq_bwd_centered_ref,
    fast_dist_bwd_mode,
    flash_alg_attn_mode,
    fused_causal_prefix_rms_scale,
    geom_block_fusion_mode,
    get_triton_launch_counts,
    prefix_scan_mode,
    reset_triton_launch_counts,
    triton_kernels_available,
    try_fused_flash_alg_attention,
)
from aro.layers import AROLayerConfig, GeometricEquivariantBlock, MetricGapAttention
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import (
    HybridMuonAdamW,
    ModelOptimizerConfig,
    backward_loss,
    build_model_optimizer,
    clip_and_step_optimizer,
    is_muon_eligible_param,
    seed_all,
    step_optimizer,
)
from aro.train.scaling_runner import ScalingJobSpec

if TYPE_CHECKING:
    from torch import Tensor

_CUDA_TRITON = torch.cuda.is_available() and triton_kernels_available()
_INTERPRET = (not _CUDA_TRITON) and triton_kernels_available() and os.environ.get("TRITON_INTERPRET") == "1"
_TRITON_EXEC = _CUDA_TRITON or _INTERPRET


def _triton_device() -> torch.device:
    return torch.device("cuda" if _CUDA_TRITON else "cpu")


def _enable_interpret_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow Triton interpreter CPU execution of strict-FP32 Stage 2b kernels."""
    if _CUDA_TRITON:
        return

    def _is_fp32(x: Tensor) -> bool:
        return kernels.get_aro_runtime_mode() == "stage2b" and x.dtype == torch.float32

    monkeypatch.setattr(kernels, "_can_use_triton_fp32_cuda", _is_fp32)


def _wrap_geom_interpret() -> object:
    """Bypass `.is_cuda` checks inside `try_fused_geom_equiv_block` for CPU TRITON_INTERPRET=1."""

    def _call(  # noqa: PLR0914
        x: Tensor,
        vc: Tensor,
        weights: tuple[Tensor, Tensor, Tensor],
        gates: tuple[Tensor, Tensor, Tensor, Tensor],
        dg: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor] | None:
        w1, w2, w3 = weights
        g1_w, g1_b, g2_w, res_alpha = gates
        bsz, seq_len, num_ch, dim_n = x.shape
        hid_ch = int(w1.shape[0])
        has_dg = dg is not None
        dg1_2d = dg[0].reshape(bsz * seq_len, hid_ch) if dg is not None else g1_w.new_empty((0, hid_ch))
        dg2_2d = dg[1].reshape(bsz * seq_len, hid_ch) if dg is not None else g1_w.new_empty((0, hid_ch))
        xo, cos_t, nu = kernels._OP_GEOM_BLOCK_FWD(  # pyright: ignore[reportPrivateUsage]
            x.reshape(bsz * seq_len, num_ch, dim_n),
            vc.reshape(bsz * seq_len, num_ch, dim_n),
            w1,
            w2,
            w3,
            g1_w,
            g1_b,
            g2_w,
            res_alpha.reshape(()),
            dg1_2d,
            dg2_2d,
            has_dg,
        )
        return (
            xo.reshape(bsz, seq_len, num_ch, dim_n),
            cos_t.reshape(bsz, seq_len, hid_ch, 1),
            nu.reshape(bsz, seq_len, hid_ch, 1),
        )

    return _call


def _wrap_flash_interpret() -> object:
    """Bypass `.is_cuda` checks inside `try_fused_flash_alg_attention` for CPU TRITON_INTERPRET=1."""

    def _call(  # noqa: PLR0914
        geom_inputs: tuple[Tensor, Tensor | None, Tensor, Tensor],
        scalar_inputs: tuple[Tensor, Tensor, Tensor],
        head_params: tuple[Tensor, Tensor, Tensor | None, Tensor],
        *,
        log2_power: int,
        bf16_sv: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_c, r_pos, d_scale_m, v_vec = geom_inputs
        sq, sk, sv = scalar_inputs
        beta, gamma_t, tau, lam_s_scaled = head_params
        use_bipolar = r_pos is not None
        use_subquad = tau is not None
        r_eff = r_pos if r_pos is not None else u_c.new_empty((0, int(u_c.shape[-1])))
        tau_eff = tau if tau is not None else beta.new_zeros(beta.shape)
        s_agg, v_agg, mean_d, mean_d2, _, _, _ = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
            u_c,
            r_eff,
            d_scale_m,
            sq,
            sk,
            sv,
            v_vec,
            beta,
            gamma_t,
            tau_eff,
            lam_s_scaled,
            log2_power,
            use_bipolar,
            use_subquad,
            bf16_sv,
        )
        return s_agg, v_agg, mean_d, mean_d2

    return _call


def test_stage2b_pure_forward_audit_includes_hopper_kernels() -> None:
    report = audit_stage2b_forward_kernels()
    assert report.passed is True
    assert all(len(v) == 0 for v in report.kernel_violations.values())
    for name in (
        "_alg_gap_weights_stats_tiled_fwd_kernel",
        "_causal_prefix_mean_d2_fwd_kernel",
        "_geom_equiv_block_fwd_kernel",
        "_flash_alg_attn_fwd_kernel",
        "_hopper_gram_kernel",
        "_hopper_rows_kernel",
        "_hopper_apply_kernel",
        "_hopper_dot_acc",
    ):
        assert name in report.pure_forward_triton_kernels
    for op_name in (
        "aro::causal_prefix_mean_d2_fwd",
        "aro::geom_equiv_block_fwd",
        "aro::flash_alg_attn_fwd",
    ):
        assert op_name in report.pure_forward_custom_ops


def test_phase3_corpus_does_not_eagerly_import_tokenizers_trainers() -> None:
    src = Path(inspect.getfile(phase3_corpus)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "tokenizers":
            imported = {alias.name for alias in node.names}
            assert "trainers" not in imported


@pytest.mark.parametrize(("seq_len", "num_ch", "dim"), [(1, 4, 8), (17, 4, 8), (33, 6, 52)])
def test_causal_prefix_rms_scale_parity_and_sim_invariance(  # noqa: PLR0914
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    num_ch: int,
    dim: int,
) -> None:
    seed_all(100 + seq_len)
    dev = _triton_device()
    u_base = torch.randn(2, 2, seq_len, num_ch, dim, device=dev)
    u_ref = (u_base + 500.0).detach().clone().requires_grad_()
    ref_scale = torch.tensor(1.75, device=dev, dtype=torch.float32)
    s_ref = pairwise_rms_scale(
        channel_pairwise_dist_sq(u_ref), causal=True, ref_scale=ref_scale, ref_weight=1e-3
    )
    grad_out = torch.randn_like(s_ref)
    (g_ref,) = torch.autograd.grad(s_ref, u_ref, grad_out)

    # Pure-PyTorch O(L) reference path.
    u_lin = u_ref.detach().clone().requires_grad_()
    s_lin = causal_prefix_rms_scale(u_lin, causal=True, ref_scale=ref_scale, ref_weight=1e-3)
    (g_lin,) = torch.autograd.grad(s_lin, u_lin, grad_out)
    torch.testing.assert_close(s_lin, s_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_lin, g_ref, rtol=1e-4, atol=1e-4)

    # Exact FP64 autograd check on CPU.
    u64 = torch.randn(1, 1, min(seq_len, 7), 2, 4, dtype=torch.float64, requires_grad=True)
    ref64 = torch.tensor(1.75, dtype=torch.float64)

    def _prefix_scale_fn(t: Tensor) -> Tensor:
        return causal_prefix_rms_scale(t, causal=True, ref_scale=ref64, ref_weight=1e-3)

    assert torch.autograd.gradcheck(_prefix_scale_fn, (u64,))

    # Exact Sim(N) equivariance under rotation + reflection + scale + translation.
    rot = random_orthogonal(
        dim,
        include_reflection=True,
        device=torch.device("cpu"),
        generator=torch.Generator(device="cpu").manual_seed(7),
    ).to(dev)
    lam = 19.5
    shift = torch.randn(1, 1, 1, 1, dim, device=dev) * 250.0
    s_base = causal_prefix_rms_scale(u_base, causal=True, ref_scale=ref_scale, ref_weight=1e-3)
    u_sim = (u_base * lam) @ rot.T + shift
    s_sim = causal_prefix_rms_scale(u_sim, causal=True, ref_scale=ref_scale * lam, ref_weight=1e-3)
    torch.testing.assert_close(s_sim, s_base * lam, rtol=1e-4, atol=1e-4)

    if _TRITON_EXEC:
        _enable_interpret_fp32(monkeypatch)
        reset_triton_launch_counts()
        u_tri = u_ref.detach().clone().requires_grad_()
        with aro_runtime_mode("stage2b"):
            s_tri = fused_causal_prefix_rms_scale(
                u_tri, causal=True, ref_scale=ref_scale, ref_weight=1e-3
            )
            (g_tri,) = torch.autograd.grad(s_tri, u_tri, grad_out)
        counts = get_triton_launch_counts()
        assert counts["causal_prefix_scale_fwd"] == 1
        assert counts["causal_prefix_scale_bwd"] == 1
        torch.testing.assert_close(s_tri, s_ref.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(g_tri, g_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(("num_ch", "dim", "scalar_dim"), [(8, 64, 64), (5, 20, 0)])
def test_fused_geom_equiv_block_parity_and_sim_invariance(  # noqa: PLR0914, PLR0915
    monkeypatch: pytest.MonkeyPatch,
    num_ch: int,
    dim: int,
    scalar_dim: int,
) -> None:
    seed_all(202 + num_ch)
    dev = _triton_device()
    cfg = AROLayerConfig(
        num_channels=num_ch,
        n_heads=2,
        head_channels=max(1, num_ch // 2),
        hidden_channels=2 * num_ch,
        scalar_dim=scalar_dim,
        scalar_mult=2,
        causal=True,
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
    )
    blk_ref = GeometricEquivariantBlock(cfg).to(dev)
    blk_fast = GeometricEquivariantBlock(cfg).to(dev)
    _ = blk_fast.load_state_dict(blk_ref.state_dict())

    x0 = torch.randn(2, 11, num_ch, dim, device=dev)
    _ = x0[(0, 0)].zero_()
    s0 = torch.randn(2, 11, scalar_dim, device=dev) if scalar_dim > 0 else None

    x_ref = x0.clone().requires_grad_()
    s_ref = s0.clone().requires_grad_() if s0 is not None else None
    xo_ref, so_ref = blk_ref.forward(x_ref, s_ref)
    gx = torch.randn_like(xo_ref)
    gs = torch.randn_like(so_ref) if so_ref is not None else None
    loss_ref = (xo_ref * gx).sum() + (
        (so_ref * gs).sum() if (so_ref is not None and gs is not None) else 0.0
    )
    backward_loss(loss_ref)

    if not _TRITON_EXEC:
        return
    _enable_interpret_fp32(monkeypatch)
    if _INTERPRET:
        wrapped_geom = _wrap_geom_interpret()
        monkeypatch.setattr(kernels, "try_fused_geom_equiv_block", wrapped_geom)
        monkeypatch.setattr(layers, "try_fused_geom_equiv_block", wrapped_geom)
    reset_triton_launch_counts()
    x_fast = x0.clone().requires_grad_()
    s_fast = s0.clone().requires_grad_() if s0 is not None else None
    with aro_runtime_mode("stage2b"), geom_block_fusion_mode(enabled=True):
        xo_fast, so_fast = blk_fast.forward(x_fast, s_fast)
        loss_fast = (xo_fast * gx).sum() + (
            (so_fast * gs).sum() if (so_fast is not None and gs is not None) else 0.0
        )
        backward_loss(loss_fast)
    counts = get_triton_launch_counts()
    assert counts["geom_block_fwd"] == 1
    assert counts["geom_block_bwd"] == 1
    torch.testing.assert_close(xo_fast, xo_ref, rtol=1e-5, atol=1e-5)
    if so_ref is not None and so_fast is not None:
        torch.testing.assert_close(so_fast, so_ref, rtol=1e-5, atol=1e-5)
    assert x_fast.grad is not None
    assert x_ref.grad is not None
    torch.testing.assert_close(x_fast.grad, x_ref.grad, rtol=2e-4, atol=2e-4)
    if s_ref is not None and s_fast is not None:
        assert s_fast.grad is not None
        assert s_ref.grad is not None
        torch.testing.assert_close(s_fast.grad, s_ref.grad, rtol=2e-4, atol=2e-4)
    for (name, p_ref), (_, p_fast) in zip(
        blk_ref.named_parameters(), blk_fast.named_parameters(), strict=True
    ):
        assert p_ref.grad is not None, name
        assert p_fast.grad is not None, name
        torch.testing.assert_close(p_fast.grad, p_ref.grad, rtol=2e-4, atol=2e-4, msg=name)

    rot = random_orthogonal(
        dim,
        include_reflection=True,
        device=torch.device("cpu"),
        generator=torch.Generator(device="cpu").manual_seed(9),
    ).to(dev)
    lam = 7.25
    shift = torch.randn(1, 1, 1, dim, device=dev) * 40.0
    x_sim = (x0 * lam) @ rot.T + shift
    with torch.no_grad(), aro_runtime_mode("stage2b"), geom_block_fusion_mode(enabled=True):
        xo_sim, so_sim = blk_fast.forward(x_sim, s0)
    torch.testing.assert_close(xo_sim, (xo_ref.detach() * lam) @ rot.T + shift, rtol=2e-4, atol=2e-4)
    if so_ref is not None and so_sim is not None:
        torch.testing.assert_close(so_sim, so_ref.detach(), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize(
    "case",
    [
        (19, True, "rational_subquad", False, False),
        (35, True, "rational_subquad", True, True),
        (17, False, "linear", False, True),
    ],
)
def test_flash_alg_attn_parity_ties_and_sim_invariance(  # noqa: PLR0914, PLR0915
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[int, bool, str, bool, bool],
) -> None:
    if not _TRITON_EXEC:
        pytest.skip("Requires CUDA+Triton or TRITON_INTERPRET=1")
    seq_len, use_bipolar, time_mode, qk_rmsnorm, tied_tokens = case
    seed_all(303 + seq_len)
    dev = _triton_device()
    num_ch, dim, n_heads, scalar_dim = 8, 16, 4, 64
    cfg = AROLayerConfig(
        num_channels=num_ch,
        n_heads=n_heads,
        head_channels=num_ch // n_heads,
        scalar_dim=scalar_dim,
        use_time_ruler=True,
        time_ruler_mode="rational_subquad" if time_mode == "rational_subquad" else "linear",
        use_bipolar_roles=use_bipolar,
        causal=True,
        attn_kernel="algebraic",
        attn_weight_norm="algebraic",
        attn_log2_power=4,
        scalar_separate_qk=True,
        scalar_qk_rmsnorm=qk_rmsnorm,
        scalar_metric_head_dim=20,
    )
    attn_ref = MetricGapAttention(cfg).to(dev)
    attn_fast = MetricGapAttention(cfg).to(dev)
    _ = attn_fast.load_state_dict(attn_ref.state_dict())

    x0 = torch.randn(2, seq_len, num_ch, dim, device=dev)
    s0 = torch.randn(2, seq_len, scalar_dim, device=dev)
    if tied_tokens:
        x0[:, 3] = x0[:, 1]
        s0[:, 3] = s0[:, 1]
        x0[:, 7] = x0[:, 2]
        s0[:, 7] = s0[:, 2]
    ref_scale = torch.tensor(2.3, device=dev, dtype=torch.float32)
    frame_axes = torch.randn(num_ch, dim, device=dev)

    x_ref = x0.clone().requires_grad_()
    s_ref = s0.clone().requires_grad_()
    fa_ref = frame_axes.clone().requires_grad_()
    with aro_runtime_mode("reference"):
        xo_ref, so_ref = attn_ref.forward(x_ref, s_ref, ref_scale=ref_scale, frame_axes=fa_ref)
    assert so_ref is not None
    gx = torch.randn_like(xo_ref)
    gs = torch.randn_like(so_ref)
    backward_loss((xo_ref * gx).sum() + (so_ref * gs).sum())

    _enable_interpret_fp32(monkeypatch)
    if _INTERPRET:
        wrapped_flash = _wrap_flash_interpret()
        monkeypatch.setattr(kernels, "try_fused_flash_alg_attention", wrapped_flash)
        monkeypatch.setattr(layers, "try_fused_flash_alg_attention", wrapped_flash)
    reset_triton_launch_counts()
    x_fast = x0.clone().requires_grad_()
    s_fast = s0.clone().requires_grad_()
    fa_fast = frame_axes.clone().requires_grad_()
    with (
        aro_runtime_mode("stage2b"),
        flash_alg_attn_mode(enabled=True),
        bf16_attn_sv_mode(enabled=False),
    ):
        xo_fast, so_fast = attn_fast.forward(x_fast, s_fast, ref_scale=ref_scale, frame_axes=fa_fast)
        assert so_fast is not None
        backward_loss((xo_fast * gx).sum() + (so_fast * gs).sum())

    counts = get_triton_launch_counts()
    assert counts["flash_alg_attn_fwd"] == 1
    assert counts["flash_alg_attn_bwd"] == 1
    assert counts["causal_prefix_scale_fwd"] == 1
    assert counts["causal_prefix_scale_bwd"] == 1

    torch.testing.assert_close(xo_fast, xo_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(so_fast, so_ref, rtol=1e-4, atol=1e-4)
    assert x_fast.grad is not None
    assert x_ref.grad is not None
    assert s_fast.grad is not None
    assert s_ref.grad is not None
    torch.testing.assert_close(x_fast.grad, x_ref.grad, rtol=5e-4, atol=5e-4)
    torch.testing.assert_close(s_fast.grad, s_ref.grad, rtol=5e-4, atol=5e-4)
    if use_bipolar:
        assert fa_fast.grad is not None
        assert fa_ref.grad is not None
        torch.testing.assert_close(fa_fast.grad, fa_ref.grad, rtol=5e-4, atol=5e-4)
    for (name, p_ref), (_, p_fast) in zip(
        attn_ref.named_parameters(), attn_fast.named_parameters(), strict=True
    ):
        assert p_ref.grad is not None, name
        assert p_fast.grad is not None, name
        torch.testing.assert_close(p_fast.grad, p_ref.grad, rtol=1e-3, atol=5e-4, msg=name)

    rot = random_orthogonal(
        dim,
        include_reflection=True,
        device=torch.device("cpu"),
        generator=torch.Generator(device="cpu").manual_seed(11),
    ).to(dev)
    lam = 13.0
    shift = torch.randn(1, 1, 1, dim, device=dev) * 80.0
    x_sim = (x0 * lam) @ rot.T + shift
    fa_sim = (frame_axes * lam) @ rot.T
    with torch.no_grad(), aro_runtime_mode("stage2b"), flash_alg_attn_mode(enabled=True):
        xo_sim, so_sim = attn_fast.forward(x_sim, s0, ref_scale=ref_scale * lam, frame_axes=fa_sim)
    assert so_sim is not None
    torch.testing.assert_close(xo_sim, (xo_ref.detach() * lam) @ rot.T + shift, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(so_sim, so_ref.detach(), rtol=2e-4, atol=2e-4)


def test_tiled_alg_gap_kernel_parity() -> None:  # noqa: PLR0914
    if not _TRITON_EXEC:
        pytest.skip("Requires CUDA+Triton or TRITON_INTERPRET=1")
    seed_all(404)
    dev = _triton_device()
    n_heads, seq_len = 2, 70
    d2 = torch.rand(1, n_heads, seq_len, seq_len, device=dev, dtype=torch.float32) * 3.0
    d2[:, :, 10, 2] = d2[:, :, 10, 5]
    beta = torch.tensor([1.5, 2.75], device=dev, dtype=torch.float32)
    mask = torch.tril(torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool))

    d2_ref = d2.clone().requires_grad_()
    beta_ref = beta.clone().requires_grad_()
    alpha_ref, d2_min_ref = alg_gap_weights_and_min(
        d2_ref, beta_ref.view(1, n_heads, 1, 1), log2_power=4, mask=mask, assume_nonempty_rows=True
    )
    md_ref = (alpha_ref * safe_sqrt(d2_ref)).sum(dim=-1)
    md2_ref = (alpha_ref * d2_ref).sum(dim=-1)
    ga = torch.randn_like(alpha_ref)
    gmd = torch.randn_like(md_ref)
    gmd2 = torch.randn_like(md2_ref)
    backward_loss((alpha_ref * ga).sum() + (md_ref * gmd).sum() + (md2_ref * gmd2).sum())

    n_rows = n_heads * seq_len
    d2_2d = d2.reshape(n_rows, seq_len).contiguous()
    alpha_t = torch.empty_like(d2_2d)
    d2_min_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    md_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    md2_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    _ = _triton_ops._alg_gap_weights_stats_tiled_fwd_kernel[(n_rows,)](  # pyright: ignore[reportPrivateUsage]
        d2_2d, beta, alpha_t, d2_min_t, md_t, md2_t, seq_len, seq_len, n_heads,
        log2_power=4, mask_mode=1, compute_stats=1, block_n=32,
    )
    gd2_t = torch.empty_like(d2_2d)
    row_gb = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    _ = _triton_ops._alg_gap_weights_stats_tiled_bwd_kernel[(n_rows,)](  # pyright: ignore[reportPrivateUsage]
        d2_2d, beta, alpha_t, d2_min_t, ga.reshape(n_rows, seq_len).contiguous(),
        d2_min_t, gmd.reshape(n_rows).contiguous(), gmd2.reshape(n_rows).contiguous(),
        gd2_t, row_gb, seq_len, seq_len, n_heads,
        log2_power=4, mask_mode=1, has_stats=1, has_g_min=0, block_n=32,
    )
    torch.testing.assert_close(alpha_t.reshape_as(alpha_ref), alpha_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(d2_min_t.reshape_as(d2_min_ref), d2_min_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(md_t.reshape_as(md_ref), md_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(md2_t.reshape_as(md2_ref), md2_ref.detach(), rtol=1e-5, atol=1e-5)
    assert d2_ref.grad is not None
    assert beta_ref.grad is not None
    torch.testing.assert_close(gd2_t.reshape_as(d2_ref), d2_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        row_gb.view(1, n_heads, seq_len).sum(dim=(0, 2)), beta_ref.grad, rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("max_norm", [0.25, 100.0])
def test_clip_fused_strict_adamw_matches_unfused_clip_plus_adamw(
    max_norm: float,
) -> None:
    seed_all(505)
    dev = _triton_device()
    p1_ref = torch.nn.Parameter(torch.randn(32, 16, device=dev))
    p2_ref = torch.nn.Parameter(torch.randn(16, device=dev))
    p1_opt = torch.nn.Parameter(p1_ref.detach().clone())
    p2_opt = torch.nn.Parameter(p2_ref.detach().clone())

    opt_ref = torch.optim.AdamW(
        [
            {"params": [p1_ref], "lr": 3e-3, "weight_decay": 0.0125},
            {"params": [p2_ref], "lr": 6e-3, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=False,
    )
    opt_fast = StrictFusedAdamW(
        [
            {"params": [p1_opt], "lr": 3e-3, "weight_decay": 0.0125},
            {"params": [p2_opt], "lr": 6e-3, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        strict_fused=True,
    )

    for step in range(4):
        g1 = torch.randn_like(p1_ref) * (2.0 if step % 2 == 0 else 0.05)
        g2 = torch.randn_like(p2_ref) * 0.5
        p1_ref.grad = g1.clone()
        p2_ref.grad = g2.clone()
        p1_opt.grad = g1.clone()
        p2_opt.grad = g2.clone()

        norm_ref = torch.nn.utils.clip_grad_norm_([p1_ref, p2_ref], max_norm)
        step_optimizer(opt_ref)

        norm_check, scale_check = compute_grad_clip_scale([p1_opt, p2_opt], max_norm)
        torch.testing.assert_close(norm_check, norm_ref, rtol=1e-6, atol=1e-6)
        assert float(scale_check.item()) <= 1.0

        norm_fast = clip_and_step_optimizer(opt_fast, [p1_opt, p2_opt], max_norm)
        torch.testing.assert_close(norm_fast, norm_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(p1_opt, p1_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(p2_opt, p2_ref, rtol=1e-6, atol=1e-6)
    if _CUDA_TRITON:
        assert opt_fast.triton_step_count == 4


def test_fast_dist_bwd_and_meta_fake_ops() -> None:  # noqa: PLR0914
    seed_all(606)
    q = torch.randn(3, 12, 2, 8, requires_grad=True)
    k = torch.randn(3, 12, 2, 8, requires_grad=True)
    d2 = exact_pairwise_dist_sq(q, k, causal=True)
    g_out = torch.randn_like(d2)
    gq_ref, gk_ref = torch.autograd.grad(d2, (q, k), g_out)
    gq_c, gk_c = exact_pairwise_dist_sq_bwd_centered_ref(
        q.detach().flatten(-2), k.detach().flatten(-2), g_out.tril()
    )
    torch.testing.assert_close(gq_c.reshape_as(q), gq_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gk_c.reshape_as(k), gk_ref, rtol=1e-4, atol=1e-4)
    with fast_dist_bwd_mode(enabled=True):
        assert kernels.get_fast_dist_bwd() is True
    assert kernels.get_fast_dist_bwd() is False

    u_m = torch.empty((4, 33, 64), device="meta", requires_grad=True)
    md2_m = kernels._OP_CAUSAL_PREFIX_D2_FWD(u_m)  # pyright: ignore[reportPrivateUsage]
    assert md2_m.shape == (4, 33)
    (gu_m,) = torch.autograd.grad(md2_m.sum(), u_m)
    assert gu_m.shape == u_m.shape

    x_m = torch.empty((16, 8, 64), device="meta", requires_grad=True)
    vc_m = torch.empty((16, 8, 64), device="meta", requires_grad=True)
    w1_m = torch.empty((16, 8), device="meta", requires_grad=True)
    w2_m = torch.empty((16, 8), device="meta", requires_grad=True)
    w3_m = torch.empty((8, 16), device="meta", requires_grad=True)
    g1w_m = torch.empty((16,), device="meta", requires_grad=True)
    g1b_m = torch.empty((16,), device="meta", requires_grad=True)
    g2w_m = torch.empty((16,), device="meta", requires_grad=True)
    ra_m = torch.empty((), device="meta", requires_grad=True)
    dg1_m = torch.empty((16, 16), device="meta", requires_grad=True)
    dg2_m = torch.empty((16, 16), device="meta", requires_grad=True)
    has_dg = True
    xo_m, cos_m, nu_m = kernels._OP_GEOM_BLOCK_FWD(  # pyright: ignore[reportPrivateUsage]
        x_m, vc_m, w1_m, w2_m, w3_m, g1w_m, g1b_m, g2w_m, ra_m, dg1_m, dg2_m, has_dg
    )
    assert xo_m.shape == (16, 8, 64)
    assert cos_m.shape == (16, 16)
    assert nu_m.shape == (16, 16)

    fu_m = torch.empty((2, 2, 3000, 64), device="meta", requires_grad=True)
    fr_m = torch.empty((2, 64), device="meta", requires_grad=True)
    fds_m = torch.empty((2, 2, 3000), device="meta", requires_grad=True)
    fsq_m = torch.empty((2, 4, 3000, 32), device="meta", requires_grad=True)
    fsk_m = torch.empty((2, 4, 3000, 32), device="meta", requires_grad=True)
    fsv_m = torch.empty((2, 4, 3000, 48), device="meta", requires_grad=True)
    fvv_m = torch.empty((2, 4, 3000, 32), device="meta", requires_grad=True)
    fb_m = torch.empty((4,), device="meta", requires_grad=True)
    fgt_m = torch.empty((4,), device="meta", requires_grad=True)
    ftau_m = torch.empty((4,), device="meta", requires_grad=True)
    flam_m = torch.empty((4,), device="meta", requires_grad=True)
    use_bipolar, use_subquad, bf16_sv = True, True, False
    sa_m, va_m, fmd_m, fmd2_m, _, _, _ = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
        fu_m, fr_m, fds_m, fsq_m, fsk_m, fsv_m, fvv_m, fb_m, fgt_m, ftau_m, flam_m,
        4, use_bipolar, use_subquad, bf16_sv,
    )
    assert sa_m.shape == (2, 4, 3000, 48)
    assert va_m.shape == (2, 4, 3000, 32)
    assert fmd_m.shape == (2, 4, 3000)
    assert fmd2_m.shape == (2, 4, 3000)


def test_end_to_end_aro_lm_stage2b_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _TRITON_EXEC:
        pytest.skip("Requires CUDA+Triton or TRITON_INTERPRET=1")
    seed_all(707)
    dev = _triton_device()
    cfg = AROLMConfig(
        vocab_size=48,
        max_seq_len=32,
        num_channels=8,
        spatial_dim=16,
        n_layers=2,
        n_heads=4,
        scalar_dim=64,
        scalar_mult=2,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        emergent_frame_method="qr",
        use_witness=False,
    )
    m_ref = AROLanguageModel(cfg).to(dev)
    m_fast = AROLanguageModel(cfg).to(dev)
    _ = m_fast.load_state_dict(m_ref.state_dict())
    xb = torch.randint(0, 48, (2, 19), device=dev)
    yb = torch.randint(0, 48, (2, 19), device=dev)

    with aro_runtime_mode("reference"):
        loss_ref = m_ref.forward_loss(xb, yb)
        backward_loss(loss_ref)

    _enable_interpret_fp32(monkeypatch)
    if _INTERPRET:
        wrapped_geom = _wrap_geom_interpret()
        wrapped_flash = _wrap_flash_interpret()
        monkeypatch.setattr(kernels, "try_fused_geom_equiv_block", wrapped_geom)
        monkeypatch.setattr(layers, "try_fused_geom_equiv_block", wrapped_geom)
        monkeypatch.setattr(kernels, "try_fused_flash_alg_attention", wrapped_flash)
        monkeypatch.setattr(layers, "try_fused_flash_alg_attention", wrapped_flash)
    reset_triton_launch_counts()
    with (
        aro_runtime_mode("stage2b"),
        flash_alg_attn_mode(enabled=True),
        geom_block_fusion_mode(enabled=True),
    ):
        loss_fast = m_fast.forward_loss(xb, yb)
        backward_loss(loss_fast)

    counts = get_triton_launch_counts()
    assert counts["flash_alg_attn_fwd"] == 2
    assert counts["flash_alg_attn_bwd"] == 2
    assert counts["geom_block_fwd"] == 2
    assert counts["geom_block_bwd"] == 2
    assert counts["causal_prefix_scale_fwd"] == 2
    assert counts["causal_prefix_scale_bwd"] == 2
    torch.testing.assert_close(loss_fast, loss_ref, rtol=1e-4, atol=1e-4)
    for (name, p_ref), (_, p_fast) in zip(
        m_ref.named_parameters(), m_fast.named_parameters(), strict=True
    ):
        assert p_ref.grad is not None, name
        assert p_fast.grad is not None, name
        torch.testing.assert_close(p_fast.grad, p_ref.grad, rtol=2e-3, atol=1e-3, msg=name)


def test_hybrid_muon_adamw_partition_step_and_roundtrip() -> None:  # noqa: PLR0915
    seed_all(808)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=8,
        n_layers=2,
        n_heads=4,
        scalar_dim=32,
        scalar_mult=2,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        emergent_frame_method="qr",
        use_witness=False,
    )
    model = AROLanguageModel(cfg)
    opt = build_model_optimizer(
        model,
        ModelOptimizerConfig(
            optimizer_mode="muon_adamw",
            lr=3e-3,
            weight_decay=0.0125,
            emb_weight_decay=0.0,
            use_fused=False,
        ),
    )
    assert isinstance(opt, HybridMuonAdamW)
    assert opt.muon is not None
    assert opt.adamw is not None
    muon_ids = {
        id(p)
        for g in opt.muon.param_groups
        for p in cast("list[Tensor]", g["params"])
    }
    adam_ids = {
        id(p)
        for g in opt.adamw.param_groups
        for p in cast("list[Tensor]", g["params"])
    }
    assert muon_ids.isdisjoint(adam_ids)
    for name, p in model.named_parameters():
        if is_muon_eligible_param(name, p):
            assert id(p) in muon_ids, name
        else:
            assert id(p) in adam_ids, name

    # Verify LR propagation via shared param_groups, step, clip, and checkpoint round-trip.
    for group in opt.param_groups:
        group["lr"] = 2e-3
    assert opt.muon.param_groups[0]["lr"] == pytest.approx(2e-3)
    assert opt.adamw.param_groups[0]["lr"] == pytest.approx(2e-3)

    xb = torch.randint(0, 32, (2, 12))
    yb = torch.randint(0, 32, (2, 12))
    params = list(model.parameters())
    loss0 = model.forward_loss(xb, yb)
    backward_loss(loss0)
    gn = clip_and_step_optimizer(opt, params, 1.0)
    assert torch.isfinite(gn)

    # Round-trip state_dict and verify next step is bitwise identical.
    model2 = AROLanguageModel(cfg)
    _ = model2.load_state_dict(model.state_dict())
    opt2 = build_model_optimizer(
        model2,
        ModelOptimizerConfig(
            optimizer_mode="muon_adamw",
            lr=2e-3,
            weight_decay=0.0125,
            emb_weight_decay=0.0,
            use_fused=False,
        ),
    )
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    opt.zero_grad(set_to_none=True)
    opt2.zero_grad(set_to_none=True)
    backward_loss(model.forward_loss(xb, yb))
    backward_loss(model2.forward_loss(xb, yb))
    _ = clip_and_step_optimizer(opt, list(model.parameters()), 1.0)
    _ = clip_and_step_optimizer(opt2, list(model2.parameters()), 1.0)
    for (n, p1), (_, p2) in zip(model.named_parameters(), model2.named_parameters(), strict=True):
        torch.testing.assert_close(p1, p2, rtol=0.0, atol=0.0, msg=n)

    # Missing or malformed state_dict sections must raise atomically with rollback & preserved linkage.
    with pytest.raises(ValueError, match="muon"):
        opt2.load_state_dict({"adamw": opt.state_dict()["adamw"]})
    with pytest.raises(ValueError, match="adamw"):
        opt2.load_state_dict({"muon": opt.state_dict()["muon"]})
    bad_sd = copy.deepcopy(opt.state_dict())
    cast("list[dict[str, object]]", cast("dict[str, object]", bad_sd["muon"])["param_groups"])[0]["lr"] = 0.9
    cast("dict[str, object]", bad_sd["adamw"])["param_groups"] = []
    with pytest.raises(ValueError, match="parameter groups"):
        opt2.load_state_dict(bad_sd)
    assert isinstance(opt2, HybridMuonAdamW)
    assert opt2.muon is not None
    assert opt2.adamw is not None
    assert opt2.muon.param_groups[0]["lr"] == pytest.approx(2e-3)
    for group in opt2.param_groups:
        group["lr"] = 0.075
    assert opt2.muon.param_groups[0]["lr"] == pytest.approx(0.075)
    assert opt2.adamw.param_groups[0]["lr"] == pytest.approx(0.075)

    # ScalingJobSpec must round-trip optimizer_mode="muon_adamw".
    spec = ScalingJobSpec.from_payload(
        {
            "run_name": "muon_smoke",
            "model_kind": "aro",
            "model_cfg": {},
            "corpus_subdir": "scaling_v3/fineweb_edu_p3",
            "optimizer_mode": "muon_adamw",
        }
    )
    assert spec.optimizer_mode == "muon_adamw"


def test_causal_prefix_backward_no_future_outlier_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex Blocker 1A regression: future outlier 1e8 must not corrupt earlier prefix grads."""
    dev = _triton_device()
    u = torch.tensor(
        [[[[0.0]], [[1.0]], [[1e8]]]], device=dev, dtype=torch.float32, requires_grad=True
    )
    md2 = causal_prefix_mean_dist_sq_ref(u)
    (g_ref,) = torch.autograd.grad(md2[(0, 1)], u)
    expected = torch.tensor([[[[-1.0]], [[1.0]], [[0.0]]]], device=dev, dtype=torch.float32)
    torch.testing.assert_close(g_ref, expected, rtol=0.0, atol=1e-6)

    with prefix_scan_mode(enabled=False):
        assert kernels.get_prefix_scan() is False
    assert kernels.get_prefix_scan() is True

    if _TRITON_EXEC:
        _enable_interpret_fp32(monkeypatch)
        u_t = u.detach().clone().flatten(-2).requires_grad_()
        md2_t = kernels._OP_CAUSAL_PREFIX_D2_FWD(u_t)  # pyright: ignore[reportPrivateUsage]
        (g_tri,) = torch.autograd.grad(md2_t[(0, 1)], u_t)
        torch.testing.assert_close(g_tri, expected.flatten(-2), rtol=0.0, atol=1e-6)


def test_geom_block_collinear_boundary_and_degenerate_translated_sim(  # noqa: PLR0914
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex Blockers 4A & 4B regression: exact cos=+-1 boundary grads & degenerate translated Sim(N)."""
    seed_all(901)
    dev = _triton_device()
    cfg = AROLayerConfig(
        num_channels=4,
        n_heads=2,
        head_channels=2,
        hidden_channels=8,
        scalar_dim=32,
        scalar_mult=2,
        causal=True,
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
    )
    blk = GeometricEquivariantBlock(cfg).to(dev)
    with torch.no_grad():
        # Force w2 = +w1 on first half (exact cos = +1) and -w1 on second half (exact cos = -1).
        _ = blk.w2[:4].copy_(blk.w1[:4])
        _ = blk.w2[4:].copy_(-blk.w1[4:])

    # Degenerate constant translated point at t=0 plus general tokens at t>0.
    x0 = torch.randn(2, 6, 4, 16, device=dev)
    _ = x0[:, 0].zero_()
    s0 = torch.randn(2, 6, 32, device=dev)
    rot = random_orthogonal(
        16,
        include_reflection=True,
        device=torch.device("cpu"),
        generator=torch.Generator(device="cpu").manual_seed(19),
    ).to(dev)
    shift = torch.full((1, 1, 1, 16), 1000.0, device=dev)
    x_sim = (x0 * 3.5) @ rot.T + shift
    with torch.no_grad(), aro_runtime_mode("reference"):
        xo_0, so_0 = blk.forward(x0, s0)
        xo_s, so_s = blk.forward(x_sim, s0)
    assert so_0 is not None
    assert so_s is not None
    torch.testing.assert_close(xo_s, (xo_0 * 3.5) @ rot.T + shift, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(so_s, so_0, rtol=1e-4, atol=1e-4)

    if not _TRITON_EXEC:
        return
    _enable_interpret_fp32(monkeypatch)
    if _INTERPRET:
        wrapped_geom = _wrap_geom_interpret()
        monkeypatch.setattr(kernels, "try_fused_geom_equiv_block", wrapped_geom)
        monkeypatch.setattr(layers, "try_fused_geom_equiv_block", wrapped_geom)

    x_ref = x0.clone().requires_grad_()
    s_ref = s0.clone().requires_grad_()
    with aro_runtime_mode("reference"):
        xo_r, so_r = blk.forward(x_ref, s_ref)
    assert so_r is not None
    gx, gs = torch.randn_like(xo_r), torch.randn_like(so_r)
    grads_ref = torch.autograd.grad((xo_r * gx).sum() + (so_r * gs).sum(), (x_ref, s_ref, blk.w1, blk.w2))

    x_f = x0.clone().requires_grad_()
    s_f = s0.clone().requires_grad_()
    with aro_runtime_mode("stage2b"), geom_block_fusion_mode(enabled=True):
        xo_f, so_f = blk.forward(x_f, s_f)
    assert so_f is not None
    grads_fast = torch.autograd.grad((xo_f * gx).sum() + (so_f * gs).sum(), (x_f, s_f, blk.w1, blk.w2))
    for g_f, g_r in zip(grads_fast, grads_ref, strict=True):
        torch.testing.assert_close(g_f, g_r, rtol=2e-4, atol=2e-4)


def test_flash_alg_attn_strict_causality_tiny_scale_and_bf16sv(  # noqa: PLR0914, PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex Blockers 5B, 5C, 5D regression: strict causality, tiny-scale finite grads, BF16-SV."""
    if not _TRITON_EXEC:
        pytest.skip("Requires CUDA+Triton or TRITON_INTERPRET=1")
    dev = _triton_device()
    _enable_interpret_fp32(monkeypatch)

    def _run_flash(  # noqa: PLR0914
        future_val: float, d_scale_val: float, *, bf16_sv: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_c = torch.zeros((1, 1, 3, 4), device=dev, dtype=torch.float32, requires_grad=True)
        r_pos = u_c.new_empty((0, 4))
        d_scale_m = torch.full((1, 1, 3), d_scale_val, device=dev, dtype=torch.float32, requires_grad=True)
        sq = torch.tensor([[[[0.0], [1.0], [future_val]]]], device=dev, dtype=torch.float32, requires_grad=True)
        sk = torch.tensor([[[[0.0], [2.0], [future_val]]]], device=dev, dtype=torch.float32, requires_grad=True)
        sv = torch.tensor([[[[1.0, -0.5], [0.25, 0.75], [-1.0, 2.0]]]], device=dev, dtype=torch.float32, requires_grad=True)
        v_vec = torch.zeros((1, 1, 3, 4), device=dev, dtype=torch.float32, requires_grad=True)
        beta = torch.tensor([1.5], device=dev, dtype=torch.float32, requires_grad=True)
        gamma_t = torch.tensor([0.0], device=dev, dtype=torch.float32, requires_grad=True)
        tau = torch.tensor([0.0], device=dev, dtype=torch.float32)
        lam_s = torch.tensor([1.0], device=dev, dtype=torch.float32, requires_grad=True)
        use_bipolar = False
        use_subquad = False
        s_agg, v_agg, md, md2, _, _, _ = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
            u_c, r_pos, d_scale_m, sq, sk, sv, v_vec, beta, gamma_t, tau, lam_s,
            2, use_bipolar, use_subquad, bf16_sv,
        )
        loss = s_agg[:, :, :2].sum() + v_agg[:, :, :2].sum() + md[:, :, :2].sum() + md2[:, :, :2].sum()
        g_ds, g_sq, g_sk, g_sv = torch.autograd.grad(loss, (d_scale_m, sq, sk, sv))
        return md2.detach(), g_ds, g_sq, g_sk + g_sv[:, :, :, :1]

    # Strict causality: changing token 2 from 0.0 to 10000.0 must NOT affect row 1 outputs or grads!
    md2_a, gds_a, gsq_a, gsk_a = _run_flash(0.0, 1.0)
    md2_b, gds_b, gsq_b, gsk_b = _run_flash(10000.0, 1.0)
    torch.testing.assert_close(md2_a[:, :, :2], md2_b[:, :, :2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gds_a[:, :, :2], gds_b[:, :, :2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gsq_a[:, :, :2], gsq_b[:, :, :2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gsk_a[:, :, :2], gsk_b[:, :, :2], rtol=0.0, atol=0.0)

    # Tiny-scale backward (1e-14): gradients must stay strictly finite (zero NaN/Inf).
    _, gds_tiny, gsq_tiny, gsk_tiny = _run_flash(0.5, 1e-14)
    assert torch.isfinite(gds_tiny).all()
    assert torch.isfinite(gsq_tiny).all()
    assert torch.isfinite(gsk_tiny).all()

    # Earlier-outlier cancellation regression (Codex B1): sq=[1e8, 1], sk=[0, 1] must match direct grads!
    sq_adv = torch.tensor([[[[1e8], [1.0]]]], device=dev, dtype=torch.float32, requires_grad=True)
    sk_adv = torch.tensor([[[[0.0], [1.0]]]], device=dev, dtype=torch.float32, requires_grad=True)
    u_adv = torch.zeros((1, 1, 2, 4), device=dev, dtype=torch.float32)
    ds_adv = torch.ones((1, 1, 2), device=dev, dtype=torch.float32)
    sv_adv = torch.ones((1, 1, 2, 2), device=dev, dtype=torch.float32)
    vv_adv = torch.zeros((1, 1, 2, 4), device=dev, dtype=torch.float32)
    b_adv = torch.tensor([1.0], device=dev, dtype=torch.float32)
    gt_adv = torch.tensor([0.0], device=dev, dtype=torch.float32)
    tau_adv = torch.tensor([0.0], device=dev, dtype=torch.float32)
    lam_adv = torch.tensor([1.0], device=dev, dtype=torch.float32)
    use_bipolar_adv, use_subquad_adv, bf16_adv = False, False, False
    _, _, _, md2_adv, _, _, _ = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
        u_adv, u_adv.new_empty((0, 4)), ds_adv, sq_adv, sk_adv, sv_adv, vv_adv,
        b_adv, gt_adv, tau_adv, lam_adv, 2, use_bipolar_adv, use_subquad_adv, bf16_adv,
    )
    gsq_adv, gsk_adv = torch.autograd.grad(md2_adv[(0, 0, 1)], (sq_adv, sk_adv))
    # Independent PyTorch direct reference for row 1 (sq=[1e8, 1], sk=[0, 1], d2=[1, 0]).
    sq_r = sq_adv.detach().clone().requires_grad_()
    sk_r = sk_adv.detach().clone().requires_grad_()
    d2_r = (sq_r.unsqueeze(-2) - sk_r.unsqueeze(-3)).square().sum(dim=-1)
    m_r = torch.tril(torch.ones((2, 2), device=dev, dtype=torch.bool))
    a_r, _ = alg_gap_weights_and_min(d2_r, b_adv.view(1, 1, 1, 1), log2_power=2, mask=m_r, assume_nonempty_rows=True)
    md2_r = (a_r * d2_r.masked_fill(~m_r, 0.0)).sum(dim=-1)
    gsq_r, gsk_r = torch.autograd.grad(md2_r[(0, 0, 1)], (sq_r, sk_r))
    torch.testing.assert_close(gsq_adv, gsq_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gsk_adv, gsk_r, rtol=1e-5, atol=1e-5)

    # BF16-SV cast-aware numerical oracle on real CUDA (cached TRITON_INTERPRET mishandles bf16 tl.dot).
    if _CUDA_TRITON:
        w_sq = torch.tensor([[[[0.0], [1.0]]]], device=dev, dtype=torch.float32)
        w_sk = torch.tensor([[[[0.0], [1.0]]]], device=dev, dtype=torch.float32)
        w_sv = torch.ones((1, 1, 2, 16), device=dev, dtype=torch.float32, requires_grad=True)
        w_b = torch.tensor([4.0], device=dev, dtype=torch.float32, requires_grad=True)
        w_lam = torch.tensor([1.0], device=dev, dtype=torch.float32)
        use_bp, use_sq, use_bf = False, False, True
        s_bf, _, _, _, _, _, _ = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
            u_adv, u_adv.new_empty((0, 4)), ds_adv, w_sq, w_sk, w_sv, vv_adv,
            w_b, gt_adv, tau_adv, w_lam, 2, use_bp, use_sq, use_bf,
        )
        g_s_up = torch.ones_like(s_bf)
        g_s_up[:, :, 0] = 0.0
        gb_bf, gsv_bf = torch.autograd.grad((s_bf * g_s_up).sum(), (w_b, w_sv))
        # Cast-aware oracle matching forward `inv_z * (bf16(w) @ bf16(sv))`:
        d2_o = torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=dev, dtype=torch.float32)
        u_g = 1.0 + (4.0 * d2_o[1]) / 4.0
        w_o = (1.0 / u_g) ** 4
        z_o = w_o.sum()
        inv_z_o = 1.0 / z_o
        s_out_o = (w_o.bfloat16().float()[:, None] * w_sv[(0, 0)].bfloat16().float()).sum(dim=0) * inv_z_o
        torch.testing.assert_close(s_bf[(0, 0, 1)], s_out_o, rtol=1e-6, atol=1e-6)
        gs_sc = (g_s_up[(0, 0, 1)] * inv_z_o).bfloat16().float()
        c_o = (g_s_up[(0, 0, 1)] * s_out_o).sum()
        gw_s = (gs_sc[None, :] * w_sv[(0, 0)].bfloat16().float()).sum(dim=-1)
        gw_tot = gw_s - c_o * inv_z_o
        gb_oracle = -((w_o * gw_tot / u_g) * d2_o[1]).sum()
        gsv_oracle = w_o.bfloat16().float()[:, None] * gs_sc[None, :]
        torch.testing.assert_close(gb_bf[0], gb_oracle, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gsv_bf[(0, 0)], gsv_oracle, rtol=1e-5, atol=1e-6)
    else:
        md2_bf, gds_bf, gsq_bf, gsk_bf = _run_flash(0.5, 1.0, bf16_sv=True)
        assert torch.isfinite(md2_bf).all()
        assert torch.isfinite(gds_bf).all()
        assert torch.isfinite(gsq_bf).all()
        assert torch.isfinite(gsk_bf).all()

    # Shape validation in try_fused_flash_alg_attention must reject mismatched head counts cleanly.
    with aro_runtime_mode("stage2b"), flash_alg_attn_mode(enabled=True):
        bad = try_fused_flash_alg_attention(
            (
                torch.zeros((1, 2, 4, 8), device=dev),
                None,
                torch.ones((1, 2, 4), device=dev),
                torch.zeros((1, 3, 4, 8), device=dev),
            ),
            (
                torch.zeros((1, 3, 4, 8), device=dev),
                torch.zeros((1, 3, 4, 8), device=dev),
                torch.zeros((1, 3, 4, 8), device=dev),
            ),
            (
                torch.ones((3,), device=dev),
                torch.zeros((3,), device=dev),
                None,
                torch.ones((3,), device=dev),
            ),
            log2_power=2,
        )
        assert bad is None


def test_fake_custom_op_strides_are_contiguous_for_permuted_inputs() -> None:  # noqa: PLR0914
    """Codex Blocker 5E regression: fake tensor outputs must be contiguous even for permuted inputs."""
    sv_perm = torch.empty((2, 128, 4, 184), device="meta").permute(0, 2, 1, 3).requires_grad_()
    vv_perm = torch.empty((2, 128, 4, 128), device="meta").permute(0, 2, 1, 3).requires_grad_()
    u_perm = torch.empty((2, 128, 2, 256), device="meta").permute(0, 2, 1, 3).requires_grad_()
    sq_perm = torch.empty((2, 128, 4, 92), device="meta").permute(0, 2, 1, 3).requires_grad_()
    sk_perm = torch.empty((2, 128, 4, 92), device="meta").permute(0, 2, 1, 3).requires_grad_()
    r_m = torch.empty((2, 256), device="meta", requires_grad=True)
    ds_m = torch.empty((2, 2, 128), device="meta", requires_grad=True)
    b_m = torch.empty((4,), device="meta", requires_grad=True)
    gt_m = torch.empty((4,), device="meta", requires_grad=True)
    tau_m = torch.empty((4,), device="meta", requires_grad=True)
    lam_m = torch.empty((4,), device="meta", requires_grad=True)
    assert not sv_perm.is_contiguous()
    use_bipolar, use_subquad, bf16_sv = True, True, False
    outs = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
        u_perm, r_m, ds_m, sq_perm, sk_perm, sv_perm, vv_perm, b_m, gt_m, tau_m, lam_m,
        4, use_bipolar, use_subquad, bf16_sv,
    )
    for out in outs:
        assert out.is_contiguous()
    grads = torch.autograd.grad(
        outs[0].sum() + outs[1].sum() + outs[2].sum() + outs[3].sum(),
        (u_perm, r_m, ds_m, sq_perm, sk_perm, sv_perm, vv_perm, b_m, gt_m, tau_m, lam_m),
    )
    for g in grads:
        assert g.is_contiguous()


def test_tiled_alg_gap_nonfinite_masked_and_cross_tile_ties() -> None:  # noqa: PLR0914
    """Codex Blocker 2B regression: masked +inf/NaN must not pollute stats; cross-tile ties match."""
    if not _TRITON_EXEC:
        pytest.skip("Requires CUDA+Triton or TRITON_INTERPRET=1")
    seed_all(409)
    dev = _triton_device()
    n_heads, seq_len = 2, 70
    d2 = torch.rand(1, n_heads, seq_len, seq_len, device=dev, dtype=torch.float32) * 3.0 + 0.5
    d2[:, :, 50, 5] = 0.05
    d2[:, :, 50, 40] = 0.05
    d2_masked = d2.clone()
    d2_masked[:, :, 10, 20] = float("inf")
    d2_masked[:, :, 50, 60] = float("nan")
    beta = torch.tensor([1.5, 2.75], device=dev, dtype=torch.float32)

    n_rows = n_heads * seq_len
    d2_2d = d2_masked.reshape(n_rows, seq_len).contiguous()
    alpha_t = torch.empty_like(d2_2d)
    d2_min_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    md_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    md2_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    _ = _triton_ops._alg_gap_weights_stats_tiled_fwd_kernel[(n_rows,)](  # pyright: ignore[reportPrivateUsage]
        d2_2d, beta, alpha_t, d2_min_t, md_t, md2_t, seq_len, seq_len, n_heads,
        log2_power=4, mask_mode=1, compute_stats=1, block_n=32, enable_fp_fusion=False,
    )
    assert torch.isfinite(alpha_t).all()
    assert torch.isfinite(d2_min_t).all()
    assert torch.isfinite(md_t).all()
    assert torch.isfinite(md2_t).all()
    d2_clean = d2.clone().requires_grad_()
    beta_ref = beta.clone().requires_grad_()
    mask = torch.tril(torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool))
    alpha_ref, _ = alg_gap_weights_and_min(
        d2_clean, beta_ref.view(1, n_heads, 1, 1), log2_power=4, mask=mask, assume_nonempty_rows=True
    )
    md_ref = (alpha_ref * safe_sqrt(d2_clean)).sum(dim=-1)
    md2_ref = (alpha_ref * d2_clean).sum(dim=-1)
    torch.testing.assert_close(alpha_t.reshape_as(alpha_ref), alpha_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(md_t.reshape_as(md_ref), md_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(md2_t.reshape_as(md2_ref), md2_ref.detach(), rtol=1e-5, atol=1e-5)


def test_pytorch_fallback_alg_gap_masks_nonfinite_entries() -> None:
    """Codex B4 regression: PyTorch fallback in fused_alg_gap_weights_and_stats must mask +inf/NaN."""
    d2 = torch.tensor([[[[0.2, float("inf"), float("nan")], [0.5, 0.1, float("nan")], [0.3, 0.2, 0.1]]]])
    beta = torch.tensor([[[[1.5]]]])
    with aro_runtime_mode("reference"):
        alpha, _, md, md2 = kernels.fused_alg_gap_weights_and_stats(
            d2, beta, log2_power=4, mask_mode="causal", compute_stats=True
        )
    assert md is not None
    assert md2 is not None
    assert torch.isfinite(alpha).all()
    assert torch.isfinite(md).all()
    assert torch.isfinite(md2).all()


def test_strict_adamw_cache_invalidation_and_fp64_fallback() -> None:
    """Codex Blockers 3A & 3B regression: param swap invalidates cache; FP64 falls back cleanly."""
    seed_all(515)
    dev = _triton_device()
    p_orig = torch.nn.Parameter(torch.randn(16, 16, device=dev, dtype=torch.float32))
    opt = StrictFusedAdamW([p_orig], lr=1e-2, betas=(0.9, 0.95), strict_fused=True)
    g_buf = torch.randn_like(p_orig)
    p_orig.grad = g_buf
    _ = opt.step_with_grad_clip(1.0)
    _ = g_buf.normal_()
    _ = opt.step_with_grad_clip(1.0)

    p_new = torch.nn.Parameter(torch.randn(16, 16, device=dev, dtype=torch.float32))
    p_orig_snap = p_orig.detach().clone()
    p_new_snap = p_new.detach().clone()
    p_new.grad = torch.randn_like(p_new)
    cast("list[Tensor]", opt.param_groups[0]["params"])[0] = p_new
    _ = opt.step_with_grad_clip(1.0)
    torch.testing.assert_close(p_orig, p_orig_snap, rtol=0.0, atol=0.0)
    assert not torch.equal(p_new, p_new_snap)

    p64 = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float64))
    p64.grad = torch.full_like(p64, 1e-3)
    opt64 = StrictFusedAdamW([p64], lr=1e-3, strict_fused=True)
    norm64 = opt64.step_with_grad_clip(1.0)
    assert norm64.dtype == torch.float64
    assert opt64.fallback_step_count == 1

    # Codex B3 regression: grad.shape mismatch must fail eligibility check (never build/reuse plan).
    p_shape = torch.zeros((4,), device=dev, dtype=torch.float32)
    g_small = torch.zeros((1,), device=dev, dtype=torch.float32)
    assert kernels._is_triton_adamw_tensor_pair(p_shape, g_small) is False  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("length", [1, 128, 512, 1024, 2048])
def test_fast_hopper_parallel_prefix_and_restore(length: int) -> None:
    seed_all(length)
    u = (torch.randn(1, 2, length, 2, 8) + 1000).requires_grad_()
    ref = causal_prefix_rms_scale(u, causal=True)
    grad = torch.randn_like(ref)
    (expected,) = torch.autograd.grad(ref, u, grad)
    precision = torch.get_float32_matmul_precision()
    fusion = os.environ.get("TRITON_DEFAULT_FP_FUSION")
    with kernels.fast_hopper_mode():
        assert torch.backends.cuda.matmul.allow_tf32
        assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "1"
        actual = fused_causal_prefix_rms_scale(u, causal=True)
        (back,) = torch.autograd.grad(actual, u, grad)
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(back, expected, rtol=1e-4, atol=2e-5)
    assert torch.get_float32_matmul_precision() == precision
    assert os.environ.get("TRITON_DEFAULT_FP_FUSION") == fusion
    assert not kernels.fast_hopper_enabled()


def test_fast_hopper_batched_muon_matches_native_and_restarts() -> None:
    seed_all(107)
    shapes = [(16, 8), (8, 12), (16, 8), (8, 12), (8, 8)]
    params = [torch.nn.Parameter(torch.randn(shape)) for shape in shapes]
    native = copy.deepcopy(params)
    with kernels.fast_hopper_mode():
        opt = HybridMuonAdamW([{"params": params}], [])
    ref = HybridMuonAdamW([{"params": native}], [])
    assert opt.batched_muon
    for step in range(3):
        if step == 2:
            opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        for i, (p, q) in enumerate(zip(params, native, strict=True)):
            p.grad = q.grad = None if step == i else torch.randn_like(p)
        step_optimizer(ref)
        step_optimizer(opt)
        for p, q in zip(params, native, strict=True):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-4)
            assert p.dtype == torch.float32


def test_fast_hopper_training_and_strict_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    seed_all(191)
    model = AROLanguageModel(AROLMConfig(
        vocab_size=64, max_seq_len=32, num_channels=8, spatial_dim=16,
        n_layers=2, n_heads=4, scalar_dim=64, scalar_mult=2,
        time_ruler_mode="rational_subquad", use_bipolar_roles=True, use_spatial_frame=True,
        attn_kernel="algebraic", gate_mode="algebraic", scalar_ffn_activation="rational_silu",
        readout_mode="alg_gap", scalar_separate_qk=True, emergent_frame_method="qr",
        use_witness=False,
    )).to(_triton_device())
    x = torch.randint(64, (2, 17), device=_triton_device())
    y = torch.randint_like(x, 64)
    ref = model.forward_loss(x, y)
    if _INTERPRET:
        _enable_interpret_fp32(monkeypatch)
    reset_triton_launch_counts()
    with kernels.fast_hopper_mode():
        loss = model.forward_loss(x, y)
        assert loss.dtype == torch.float32
        backward_loss(loss)
        if _TRITON_EXEC:
            counts = get_triton_launch_counts()
            assert counts["flash_alg_attn_fwd"] == 2
            assert counts["flash_alg_attn_bwd"] == 2
            assert counts["rational_swiglu_bwd"] == 2
        torch.testing.assert_close(loss, ref, atol=0.01, rtol=0.001)
        for p in model.parameters():
            assert p.dtype == torch.float32
            if p.grad is not None:
                assert p.grad.dtype == torch.float32
                assert torch.isfinite(p.grad).all()
    torch.testing.assert_close(model.forward_loss(x, y), ref, atol=0, rtol=0)


@pytest.mark.skipif(not _TRITON_EXEC, reason="Requires Triton CUDA or interpreter")
def test_fast_hopper_flash_mixed_forward_backward() -> None:
    seed_all(16)
    dev = _triton_device()
    length = 35
    shape = (1, 1, length, 16)
    q, k, v, u, vec = (torch.randn(shape, device=dev) * 0.125 for _ in range(5))
    scale = torch.ones(shape[:-1], device=dev)
    one = torch.ones(1, device=dev)
    zero = torch.zeros(1, device=dev)

    def run(*, mixed: bool) -> tuple[Tensor, ...]:
        dt = torch.bfloat16 if mixed else torch.float32
        fields = [t.to(dt).requires_grad_() for t in (u, q, k, v, vec)]
        bipolar, subquad = False, False
        out = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
            fields[0], one.new_empty((0, 16)), scale, *fields[1:],
            one, zero, one, one, 4, bipolar, subquad, mixed,
        )
        assert all(t.dtype == torch.float32 for t in out)
        loss = sum((t[:, :, :30].sum() for t in out[:4]), zero.sum())
        grads = torch.autograd.grad(loss, fields)
        assert all(torch.count_nonzero(t[:, :, 30:]).item() == 0 for t in grads)
        return (*out[:4], *grads)

    actual = run(mixed=True)
    expected = run(mixed=False)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.float(), b, atol=0.015, rtol=0.04)


def test_fast_hopper_dense_bmm_and_backward() -> None:
    dev = _triton_device()
    a = torch.randn(2, 4, 17, 32, device=dev, requires_grad=True)
    b = torch.randn(2, 4, 32, 16, device=dev, requires_grad=True)
    with kernels.fast_hopper_mode():
        y = kernels.mixed_attention_product(a, b)
        g = torch.randn_like(y)
        ga, gb = torch.autograd.grad(y, (a, b), g)
    ar, br = a.bfloat16(), b.bfloat16()
    torch.testing.assert_close(y, ar.float() @ br.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ga, (g.bfloat16() @ br.transpose(-1, -2)).float())
    torch.testing.assert_close(gb, (ar.transpose(-1, -2) @ g.bfloat16()).float())


@pytest.mark.skipif(not _TRITON_EXEC, reason="Requires Triton CUDA or interpreter")
@pytest.mark.parametrize("ds", [96, 128])
def test_hopper_staged_matches_streaming(ds: int, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0914
    """Exercise both production widths, partial chunks, ties and causal tile boundaries."""
    seed_all(170 + ds)
    dev = _triton_device()
    batch, heads, length = 3, 2, 128
    shape = (batch, heads, length)
    monkeypatch.setattr(_triton_ops, "_HOPPER_PAIRS", 2 * heads * length * length)

    def field(*size: int) -> Tensor:
        return (torch.randn(*size, device=dev) * 0.04).bfloat16()

    u = field(batch, 1, length, 256)
    r = torch.randn(1, 256, device=dev) * 0.025
    scale = torch.rand(batch, 1, length, device=dev) + 0.5
    q, k = field(*shape, ds), field(*shape, ds)
    sv, vec = field(*shape, 2 * ds), field(*shape, 128)
    beta = torch.tensor([1.0, 1.5], device=dev)
    gamma = torch.tensor([0.0, 0.03], device=dev)
    # Identical keys on either side of the tile boundary.
    u[0] = 0
    k[(0, 0)] = 1
    k[(0, 0, 3)] = k[(0, 0, 72)] = 0
    scale[1, :, :3] = 0
    args = (u, r, scale, q, k, sv, vec, beta, gamma, beta * 4, beta * 0.5)
    grads = tuple(torch.randn_like(t, dtype=torch.float32) for t in (sv, vec, q[(..., 0)], k[(..., 0)]))
    for grad in grads:
        grad[:, :, 101:] = 0

    def run() -> tuple[Tensor, ...]:
        out = _triton_ops.launch_flash_alg_attn_fwd(
            args, log2_power=4, use_bipolar=True, use_subquad_time=True, bf16_sv=True,
        )
        back = _triton_ops.launch_flash_alg_attn_bwd(
            (*args, *out), (grads[0], grads[1], grads[2], grads[3]),
            log2_power=4, use_bipolar=True, use_subquad_time=True, bf16_sv=True,
        )
        assert out[-1][(0, 0, 100)].item() == 2
        for idx in (0, 2, 3, 4, 5, 6):
            assert torch.count_nonzero(back[idx][:, :, 101:]).item() == 0
        return *out, *back

    actual = run()
    monkeypatch.setattr(_triton_ops, "_HOPPER_PAIRS", 0)
    expected = run()
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.float(), e.float(), atol=0.002, rtol=0.012)


@pytest.mark.skipif(not _TRITON_EXEC, reason="Requires Triton CUDA or interpreter")
@pytest.mark.parametrize("nesterov", [True, False])
def test_hopper_muon_pack_and_partial_norm(*, nesterov: bool) -> None:
    seed_all(15)
    dev = _triton_device()
    grads = [torch.randn(71, 33, device=dev) for _ in range(3)]
    buffers = [torch.randn_like(g) for g in grads]
    momentum = 0.95
    expected = torch.stack(buffers).lerp(torch.stack(grads), 1 - momentum)
    update = torch.stack(grads).lerp(expected, momentum) if nesterov else expected
    packed, norm = _triton_ops.launch_hopper_muon_pack(grads, buffers, momentum, nesterov=nesterov)
    torch.testing.assert_close(torch.stack(buffers), expected)
    torch.testing.assert_close(packed.float(), update, atol=1e-6, rtol=0.008)
    torch.testing.assert_close(norm, packed.float().square().sum(dim=(1, 2), keepdim=True).sqrt())
