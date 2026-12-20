"""Comprehensive verification tests for Hopper pure-geometric optimizations and Triton kernels."""

from __future__ import annotations

import copy
import os
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro import _triton_ops, kernels  # noqa: PLC2701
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
    aro_runtime_mode,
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
from aro.train.train_lm import CudaGraphStepRunner

if TYPE_CHECKING:
    from torch import Tensor

_CUDA_TRITON = torch.cuda.is_available() and triton_kernels_available()


def _triton_device() -> torch.device:
    return torch.device("cuda" if _CUDA_TRITON else "cpu")


@pytest.mark.parametrize(
    ("seq_len", "num_ch", "dim"), [(1, 4, 8), (17, 4, 8), (33, 6, 52)]
)
def test_causal_prefix_rms_scale_parity_and_sim_invariance(  # noqa: PLR0914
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
        channel_pairwise_dist_sq(u_ref),
        causal=True,
        ref_scale=ref_scale,
        ref_weight=1e-3,
    )
    grad_out = torch.randn_like(s_ref)
    (g_ref,) = torch.autograd.grad(s_ref, u_ref, grad_out)

    # Pure-PyTorch O(L) reference path.
    u_lin = u_ref.detach().clone().requires_grad_()
    s_lin = causal_prefix_rms_scale(
        u_lin, causal=True, ref_scale=ref_scale, ref_weight=1e-3
    )
    (g_lin,) = torch.autograd.grad(s_lin, u_lin, grad_out)
    torch.testing.assert_close(s_lin, s_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_lin, g_ref, rtol=1e-4, atol=1e-4)

    # Exact FP64 autograd check on CPU.
    u64 = torch.randn(
        1, 1, min(seq_len, 7), 2, 4, dtype=torch.float64, requires_grad=True
    )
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
    s_base = causal_prefix_rms_scale(
        u_base, causal=True, ref_scale=ref_scale, ref_weight=1e-3
    )
    u_sim = (u_base * lam) @ rot.T + shift
    s_sim = causal_prefix_rms_scale(
        u_sim, causal=True, ref_scale=ref_scale * lam, ref_weight=1e-3
    )
    torch.testing.assert_close(s_sim, s_base * lam, rtol=1e-4, atol=1e-4)

    if _CUDA_TRITON:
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


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize(("num_ch", "dim", "scalar_dim"), [(8, 64, 64), (5, 20, 0)])
def test_fused_geom_equiv_block_parity_and_sim_invariance(  # noqa: PLR0914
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
        torch.testing.assert_close(
            p_fast.grad, p_ref.grad, rtol=2e-4, atol=2e-4, msg=name
        )

    rot = random_orthogonal(
        dim,
        include_reflection=True,
        device=torch.device("cpu"),
        generator=torch.Generator(device="cpu").manual_seed(9),
    ).to(dev)
    lam = 7.25
    shift = torch.randn(1, 1, 1, dim, device=dev) * 40.0
    x_sim = (x0 * lam) @ rot.T + shift
    with (
        torch.no_grad(),
        aro_runtime_mode("stage2b"),
        geom_block_fusion_mode(enabled=True),
    ):
        xo_sim, so_sim = blk_fast.forward(x_sim, s0)
    torch.testing.assert_close(
        xo_sim, (xo_ref.detach() * lam) @ rot.T + shift, rtol=2e-4, atol=2e-4
    )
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
    case: tuple[int, bool, str, bool, bool],
) -> None:
    if not _CUDA_TRITON:
        pytest.skip("Requires CUDA+Triton")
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
        time_ruler_mode="rational_subquad"
        if time_mode == "rational_subquad"
        else "linear",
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
        xo_ref, so_ref = attn_ref.forward(
            x_ref, s_ref, ref_scale=ref_scale, frame_axes=fa_ref
        )
    assert so_ref is not None
    gx = torch.randn_like(xo_ref)
    gs = torch.randn_like(so_ref)
    backward_loss((xo_ref * gx).sum() + (so_ref * gs).sum())

    reset_triton_launch_counts()
    x_fast = x0.clone().requires_grad_()
    s_fast = s0.clone().requires_grad_()
    fa_fast = frame_axes.clone().requires_grad_()
    with aro_runtime_mode("stage2b"), flash_alg_attn_mode(enabled=True):
        xo_fast, so_fast = attn_fast.forward(
            x_fast, s_fast, ref_scale=ref_scale, frame_axes=fa_fast
        )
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
        torch.testing.assert_close(
            p_fast.grad, p_ref.grad, rtol=1e-3, atol=5e-4, msg=name
        )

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
    with (
        torch.no_grad(),
        aro_runtime_mode("stage2b"),
        flash_alg_attn_mode(enabled=True),
    ):
        xo_sim, so_sim = attn_fast.forward(
            x_sim, s0, ref_scale=ref_scale * lam, frame_axes=fa_sim
        )
    assert so_sim is not None
    torch.testing.assert_close(
        xo_sim, (xo_ref.detach() * lam) @ rot.T + shift, rtol=2e-4, atol=2e-4
    )
    torch.testing.assert_close(so_sim, so_ref.detach(), rtol=2e-4, atol=2e-4)


def test_tiled_alg_gap_kernel_parity() -> None:  # noqa: PLR0914
    if not _CUDA_TRITON:
        pytest.skip("Requires CUDA+Triton")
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
        d2_ref,
        beta_ref.view(1, n_heads, 1, 1),
        log2_power=4,
        mask=mask,
        assume_nonempty_rows=True,
    )
    md_ref = (alpha_ref * safe_sqrt(d2_ref)).sum(dim=-1)
    md2_ref = (alpha_ref * d2_ref).sum(dim=-1)
    ga = torch.randn_like(alpha_ref)
    gmd = torch.randn_like(md_ref)
    gmd2 = torch.randn_like(md2_ref)
    backward_loss(
        (alpha_ref * ga).sum() + (md_ref * gmd).sum() + (md2_ref * gmd2).sum()
    )

    n_rows = n_heads * seq_len
    d2_2d = d2.reshape(n_rows, seq_len).contiguous()
    alpha_t = torch.empty_like(d2_2d)
    d2_min_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    md_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    md2_t = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    _ = _triton_ops._alg_gap_weights_stats_tiled_fwd_kernel[(n_rows,)](  # pyright: ignore[reportPrivateUsage]
        d2_2d,
        beta,
        alpha_t,
        d2_min_t,
        md_t,
        md2_t,
        seq_len,
        seq_len,
        n_heads,
        log2_power=4,
        mask_mode=1,
        compute_stats=1,
        block_n=32,
    )
    gd2_t = torch.empty_like(d2_2d)
    row_gb = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    _ = _triton_ops._alg_gap_weights_stats_tiled_bwd_kernel[(n_rows,)](  # pyright: ignore[reportPrivateUsage]
        d2_2d,
        beta,
        alpha_t,
        d2_min_t,
        ga.reshape(n_rows, seq_len).contiguous(),
        d2_min_t,
        gmd.reshape(n_rows).contiguous(),
        gmd2.reshape(n_rows).contiguous(),
        gd2_t,
        row_gb,
        seq_len,
        seq_len,
        n_heads,
        log2_power=4,
        mask_mode=1,
        has_stats=1,
        has_g_min=0,
        block_n=32,
    )
    torch.testing.assert_close(
        alpha_t.reshape_as(alpha_ref), alpha_ref.detach(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        d2_min_t.reshape_as(d2_min_ref), d2_min_ref.detach(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        md_t.reshape_as(md_ref), md_ref.detach(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        md2_t.reshape_as(md2_ref), md2_ref.detach(), rtol=1e-5, atol=1e-5
    )
    assert d2_ref.grad is not None
    assert beta_ref.grad is not None
    torch.testing.assert_close(
        gd2_t.reshape_as(d2_ref), d2_ref.grad, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        row_gb.view(1, n_heads, seq_len).sum(dim=(0, 2)),
        beta_ref.grad,
        rtol=1e-4,
        atol=1e-4,
    )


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
        fu_m,
        fr_m,
        fds_m,
        fsq_m,
        fsk_m,
        fsv_m,
        fvv_m,
        fb_m,
        fgt_m,
        ftau_m,
        flam_m,
        4,
        use_bipolar,
        use_subquad,
        bf16_sv,
    )
    assert sa_m.shape == (2, 4, 3000, 48)
    assert va_m.shape == (2, 4, 3000, 32)
    assert fmd_m.shape == (2, 4, 3000)
    assert fmd2_m.shape == (2, 4, 3000)


def test_end_to_end_aro_lm_stage2b_matches_reference() -> None:
    if not _CUDA_TRITON:
        pytest.skip("Requires CUDA+Triton")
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
        torch.testing.assert_close(
            p_fast.grad, p_ref.grad, rtol=2e-3, atol=1e-3, msg=name
        )


def test_kernel_mode_contexts_restore_previous_setting() -> None:
    assert kernels.get_fast_dist_bwd() is False
    with fast_dist_bwd_mode(enabled=True):
        assert kernels.get_fast_dist_bwd() is True
    assert kernels.get_fast_dist_bwd() is False
    assert kernels.get_prefix_scan() is True
    with prefix_scan_mode(enabled=False):
        assert kernels.get_prefix_scan() is False
    assert kernels.get_prefix_scan() is True


def test_hybrid_muon_adamw_partition_step_and_roundtrip() -> None:  # noqa: PLR0915
    seed_all(808)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=8,
        n_layers=1,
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
        id(p) for g in opt.muon.param_groups for p in cast("list[Tensor]", g["params"])
    }
    adam_ids = {
        id(p) for g in opt.adamw.param_groups for p in cast("list[Tensor]", g["params"])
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
    for (n, p1), (_, p2) in zip(
        model.named_parameters(), model2.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p1, p2, rtol=0.0, atol=0.0, msg=n)

    # Missing or malformed state_dict sections must raise atomically with rollback & preserved linkage.
    with pytest.raises(ValueError, match="muon"):
        opt2.load_state_dict({"adamw": opt.state_dict()["adamw"]})
    with pytest.raises(ValueError, match="adamw"):
        opt2.load_state_dict({"muon": opt.state_dict()["muon"]})
    bad_sd = copy.deepcopy(opt.state_dict())
    cast(
        "list[dict[str, object]]",
        cast("dict[str, object]", bad_sd["muon"])["param_groups"],
    )[0]["lr"] = 0.9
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


def test_causal_prefix_backward_no_future_outlier_cancellation() -> None:
    """Codex Blocker 1A regression: future outlier 1e8 must not corrupt earlier prefix grads."""
    dev = _triton_device()
    u = torch.tensor(
        [[[[0.0]], [[1.0]], [[1e8]]]],
        device=dev,
        dtype=torch.float32,
        requires_grad=True,
    )
    md2 = causal_prefix_mean_dist_sq_ref(u)
    (g_ref,) = torch.autograd.grad(md2[(0, 1)], u)
    expected = torch.tensor(
        [[[[-1.0]], [[1.0]], [[0.0]]]], device=dev, dtype=torch.float32
    )
    torch.testing.assert_close(g_ref, expected, rtol=0.0, atol=1e-6)

    if _CUDA_TRITON:
        u_t = u.detach().clone().flatten(-2).requires_grad_()
        md2_t = kernels._OP_CAUSAL_PREFIX_D2_FWD(u_t)  # pyright: ignore[reportPrivateUsage]
        (g_tri,) = torch.autograd.grad(md2_t[(0, 1)], u_t)
        torch.testing.assert_close(g_tri, expected.flatten(-2), rtol=0.0, atol=1e-6)


def test_geom_block_collinear_boundary_and_degenerate_translated_sim(  # noqa: PLR0914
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

    if not _CUDA_TRITON:
        return
    x_ref = x0.clone().requires_grad_()
    s_ref = s0.clone().requires_grad_()
    with aro_runtime_mode("reference"):
        xo_r, so_r = blk.forward(x_ref, s_ref)
    assert so_r is not None
    gx, gs = torch.randn_like(xo_r), torch.randn_like(so_r)
    grads_ref = torch.autograd.grad(
        (xo_r * gx).sum() + (so_r * gs).sum(), (x_ref, s_ref, blk.w1, blk.w2)
    )

    x_f = x0.clone().requires_grad_()
    s_f = s0.clone().requires_grad_()
    with aro_runtime_mode("stage2b"), geom_block_fusion_mode(enabled=True):
        xo_f, so_f = blk.forward(x_f, s_f)
    assert so_f is not None
    grads_fast = torch.autograd.grad(
        (xo_f * gx).sum() + (so_f * gs).sum(), (x_f, s_f, blk.w1, blk.w2)
    )
    for g_f, g_r in zip(grads_fast, grads_ref, strict=True):
        torch.testing.assert_close(g_f, g_r, rtol=2e-4, atol=2e-4)


def test_flash_alg_attn_strict_causality_tiny_scale_and_bf16sv(  # noqa: PLR0914, PLR0915
) -> None:
    """Codex Blockers 5B, 5C, 5D regression: strict causality, tiny-scale finite grads, BF16-SV."""
    if not _CUDA_TRITON:
        pytest.skip("Requires CUDA+Triton")
    dev = _triton_device()

    def _run_flash(  # noqa: PLR0914
        future_val: float, d_scale_val: float, *, bf16_sv: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_c = torch.zeros(
            (1, 1, 3, 4), device=dev, dtype=torch.float32, requires_grad=True
        )
        r_pos = u_c.new_empty((0, 4))
        d_scale_m = torch.full(
            (1, 1, 3), d_scale_val, device=dev, dtype=torch.float32, requires_grad=True
        )
        sq = torch.tensor(
            [[[[0.0], [1.0], [future_val]]]],
            device=dev,
            dtype=torch.float32,
            requires_grad=True,
        )
        sk = torch.tensor(
            [[[[0.0], [2.0], [future_val]]]],
            device=dev,
            dtype=torch.float32,
            requires_grad=True,
        )
        sv = torch.tensor(
            [[[[1.0, -0.5], [0.25, 0.75], [-1.0, 2.0]]]],
            device=dev,
            dtype=torch.float32,
            requires_grad=True,
        )
        v_vec = torch.zeros(
            (1, 1, 3, 4), device=dev, dtype=torch.float32, requires_grad=True
        )
        beta = torch.tensor([1.5], device=dev, dtype=torch.float32, requires_grad=True)
        gamma_t = torch.tensor(
            [0.0], device=dev, dtype=torch.float32, requires_grad=True
        )
        tau = torch.tensor([0.0], device=dev, dtype=torch.float32)
        lam_s = torch.tensor([1.0], device=dev, dtype=torch.float32, requires_grad=True)
        use_bipolar = False
        use_subquad = False
        s_agg, v_agg, md, md2, _, _, _ = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
            u_c,
            r_pos,
            d_scale_m,
            sq,
            sk,
            sv,
            v_vec,
            beta,
            gamma_t,
            tau,
            lam_s,
            2,
            use_bipolar,
            use_subquad,
            bf16_sv,
        )
        loss = (
            s_agg[:, :, :2].sum()
            + v_agg[:, :, :2].sum()
            + md[:, :, :2].sum()
            + md2[:, :, :2].sum()
        )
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
    sq_adv = torch.tensor(
        [[[[1e8], [1.0]]]], device=dev, dtype=torch.float32, requires_grad=True
    )
    sk_adv = torch.tensor(
        [[[[0.0], [1.0]]]], device=dev, dtype=torch.float32, requires_grad=True
    )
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
        u_adv,
        u_adv.new_empty((0, 4)),
        ds_adv,
        sq_adv,
        sk_adv,
        sv_adv,
        vv_adv,
        b_adv,
        gt_adv,
        tau_adv,
        lam_adv,
        2,
        use_bipolar_adv,
        use_subquad_adv,
        bf16_adv,
    )
    gsq_adv, gsk_adv = torch.autograd.grad(md2_adv[(0, 0, 1)], (sq_adv, sk_adv))
    # Independent PyTorch direct reference for row 1 (sq=[1e8, 1], sk=[0, 1], d2=[1, 0]).
    sq_r = sq_adv.detach().clone().requires_grad_()
    sk_r = sk_adv.detach().clone().requires_grad_()
    d2_r = (sq_r.unsqueeze(-2) - sk_r.unsqueeze(-3)).square().sum(dim=-1)
    m_r = torch.tril(torch.ones((2, 2), device=dev, dtype=torch.bool))
    a_r, _ = alg_gap_weights_and_min(
        d2_r, b_adv.view(1, 1, 1, 1), log2_power=2, mask=m_r, assume_nonempty_rows=True
    )
    md2_r = (a_r * d2_r.masked_fill(~m_r, 0.0)).sum(dim=-1)
    gsq_r, gsk_r = torch.autograd.grad(md2_r[(0, 0, 1)], (sq_r, sk_r))
    torch.testing.assert_close(gsq_adv, gsq_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gsk_adv, gsk_r, rtol=1e-5, atol=1e-5)

    # BF16-SV cast-aware numerical oracle.
    if True:
        w_sq = torch.tensor([[[[0.0], [1.0]]]], device=dev, dtype=torch.float32)
        w_sk = torch.tensor([[[[0.0], [1.0]]]], device=dev, dtype=torch.float32)
        w_sv = torch.ones(
            (1, 1, 2, 16), device=dev, dtype=torch.float32, requires_grad=True
        )
        w_b = torch.tensor([4.0], device=dev, dtype=torch.float32, requires_grad=True)
        w_lam = torch.tensor([1.0], device=dev, dtype=torch.float32)
        use_bp, use_sq, use_bf = False, False, True
        s_bf, _, _, _, _, _, _ = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
            u_adv,
            u_adv.new_empty((0, 4)),
            ds_adv,
            w_sq,
            w_sk,
            w_sv,
            vv_adv,
            w_b,
            gt_adv,
            tau_adv,
            w_lam,
            2,
            use_bp,
            use_sq,
            use_bf,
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
        s_out_o = (
            w_o.bfloat16().float()[:, None] * w_sv[(0, 0)].bfloat16().float()
        ).sum(dim=0) * inv_z_o
        torch.testing.assert_close(s_bf[(0, 0, 1)], s_out_o, rtol=1e-6, atol=1e-6)
        gs_sc = (g_s_up[(0, 0, 1)] * inv_z_o).bfloat16().float()
        c_o = (g_s_up[(0, 0, 1)] * s_out_o).sum()
        gw_s = (gs_sc[None, :] * w_sv[(0, 0)].bfloat16().float()).sum(dim=-1)
        gw_tot = gw_s - c_o * inv_z_o
        gb_oracle = -((w_o * gw_tot / u_g) * d2_o[1]).sum()
        gsv_oracle = w_o.bfloat16().float()[:, None] * gs_sc[None, :]
        torch.testing.assert_close(gb_bf[0], gb_oracle, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gsv_bf[(0, 0)], gsv_oracle, rtol=1e-5, atol=1e-6)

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
    sv_perm = (
        torch.empty((2, 128, 4, 184), device="meta")
        .permute(0, 2, 1, 3)
        .requires_grad_()
    )
    vv_perm = (
        torch.empty((2, 128, 4, 128), device="meta")
        .permute(0, 2, 1, 3)
        .requires_grad_()
    )
    u_perm = (
        torch.empty((2, 128, 2, 256), device="meta")
        .permute(0, 2, 1, 3)
        .requires_grad_()
    )
    sq_perm = (
        torch.empty((2, 128, 4, 92), device="meta").permute(0, 2, 1, 3).requires_grad_()
    )
    sk_perm = (
        torch.empty((2, 128, 4, 92), device="meta").permute(0, 2, 1, 3).requires_grad_()
    )
    r_m = torch.empty((2, 256), device="meta", requires_grad=True)
    ds_m = torch.empty((2, 2, 128), device="meta", requires_grad=True)
    b_m = torch.empty((4,), device="meta", requires_grad=True)
    gt_m = torch.empty((4,), device="meta", requires_grad=True)
    tau_m = torch.empty((4,), device="meta", requires_grad=True)
    lam_m = torch.empty((4,), device="meta", requires_grad=True)
    assert not sv_perm.is_contiguous()
    use_bipolar, use_subquad, bf16_sv = True, True, False
    outs = kernels._OP_FLASH_ALG_ATTN_FWD(  # pyright: ignore[reportPrivateUsage]
        u_perm,
        r_m,
        ds_m,
        sq_perm,
        sk_perm,
        sv_perm,
        vv_perm,
        b_m,
        gt_m,
        tau_m,
        lam_m,
        4,
        use_bipolar,
        use_subquad,
        bf16_sv,
    )
    for out in outs:
        assert out.is_contiguous()
    grads = torch.autograd.grad(
        outs[0].sum() + outs[1].sum() + outs[2].sum() + outs[3].sum(),
        (
            u_perm,
            r_m,
            ds_m,
            sq_perm,
            sk_perm,
            sv_perm,
            vv_perm,
            b_m,
            gt_m,
            tau_m,
            lam_m,
        ),
    )
    for g in grads:
        assert g.is_contiguous()


def test_tiled_alg_gap_nonfinite_masked_and_cross_tile_ties() -> None:  # noqa: PLR0914
    """Codex Blocker 2B regression: masked +inf/NaN must not pollute stats; cross-tile ties match."""
    if not _CUDA_TRITON:
        pytest.skip("Requires CUDA+Triton")
    seed_all(409)
    dev = _triton_device()
    n_heads, seq_len = 2, 70
    d2 = (
        torch.rand(1, n_heads, seq_len, seq_len, device=dev, dtype=torch.float32) * 3.0
        + 0.5
    )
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
        d2_2d,
        beta,
        alpha_t,
        d2_min_t,
        md_t,
        md2_t,
        seq_len,
        seq_len,
        n_heads,
        log2_power=4,
        mask_mode=1,
        compute_stats=1,
        block_n=32,
        enable_fp_fusion=False,
    )
    assert torch.isfinite(alpha_t).all()
    assert torch.isfinite(d2_min_t).all()
    assert torch.isfinite(md_t).all()
    assert torch.isfinite(md2_t).all()
    d2_clean = d2.clone().requires_grad_()
    beta_ref = beta.clone().requires_grad_()
    mask = torch.tril(torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool))
    alpha_ref, _ = alg_gap_weights_and_min(
        d2_clean,
        beta_ref.view(1, n_heads, 1, 1),
        log2_power=4,
        mask=mask,
        assume_nonempty_rows=True,
    )
    md_ref = (alpha_ref * safe_sqrt(d2_clean)).sum(dim=-1)
    md2_ref = (alpha_ref * d2_clean).sum(dim=-1)
    torch.testing.assert_close(
        alpha_t.reshape_as(alpha_ref), alpha_ref.detach(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        md_t.reshape_as(md_ref), md_ref.detach(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        md2_t.reshape_as(md2_ref), md2_ref.detach(), rtol=1e-5, atol=1e-5
    )


def test_pytorch_fallback_alg_gap_masks_nonfinite_entries() -> None:
    """Codex B4 regression: PyTorch fallback in fused_alg_gap_weights_and_stats must mask +inf/NaN."""
    d2 = torch.tensor(
        [
            [
                [
                    [0.2, float("inf"), float("nan")],
                    [0.5, 0.1, float("nan")],
                    [0.3, 0.2, 0.1],
                ]
            ]
        ]
    )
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


def test_hopper_scalar_storage_and_norm() -> None:
    """Only scalar residuals may round. Small values expose the BF16 RMS epsilon."""
    seed_all(691)
    cfg = AROLayerConfig(
        num_channels=8, n_heads=4, scalar_dim=64, gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
    )
    block = GeometricEquivariantBlock(cfg).to(_triton_device())
    x = torch.randn(2, 7, 8, 64, device=_triton_device())
    s = torch.randn(2, 7, 64, device=x.device) * 1e-3
    branch = block.scalar_branch
    assert branch is not None
    with kernels.fast_hopper_mode():
        points, residual = block.forward(x, s)
        assert residual is not None
        assert residual.dtype == torch.bfloat16
        assert points.dtype == torch.float32
        norm = branch.s_norm.forward(residual)
        assert norm.dtype == torch.float32
        torch.testing.assert_close(norm, branch.s_norm.forward(residual.float()), atol=0, rtol=0)
        backward_loss(norm.square().mean())
        for weight in (branch.s_w3.weight, branch.s_norm.weight, branch.res_alpha_s):
            assert weight.grad is not None
            assert weight.grad.dtype == torch.float32
            assert torch.isfinite(weight.grad).all()
    for dtype in (torch.float32, torch.float64):
        _, strict = block.to(dtype).forward(x.to(dtype), s.to(dtype))
        assert strict is not None
        assert strict.dtype == dtype


def test_fast_hopper_training_and_strict_reload() -> None:
    seed_all(191)
    model = AROLanguageModel(
        AROLMConfig(
            vocab_size=64,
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
    ).to(_triton_device())
    x = torch.randint(64, (2, 17), device=_triton_device())
    y = torch.randint_like(x, 64)
    ref = model.forward_loss(x, y)
    reset_triton_launch_counts()
    with kernels.fast_hopper_mode():
        loss = model.forward_loss(x, y)
        assert loss.dtype == torch.float32
        backward_loss(loss)
        if _CUDA_TRITON:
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


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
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
            fields[0],
            one.new_empty((0, 16)),
            scale,
            *fields[1:],
            one,
            zero,
            one,
            one,
            4,
            bipolar,
            subquad,
            mixed,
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
    # Input gradients keep the FP32 accumulation instead of rounding it to BF16.
    g16 = g.bfloat16().float()
    assert ga.dtype == gb.dtype == torch.float32
    torch.testing.assert_close(ga, g16 @ br.float().transpose(-1, -2), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gb, ar.float().transpose(-1, -2) @ g16, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("ds", [96, 128])
def test_hopper_staged_matches_streaming(  # noqa: PLR0914
    ds: int, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    grads = tuple(
        torch.randn_like(t, dtype=torch.float32)
        for t in (sv, vec, q[(..., 0)], k[(..., 0)])
    )
    for grad in grads:
        grad[:, :, 101:] = 0

    def run() -> tuple[Tensor, ...]:
        out = _triton_ops.launch_flash_alg_attn_fwd(
            args,
            log2_power=4,
            use_bipolar=True,
            use_subquad_time=True,
            bf16_sv=True,
        )
        back = _triton_ops.launch_flash_alg_attn_bwd(
            (*args, *out),
            (grads[0], grads[1], grads[2], grads[3]),
            log2_power=4,
            use_bipolar=True,
            use_subquad_time=True,
            bf16_sv=True,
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


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("nesterov", [True, False])
def test_hopper_muon_pack_and_partial_norm(*, nesterov: bool) -> None:
    seed_all(15)
    dev = _triton_device()
    grads = [torch.randn(71, 33, device=dev) for _ in range(3)]
    buffers = [torch.randn_like(g) for g in grads]
    momentum = 0.95
    expected = torch.stack(buffers).lerp(torch.stack(grads), 1 - momentum)
    update = torch.stack(grads).lerp(expected, momentum) if nesterov else expected
    packed, norm = _triton_ops.launch_hopper_muon_pack(
        grads, buffers, momentum, nesterov=nesterov
    )
    torch.testing.assert_close(torch.stack(buffers), expected)
    torch.testing.assert_close(packed.float(), update, atol=1e-6, rtol=0.008)
    torch.testing.assert_close(
        norm, packed.float().square().sum(dim=(1, 2), keepdim=True).sqrt()
    )


_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1" and triton_kernels_available()


@pytest.mark.skipif(not (_INTERPRET or _CUDA_TRITON), reason="Requires Triton")
def test_segment_scan_triton() -> None:
    dev = _triton_device()
    starts = torch.tensor([[0, 0, 0, 3, 3, 5, 5], [0, 1, 2, 2, 2, 2, 2]], device=dev)
    rows = torch.randn(2, 4, 7, device=dev)
    pair = starts[:, :, None] == starts[:, None, :]
    for reverse in (True, False):
        mask = pair.triu() if reverse else pair.tril()
        expected = rows @ mask.float().transpose(1, 2)
        actual = _triton_ops.launch_segment_scan(rows, starts, reverse=reverse)
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not (_INTERPRET or _CUDA_TRITON), reason="Requires Triton")
def test_readout_panel_triton() -> None:
    """Exercise the three actual GEMMs with ragged dimensions and a tied minimum."""
    dev = _triton_device()
    x = torch.randn(3, 17, device=dev)
    e = torch.randn(1027, 17, device=dev)
    x[0] = e[0] = e[-1] = 0
    panel = torch.empty(3, 1027, device=dev)
    _triton_ops.launch_readout_mm(x, e, panel, trans_b=True)
    torch.testing.assert_close(panel, x @ e.t())
    inputs = (
        panel,
        x.square().sum(1),
        e.square().sum(1),
        torch.tensor(8.0, device=dev),
        torch.tensor([0, 1026, 25], device=dev),
        torch.tensor(5.0, device=dev),
    )
    loss, low, z, ties = _triton_ops.launch_vocab_alg_gap_nll_fwd(inputs, log2_power=7)
    assert ties[0] == 2
    grad = _triton_ops.launch_vocab_alg_gap_nll_bwd(
        (*inputs, low, z, ties), torch.ones_like(loss), log2_power=7
    )
    expected = kernels._panel_reference(inputs, torch.ones_like(loss), 7, 0.0)  # pyright: ignore[reportPrivateUsage]
    for a, b in zip((loss, *grad), expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    gp = torch.empty_like(x)
    ge = torch.ones_like(e)
    _triton_ops.launch_readout_mm(grad[0], e, gp)
    _triton_ops.launch_readout_mm(grad[0], x, ge, trans_a=True, accumulate=True)
    torch.testing.assert_close(gp, grad[0] @ e)
    torch.testing.assert_close(ge, 1 + grad[0].t() @ x)


@pytest.mark.skipif(not (_INTERPRET or _CUDA_TRITON), reason="Requires Triton")
def test_packed_staged_attention_kernel() -> None:
    """Check a mid-tile boundary in actual staged forward and both backward orientations."""
    dev = _triton_device()
    seed_all(246)
    cut = 31
    starts = torch.zeros(1, 64, device=dev, dtype=torch.long)
    starts[:, cut:] = cut

    def field(heads: int, dim: int) -> Tensor:
        return (0.02 * torch.randn(1, heads, 64, dim, device=dev)).bfloat16()

    u, q, k, sv, vec = (
        field(1, 256),
        field(2, 96),
        field(2, 96),
        field(2, 192),
        field(2, 128),
    )
    h = torch.ones(2, device=dev)
    args = (
        u,
        torch.zeros(1, 256, device=dev),
        torch.ones(1, 1, 64, device=dev),
        q,
        k,
        sv,
        vec,
        h,
        h * 0.01,
        h * 3,
        h,
    )
    out = _triton_ops.launch_flash_alg_attn_fwd(
        args,
        log2_power=4,
        use_bipolar=True,
        use_subquad_time=True,
        bf16_sv=True,
        starts=starts,
    )
    grad = [torch.ones_like(t) for t in out[:4]]
    for g in grad:
        g[:, :, :cut] = 0
    back = _triton_ops.launch_flash_alg_attn_bwd(
        (*args, *out),
        (grad[0], grad[1], grad[2], grad[3]),
        log2_power=4,
        use_bipolar=True,
        use_subquad_time=True,
        bf16_sv=True,
        starts=starts,
    )
    for idx in (0, 2, 3, 4, 5, 6):
        assert torch.count_nonzero(back[idx][:, :, :cut]) == 0
    assert torch.count_nonzero(back[5][:, :, cut:]) > 0
    for t in (u, q, k, sv, vec):
        t[:, :, :cut] = 1
    changed = _triton_ops.launch_flash_alg_attn_fwd(
        args,
        log2_power=4,
        use_bipolar=True,
        use_subquad_time=True,
        bf16_sv=True,
        starts=starts,
    )
    for a, b in zip(out, changed, strict=True):
        torch.testing.assert_close(a[:, :, cut:], b[:, :, cut:], atol=0, rtol=0)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
def test_exact_distance_backward_follows_forward_mode() -> None:
    seed_all(301)
    dev = torch.device("cuda")
    q = torch.randn(2, 9, 3, 4, device=dev) + 50.0
    k = torch.randn(2, 9, 3, 4, device=dev) + 50.0
    grad = torch.randn(2, 9, 9, device=dev)

    def grads(*, fwd_fast: bool, bwd_fast: bool) -> tuple[Tensor, ...]:
        qq, kk = q.clone().requires_grad_(), k.clone().requires_grad_()
        with aro_runtime_mode("stage2b"), fast_dist_bwd_mode(enabled=fwd_fast):
            d2 = exact_pairwise_dist_sq(qq, kk, causal=True)
        with fast_dist_bwd_mode(enabled=bwd_fast):
            return torch.autograd.grad(d2, (qq, kk), grad)

    fast = grads(fwd_fast=True, bwd_fast=True)
    strict = grads(fwd_fast=False, bwd_fast=False)
    assert not all(map(torch.equal, fast, strict, strict=True))
    assert all(
        map(torch.equal, grads(fwd_fast=True, bwd_fast=False), fast, strict=True)
    )
    assert all(
        map(torch.equal, grads(fwd_fast=False, bwd_fast=True), strict, strict=True)
    )


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
def test_vocab_nll_backward_follows_forward_mode() -> None:
    seed_all(302)
    points = torch.randn(6, 8, device="cuda")
    emb = torch.randn(4096, 8, device="cuda")
    targets = torch.randint(0, 4096, (6,), device="cuda")
    # Differentiate only through the custom op, with leaves computed outside the mode.
    dot, p_sq = points @ emb.T, points.square().sum(-1)

    def forward() -> tuple[tuple[Tensor, Tensor], Tensor]:
        leaves = (dot.clone().requires_grad_(), p_sq.clone().requires_grad_())
        loss = kernels.fused_vocab_alg_gap_nll(
            *leaves,
            emb.square().sum(-1),
            torch.tensor(2.0, device="cuda"),
            targets=targets,
            gamma=torch.tensor(3.0, device="cuda"),
            log2_power=7,
        )
        return leaves, loss

    with kernels.fast_hopper_mode():
        leaves_in, loss_in = forward()
        inside = torch.autograd.grad(loss_in, leaves_in)
        leaves_out, loss_out = forward()
    outside = torch.autograd.grad(loss_out, leaves_out)
    assert torch.equal(loss_in, loss_out)
    assert all(map(torch.equal, inside, outside, strict=True))


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("shape", [(8, 16, 64), (6, 12, 128), (4, 8, 128)])
def test_fast_hopper_geom_block_generalized_shapes(  # noqa: PLR0914
    shape: tuple[int, int, int],
) -> None:
    """Fused mixed Hopper geometric FFN supports (8,16,64), (6,12,128), and (4,8,128)."""
    num_ch, hid_ch, dim = shape
    seed_all(404 + num_ch * 17 + dim)
    dev = _triton_device()
    cfg = AROLayerConfig(
        num_channels=num_ch,
        n_heads=2,
        head_channels=max(1, num_ch // 2),
        hidden_channels=hid_ch,
        scalar_dim=32,
        scalar_mult=2,
        causal=True,
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
    )
    blk_ref = GeometricEquivariantBlock(cfg).to(dev)
    blk_fb = GeometricEquivariantBlock(cfg).to(dev)
    blk_fast = GeometricEquivariantBlock(cfg).to(dev)
    _ = blk_fb.load_state_dict(blk_ref.state_dict())
    _ = blk_fast.load_state_dict(blk_ref.state_dict())

    x0 = torch.randn(2, 13, num_ch, dim, device=dev) * 0.5
    # Include a zero-norm token and a repeated/collinear token to stress guards.
    _ = x0[(0, 0)].zero_()
    x0[(0, 1)] = x0[(0, 2)]
    s0 = torch.randn(2, 13, 32, device=dev)
    gx = torch.randn_like(x0)
    gs = torch.randn_like(s0)

    def _run(
        blk: GeometricEquivariantBlock, *, mode: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
        x = x0.clone().requires_grad_()
        s = s0.clone().requires_grad_()
        reset_triton_launch_counts()
        if mode == "ref":
            with aro_runtime_mode("reference"):
                xo, so = blk.forward(x, s)
                assert so is not None
                backward_loss((xo * gx).sum() + (so * gs).sum())
        else:
            with kernels.fast_hopper_mode(), geom_block_fusion_mode(enabled=(mode == "fast")):
                xo, so = blk.forward(x, s)
                assert so is not None
                backward_loss((xo * gx).sum() + (so * gs).sum())
        assert x.grad is not None
        assert s.grad is not None
        return xo, so, x.grad, s.grad, get_triton_launch_counts()

    xo_ref, so_ref, _, _, _ = _run(blk_ref, mode="ref")
    xo_fb, so_fb, xg_fb, sg_fb, fb_counts = _run(blk_fb, mode="fb")
    xo_fast, so_fast, xg_fast, sg_fast, counts = _run(blk_fast, mode="fast")

    assert (fb_counts["geom_block_fwd"], fb_counts["geom_block_bwd"]) == (0, 0)
    assert (counts["geom_block_fwd"], counts["geom_block_bwd"]) == (1, 1)
    assert all(bool(torch.isfinite(t).all()) for t in (xo_fast, so_fast, xg_fast, sg_fast))
    # Tight parity against the same-precision BF16 fallback path.
    torch.testing.assert_close(xo_fast, xo_fb, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(so_fast, so_fb, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(xg_fast, xg_fb, rtol=2e-2, atol=1e-2)
    torch.testing.assert_close(sg_fast, sg_fb, rtol=2e-2, atol=1e-2)
    # Mixed BF16 vs strict FP32 reference output parity (`so_fast` is BF16 under fast_hopper_mode).
    assert so_fast.dtype == torch.bfloat16
    assert so_fb.dtype == torch.bfloat16
    torch.testing.assert_close(xo_fast, xo_ref, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(so_fast.float(), so_ref, rtol=3e-2, atol=3e-2)
    for (name, p_fb), (_, p_fast) in zip(
        blk_fb.named_parameters(), blk_fast.named_parameters(), strict=True
    ):
        assert p_fb.grad is not None, name
        assert p_fast.grad is not None, name
        assert torch.isfinite(p_fast.grad).all(), name
        torch.testing.assert_close(p_fast.grad, p_fb.grad, rtol=2e-2, atol=1e-2, msg=name)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("shape", [(8, 16, 64), (6, 12, 128), (4, 8, 128)])
def test_fast_hopper_geom_block_tails_and_collinearity(  # noqa: PLR0914
    shape: tuple[int, int, int],
) -> None:
    """Cover collinearity (w2=+/-w1), zero u/k, backward tails (1,3,5,17), scalar_dim=0, noncontiguous."""
    num_ch, hid_ch, dim = shape
    seed_all(909 + num_ch * 13 + dim)
    dev = _triton_device()
    for n_tok in (1, 3, 5, 17):
        cfg0 = AROLayerConfig(
            num_channels=num_ch,
            n_heads=2,
            head_channels=max(1, num_ch // 2),
            hidden_channels=hid_ch,
            scalar_dim=0,
            scalar_mult=2,
            causal=True,
            gate_mode="algebraic",
            scalar_ffn_activation="rational_silu",
        )
        blk_fb = GeometricEquivariantBlock(cfg0).to(dev)
        blk_fast = GeometricEquivariantBlock(cfg0).to(dev)
        with torch.no_grad():
            if n_tok == 1:
                _ = blk_fb.w2.copy_(blk_fb.w1)
            elif n_tok == 3:
                _ = blk_fb.w2.copy_(-blk_fb.w1)
            elif n_tok == 5:
                _ = blk_fb.w1.zero_()
            else:
                _ = blk_fb.w2.zero_()
        _ = blk_fast.load_state_dict(blk_fb.state_dict())

        x0 = torch.randn(n_tok, 1, num_ch, dim, device=dev).transpose(0, 1) * 0.5
        gx = torch.randn_like(x0).transpose(0, 1).contiguous().transpose(0, 1)
        x_fb = x0.clone().requires_grad_()
        with kernels.fast_hopper_mode(), geom_block_fusion_mode(enabled=False):
            xo_fb, so_fb = blk_fb.forward(x_fb, None)
            assert so_fb is None
            backward_loss((xo_fb * gx).sum())
        reset_triton_launch_counts()
        x_fast = x0.clone().requires_grad_()
        with kernels.fast_hopper_mode(), geom_block_fusion_mode(enabled=True):
            xo_fast, so_fast = blk_fast.forward(x_fast, None)
            assert so_fast is None
            backward_loss((xo_fast * gx).sum())
        counts = get_triton_launch_counts()
        assert (counts["geom_block_fwd"], counts["geom_block_bwd"]) == (1, 1)
        assert x_fast.grad is not None
        assert x_fb.grad is not None
        assert torch.isfinite(xo_fast).all()
        assert torch.isfinite(x_fast.grad).all()
        torch.testing.assert_close(xo_fast, xo_fb, rtol=2e-2, atol=1e-2)
        torch.testing.assert_close(x_fast.grad, x_fb.grad, rtol=3e-2, atol=2e-2)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("shape", [(8, 16, 64), (6, 12, 128), (4, 8, 128)])
def test_fast_hopper_geom_block_mixed_sim_equivariance(  # noqa: PLR0914
    shape: tuple[int, int, int],
) -> None:
    """Mixed-precision Sim(N) equivariance on well-conditioned points (rot+refl+scale+shift)."""
    num_ch, hid_ch, dim = shape
    seed_all(955 + num_ch * 13 + dim)
    dev = _triton_device()
    cfg_s = AROLayerConfig(
        num_channels=num_ch,
        n_heads=2,
        head_channels=max(1, num_ch // 2),
        hidden_channels=hid_ch,
        scalar_dim=32,
        scalar_mult=2,
        causal=True,
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
    )
    blk = GeometricEquivariantBlock(cfg_s).to(dev).eval()
    x_base = torch.randn(2, 7, num_ch, dim, device=dev)
    s_base = torch.randn(2, 7, 32, device=dev)
    rot = random_orthogonal(
        dim,
        include_reflection=True,
        device=torch.device("cpu"),
        generator=torch.Generator(device="cpu").manual_seed(31),
    ).to(dev)
    lam = 7.5
    shift = torch.randn(1, 1, 1, dim, device=dev) * 25.0
    x_sim = (x_base * lam) @ rot.T + shift
    with torch.no_grad(), kernels.fast_hopper_mode(), geom_block_fusion_mode(enabled=True):
        xo_base, so_base = blk.forward(x_base, s_base)
        xo_sim, so_sim = blk.forward(x_sim, s_base)
    assert so_base is not None
    assert so_sim is not None
    torch.testing.assert_close(xo_sim, (xo_base * lam) @ rot.T + shift, rtol=3e-2, atol=5e-1)
    torch.testing.assert_close(so_sim.float(), so_base.float(), rtol=3e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_graph_step_runner_pinned_ring_no_race() -> None:  # noqa: PLR0914
    """Replaying many distinct CPU microbatches without sync must match eager exactly."""
    seed_all(777)
    dev = torch.device("cuda")
    vocab, dim, bsz, seq_len, grad_accum = 64, 128, 16, 32, 2
    emb = torch.nn.Embedding(vocab, dim, device=dev)
    proj1 = torch.nn.Linear(dim, dim * 4, device=dev)
    proj2 = torch.nn.Linear(dim * 4, vocab, device=dev)
    model_g = torch.nn.Sequential(emb, proj1, torch.nn.SiLU(), proj2)
    model_e = copy.deepcopy(model_g)

    def _loss(m: torch.nn.Module, xb: Tensor, yb: Tensor) -> Tensor:
        logits = cast("Tensor", m(xb))
        return torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1))

    opt_g = torch.optim.SGD(model_g.parameters(), lr=0.01)
    sample = (
        torch.randint(0, vocab, (bsz, seq_len), device=dev),
        torch.randint(0, vocab, (bsz, seq_len), device=dev),
    )
    runner = CudaGraphStepRunner(
        lambda xb, yb: _loss(model_g, xb, yb),
        opt_g,
        sample,
        grad_accum_steps=grad_accum,
    )
    # Build 12 distinct CPU steps (24 microbatches), exceeding the pinned ring size, and queue back-to-back.
    steps = [
        [
            (
                torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long),
                torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long),
            )
            for _ in range(grad_accum)
        ]
        for _ in range(12)
    ]
    graph_losses: list[Tensor] = []
    # Queue extra work on GPU before replaying so CPU races ahead of the stream.
    burn = torch.randn((1024, 1024), device=dev)
    _ = burn @ burn @ burn
    for microbatches in steps:
        graph_losses.append(runner.forward_backward_accum(microbatches))
    torch.cuda.synchronize(dev)

    # Compare the final step's gradients and every step's loss against eager execution.
    eager_losses: list[Tensor] = []
    for microbatches in steps:
        model_e.zero_grad(set_to_none=True)
        tot = torch.zeros((), device=dev)
        for xb, yb in microbatches:
            loss_i = _loss(model_e, xb.to(dev), yb.to(dev)) / float(grad_accum)
            backward_loss(loss_i)
            tot += loss_i.detach()
        eager_losses.append(tot)
    for gl, el in zip(graph_losses, eager_losses, strict=True):
        torch.testing.assert_close(gl, el, rtol=1e-5, atol=1e-5)
    for p_g, p_e in zip(model_g.parameters(), model_e.parameters(), strict=True):
        assert p_g.grad is not None
        assert p_e.grad is not None
        torch.testing.assert_close(p_g.grad, p_e.grad, rtol=1e-4, atol=1e-4)
