"""Comprehensive verification tests for Hopper pure-geometric optimizations and Triton kernels."""

from __future__ import annotations

import copy
import os
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro import _hopper_fp8, _triton_attn, _triton_geom, _triton_ops, kernels  # noqa: PLC2701
from aro.geometry import (
    alg_gap_nll,
    alg_gap_weights_and_min,
    channel_pairwise_dist_sq,
    random_orthogonal,
    safe_sqrt,
    vocab_d2_hat,
)
from aro.kernels import (
    aro_runtime_mode,
    flash_alg_attn_mode,
    fused_causal_prefix_rms_scale,
    geom_block_fusion_mode,
    get_triton_launch_counts,
    panel_vocab_nll,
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
from tests.invariant_checks import pairwise_rms_scale_oracle

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

_CUDA_TRITON = torch.cuda.is_available() and triton_kernels_available()


def _triton_device() -> torch.device:
    return torch.device("cuda" if _CUDA_TRITON else "cpu")


def _staged_flash_ref(  # noqa: PLR0914
    inputs: tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ],
    *,
    log2_power: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-PyTorch FP32 reference for staged Hopper causal bipolar algebraic attention."""
    u, r, scale, q, k, sv, vec, beta, gamma, tau, lam = inputs
    bsz, n_heads, length, _ = q.shape
    u_f = u.float()
    r_f = r.float()
    q_f = q.float()
    k_f = k.float()
    sv_f = sv.float()
    vec_f = vec.float()

    u_sq = (u_f * u_f).sum(dim=-1)
    eye = torch.eye(length, device=u.device, dtype=torch.bool)
    d2_un = (
        u_sq.unsqueeze(-1) + u_sq.unsqueeze(-2) - 2.0 * (u_f @ u_f.transpose(-1, -2))
    ).clamp_min(0.0).masked_fill(eye, 0.0)
    r_sq = (r_f * r_f).sum(dim=-1)[None, :, None, None]
    udr = (u_f * r_f[None, :, None, :]).sum(dim=-1)
    shift = 2.0 * (udr.unsqueeze(-1) - udr.unsqueeze(-2))
    base = d2_un + r_sq
    spatial = torch.stack(
        [(base + shift).clamp_min(0.0), (base - shift).clamp_min(0.0)], dim=2
    ).reshape(bsz, n_heads, length, length)

    ds = scale.repeat_interleave(2, dim=1).unsqueeze(-1)
    ok = ds * ds > 1e-30
    inv = torch.where(ok, 1.0 / torch.where(ok, ds * ds, 1.0), 0.0)
    sem = spatial * inv
    scalar = (
        (q_f * q_f).sum(dim=-1, keepdim=True)
        + (k_f * k_f).sum(dim=-1).unsqueeze(-2)
        - 2.0 * (q_f @ k_f.transpose(-1, -2))
    ).clamp_min(0.0)
    pos = torch.arange(length, device=u.device, dtype=torch.float32)
    delta = (pos[:, None] - pos[None, :]).clamp_min(0.0)[(None, None)]
    g = gamma.view(1, n_heads, 1, 1)
    t = tau.view(1, n_heads, 1, 1)
    b = beta.view(1, n_heads, 1, 1)
    ls = lam.view(1, n_heads, 1, 1)
    time = torch.where(ok, ((g * delta) ** 2) / (1.0 + delta / t), 0.0)
    valid = torch.tril(torch.ones((length, length), device=u.device, dtype=torch.bool))[
        (None, None)
    ]
    d2 = torch.where(valid, sem + time + ls * scalar, 0.0)
    alpha, _ = alg_gap_weights_and_min(
        d2, b, log2_power=log2_power, mask=valid, assume_nonempty_rows=True
    )
    s_agg = alpha @ sv_f
    v_agg = alpha @ vec_f - vec_f
    mean_d = (alpha * safe_sqrt(d2)).sum(dim=-1)
    mean_d2 = (alpha * d2).sum(dim=-1)
    return s_agg, v_agg, mean_d, mean_d2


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
    s_ref = pairwise_rms_scale_oracle(
        channel_pairwise_dist_sq(u_ref),
        ref_scale=ref_scale,
        ref_weight=1e-3,
    )
    grad_out = torch.randn_like(s_ref)
    (g_ref,) = torch.autograd.grad(s_ref, u_ref, grad_out)

    # Pure-PyTorch / unified O(L) reference path.
    u_lin = u_ref.detach().clone().requires_grad_()
    s_lin = fused_causal_prefix_rms_scale(u_lin, ref_scale=ref_scale, ref_weight=1e-3)
    (g_lin,) = torch.autograd.grad(s_lin, u_lin, grad_out)
    torch.testing.assert_close(s_lin, s_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_lin, g_ref, rtol=1e-4, atol=1e-4)

    # Exact FP64 autograd check on CPU.
    u64 = torch.randn(
        1, 1, min(seq_len, 7), 2, 4, dtype=torch.float64, requires_grad=True
    )
    ref64 = torch.tensor(1.75, dtype=torch.float64)

    def _prefix_scale_fn(t: Tensor) -> Tensor:
        return fused_causal_prefix_rms_scale(t, ref_scale=ref64, ref_weight=1e-3)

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
    s_base = fused_causal_prefix_rms_scale(u_base, ref_scale=ref_scale, ref_weight=1e-3)
    u_sim = (u_base * lam) @ rot.T + shift
    s_sim = fused_causal_prefix_rms_scale(u_sim, ref_scale=ref_scale * lam, ref_weight=1e-3)
    torch.testing.assert_close(s_sim, s_base * lam, rtol=1e-4, atol=1e-4)

    if _CUDA_TRITON:
        u_tri = u_ref.detach().clone().requires_grad_()
        with aro_runtime_mode("stage2b"):
            s_tri = fused_causal_prefix_rms_scale(
                u_tri, ref_scale=ref_scale, ref_weight=1e-3
            )
            (g_tri,) = torch.autograd.grad(s_tri, u_tri, grad_out)
        torch.testing.assert_close(s_tri, s_ref.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(g_tri, g_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize(("num_ch", "dim", "scalar_dim"), [(8, 64, 64), (5, 20, 32)])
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
    )
    blk_ref = GeometricEquivariantBlock(cfg).to(dev)
    blk_fast = GeometricEquivariantBlock(cfg).to(dev)
    _ = blk_fast.load_state_dict(blk_ref.state_dict())

    x0 = torch.randn(2, 11, num_ch, dim, device=dev)
    _ = x0[(0, 0)].zero_()
    s0 = torch.randn(2, 11, scalar_dim, device=dev)

    x_ref = x0.clone().requires_grad_()
    s_ref = s0.clone().requires_grad_()
    xo_ref, so_ref = blk_ref.forward(x_ref, s_ref)
    gx = torch.randn_like(xo_ref)
    gs = torch.randn_like(so_ref)
    backward_loss((xo_ref * gx).sum() + (so_ref * gs).sum())

    reset_triton_launch_counts()
    x_fast = x0.clone().requires_grad_()
    s_fast = s0.clone().requires_grad_()
    with aro_runtime_mode("stage2b"), geom_block_fusion_mode(enabled=True):
        xo_fast, so_fast = blk_fast.forward(x_fast, s_fast)
        backward_loss((xo_fast * gx).sum() + (so_fast * gs).sum())
    counts = get_triton_launch_counts()
    assert counts["geom_block_fwd"] == 1
    assert counts["geom_block_bwd"] == 1
    torch.testing.assert_close(xo_fast, xo_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(so_fast, so_ref, rtol=1e-5, atol=1e-5)
    assert x_fast.grad is not None
    assert x_ref.grad is not None
    assert s_fast.grad is not None
    assert s_ref.grad is not None
    torch.testing.assert_close(x_fast.grad, x_ref.grad, rtol=2e-4, atol=2e-4)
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
    torch.testing.assert_close(so_sim, so_ref.detach(), rtol=2e-4, atol=2e-4)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize(
    "case",
    [
        (64, 96, 384, False),
        (128, 96, 384, True),
        (64, 128, 512, True),
    ],
)
def test_flash_alg_attn_parity_ties_and_sim_invariance(  # noqa: PLR0914, PLR0915
    case: tuple[int, int, int, bool],
) -> None:
    seq_len, metric_dim, scalar_dim, tied_tokens = case
    seed_all(303 + seq_len + metric_dim)
    dev = _triton_device()
    num_ch, dim, n_heads = 4, 64, 2
    cfg = AROLayerConfig(
        num_channels=num_ch,
        n_heads=n_heads,
        head_channels=num_ch // n_heads,
        scalar_dim=scalar_dim,
        attn_log2_power=4,
        scalar_metric_head_dim=metric_dim,
    )
    attn_ref = MetricGapAttention(cfg).to(dev)
    attn_fb = MetricGapAttention(cfg).to(dev)
    attn_fast = MetricGapAttention(cfg).to(dev)
    _ = attn_fb.load_state_dict(attn_ref.state_dict())
    _ = attn_fast.load_state_dict(attn_ref.state_dict())

    x0 = torch.randn(2, seq_len, num_ch, dim, device=dev) * 0.25
    s0 = torch.randn(2, seq_len, scalar_dim, device=dev) * 0.25
    if tied_tokens:
        x0[:, 3] = x0[:, 1]
        s0[:, 3] = s0[:, 1]
        x0[:, 7] = x0[:, 2]
        s0[:, 7] = s0[:, 2]
    ref_scale = torch.tensor(2.3, device=dev, dtype=torch.float32)
    frame_axes = torch.randn(num_ch, dim, device=dev) * 0.25

    x_ref = x0.clone().requires_grad_()
    s_ref = s0.clone().requires_grad_()
    fa_ref = frame_axes.clone().requires_grad_()
    with aro_runtime_mode("reference"):
        xo_ref, so_ref = attn_ref.forward(
            x_ref, s_ref, ref_scale=ref_scale, frame_axes=fa_ref
        )
    gx = torch.randn_like(xo_ref)
    gs = torch.randn_like(so_ref)
    backward_loss((xo_ref * gx).sum() + (so_ref * gs).sum())

    x_fb = x0.clone().requires_grad_()
    s_fb = s0.clone().requires_grad_()
    fa_fb = frame_axes.clone().requires_grad_()
    with kernels.fast_hopper_mode(), flash_alg_attn_mode(enabled=False):
        xo_fb, so_fb = attn_fb.forward(
            x_fb, s_fb, ref_scale=ref_scale, frame_axes=fa_fb
        )
        backward_loss((xo_fb * gx).sum() + (so_fb.float() * gs).sum())

    reset_triton_launch_counts()
    x_fast = x0.clone().requires_grad_()
    s_fast = s0.clone().requires_grad_()
    fa_fast = frame_axes.clone().requires_grad_()
    with kernels.fast_hopper_mode():
        xo_fast, so_fast = attn_fast.forward(
            x_fast, s_fast, ref_scale=ref_scale, frame_axes=fa_fast
        )
        backward_loss((xo_fast * gx).sum() + (so_fast.float() * gs).sum())

    counts = get_triton_launch_counts()
    assert counts["flash_alg_attn_fwd"] == 1
    assert counts["flash_alg_attn_bwd"] == 1

    torch.testing.assert_close(xo_fast, xo_fb, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(so_fast.float(), so_fb.float(), rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(xo_fast, xo_ref, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(so_fast.float(), so_ref, rtol=3e-2, atol=3e-2)
    assert x_fast.grad is not None
    assert x_fb.grad is not None
    assert s_fast.grad is not None
    assert s_fb.grad is not None
    assert fa_fast.grad is not None
    assert fa_fb.grad is not None
    for got, want in (
        (x_fast.grad, x_fb.grad),
        (s_fast.grad, s_fb.grad),
        (fa_fast.grad, fa_fb.grad),
    ):
        err = (got.float() - want.float()).square().sum().sqrt()
        ref_norm = want.float().square().sum().sqrt()
        assert err <= 0.015 * ref_norm + 1e-4
    for (name, p_fb), (_, p_fast) in zip(
        attn_fb.named_parameters(), attn_fast.named_parameters(), strict=True
    ):
        assert p_fb.grad is not None, name
        assert p_fast.grad is not None, name
        err = (p_fast.grad.float() - p_fb.grad.float()).square().sum().sqrt()
        ref_norm = p_fb.grad.float().square().sum().sqrt()
        assert err <= 0.04 * ref_norm + 1e-4, name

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
    with torch.no_grad(), kernels.fast_hopper_mode():
        xo_sim, so_sim = attn_fast.forward(
            x_sim, s0, ref_scale=ref_scale * lam, frame_axes=fa_sim
        )
    torch.testing.assert_close(
        xo_sim, (xo_ref.detach() * lam) @ rot.T + shift, rtol=3e-2, atol=5e-1
    )
    torch.testing.assert_close(so_sim.float(), so_ref.detach(), rtol=3e-2, atol=3e-2)


def test_meta_fake_ops() -> None:  # noqa: PLR0914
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
    xo_m, cos_m, nu_m = kernels._OP_GEOM_BLOCK_FWD(  # pyright: ignore[reportPrivateUsage]
        x_m, vc_m, w1_m, w2_m, w3_m, g1w_m, g1b_m, g2w_m, ra_m, dg1_m, dg2_m, False  # noqa: FBT003
    )
    assert xo_m.shape == (16, 8, 64)
    assert cos_m.shape == (16, 16)
    assert nu_m.shape == (16, 16)

    fu_m = torch.empty((2, 2, 128, 256), device="meta", requires_grad=True)
    fr_m = torch.empty((2, 256), device="meta", requires_grad=True)
    fds_m = torch.empty((2, 2, 128), device="meta", requires_grad=True)
    fsq_m = torch.empty((2, 4, 128, 96), device="meta", requires_grad=True)
    fsk_m = torch.empty((2, 4, 128, 96), device="meta", requires_grad=True)
    fsv_m = torch.empty((2, 4, 128, 192), device="meta", requires_grad=True)
    fvv_m = torch.empty((2, 4, 128, 128), device="meta", requires_grad=True)
    fb_m = torch.empty((4,), device="meta", requires_grad=True)
    fgt_m = torch.empty((4,), device="meta", requires_grad=True)
    ftau_m = torch.empty((4,), device="meta", requires_grad=True)
    flam_m = torch.empty((4,), device="meta", requires_grad=True)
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
    )
    assert sa_m.shape == (2, 4, 128, 192)
    assert va_m.shape == (2, 4, 128, 128)
    assert fmd_m.shape == (2, 4, 128)
    assert fmd2_m.shape == (2, 4, 128)

    ab_m = torch.empty((4, 16), device="meta", requires_grad=True)
    rg_m = kernels._OP_RATIONAL_FWD(ab_m, False)  # noqa: FBT003  # pyright: ignore[reportPrivateUsage]
    assert rg_m.shape == (4, 8)
    (gab_m,) = torch.autograd.grad(rg_m.sum(), ab_m)
    assert gab_m.shape == ab_m.shape

    scan_m = torch.empty((2, 4, 16), device="meta", requires_grad=True)
    starts_m = torch.empty((2, 16), device="meta", dtype=torch.long)
    scan_out_m = kernels._SCAN(scan_m, starts_m, False)  # noqa: FBT003  # pyright: ignore[reportPrivateUsage]
    assert scan_out_m.shape == scan_m.shape
    (gscan_m,) = torch.autograd.grad(scan_out_m.sum(), scan_m)
    assert gscan_m.shape == scan_m.shape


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
        eod_token_id=None,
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
        geom_block_fusion_mode(enabled=True),
    ):
        loss_fast = m_fast.forward_loss(xb, yb)
        backward_loss(loss_fast)

    counts = get_triton_launch_counts()
    assert counts["geom_block_fwd"] == 2
    assert counts["geom_block_bwd"] == 2
    assert counts["rational_swiglu_fwd"] == 2
    assert counts["rational_swiglu_bwd"] == 2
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
    assert kernels.get_aro_runtime_mode() == "reference"
    with aro_runtime_mode("stage2b"):
        assert kernels.get_aro_runtime_mode() == "stage2b"
    assert kernels.get_aro_runtime_mode() == "reference"

    assert kernels.get_flash_alg_attn() is False
    with flash_alg_attn_mode(enabled=True):
        assert kernels.get_flash_alg_attn() is True
    assert kernels.get_flash_alg_attn() is False

    assert kernels.get_geom_block_fusion() is False
    with geom_block_fusion_mode(enabled=True):
        assert kernels.get_geom_block_fusion() is True
    assert kernels.get_geom_block_fusion() is False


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
        eod_token_id=None,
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
    sc = fused_causal_prefix_rms_scale(u)
    (g_ref,) = torch.autograd.grad((sc * sc)[(0, 1, 0)], u)
    expected = torch.tensor(
        [[[[-1.0]], [[1.0]], [[0.0]]]], device=dev, dtype=torch.float32
    )
    torch.testing.assert_close(g_ref, expected, rtol=0.0, atol=1e-6)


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
    torch.testing.assert_close(xo_s, (xo_0 * 3.5) @ rot.T + shift, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(so_s, so_0, rtol=1e-4, atol=1e-4)

    if not _CUDA_TRITON:
        return
    x_ref = x0.clone().requires_grad_()
    s_ref = s0.clone().requires_grad_()
    with aro_runtime_mode("reference"):
        xo_r, so_r = blk.forward(x_ref, s_ref)
    gx, gs = torch.randn_like(xo_r), torch.randn_like(so_r)
    grads_ref = torch.autograd.grad(
        (xo_r * gx).sum() + (so_r * gs).sum(), (x_ref, s_ref, blk.w1, blk.w2)
    )

    x_f = x0.clone().requires_grad_()
    s_f = s0.clone().requires_grad_()
    with aro_runtime_mode("stage2b"), geom_block_fusion_mode(enabled=True):
        xo_f, so_f = blk.forward(x_f, s_f)
    grads_fast = torch.autograd.grad(
        (xo_f * gx).sum() + (so_f * gs).sum(), (x_f, s_f, blk.w1, blk.w2)
    )
    for g_f, g_r in zip(grads_fast, grads_ref, strict=True):
        torch.testing.assert_close(g_f, g_r, rtol=2e-4, atol=2e-4)


def test_flash_alg_attn_strict_causality_tiny_scale_and_shape_checks() -> None:
    """Verify staged Hopper flash strict causality, tiny-scale finite grads, and shape validation."""
    dev = _triton_device()
    # Shape validation in try_fused_flash_alg_attention must reject mismatched head counts cleanly.
    with kernels.fast_hopper_mode():
        bad = try_fused_flash_alg_attention(
            (
                torch.zeros((1, 2, 64, 256), device=dev),
                torch.zeros((2, 256), device=dev),
                torch.ones((1, 2, 64), device=dev),
                torch.zeros((1, 3, 64, 128), device=dev),
            ),
            (
                torch.zeros((1, 3, 64, 96), device=dev),
                torch.zeros((1, 3, 64, 96), device=dev),
                torch.zeros((1, 3, 64, 192), device=dev),
            ),
            (
                torch.ones((3,), device=dev),
                torch.zeros((3,), device=dev),
                torch.ones((3,), device=dev),
                torch.ones((3,), device=dev),
            ),
            log2_power=2,
        )
        assert bad is None

    if not _CUDA_TRITON:
        return

    def _run_flash(  # noqa: PLR0914
        future_val: float, d_scale_val: float
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_c = torch.zeros(
            (1, 1, 64, 256), device=dev, dtype=torch.float32, requires_grad=True
        )
        r_pos = torch.zeros((1, 256), device=dev, dtype=torch.float32)
        d_scale_m = torch.full(
            (1, 1, 64), d_scale_val, device=dev, dtype=torch.float32, requires_grad=True
        )
        sq_base = torch.zeros((1, 2, 64, 96), device=dev, dtype=torch.float32)
        sq_base[:, :, 1:32, 0] = 1.0
        sq_base[:, :, 32:, 0] = future_val
        sq = sq_base.clone().requires_grad_()
        sk_base = torch.zeros((1, 2, 64, 96), device=dev, dtype=torch.float32)
        sk_base[:, :, 1:32, 0] = 2.0
        sk_base[:, :, 32:, 0] = future_val
        sk = sk_base.clone().requires_grad_()
        sv = torch.full(
            (1, 2, 64, 192), 0.25, device=dev, dtype=torch.float32, requires_grad=True
        )
        v_vec = torch.zeros(
            (1, 2, 64, 128), device=dev, dtype=torch.float32, requires_grad=True
        )
        beta = torch.tensor([1.5, 2.0], device=dev, dtype=torch.float32, requires_grad=True)
        gamma_t = torch.tensor([0.0, 0.02], device=dev, dtype=torch.float32, requires_grad=True)
        tau = torch.tensor([4.0, 8.0], device=dev, dtype=torch.float32, requires_grad=True)
        lam_s = torch.tensor([1.0, 1.0], device=dev, dtype=torch.float32, requires_grad=True)
        with kernels.fast_hopper_mode():
            res = try_fused_flash_alg_attention(
                (u_c, r_pos, d_scale_m, v_vec),
                (sq, sk, sv),
                (beta, gamma_t, tau, lam_s),
                log2_power=4,
            )
        assert res is not None
        s_agg, v_agg, md, md2 = res
        loss = (
            s_agg[:, :, :32].sum()
            + v_agg[:, :, :32].sum()
            + md[:, :, :32].sum()
            + md2[:, :, :32].sum()
        )
        g_ds, g_sq, g_sk, g_sv = torch.autograd.grad(loss, (d_scale_m, sq, sk, sv))
        assert g_sq.dtype == g_sk.dtype == g_sv.dtype == torch.float32
        return md2.detach(), g_ds, g_sq, g_sk + g_sv[:, :, :, :96]

    # Strict causality: changing tokens 32..63 must NOT affect positions 0..31 outputs or grads.
    md2_a, gds_a, gsq_a, gsk_a = _run_flash(0.0, 1.0)
    md2_b, gds_b, gsq_b, gsk_b = _run_flash(1000.0, 1.0)
    torch.testing.assert_close(md2_a[:, :, :32], md2_b[:, :, :32], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gds_a[:, :, :32], gds_b[:, :, :32], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gsq_a[:, :, :32], gsq_b[:, :, :32], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gsk_a[:, :, :32], gsk_b[:, :, :32], rtol=0.0, atol=0.0)

    # Tiny-scale backward (1e-14): gradients must stay strictly finite (zero NaN/Inf).
    _, gds_tiny, gsq_tiny, gsk_tiny = _run_flash(0.5, 1e-14)
    assert torch.isfinite(gds_tiny).all()
    assert torch.isfinite(gsq_tiny).all()
    assert torch.isfinite(gsk_tiny).all()


def test_fake_custom_op_strides_are_contiguous_for_permuted_inputs() -> None:
    """Codex Blocker 5E regression: fake tensor outputs must be contiguous even for permuted inputs."""
    sv_perm = (
        torch.empty((2, 128, 4, 192), device="meta")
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
        torch.empty((2, 128, 4, 96), device="meta").permute(0, 2, 1, 3).requires_grad_()
    )
    sk_perm = (
        torch.empty((2, 128, 4, 96), device="meta").permute(0, 2, 1, 3).requires_grad_()
    )
    r_m = torch.empty((2, 256), device="meta", requires_grad=True)
    ds_m = torch.empty((2, 2, 128), device="meta", requires_grad=True)
    b_m = torch.empty((4,), device="meta", requires_grad=True)
    gt_m = torch.empty((4,), device="meta", requires_grad=True)
    tau_m = torch.empty((4,), device="meta", requires_grad=True)
    lam_m = torch.empty((4,), device="meta", requires_grad=True)
    assert not sv_perm.is_contiguous()
    apply_fn = cast(
        "Callable[..., tuple[Tensor, Tensor, Tensor, Tensor]]",
        kernels._FlashAlgAttnFn.apply,  # pyright: ignore[reportPrivateUsage]
    )
    outs = apply_fn(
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
        None,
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


@pytest.mark.parametrize("length", [1, 128, 512, 1024, 2048])
def test_fast_hopper_parallel_prefix_and_restore(length: int) -> None:
    seed_all(length)
    u = (torch.randn(1, 2, length, 2, 8) + 1000).requires_grad_()
    ref = fused_causal_prefix_rms_scale(u)
    grad = torch.randn_like(ref)
    (expected,) = torch.autograd.grad(ref, u, grad)
    precision = torch.get_float32_matmul_precision()
    fusion = os.environ.get("TRITON_DEFAULT_FP_FUSION")
    with kernels.fast_hopper_mode():
        assert torch.get_float32_matmul_precision() == precision
        assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "1"
        actual = fused_causal_prefix_rms_scale(u)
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
    opt = HybridMuonAdamW([{"params": params}], [], batched_muon=True)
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
    cfg = AROLayerConfig(num_channels=8, n_heads=4, scalar_dim=64)
    block = GeometricEquivariantBlock(cfg).to(_triton_device())
    x = torch.randn(2, 7, 8, 64, device=_triton_device())
    s = torch.randn(2, 7, 64, device=x.device) * 1e-3
    branch = block.scalar_branch
    with kernels.fast_hopper_mode():
        points, residual = block.forward(x, s)
        assert residual.dtype == torch.bfloat16
        assert points.dtype == torch.float32
        norm = branch.s_norm.forward(residual)
        assert norm.dtype == torch.float32
        torch.testing.assert_close(
            norm, branch.s_norm.forward(residual.float()), atol=0, rtol=0
        )
        backward_loss(norm.square().mean())
        for weight in (branch.s_w3.weight, branch.s_norm.weight, branch.res_alpha_s):
            assert weight.grad is not None
            assert weight.grad.dtype == torch.float32
            assert torch.isfinite(weight.grad).all()
    for dtype in (torch.float32, torch.float64):
        _, strict = block.to(dtype).forward(x.to(dtype), s.to(dtype))
        assert strict.dtype == dtype


def test_fast_hopper_training_and_strict_reload() -> None:
    seed_all(191)
    dev = _triton_device()
    if _CUDA_TRITON:
        cfg = AROLMConfig(
            vocab_size=96,
            max_seq_len=64,
            num_channels=8,
            spatial_dim=64,
            n_layers=2,
            n_heads=4,
            scalar_dim=768,
            scalar_mult=2,
            scalar_metric_head_dims=(96, 96),
            eod_token_id=None,
        )
        seq_len = 64
    else:
        cfg = AROLMConfig(
            vocab_size=64,
            max_seq_len=32,
            num_channels=8,
            spatial_dim=16,
            n_layers=2,
            n_heads=4,
            scalar_dim=64,
            scalar_mult=2,
            eod_token_id=None,
        )
        seq_len = 17
    model = AROLanguageModel(cfg).to(dev)
    x = torch.randint(cfg.vocab_size, (2, seq_len), device=dev)
    y = torch.randint_like(x, cfg.vocab_size)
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
            assert counts["geom_block_fwd"] == 2
            assert counts["geom_block_bwd"] == 2
            assert counts["rational_swiglu_fwd"] == 2
            assert counts["rational_swiglu_bwd"] == 2
        torch.testing.assert_close(loss, ref, atol=0.02, rtol=0.005)
        for p in model.parameters():
            assert p.dtype == torch.float32
            if p.grad is not None:
                assert p.grad.dtype == torch.float32
                assert torch.isfinite(p.grad).all()
    torch.testing.assert_close(model.forward_loss(x, y), ref, atol=0, rtol=0)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
def test_fast_hopper_flash_mixed_forward_backward() -> None:  # noqa: PLR0914
    seed_all(16)
    dev = _triton_device()
    length = 64
    u = (torch.randn(1, 1, length, 256, device=dev) * 0.04).bfloat16()
    r = torch.randn(1, 256, device=dev) * 0.025
    scale = torch.rand(1, 1, length, device=dev) + 0.5
    q = (torch.randn(1, 2, length, 96, device=dev) * 0.04).bfloat16()
    k = (torch.randn(1, 2, length, 96, device=dev) * 0.04).bfloat16()
    sv = (torch.randn(1, 2, length, 192, device=dev) * 0.04).bfloat16()
    vec = (torch.randn(1, 2, length, 128, device=dev) * 0.04).bfloat16()
    beta = torch.tensor([1.0, 1.5], device=dev)
    gamma = torch.tensor([0.0, 0.03], device=dev)
    tau = torch.tensor([4.0, 6.0], device=dev)
    lam = torch.tensor([0.5, 0.75], device=dev)

    fields = [t.float().clone().requires_grad_() for t in (u, q, k, sv, vec)]
    with kernels.fast_hopper_mode():
        res = try_fused_flash_alg_attention(
            (fields[0], r, scale, fields[4]),
            (fields[1], fields[2], fields[3]),
            (beta, gamma, tau, lam),
            log2_power=4,
        )
    assert res is not None
    out = res
    assert all(t.dtype == torch.float32 for t in out)
    zero = torch.zeros((), device=dev)
    loss = sum((t[:, :, :30].sum() for t in out), zero)
    grads = torch.autograd.grad(loss, fields)
    assert all(g.dtype == torch.float32 for g in grads)
    assert all(torch.count_nonzero(t[:, :, 30:]).item() == 0 for t in grads)

    ref_fields = [t.float().clone().requires_grad_() for t in (u, q, k, sv, vec)]
    ref_out = _staged_flash_ref(
        (
            ref_fields[0],
            r,
            scale,
            ref_fields[1],
            ref_fields[2],
            ref_fields[3],
            ref_fields[4],
            beta,
            gamma,
            tau,
            lam,
        ),
        log2_power=4,
    )
    ref_loss = sum((t[:, :, :30].sum() for t in ref_out), zero)
    ref_grads = torch.autograd.grad(ref_loss, ref_fields)
    for a, b in zip((*out, *grads), (*ref_out, *ref_grads), strict=True):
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
    torch.testing.assert_close(
        ga, g16 @ br.float().transpose(-1, -2), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        gb, ar.float().transpose(-1, -2) @ g16, rtol=1e-5, atol=1e-5
    )


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("ds", [96, 128])
def test_hopper_staged_matches_reference(  # noqa: PLR0914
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
        out = _triton_ops.launch_flash_alg_attn_fwd(args, log2_power=4)
        back = _triton_ops.launch_flash_alg_attn_bwd(
            (*args, *out),
            (grads[0], grads[1], grads[2], grads[3]),
            log2_power=4,
        )
        assert all(g.dtype == torch.float32 for g in back)
        for idx in (0, 2, 3, 4, 5, 6):
            assert torch.count_nonzero(back[idx][:, :, 101:]).item() == 0
        return *out, *back

    chunked = run()
    monkeypatch.setattr(_triton_ops, "_HOPPER_PAIRS", batch * heads * length * length)
    unchunked = run()
    for a, e in zip(chunked, unchunked, strict=True):
        torch.testing.assert_close(a.float(), e.float(), atol=0.0, rtol=0.0)

    ref_args = (
        u.float().clone().requires_grad_(),
        r.clone().requires_grad_(),
        scale.clone().requires_grad_(),
        q.float().clone().requires_grad_(),
        k.float().clone().requires_grad_(),
        sv.float().clone().requires_grad_(),
        vec.float().clone().requires_grad_(),
        beta.clone().requires_grad_(),
        gamma.clone().requires_grad_(),
        (beta * 4).clone().requires_grad_(),
        (beta * 0.5).clone().requires_grad_(),
    )
    ref_out = _staged_flash_ref(ref_args, log2_power=4)
    ref_loss = sum(
        ((o * g).sum() for o, g in zip(ref_out, grads, strict=True)),
        torch.zeros((), device=dev),
    )
    ref_back = torch.autograd.grad(ref_loss, ref_args)
    for a, e in zip((*chunked[:4], *chunked[5:]), (*ref_out, *ref_back), strict=True):
        err = (a.float() - e.float()).square().sum().sqrt()
        ref_norm = e.float().square().sum().sqrt()
        assert err <= 0.015 * ref_norm + 1e-4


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
    expected = kernels._panel_reference(inputs, torch.ones_like(loss), 7)  # pyright: ignore[reportPrivateUsage]
    for a, b in zip((loss, *grad), expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    gp = torch.empty_like(x)
    ge = torch.ones_like(e)
    _triton_ops.launch_readout_mm(grad[0], e, gp)
    _triton_ops.launch_readout_mm(grad[0], x, ge, trans_a=True, accumulate=True)
    torch.testing.assert_close(gp, grad[0] @ e)
    torch.testing.assert_close(ge, 1 + grad[0].t() @ x)


def test_panel_vocab_nll_parity_and_no_grad() -> None:  # noqa: PLR0914
    """Verify `panel_vocab_nll` matches direct `alg_gap_nll` in grad and no-grad modes."""
    seed_all(302)
    dev = _triton_device()
    points = torch.randn(2, 5, 16, device=dev, requires_grad=True)
    vocab = torch.randn(64, 16, device=dev, requires_grad=True)
    norms = (vocab * vocab).sum(dim=-1)
    den = torch.tensor(3.5, device=dev, requires_grad=True)
    gamma = torch.tensor(4.0, device=dev, requires_grad=True)
    targets = torch.randint(0, 64, (2, 5), device=dev)

    dot = points @ vocab.t()
    d2_hat = vocab_d2_hat(
        (points * points).sum(dim=-1, keepdim=True),
        norms.view(1, 1, -1),
        dot,
        den,
    )
    ref_loss = alg_gap_nll(d2_hat, targets, gamma, log2_power=7)
    ref_grads = torch.autograd.grad(ref_loss, (points, vocab, den, gamma))

    p_in = points.detach().clone().requires_grad_()
    v_in = vocab.detach().clone().requires_grad_()
    n_in = (v_in * v_in).sum(dim=-1)
    d_in = den.detach().clone().requires_grad_()
    g_in = gamma.detach().clone().requires_grad_()
    with aro_runtime_mode("stage2b"):
        panel_loss = panel_vocab_nll(
            p_in, v_in, n_in, d_in, targets=targets, gamma=g_in, log2_power=7
        )
        panel_grads = torch.autograd.grad(panel_loss, (p_in, v_in, d_in, g_in))
        with torch.no_grad():
            eval_loss = panel_vocab_nll(
                p_in, v_in, n_in, d_in, targets=targets, gamma=g_in, log2_power=7
            )

    torch.testing.assert_close(panel_loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(eval_loss, panel_loss.detach(), rtol=1e-6, atol=1e-6)
    for got, exp in zip(panel_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, exp, rtol=1e-4, atol=1e-4)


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
        starts=starts,
    )
    grad = [torch.ones_like(t) for t in out[:4]]
    for g in grad:
        g[:, :, :cut] = 0
    back = _triton_ops.launch_flash_alg_attn_bwd(
        (*args, *out),
        (grad[0], grad[1], grad[2], grad[3]),
        log2_power=4,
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
        starts=starts,
    )
    for a, b in zip(out, changed, strict=True):
        torch.testing.assert_close(a[:, :, cut:], b[:, :, cut:], atol=0, rtol=0)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("shape", [(8, 16, 64), (6, 12, 128), (4, 8, 128)])
def test_fast_hopper_geom_block_generalized_shapes(  # noqa: PLR0914, PLR0915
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
                backward_loss((xo * gx).sum() + (so * gs).sum())
        else:
            with kernels.fast_hopper_mode(), geom_block_fusion_mode(
                enabled=(mode == "fast")
            ):
                xo, so = blk.forward(x, s)
                backward_loss((xo * gx).sum() + (so * gs).sum())
        assert x.grad is not None
        assert s.grad is not None
        return xo, so, x.grad, s.grad, get_triton_launch_counts()

    xo_ref, so_ref, _, _, _ = _run(blk_ref, mode="ref")
    xo_fb, so_fb, xg_fb, sg_fb, fb_counts = _run(blk_fb, mode="fb")
    xo_fast, so_fast, xg_fast, sg_fast, counts = _run(blk_fast, mode="fast")

    assert (fb_counts["geom_block_fwd"], fb_counts["geom_block_bwd"]) == (0, 0)
    assert (counts["geom_block_fwd"], counts["geom_block_bwd"]) == (1, 1)
    assert all(
        bool(torch.isfinite(t).all()) for t in (xo_fast, so_fast, xg_fast, sg_fast)
    )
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
    for (name, p_fb), (_, p_fast), (_, p_ref) in zip(
        blk_fb.named_parameters(),
        blk_fast.named_parameters(),
        blk_ref.named_parameters(),
        strict=True,
    ):
        assert p_fb.grad is not None, name
        assert p_fast.grad is not None, name
        assert p_ref.grad is not None, name
        assert torch.isfinite(p_fast.grad).all(), name
        # `blk_fb` uses exact FP32 `_triton_geom` channel projections while `blk_fast` uses
        # BF16 tensor cores; verify tight relative-L2 and cosine parity against both `blk_fb`
        # and the strict FP32 oracle `blk_ref`.
        for label, target in (("fb", p_fb.grad), ("ref", p_ref.grad)):
            t_norm = max(float(target.square().sum().sqrt().item()), 1e-12)
            f_norm = max(float(p_fast.grad.square().sum().sqrt().item()), 1e-12)
            rel = float((p_fast.grad - target).square().sum().sqrt().item()) / t_norm
            cos = float((p_fast.grad * target).sum().item()) / (f_norm * t_norm)
            assert rel <= 0.02, f"{name} vs {label} rel_l2={rel:.5f}"
            assert cos >= 0.9995, f"{name} vs {label} cos={cos:.6f}"


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA+Triton")
@pytest.mark.parametrize("shape", [(8, 16, 64), (6, 12, 128), (4, 8, 128)])
def test_fast_hopper_geom_block_tails_and_collinearity(  # noqa: PLR0914
    shape: tuple[int, int, int],
) -> None:
    """Cover collinearity (w2=+/-w1), zero u/k, backward tails (1,3,5,17), and noncontiguous inputs."""
    num_ch, hid_ch, dim = shape
    seed_all(909 + num_ch * 13 + dim)
    dev = _triton_device()
    for n_tok in (1, 3, 5, 17):
        cfg = AROLayerConfig(
            num_channels=num_ch,
            n_heads=2,
            head_channels=max(1, num_ch // 2),
            hidden_channels=hid_ch,
            scalar_dim=32,
            scalar_mult=2,
        )
        blk_fb = GeometricEquivariantBlock(cfg).to(dev)
        blk_fast = GeometricEquivariantBlock(cfg).to(dev)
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
        s0 = torch.randn(1, n_tok, 32, device=dev) * 0.5
        gx = torch.randn_like(x0).transpose(0, 1).contiguous().transpose(0, 1)
        gs = torch.randn_like(s0)
        x_fb = x0.clone().requires_grad_()
        s_fb = s0.clone().requires_grad_()
        with kernels.fast_hopper_mode(), geom_block_fusion_mode(enabled=False):
            xo_fb, so_fb = blk_fb.forward(x_fb, s_fb)
            backward_loss((xo_fb * gx).sum() + (so_fb.float() * gs).sum())
        reset_triton_launch_counts()
        x_fast = x0.clone().requires_grad_()
        s_fast = s0.clone().requires_grad_()
        with kernels.fast_hopper_mode(), geom_block_fusion_mode(enabled=True):
            xo_fast, so_fast = blk_fast.forward(x_fast, s_fast)
            backward_loss((xo_fast * gx).sum() + (so_fast.float() * gs).sum())
        counts = get_triton_launch_counts()
        assert (counts["geom_block_fwd"], counts["geom_block_bwd"]) == (1, 1)
        assert x_fast.grad is not None
        assert x_fb.grad is not None
        assert s_fast.grad is not None
        assert s_fb.grad is not None
        assert torch.isfinite(xo_fast).all()
        assert torch.isfinite(so_fast).all()
        assert torch.isfinite(x_fast.grad).all()
        assert torch.isfinite(s_fast.grad).all()
        torch.testing.assert_close(xo_fast, xo_fb, rtol=2e-2, atol=1e-2)
        torch.testing.assert_close(so_fast.float(), so_fb.float(), rtol=2e-2, atol=1e-2)
        torch.testing.assert_close(x_fast.grad, x_fb.grad, rtol=3e-2, atol=2e-2)
        torch.testing.assert_close(s_fast.grad, s_fb.grad, rtol=3e-2, atol=2e-2)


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
    with (
        torch.no_grad(),
        kernels.fast_hopper_mode(),
        geom_block_fusion_mode(enabled=True),
    ):
        xo_base, so_base = blk.forward(x_base, s_base)
        xo_sim, so_sim = blk.forward(x_sim, s_base)
    torch.testing.assert_close(
        xo_sim, (xo_base * lam) @ rot.T + shift, rtol=3e-2, atol=5e-1
    )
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
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, vocab), yb.reshape(-1)
        )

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


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA + Triton")
@pytest.mark.parametrize(("seq_len", "cut"), [(128, 63), (128, 64), (192, 65), (256, 64)])
def test_staged_packed_short_lengths_eod_isolation(seq_len: int, cut: int) -> None:  # noqa: PLR0914
    """Verify staged packed attention isolates documents at L<=256 across tile boundaries."""
    dev = torch.device("cuda")
    seed_all(7)
    bsz, n_heads, n_mh = 2, 4, 2
    pos = torch.arange(seq_len, device=dev)
    starts = torch.where(pos < cut, 0, cut).unsqueeze(0).expand(bsz, seq_len).contiguous()

    def _make_inputs() -> tuple[Tensor, ...]:
        u = (torch.randn(bsz, n_mh, seq_len, 256, device=dev) * 0.1).requires_grad_()
        r = (torch.randn(n_mh, 256, device=dev) * 0.05).requires_grad_()
        ds = torch.full((bsz, n_mh, seq_len), 1.0, device=dev, requires_grad=True)
        sq = (torch.randn(bsz, n_heads, seq_len, 96, device=dev) * 0.1).requires_grad_()
        sk = (torch.randn(bsz, n_heads, seq_len, 96, device=dev) * 0.1).requires_grad_()
        sv = (torch.randn(bsz, n_heads, seq_len, 192, device=dev) * 0.1).requires_grad_()
        vv = (torch.randn(bsz, n_heads, seq_len, 128, device=dev) * 0.1).requires_grad_()
        p4 = tuple(torch.full((n_heads,), v, device=dev, requires_grad=True) for v in (2.0, 0.2, 4.0, 0.5))
        return (u, r, ds, sq, sk, sv, vv, *p4)

    # Pre-fill allocator memory with NaNs before running to catch uninitialized pair reads.
    poison = torch.full((16, 1024, 1024), float("nan"), device=dev)
    del poison
    u, r, ds, sq, sk, sv, vv, beta, gamma, tau, lam = _make_inputs()
    with kernels.fast_hopper_mode():
        res = try_fused_flash_alg_attention(
            (u, r, ds, vv), (sq, sk, sv), (beta, gamma, tau, lam), log2_power=4, starts=starts
        )
    assert res is not None
    s_agg, v_agg, md, md2 = res
    for t in (s_agg, v_agg, md, md2):
        assert torch.isfinite(t).all()
    loss = s_agg[:, :, cut:].sum() + v_agg[:, :, cut:].sum() + md[:, :, cut:].sum() + md2[:, :, cut:].sum()
    grads = torch.autograd.grad(loss, (u, sq, sk, sv, vv))
    for g in grads:
        assert torch.isfinite(g).all()
        assert torch.equal(g[:, :, :cut], torch.zeros_like(g[:, :, :cut]))

    # Perturb prefix and confirm suffix outputs are bitwise unchanged.
    u2 = u.detach().clone()
    sv2 = sv.detach().clone()
    u2[:, :, :cut] += 5.0
    sv2[:, :, :cut] -= 7.0
    with torch.no_grad(), kernels.fast_hopper_mode():
        res2 = try_fused_flash_alg_attention(
            (u2, r.detach(), ds.detach(), vv.detach()),
            (sq.detach(), sk.detach(), sv2),
            (beta.detach(), gamma.detach(), tau.detach(), lam.detach()),
            log2_power=4,
            starts=starts,
        )
    assert res2 is not None
    for a, b in zip(res, res2, strict=True):
        assert torch.equal(a[:, :, cut:], b[:, :, cut:])


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA + Triton")
def test_staged_bipolar_self_pair_cancellation_fp32_gsem() -> None:  # noqa: PLR0914
    """Verify FP32 `gsem` preserves exact self-pair cancellation in the bipolar role gradient."""
    dev = torch.device("cuda")
    bsz, n_heads, n_mh, seq_len = 1, 2, 1, 64
    u = torch.ones(bsz, n_mh, seq_len, 256, device=dev, dtype=torch.bfloat16)
    r = torch.full((n_mh, 256), 1e-4, device=dev, dtype=torch.float32)
    ds = torch.ones(bsz, n_mh, seq_len, device=dev, dtype=torch.float32)
    sq = torch.zeros(bsz, n_heads, seq_len, 96, device=dev, dtype=torch.bfloat16)
    sk = torch.zeros_like(sq)
    sv = torch.zeros(bsz, n_heads, seq_len, 192, device=dev, dtype=torch.bfloat16)
    vv = torch.zeros(bsz, n_heads, seq_len, 128, device=dev, dtype=torch.bfloat16)
    beta = torch.full((n_heads,), 2.0, device=dev)
    gamma = torch.full((n_heads,), 1e3, device=dev)
    tau = torch.full((n_heads,), 1.0, device=dev)
    lam = torch.full((n_heads,), 0.5, device=dev)
    fwd_in = (u, r, ds, sq, sk, sv, vv, beta, gamma, tau, lam)
    out_s = _triton_ops.launch_flash_alg_attn_fwd_cached(fwd_in, log2_power=4)
    out_t = _triton_attn.launch_tiled_flash_alg_attn_fwd(fwd_in, log2_power=4)
    gm2 = torch.zeros_like(out_s[3])
    gm2[(0, 0, 0)] = 1.0
    grads_in = (torch.zeros_like(out_s[0]), torch.zeros_like(out_s[1]), torch.zeros_like(out_s[2]), gm2)
    bwd_s = _triton_ops.launch_flash_alg_attn_bwd((*fwd_in, *out_s), grads_in, log2_power=4)
    bwd_t = _triton_attn.launch_tiled_flash_alg_attn_bwd((*fwd_in, *out_t), grads_in, log2_power=4)
    torch.testing.assert_close(bwd_s[1], bwd_t[1], rtol=1e-4, atol=1e-6)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA + Triton")
def test_noncontiguous_starts_staged_and_tiled_isolation() -> None:  # noqa: PLR0914
    """Strided and zero-stride expanded `starts` must match contiguous `starts` bitwise."""
    dev = torch.device("cuda")
    bsz, n_heads, n_mh, seq_len = 2, 2, 1, 64
    pos = torch.arange(seq_len, device=dev)
    base_starts = torch.where(pos < 32, 0, 32)
    buf = torch.zeros((bsz, seq_len * 2), device=dev, dtype=torch.int64)
    buf[:, ::2] = base_starts.unsqueeze(0)
    starts_sliced = buf[:, ::2]
    starts_expanded = base_starts.unsqueeze(0).expand(bsz, seq_len)
    starts_contig = starts_expanded.contiguous()
    assert not starts_sliced.is_contiguous()
    assert not starts_expanded.is_contiguous()

    u = torch.zeros(bsz, n_mh, seq_len, 256, device=dev, dtype=torch.bfloat16)
    r = torch.zeros(n_mh, 256, device=dev)
    ds = torch.ones(bsz, n_mh, seq_len, device=dev)
    sq = torch.zeros(bsz, n_heads, seq_len, 96, device=dev, dtype=torch.bfloat16)
    sk = torch.zeros_like(sq)
    sv = torch.ones(bsz, n_heads, seq_len, 192, device=dev, dtype=torch.bfloat16)
    vv = torch.zeros(bsz, n_heads, seq_len, 128, device=dev, dtype=torch.bfloat16)
    h1 = torch.ones(n_heads, device=dev)
    fwd_in = (u, r, ds, sq, sk, sv, vv, h1, h1 * 0, h1, h1)

    ref_s = _triton_ops.launch_flash_alg_attn_fwd_cached(fwd_in, log2_power=4, starts=starts_contig)
    ref_t = _triton_attn.launch_tiled_flash_alg_attn_fwd(fwd_in, log2_power=4, starts=starts_contig)
    for st_view in (starts_sliced, starts_expanded):
        got_s = _triton_ops.launch_flash_alg_attn_fwd_cached(fwd_in, log2_power=4, starts=st_view)
        got_t = _triton_attn.launch_tiled_flash_alg_attn_fwd(fwd_in, log2_power=4, starts=st_view)
        assert float(got_s[4][(0, 0, 32)].item()) == pytest.approx(1.0, abs=0.0)
        assert float(got_t[4][(0, 0, 32)].item()) == pytest.approx(1.0, abs=0.0)
        for a, b in zip(ref_s, got_s, strict=True):
            assert torch.equal(a, b)
        for a, b in zip(ref_t, got_t, strict=True):
            assert torch.equal(a, b)


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA + Triton")
@pytest.mark.parametrize(("d_s", "d_sv"), [(96, 192), (128, 256)])
def test_tiled_long_context_4096_launch_and_masked_overflow(d_s: int, d_sv: int) -> None:  # noqa: PLR0914
    """Verify L=4096 tiled attention launches within SM90 shmem for both 150M and 350M widths."""
    dev = torch.device("cuda")
    bsz, n_heads, n_mh, seq_len = 1, 4, 2, 4096
    u = torch.randn(bsz, n_mh, seq_len, 256, device=dev, dtype=torch.bfloat16) * 0.05
    r = torch.randn(n_mh, 256, device=dev) * 0.05
    ds = torch.ones(bsz, n_mh, seq_len, device=dev)
    sq = torch.randn(bsz, n_heads, seq_len, d_s, device=dev, dtype=torch.bfloat16) * 0.05
    sk = torch.randn(bsz, n_heads, seq_len, d_s, device=dev, dtype=torch.bfloat16) * 0.05
    sv = torch.randn(bsz, n_heads, seq_len, d_sv, device=dev, dtype=torch.bfloat16) * 0.05
    vv = torch.randn(bsz, n_heads, seq_len, 128, device=dev, dtype=torch.bfloat16) * 0.05
    h1 = torch.ones(n_heads, device=dev)
    fwd_in = (u, r, ds, sq, sk, sv, vv, h1 * 2.0, h1 * 0.1, h1 * 4.0, h1 * 0.5)
    out = _triton_attn.launch_tiled_flash_alg_attn_fwd(fwd_in, log2_power=4)
    for t in out:
        assert torch.isfinite(t).all()
    if d_s == 96:
        seq_s = 64
        pos = torch.arange(seq_s, device=dev)
        starts = torch.where(pos < 32, 0, 32).unsqueeze(0)
        u_o = torch.zeros(1, 1, seq_s, 256, device=dev, dtype=torch.bfloat16)
        u_o[:, :, :32] = 1e10
        r_o = torch.zeros(1, 256, device=dev)
        ds_o = torch.full((1, 1, seq_s), 1.0, device=dev)
        ds_o[:, :, 32:] = 1e-10
        sq_o = torch.zeros(1, 2, seq_s, 96, device=dev, dtype=torch.bfloat16)
        sk_o = torch.zeros_like(sq_o)
        sv_o = torch.ones(1, 2, seq_s, 192, device=dev, dtype=torch.bfloat16)
        vv_o = torch.zeros(1, 2, seq_s, 128, device=dev, dtype=torch.bfloat16)
        h2 = torch.ones(2, device=dev)
        fin = (u_o, r_o, ds_o, sq_o, sk_o, sv_o, vv_o, h2 * 2.0, h2 * 0.1, h2 * 4.0, h2 * 0.5)
        fout = _triton_attn.launch_tiled_flash_alg_attn_fwd(fin, log2_power=4, starts=starts)
        gs = torch.zeros_like(fout[0])
        gs[:, :, 32:] = 1.0
        bout = _triton_attn.launch_tiled_flash_alg_attn_bwd(
            (*fin, *fout),
            (gs, torch.zeros_like(fout[1]), torch.zeros_like(fout[2]), torch.zeros_like(fout[3])),
            log2_power=4,
            starts=starts,
        )
        assert torch.isfinite(bout[2][:, :, 32:]).all()


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA + Triton")
def test_triton_geom_launchers_and_opcheck_noncontiguous() -> None:  # noqa: PLR0914
    """Verify Triton geometry kernels against references and `opcheck` on non-contiguous inputs."""
    dev = torch.device("cuda")
    seed_all(11)
    bsz, seq_len, c_in, dim = 2, 65, 6, 128
    x_nc = torch.randn(bsz, seq_len, dim, c_in, device=dev).transpose(-1, -2)
    assert not x_nc.is_contiguous()
    w_nc = torch.randn(c_in, 8, device=dev).t()
    assert not w_nc.is_contiguous()

    y_tri = _triton_geom.launch_channel_proj_fwd(w_nc, x_nc)
    y_ref = _triton_geom.ref_channel_proj_fwd(w_nc, x_nc)
    torch.testing.assert_close(y_tri, y_ref, rtol=1e-4, atol=1e-4)
    gy = torch.randn_like(y_tri)
    gw_t, gx_t = _triton_geom.launch_channel_proj_bwd(w_nc, x_nc, gy)
    gw_r, gx_r = _triton_geom.ref_channel_proj_bwd(w_nc, x_nc, gy)
    torch.testing.assert_close(gw_t, gw_r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gx_t, gx_r, rtol=1e-4, atol=1e-4)

    pos = torch.arange(seq_len, device=dev)
    starts = torch.where(pos < 31, 0, 31).unsqueeze(0).expand(bsz, seq_len).contiguous()
    u_t, v_t = _triton_geom.launch_anchor_project_uv_fwd(x_nc, starts, w_nc, 2, 2, 4, 1)
    u_r, v_r = _triton_geom.ref_anchor_project_uv_fwd(x_nc, starts, w_nc, 2, 2, 4, 1)
    torch.testing.assert_close(u_t, u_r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(v_t, v_r, rtol=1e-4, atol=1e-4)
    gu, gv = torch.randn_like(u_t), torch.randn_like(v_t)
    gx_ut, gw_ut = _triton_geom.launch_anchor_project_uv_bwd(x_nc, starts, w_nc, gu, gv)
    gx_ur, gw_ur = _triton_geom.ref_anchor_project_uv_bwd(x_nc, starts, w_nc, gu, gv)
    torch.testing.assert_close(gx_ut, gx_ur, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gw_ut, gw_ur, rtol=1e-4, atol=1e-4)

    v_agg_nc = torch.randn(bsz, seq_len, 4, dim, device=dev).transpose(1, 2)
    w_out = torch.randn(c_in, 4, device=dev)
    alpha = torch.tensor(0.5, device=dev)
    xo_t = _triton_geom.launch_combine_spatial_out_fwd(x_nc, v_agg_nc, w_out, alpha)
    xo_r = _triton_geom.ref_combine_spatial_out_fwd(x_nc, v_agg_nc, w_out, alpha)
    torch.testing.assert_close(xo_t, xo_r, rtol=1e-4, atol=1e-4)

    opcheck_fn = cast("Callable[..., object]", torch.library.opcheck)
    check_utils = ("test_schema", "test_autograd_registration", "test_faketensor")
    _ = opcheck_fn(
        torch.ops.aro.channel_proj_fwd,
        (w_nc.clone().requires_grad_(), x_nc.clone().requires_grad_()),
        test_utils=check_utils,
    )
    _ = opcheck_fn(
        torch.ops.aro.anchor_project_uv_fwd,
        (x_nc.clone().requires_grad_(), starts, w_nc.clone().requires_grad_(), 2, 2, 4, 1),
        test_utils=check_utils,
    )
    _ = opcheck_fn(
        torch.ops.aro.combine_spatial_out_fwd,
        (
            x_nc.clone().requires_grad_(),
            v_agg_nc.clone().requires_grad_(),
            w_out.clone().requires_grad_(),
            alpha.clone().requires_grad_(),
        ),
        test_utils=check_utils,
    )


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA + Triton")
def test_fp8_cuda_quantize_nonfinite_and_rational_ffn() -> None:
    """Verify CUDA rowwise FP8 propagates NaN/Inf, handles >8192 width, and passes FFN parity."""
    dev = torch.device("cuda")
    if torch.cuda.get_device_capability(dev)[0] < 9:
        pytest.skip("Rowwise FP8 requires Hopper SM90+")
    for width in (128, 9216):
        x = torch.randn(4, width, device=dev)
        x[0] = 0.0
        x[(1, 3)] = float("nan")
        x[(2, 5)] = float("inf")
        _, s = _hopper_fp8._fp8_rowwise_quantize(x)  # pyright: ignore[reportPrivateUsage]
        assert torch.isfinite(s[0]).all()
        assert float(s[0].item()) > 0.0
        assert torch.isnan(s[1]).all()
        assert torch.isnan(s[2]).all()
        assert torch.isfinite(s[3]).all()
    x = torch.randn(64, 768, device=dev, requires_grad=True)
    w12 = torch.randn(5376, 768, device=dev, requires_grad=True) * 0.02
    w3 = torch.randn(768, 2688, device=dev, requires_grad=True) * 0.02
    with kernels.fast_hopper_mode():
        y_bf = kernels.try_bf16_rational_ffn(x, w12, w3)
        assert y_bf is not None
        g_bf = torch.autograd.grad(y_bf.square().mean(), (x, w12, w3))
    with kernels.fast_hopper_mode(), kernels.hopper_fp8_mode("safe"):
        y_fp8 = kernels.try_bf16_rational_ffn(x, w12, w3)
        assert y_fp8 is not None
        g_fp8 = torch.autograd.grad(y_fp8.square().mean(), (x, w12, w3))
    cos = float(
        torch.nn.functional.cosine_similarity(
            y_bf.detach().float().flatten(), y_fp8.detach().float().flatten(), dim=0
        ).item()
    )
    assert cos >= 0.996
    for a, b in zip(g_bf, g_fp8, strict=True):
        g_cos = float(
            torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
        )
        assert g_cos >= 0.993


@pytest.mark.skipif(not _CUDA_TRITON, reason="Requires CUDA + Triton")
def test_compiled_packed_qkv_cuda_graph_optimizer_update_parity() -> None:  # noqa: PLR0914
    """Qualify compiled + packed QKV + CUDA Graph replay through an optimizer update vs reference."""
    dev = torch.device("cuda")
    cfg = AROLMConfig(
        vocab_size=256,
        eod_token_id=0,
        max_seq_len=128,
        num_channels=6,
        spatial_dim=128,
        emergent_frame_dim=64,
        n_layers=2,
        n_heads=4,
        scalar_dim=768,
        scalar_ffn_hidden_dims=(1536, 1536),
        scalar_metric_head_dims=(96, 96),
        attn_log2_power=4,
        readout_log2_power=7,
    )
    seed_all(19)
    model_ref = AROLanguageModel(cfg).to(dev)
    model_prod = copy.deepcopy(model_ref)
    opt_ref = build_model_optimizer(
        model_ref, ModelOptimizerConfig(optimizer_mode="muon_adamw", lr=1e-3, weight_decay=0.05)
    )
    with kernels.fast_hopper_mode():
        opt_prod = build_model_optimizer(
            model_prod, ModelOptimizerConfig(optimizer_mode="muon_adamw", lr=1e-3, weight_decay=0.05)
        )
        model_prod.compile_backbone_layers()
        sample = torch.randint(1, 256, (2, 128), device=dev)
        with model_prod.packed_qkv_for_capture():
            runner = CudaGraphStepRunner(model_prod.forward_loss, opt_prod, (sample, sample), grad_accum_steps=1)

        xb1 = torch.randint(1, 256, (2, 128), device=dev)
        yb1 = torch.randint(1, 256, (2, 128), device=dev)
        xb1[:, 63] = 0
        xb2 = torch.randint(1, 256, (2, 128), device=dev)
        yb2 = torch.randint(1, 256, (2, 128), device=dev)
        xb2[:, 31] = 0
        xb2[:, 95] = 0

        for xb, yb in ((xb1, yb1), (xb2, yb2)):
            with kernels.aro_runtime_mode("reference"):
                opt_ref.zero_grad(set_to_none=True)
                loss_ref = model_ref.forward_loss(xb, yb)
                backward_loss(loss_ref)
            loss_prod = runner.forward_backward(xb, yb)
            assert abs(float(loss_ref.item()) - float(loss_prod.item())) <= 0.02
            num = 0.0
            den = 0.0
            for p_r, p_p in zip(model_ref.parameters(), model_prod.parameters(), strict=True):
                assert p_r.grad is not None
                assert p_p.grad is not None
                num += float((p_r.grad - p_p.grad).square().sum().item())
                den += float(p_r.grad.square().sum().item())
            assert (num / max(den, 1e-30)) ** 0.5 <= 0.03
            _ = clip_and_step_optimizer(opt_ref, list(model_ref.parameters()), 1.0)
            _ = clip_and_step_optimizer(opt_prod, list(model_prod.parameters()), 1.0)
            for layer in model_prod.aro_layers:
                ws = layer.attn.scalar_branch.projection_weights()
                assert ws[0].untyped_storage().data_ptr() == ws[1].untyped_storage().data_ptr()
                assert ws[1].untyped_storage().data_ptr() == ws[2].untyped_storage().data_ptr()
