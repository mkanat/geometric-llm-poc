"""Run Hopper kernels on CUDA or with TRITON_INTERPRET=1 on CPU."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
import torch

from aro import _triton_ops as ops  # noqa: PLC2701
from aro import kernels
from aro.geometry import (
    alg_gap_nll,
    alg_sigmoid,
    alg_tanh,
    bounded_norm_ratio,
    cosine_sim_dimless,
)

if TYPE_CHECKING:
    from torch import Tensor

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_DEVICE = torch.device("cpu" if _INTERPRET else "cuda")
pytestmark = pytest.mark.skipif(
    not (ops.triton_available() and (_INTERPRET or torch.cuda.is_available())),
    reason="Requires CUDA or the Triton CPU interpreter",
)


def test_compensated_panel_products() -> None:
    """Include tails on all three axes, split dPoints and nonzero dVocab."""
    gen = torch.Generator(device=_DEVICE).manual_seed(42)
    x = torch.randn(17, 35, generator=gen, device=_DEVICE)
    e = torch.randn(8193, 35, generator=gen, device=_DEVICE)
    g = torch.randn(17, 8193, generator=gen, device=_DEVICE)
    dot, dx, de = torch.empty_like(g), torch.empty_like(x), torch.ones_like(e)
    with ops.FAST_HOPPER.set(False):
        assert ops.pack_readout(e) is e
    with ops.FAST_HOPPER.set(True):
        xp, ep, gp = map(ops.pack_readout, (x, e, g))
        ops.launch_readout_mm(xp, ep, dot, trans_b=True)
        ops.launch_readout_mm(gp, ep, dx)
        ops.launch_readout_mm(gp, xp, de, trans_a=True, accumulate=True)
    for actual, ref in ((dot, x @ e.T), (dx, g @ e), (de, 1 + g.T @ x)):
        # The interpreter truncates BF16 conversions. Both paths should
        # recover substantially more precision than a single BF16 product.
        assert (actual - ref).square().sum() < (5e-5) ** 2 * ref.square().sum()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="panel_vocab_nll uses Triton only on CUDA"
)
def test_fast_panel_loss_and_all_derivatives() -> None:
    """Exercise the aligned packed GEMMs through the custom loss and its backward."""
    gen = torch.Generator(device=_DEVICE).manual_seed(321)
    x = torch.randn(6, 64, device=_DEVICE, generator=gen, requires_grad=True)
    e = torch.randn(1536, 64, device=_DEVICE, generator=gen, requires_grad=True)
    norms = e.detach().square().sum(1).requires_grad_()
    scale = x.new_tensor(128.0, requires_grad=True)
    gamma = x.new_tensor(4.0, requires_grad=True)
    targets = torch.randint(1536, (6,), generator=gen, device=_DEVICE)
    inputs = (x, e, norms, scale, gamma)
    dist = (x.square().sum(1, keepdim=True) + norms - 2 * (x @ e.T)).clamp_min(0)
    ref = alg_gap_nll(
        dist / scale - 0.15 * (norms / scale), targets, gamma, log2_power=7
    )
    expected = torch.autograd.grad(ref, inputs)
    with kernels.fast_hopper_mode():
        loss = kernels.panel_vocab_nll(
            x,
            e,
            norms,
            scale,
            targets=targets,
            gamma=gamma,
            log2_power=7,
            norm_bias_lambda=0.15,
        )
        actual = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(loss, ref, atol=2e-5, rtol=2e-6)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-4)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="panel_vocab_nll uses Triton only on CUDA"
)
@pytest.mark.parametrize("vocab_size", [1536, 8192])
def test_panel_loss_without_autograd_matches_training_loss_bitwise(vocab_size: int) -> None:
    """The forward-only evaluation loss equals the training loss, packed and native BF16 alike."""
    gen = torch.Generator(device=_DEVICE).manual_seed(322)
    x = torch.randn(300, 64, device=_DEVICE, generator=gen, requires_grad=True)
    e = torch.randn(vocab_size, 64, device=_DEVICE, generator=gen, requires_grad=True)
    norms = e.detach().square().sum(1).requires_grad_()
    scale = x.new_tensor(128.0, requires_grad=True)
    gamma = x.new_tensor(4.0, requires_grad=True)
    targets = torch.randint(vocab_size, (300,), generator=gen, device=_DEVICE)

    def loss() -> torch.Tensor:
        return kernels.panel_vocab_nll(
            x, e, norms, scale, targets=targets, gamma=gamma, log2_power=7, norm_bias_lambda=0.15
        )

    with kernels.fast_hopper_mode():
        train = loss()
        with torch.no_grad():
            evaluated = loss()
    assert train.grad_fn is not None
    assert evaluated.grad_fn is None
    assert torch.equal(evaluated, train.detach())


def test_packed_hopper_window_coverage() -> None:
    """Uniform scores give exact counts through half-tiles and both fallback thresholds."""
    length = 512
    pos = torch.arange(length, device=_DEVICE)
    starts = torch.where(pos < 301, 0, 301 + (pos - 301) // 97 * 97).unsqueeze(0)
    h = torch.ones(2, device=_DEVICE)
    u = h.new_zeros((1, 1, length, 256), dtype=torch.bfloat16)
    q = u.expand(1, 2, length, 256)[..., :128].contiguous()
    values = torch.ones_like(q).repeat(1, 1, 1, 2)
    out = ops.launch_flash_alg_attn_fwd(
        (u, h.new_zeros(1, 256), h.new_ones(1, 1, length), q, q, values, q, h, h * 0, h, h),
        log2_power=4,
        use_bipolar=True,
        use_subquad_time=True,
        bf16_sv=True,
        starts=starts,
    )
    counts = (pos + 1 - starts).float().unsqueeze(1)
    for stat in out[5:]:
        torch.testing.assert_close(stat, counts.expand_as(stat), rtol=0, atol=0)
    torch.testing.assert_close(out[0], torch.ones_like(out[0]))


def test_packed_hopper_tile_boundary() -> None:
    """Mix long and short rows in a single tile, then change earlier boundaries."""
    length, cut = 384, 301
    gen = torch.Generator(device=_DEVICE).manual_seed(32)

    def field(heads: int, width: int) -> Tensor:
        return (
            torch.randn(1, heads, length, width, device=_DEVICE, generator=gen) * 0.02
        ).bfloat16()

    u, q, k, sv, v = (
        field(1, 256),
        field(2, 96),
        field(2, 96),
        field(2, 192),
        field(2, 128),
    )
    h = torch.ones(2, device=_DEVICE)
    args = (
        u,
        h.new_zeros(1, 256),
        h.new_ones(1, 1, length),
        q,
        k,
        sv,
        v,
        h,
        h * 0.01,
        h * 3,
        h,
    )
    starts = torch.zeros(1, length, device=_DEVICE, dtype=torch.long)
    starts[:, cut:] = cut

    def forward() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return ops.launch_flash_alg_attn_fwd(
            args,
            log2_power=4,
            use_bipolar=True,
            use_subquad_time=True,
            bf16_sv=True,
            starts=starts,
        )

    out = forward()
    grads = [torch.ones_like(t) for t in out[:4]]
    for grad in grads:
        grad[:, :, :cut] = 0
    back = ops.launch_flash_alg_attn_bwd(
        (*args, *out),
        (grads[0], grads[1], grads[2], grads[3]),
        log2_power=4,
        use_bipolar=True,
        use_subquad_time=True,
        bf16_sv=True,
        starts=starts,
    )
    for idx in (0, 2, 3, 4, 5, 6):
        assert torch.count_nonzero(back[idx][:, :, :cut]) == 0
    assert torch.count_nonzero(back[5][:, :, cut:]) > 0
    starts[:, 225:cut] = 225
    for t in (u, q, k, sv, v):
        t[:, :, :cut] = 1
    for a, b in zip(out, forward(), strict=True):
        torch.testing.assert_close(a[:, :, cut:], b[:, :, cut:], rtol=0, atol=0)


@pytest.mark.parametrize("bias", [0.0, 0.25])
def test_native_bf16_readout(bias: float) -> None:  # noqa: PLR0914
    """Check the three native products, fused tie correction and all five derivatives."""
    gen = torch.Generator(device=_DEVICE).manual_seed(43)
    x = torch.randn(5, 64, generator=gen, device=_DEVICE).bfloat16()
    e = torch.randn(8192, 64, generator=gen, device=_DEVICE).bfloat16()
    # Duplicate a live, non-clamped nearest candidate across vocabulary tiles.
    e[0] = e[-1] = x[0] * 0.75
    dot = torch.empty(5, 8192, device=_DEVICE)
    ops.launch_readout_mm(x, e, dot, trans_b=True)
    torch.testing.assert_close(dot, x.float() @ e.float().T)
    args = (
        dot,
        x.float().square().sum(1),
        e.float().square().sum(1),
        x.new_tensor(128.0, dtype=torch.float32),
        torch.tensor([0, 8191, 123, 201, 4000], device=_DEVICE),
        x.new_tensor(12.0, dtype=torch.float32),
    )
    weight = dot.new_tensor(0.375)
    correction = dot.new_empty(5)
    loss, low, z, ties = ops.launch_vocab_alg_gap_nll_fwd(
        args, log2_power=7, norm_bias_lambda=bias, tie_grad=correction
    )
    assert ties[0] == 2
    g, px, ne, ds, gs = ops.launch_vocab_alg_gap_nll_bwd(
        (*args, low, z, ties),
        weight,
        log2_power=7,
        norm_bias_lambda=bias,
        tie_grad=correction,
    )
    ref, grad, *other = kernels._panel_reference(args, weight, 7, bias)  # pyright: ignore[reportPrivateUsage]
    assert g.dtype == torch.bfloat16
    for a, b in zip((loss, px, ne, ds, gs), (ref, *other), strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    assert (g.float() - grad).square().sum().sqrt() < 0.008 * grad.square().sum().sqrt()
    dx, de = torch.empty_like(x.float()), torch.ones_like(e.float())
    ops.launch_readout_mm(g, e, dx)
    ops.launch_readout_mm(g, x, de, trans_a=True, accumulate=True)
    torch.testing.assert_close(dx, g.float() @ e.float())
    torch.testing.assert_close(de, 1 + g.float().T @ x.float())


def test_fused_hopper_geometry() -> None:  # noqa: PLR0914
    """Exercise recomputation, residual gain, both gates and zero-length vectors."""
    gen = torch.Generator(device=_DEVICE).manual_seed(11)

    def sample(*shape: int) -> Tensor:
        return torch.randn(shape, device=_DEVICE, generator=gen) * 0.2

    x = sample(3, 8, 64)
    vc = sample(3, 8, 64).bfloat16()
    vc[0] = 0
    params = (
        sample(16, 8),
        sample(16, 8),
        sample(8, 16),
        sample(16),
        sample(16),
        sample(16),
        sample(),
        sample(3, 16),
        sample(3, 16),
    )
    grads = sample(3, 8, 64), sample(3, 16), sample(3, 16)
    for t in (vc, *params):
        _ = t.requires_grad_()
    actual = kernels._OP_GEOM_BLOCK_FWD(x, vc, *params, True)  # pyright: ignore[reportPrivateUsage]  # noqa: FBT003
    back = torch.autograd.grad(actual, (vc, *params), grads)
    w1, w2, w3, a, b, c, scale, dg1, dg2 = params

    def project(w: Tensor, v: Tensor) -> Tensor:
        return kernels.scalar_projection(
            v.transpose(1, 2).float(), w
        ).transpose(1, 2)

    with kernels.fast_hopper_mode():
        u, k = project(w1, vc), project(w2, vc)
        cos, nu, nk = cosine_sim_dimless(u, k)
        g1 = alg_sigmoid(cos.squeeze(-1) * a + b + dg1)
        g2 = alg_tanh(cos.squeeze(-1) * c + dg2)
        z = g1.unsqueeze(-1) * u + (g2.unsqueeze(-1) * bounded_norm_ratio(nu, nk)) * k
        ref = x + scale * project(w3, z), cos.squeeze(-1), nu.squeeze(-1)
        expected = torch.autograd.grad(ref, (vc, *params), grads)
    for got, want in zip((*actual, *back), (*ref, *expected), strict=True):
        error = (got.float() - want.float()).square().sum().sqrt()
        assert (
            error
            <= (0.035 if _INTERPRET else 0.006) * want.float().square().sum().sqrt()
            + 1e-6
        )
