"""Run Hopper kernels on CUDA or with TRITON_INTERPRET=1 on CPU."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
import torch

from aro import _triton_ops as ops  # noqa: PLC2701
from aro import kernels
from aro.geometry import alg_gap_nll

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


def test_fast_panel_loss_and_all_derivatives(monkeypatch: pytest.MonkeyPatch) -> None:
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
    if _INTERPRET:

        def interpretable(t: Tensor) -> bool:
            return t.device.type == "cpu" and t.dtype == torch.float32

        monkeypatch.setattr(kernels, "_can_use_triton_fp32_cuda", interpretable)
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
