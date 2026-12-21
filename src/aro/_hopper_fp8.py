"""Selective Hopper SM90 FP8 (`float8_e4m3fn`) kernels with strict per-token EOD isolation.

Every activation quantization scale is computed **strictly per token row** (`(M, 1)`) so
tokens in unrelated packed documents never share a quantization scale — preserving exact `0.0`
cross-document probability and gradient isolation across `<|endoftext|>` boundaries.

Opt-in context scope for A/B qualification:
  - `hopper_fp8_mode("safe")`: per-token rowwise E4M3 FP8 on invariant scalar FFN (`s_w12`,
    `s_w3`) with fused SwiGLU+FP8 quantization and zero-copy BF16 `dW`, keeping all spatial
    geometry, attention, QKV, and vocabulary readout in BF16/FP32.
"""

# ruff: noqa: ANN001

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from torch import Tensor

    class _TritonLauncher(Protocol):
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., object]: ...

    class triton:  # noqa: N801
        """Minimal typed static namespace matching `triton` helper functions."""

        @staticmethod
        def next_power_of_2(_x: int) -> int:
            raise NotImplementedError

    class _AutogradCtx(Protocol):
        saved_tensors: tuple[Tensor, ...]

        def save_for_backward(self, *tensors: Tensor) -> None: ...

    class _FFNCtx(_AutogradCtx, Protocol):
        swiglu_fwd: Callable[[Tensor, bool], Tensor]
        swiglu_bwd: Callable[[Tensor, Tensor, bool], Tensor]

    _TRITON_FP8: bool = False
    _fp8_rowwise_quantize_kernel: _TritonLauncher
    _swiglu_fwd_fp8_kernel: _TritonLauncher
else:
    try:  # pragma: no cover
        import triton
        import triton.language as tl

        _TRITON_FP8 = True
    except ImportError:  # pragma: no cover
        _TRITON_FP8 = False

    if _TRITON_FP8:  # pragma: no cover

        @triton.jit
        def _fp8_rowwise_quantize_kernel(  # noqa: ANN202
            x_ptr,
            q_ptr,
            scale_ptr,
            width,
            block: tl.constexpr,
        ):
            """Single-pass per-row E4M3 quantization (zero cross-row dependency, propagates NaN/Inf)."""
            row = tl.program_id(0).to(tl.int64)
            base = row * width
            if width <= block:
                cols = tl.arange(0, block)
                mask = cols < width
                vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
                abs_v = tl.abs(vals)
                nonfinite = tl.max(
                    tl.where(mask & ((vals != vals) | (abs_v > 3.4028234663852886e+38)), 1, 0),  # noqa: PLR0124
                    axis=0,
                )
                amax = tl.max(tl.where(mask, abs_v, 0.0), axis=0)
                scale = tl.where(nonfinite > 0, tl.div_rn(0.0, 0.0), tl.maximum(amax * (1.0 / 448.0), 1e-12))
                inv_scale = tl.div_rn(1.0, scale)
                scaled = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0)
                tl.store(q_ptr + base + cols, scaled.to(tl.float8e4nv), mask=mask)
                tl.store(scale_ptr + row, scale)
            else:
                amax = tl.full((), 0.0, dtype=tl.float32)
                nonfinite = tl.full((), 0, dtype=tl.int32)
                for off in range(0, width, block):
                    cols = off + tl.arange(0, block)
                    mask = cols < width
                    vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
                    abs_v = tl.abs(vals)
                    nonfinite = tl.maximum(
                        nonfinite,
                        tl.max(
                            tl.where(
                                mask & ((vals != vals) | (abs_v > 3.4028234663852886e+38)),  # noqa: PLR0124
                                1,
                                0,
                            ),
                            axis=0,
                        ),
                    )
                    amax = tl.maximum(amax, tl.max(tl.where(mask, abs_v, 0.0), axis=0))
                scale = tl.where(nonfinite > 0, tl.div_rn(0.0, 0.0), tl.maximum(amax * (1.0 / 448.0), 1e-12))
                inv_scale = tl.div_rn(1.0, scale)
                tl.store(scale_ptr + row, scale)
                for off in range(0, width, block):
                    cols = off + tl.arange(0, block)
                    mask = cols < width
                    vals = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
                    scaled = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0)
                    tl.store(q_ptr + base + cols, scaled.to(tl.float8e4nv), mask=mask)

        @triton.jit
        def _fp8_rational_horner(a):  # noqa: ANN202
            t = tl.where(a < 0.0, -a, a)
            c3 = (1.0 / 6.0) + t * (1.0 / 24.0)
            c2 = 0.5 + t * c3
            c1 = 1.0 + t * c2
            inv = tl.div_rn(1.0, 2.0 + t * c1)
            gate = tl.where(a < 0.0, inv, 1.0 - inv)
            return gate, inv, t, c1, c2, c3

        @triton.jit
        def _swiglu_fwd_fp8_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            ab_ptr,
            bf16_out_ptr,
            fp8_out_ptr,
            scale_ptr,
            width: tl.constexpr,
            block: tl.constexpr,
        ):
            """Fused rational SwiGLU forward + per-row E4M3 quantization (single-pass <=4096, exact FP32 tiled >4096)."""
            row = tl.program_id(0).to(tl.int64)
            ab_row = ab_ptr + row * (2 * width)
            out_row = row * width
            if width <= block:
                cols = tl.arange(0, block)
                mask = cols < width
                a = tl.load(ab_row + cols, mask=mask, other=0.0).to(tl.float32)
                b = tl.load(ab_row + cols + width, mask=mask, other=0.0).to(tl.float32)
                gate, _, _, _, _, _ = _fp8_rational_horner(a)
                h = (a * gate) * b
                h_bf = h.to(tl.bfloat16)
                tl.store(bf16_out_ptr + out_row + cols, h_bf, mask=mask)
                abs_h = tl.abs(h)
                h_bf_f = h_bf.to(tl.float32)
                abs_bf = tl.abs(h_bf_f)
                bad = (
                    (h != h)  # noqa: PLR0124
                    | (abs_h > 3.4028234663852886e+38)
                    | (h_bf_f != h_bf_f)  # noqa: PLR0124
                    | (abs_bf > 3.4028234663852886e+38)
                )
                nonfinite = tl.max(tl.where(mask & bad, 1, 0), axis=0)
                amax = tl.max(tl.where(mask, abs_h, 0.0), axis=0)
                scale = tl.where(
                    nonfinite > 0, tl.div_rn(0.0, 0.0), tl.maximum(amax * (1.0 / 448.0), 1e-12)
                )
                inv_scale = tl.div_rn(1.0, scale)
                q = tl.minimum(tl.maximum(h * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
                tl.store(fp8_out_ptr + out_row + cols, q, mask=mask)
                tl.store(scale_ptr + row, scale)
            else:
                amax = tl.full((), 0.0, dtype=tl.float32)
                nonfinite = tl.full((), 0, dtype=tl.int32)
                for off in range(0, width, block):
                    cols = off + tl.arange(0, block)
                    mask = cols < width
                    a = tl.load(ab_row + cols, mask=mask, other=0.0).to(tl.float32)
                    b = tl.load(ab_row + cols + width, mask=mask, other=0.0).to(tl.float32)
                    gate, _, _, _, _, _ = _fp8_rational_horner(a)
                    h = (a * gate) * b
                    h_bf = h.to(tl.bfloat16)
                    tl.store(bf16_out_ptr + out_row + cols, h_bf, mask=mask)
                    abs_h = tl.abs(h)
                    h_bf_f = h_bf.to(tl.float32)
                    abs_bf = tl.abs(h_bf_f)
                    bad = (
                        (h != h)  # noqa: PLR0124
                        | (abs_h > 3.4028234663852886e+38)
                        | (h_bf_f != h_bf_f)  # noqa: PLR0124
                        | (abs_bf > 3.4028234663852886e+38)
                    )
                    nonfinite = tl.maximum(nonfinite, tl.max(tl.where(mask & bad, 1, 0), axis=0))
                    amax = tl.maximum(amax, tl.max(tl.where(mask, abs_h, 0.0), axis=0))
                scale = tl.where(
                    nonfinite > 0, tl.div_rn(0.0, 0.0), tl.maximum(amax * (1.0 / 448.0), 1e-12)
                )
                inv_scale = tl.div_rn(1.0, scale)
                tl.store(scale_ptr + row, scale)
                # Recompute exact FP32 h from ab (matching single-pass quantization bit-for-bit).
                for off in range(0, width, block):
                    cols = off + tl.arange(0, block)
                    mask = cols < width
                    a = tl.load(ab_row + cols, mask=mask, other=0.0).to(tl.float32)
                    b = tl.load(ab_row + cols + width, mask=mask, other=0.0).to(tl.float32)
                    gate, _, _, _, _, _ = _fp8_rational_horner(a)
                    h = (a * gate) * b
                    q = tl.minimum(tl.maximum(h * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
                    tl.store(fp8_out_ptr + out_row + cols, q, mask=mask)


type FP8Mode = Literal["off", "safe"]

_FP8_MODE: ContextVar[FP8Mode] = ContextVar("aro_hopper_fp8_mode", default="off")
_E4M3_MAX = 448.0
_MIN_SCALE = 1e-12


def get_hopper_fp8_mode() -> FP8Mode:
    """Return the active Hopper FP8 mode (`'off'` or `'safe'`)."""
    return _FP8_MODE.get()


def hopper_fp8_safe_enabled() -> bool:
    """Return whether safe scalar-FFN FP8 is active."""
    return _FP8_MODE.get() == "safe"


@contextmanager
def hopper_fp8_mode(mode: FP8Mode = "safe") -> Generator[None]:
    """Activate selective Hopper FP8 (`'off'` or `'safe'`) within a `with` scope."""
    if mode not in {"off", "safe"}:
        raise ValueError(f"Unknown hopper_fp8_mode: {mode!r}")
    token = _FP8_MODE.set(mode)
    try:
        yield
    finally:
        _FP8_MODE.reset(token)


def _fp8_rowwise_quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize 2D tensor `(M, K)` per row into `(x_e4m3_rowmajor, scale_fp32 (M, 1))`.

    Per-row scaling has zero cross-token dependency, preserving strict EOD isolation.
    Non-finite entries propagate a NaN row scale so instability is never masked.
    """
    xc = x.contiguous()
    if _TRITON_FP8 and xc.is_cuda:  # pragma: no cover
        rows, width = xc.shape
        q = torch.empty((rows, width), device=xc.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows, 1), device=xc.device, dtype=torch.float32)
        block = min(8192, max(16, int(triton.next_power_of_2(width))))
        _ = _fp8_rowwise_quantize_kernel[(rows,)](
            xc, q, scale, width, block=block, num_warps=4 if block <= 1024 else 8
        )
        return q, scale
    xf = xc.float()
    nonfinite = (~torch.isfinite(xf)).any(dim=-1, keepdim=True)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(
        nonfinite,
        torch.full_like(amax, float("nan")),
        (amax / _E4M3_MAX).clamp_min(_MIN_SCALE),
    )
    q = (xf * scale.reciprocal()).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _fp8_mm_rowwise(
    a_row: Tensor,
    b_row: Tensor,
    *,
    out_dtype: torch.dtype,
    use_fast_accum: bool = True,
) -> Tensor:  # pragma: no cover
    """Quantize `a_row (M, K)` and `b_row (N, K)` per row and compute `a_row @ b_row.T`."""
    a8, sa = _fp8_rowwise_quantize(a_row)
    b8, sb = _fp8_rowwise_quantize(b_row)
    out = torch._scaled_mm(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
        a8,
        b8.t(),
        scale_a=sa,
        scale_b=sb.t(),
        out_dtype=torch.bfloat16,
        use_fast_accum=use_fast_accum,
    )
    return out if out_dtype == torch.bfloat16 else out.float()


def fp8_gemm_shapes_aligned(m: int, n: int, k: int) -> bool:
    """Return whether `(M, K) @ (K, N)` satisfies SM90 rowwise FP8 16-element alignment."""
    return m >= 16 and n >= 16 and k >= 16 and m % 16 == 0 and n % 16 == 0 and k % 16 == 0


_FP8_CAP_CACHE: dict[int, bool] = {}


def _cuda_device_supports_fp8(device_index: int) -> bool:  # pragma: no cover
    cached = _FP8_CAP_CACHE.get(device_index)
    if cached is not None:
        return cached
    major, _ = torch.cuda.get_device_capability(device_index)
    ok = major >= 9
    _FP8_CAP_CACHE[device_index] = ok
    return ok


def can_use_fp8_gemm(m: int, n: int, k: int, device: torch.device) -> bool:
    """Return whether `(M, K) @ (K, N)` is eligible for Hopper SM90+ rowwise FP8."""
    if device.type != "cuda" or not fp8_gemm_shapes_aligned(m, n, k):
        return False
    if not torch.cuda.is_available():
        return False
    raw_idx = cast("int | None", device.index)  # pragma: no cover
    return _cuda_device_supports_fp8(0 if raw_idx is None else raw_idx)  # pragma: no cover


def _fp8_scaled_mm_prequant(
    a8: Tensor,
    sa: Tensor,
    b_row: Tensor,
    *,
    out_dtype: torch.dtype,
    use_fast_accum: bool = True,
) -> Tensor:  # pragma: no cover
    """Multiply pre-quantized `(a8, sa)` by rowwise-quantized `b_row` -> `a @ b.T`."""
    b8, sb = _fp8_rowwise_quantize(b_row)
    out = torch._scaled_mm(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
        a8,
        b8.t(),
        scale_a=sa,
        scale_b=sb.t(),
        out_dtype=torch.bfloat16,
        use_fast_accum=use_fast_accum,
    )
    return out if out_dtype == torch.bfloat16 else out.float()


def _swiglu_fwd_with_fp8(ab: Tensor) -> tuple[Tensor, Tensor, Tensor]:  # pragma: no cover
    """Compute rational SwiGLU forward and rowwise E4M3 quantization (tiled for width > 4096)."""
    rows, width2 = ab.shape
    width = width2 // 2
    block = min(4096, max(16, int(triton.next_power_of_2(width))))
    h16 = torch.empty((rows, width), device=ab.device, dtype=torch.bfloat16)
    h8 = torch.empty((rows, width), device=ab.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), device=ab.device, dtype=torch.float32)
    _ = _swiglu_fwd_fp8_kernel[(rows,)](
        ab.contiguous(), h16, h8, scale, width=width, block=block,
        num_warps=4 if block <= 1024 else 8, enable_fp_fusion=True,
    )
    return h16, h8, scale


class _FP8RationalFFN(torch.autograd.Function):  # pragma: no cover
    """Hopper rowwise-FP8 rational SwiGLU FFN with fused SwiGLU+FP8 quantize and BF16 dW."""

    @staticmethod
    @override
    def forward(
        ctx: _AutogradCtx,
        x: Tensor,
        w12: Tensor,
        w3: Tensor,
        swiglu_fwd: Callable[[Tensor, bool], Tensor],
        swiglu_bwd: Callable[[Tensor, Tensor, bool], Tensor],
    ) -> Tensor:
        ab = _fp8_mm_rowwise(x, w12, out_dtype=torch.bfloat16)
        if _TRITON_FP8 and ab.is_cuda:
            hidden, h8, sh = _swiglu_fwd_with_fp8(ab)
            out = _fp8_scaled_mm_prequant(h8, sh, w3, out_dtype=torch.bfloat16)
        else:
            hidden = swiglu_fwd(ab, True)  # noqa: FBT003
            out = _fp8_mm_rowwise(hidden, w3, out_dtype=torch.bfloat16)
        ctx.save_for_backward(x.bfloat16(), w12.bfloat16(), w3.bfloat16(), ab, hidden)
        ffn_ctx = cast("_FFNCtx", ctx)
        ffn_ctx.swiglu_fwd = swiglu_fwd
        ffn_ctx.swiglu_bwd = swiglu_bwd
        return out

    @staticmethod
    @override
    def backward(
        ctx: _AutogradCtx, *grad_outputs: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, None, None]:
        ffn_ctx = cast("_FFNCtx", ctx)
        x16, w12_16, w3_16, ab, hidden = ctx.saved_tensors
        dy = grad_outputs[0]
        dy16 = dy.bfloat16()
        dh = _fp8_mm_rowwise(dy16, w3_16.t(), out_dtype=torch.bfloat16)
        dab = ffn_ctx.swiglu_bwd(ab, dh, True)  # noqa: FBT003
        dx = _fp8_mm_rowwise(dab, w12_16.t(), out_dtype=torch.float32)
        dw12 = torch.mm(dab.t(), x16, out_dtype=torch.float32)
        dw3 = torch.mm(dy16.t(), hidden, out_dtype=torch.float32)
        return dx, dw12, dw3, None, None


def fp8_rational_ffn(
    x: Tensor,
    w12: Tensor,
    w3: Tensor,
    *,
    swiglu_fwd: Callable[[Tensor, bool], Tensor],
    swiglu_bwd: Callable[[Tensor, Tensor, bool], Tensor],
) -> Tensor:  # pragma: no cover
    """Run Hopper rowwise-FP8 rational SwiGLU FFN on 2D `x: (M, d)`."""
    return cast("Callable[..., Tensor]", _FP8RationalFFN.apply)(
        x, w12, w3, swiglu_fwd, swiglu_bwd
    )
