"""Strict IEEE-754 Stage 2b / Hopper kernels and exact analytic-backward custom ops for ARO.

Provides explicit runtime-mode separation (`ARORuntimeMode = 'reference' | 'stage2b'`) plus
pure-geometric CUDA Triton accelerations with zero transcendental ops in pure-forward kernels,
exact tie-aware analytic backwards, and automatic pure-PyTorch fallbacks for CPU, FP64, and
ATen dispatch auditing (`TorchDispatchMode`):

  1. `panel_vocab_nll`: panel-tiled vocabulary squared-distance + algebraic-gap NLL loss
     without materializing `(B*L, V)` intermediates.
  2. `fused_causal_prefix_rms_scale`: O(L) causal prefix RMS pairwise scale scan.
  3. `try_fused_geom_equiv_block`: register-resident fused `GeometricEquivariantBlock`.
  4. `try_fused_flash_alg_attention`: staged Hopper causal bipolar algebraic attention.
  5. `rational_swiglu_packed` / `try_bf16_rational_ffn`: Horner gate with recomputing backward.
"""

from __future__ import annotations

import contextvars
import importlib
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import torch

from aro._hopper_fp8 import (
    FP8Mode as _FP8Mode,
)
from aro._hopper_fp8 import (
    can_use_fp8_gemm,
    fp8_rational_ffn,
    hopper_fp8_safe_enabled,
)
from aro._hopper_fp8 import (
    get_hopper_fp8_mode as _get_hopper_fp8_mode,
)
from aro._hopper_fp8 import (
    hopper_fp8_mode as _hopper_fp8_mode,
)
from aro._triton_attn import (
    launch_tiled_flash_alg_attn_bwd,
    launch_tiled_flash_alg_attn_fwd,
    tiled_flash_alg_attn_shapes,
)
from aro._triton_geom import (
    can_use_anchor_project_uv_triton,
    can_use_channel_proj_triton,
    can_use_combine_spatial_out_triton,
    launch_anchor_project_uv_bwd,
    launch_anchor_project_uv_fwd,
    launch_channel_proj_bwd,
    launch_channel_proj_fwd,
    launch_combine_spatial_out_bwd,
    launch_combine_spatial_out_fwd,
)
from aro._triton_ops import (
    hopper_staged_shapes,
    launch_flash_alg_attn_bwd,
    launch_flash_alg_attn_fwd_cached,
    launch_geom_equiv_block_bwd,
    launch_geom_equiv_block_fwd,
    launch_rational_swiglu_packed,
    launch_readout_mm,
    launch_segment_scan,
    launch_vocab_alg_gap_nll_bwd,
    launch_vocab_alg_gap_nll_fwd,
    normalize_attention_starts,
    pack_readout,
    triton_available,
)
from aro.geometry import (
    anchor_to_starts,
    cached_eye_bool,
    rational_sigmoid,
    rms_scale_from_mean_d2,
    safe_div,
    work_float_dtype,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from contextlib import AbstractContextManager

    from torch import Tensor

type ARORuntimeMode = Literal["reference", "stage2b"]

_RUNTIME_MODE: contextvars.ContextVar[ARORuntimeMode] = contextvars.ContextVar(
    "aro_runtime_mode", default="reference"
)
_FAST_HOPPER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_fast_hopper", default=False
)
_FLASH_ALG_ATTN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_flash_alg_attn", default=False
)
_GEOM_BLOCK_FUSION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_geom_block_fusion", default=False
)
_TRITON_LAUNCH_COUNTS: dict[str, int] = {
    "rational_swiglu_fwd": 0,
    "rational_swiglu_bwd": 0,
    "geom_block_fwd": 0,
    "geom_block_bwd": 0,
    "flash_alg_attn_fwd": 0,
    "flash_alg_attn_bwd": 0,
    "vocab_nll_fwd": 0,
    "vocab_nll_bwd": 0,
}
_INT_TARGET_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8}
)
# `(channels, hidden channels, N)` shapes accepted by the fused geometric FFN under `fast_hopper_mode`.
_HOPPER_GEOM_BLOCK_DIMS: frozenset[tuple[int, int, int]] = frozenset(
    {
        (8, 16, 64),
        (6, 12, 128),
        (8, 16, 128),
        (4, 8, 128),
    }
)

_PY_DISPATCH_MOD = importlib.import_module("torch.utils._python_dispatch")
_GET_CURRENT_DISPATCH_MODE = cast(
    "Callable[[], object | None]",
    _PY_DISPATCH_MOD._get_current_dispatch_mode,  # noqa: SLF001
)


class _AutogradCtx(Protocol):
    """Typed view of `torch.library.register_autograd` context objects."""

    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


class _GeomBlockBwdCtx(_AutogradCtx, Protocol):
    mixed: bool


class _SegmentScanCtx(_AutogradCtx, Protocol):
    reverse: bool


class _FlashAlgAttnBwdCtx(_AutogradCtx, Protocol):
    log2_power: int


class _CustomOpHandle(Protocol):
    """Typed view of `torch.library.custom_op` handles for zero-`Any` registration."""

    def register_fake(self, fn: Callable[..., object]) -> object: ...
    def register_autograd(
        self,
        backward: Callable[..., object],
        *,
        setup_context: Callable[..., object] | None = None,
    ) -> None: ...


def _register_custom_op(
    name: str,
    impl: Callable[..., object],
    fake_impl: Callable[..., object],
    *,
    bwd_impl: Callable[..., object] | None = None,
    setup_ctx: Callable[..., object] | None = None,
) -> object:
    custom_op_fn = cast("Callable[..., Callable[[object], object]]", torch.library.custom_op)
    op = cast("_CustomOpHandle", custom_op_fn(name, mutates_args=())(impl))
    _ = op.register_fake(fake_impl)
    if bwd_impl is not None:
        op.register_autograd(bwd_impl, setup_context=setup_ctx)
    return op


def get_aro_runtime_mode() -> ARORuntimeMode:
    """Return the active ARO execution mode (`'reference'` or `'stage2b'`)."""
    return _RUNTIME_MODE.get()


@contextmanager
def aro_runtime_mode(mode: ARORuntimeMode) -> Generator[None]:
    """Temporarily switch the active ARO execution mode (`'reference'` or `'stage2b'`)."""
    token = _RUNTIME_MODE.set(mode)
    try:
        yield
    finally:
        _RUNTIME_MODE.reset(token)


def fast_hopper_enabled() -> bool:
    """Return whether the training-only mixed path is active."""
    return _FAST_HOPPER.get() and get_aro_runtime_mode() == "stage2b"


type FP8Mode = _FP8Mode


def get_hopper_fp8_mode() -> FP8Mode:
    """Return the active Hopper FP8 mode (`'off'`, `'safe'`, or `'stretch'`)."""
    return _get_hopper_fp8_mode()


@contextmanager
def hopper_fp8_mode(mode: FP8Mode = "safe") -> Generator[None]:
    """Activate selective Hopper FP8 (`'off'`, `'safe'`, or `'stretch'`) within a `with` scope."""
    with _hopper_fp8_mode(mode):
        yield


@contextmanager
def fast_hopper_mode() -> Generator[None]:
    """Scope selective-BF16 training to model compilation, optimizer construction, and updates.

    Disables TF32 and keeps model/optimizer storage, emergent frame QR, role shifts, and
    residual/gradient accumulations in FP32. Selective BF16 operand rounding is applied by
    explicit `_BF16Linear` (including spatial `apply_channel_matrix` projections), `_BF16Bmm`,
    `_BF16RationalFFN`, and Hopper Triton kernels; exact `Sim(N)` invariance is a strict
    reference-mode guarantee. Leave this scope before strict evaluation.
    """
    matmul = torch.backends.cuda.matmul
    reduced = matmul.allow_bf16_reduced_precision_reduction
    split_k = matmul.allow_bf16_reduced_precision_reduction_split_k
    env = {"TRITON_DEFAULT_FP_FUSION": "1", "TORCHINDUCTOR_NUMERICS": "default"}
    saved = {key: os.environ.get(key) for key in env}
    config = importlib.import_module("torch._inductor.config")
    patch = cast("Callable[[dict[str, object]], AbstractContextManager[object]]", config.patch)
    token = _FAST_HOPPER.set(True)
    try:
        os.environ.update(env)
        matmul.allow_bf16_reduced_precision_reduction = (False, split_k)
        with (
            patch({"numerics": "default", "triton.enable_fp_fusion": True}),
            aro_runtime_mode("stage2b"),
            flash_alg_attn_mode(),
            geom_block_fusion_mode(enabled=True),
        ):
            yield
    finally:
        _FAST_HOPPER.reset(token)
        matmul.allow_bf16_reduced_precision_reduction = (reduced, split_k)
        for key, value in saved.items():
            if value is None:
                _ = os.environ.pop(key, None)
            else:
                os.environ[key] = value


def get_flash_alg_attn() -> bool:
    """Return whether staged Hopper Flash-Algebraic attention is enabled in Stage 2b."""
    return _FLASH_ALG_ATTN.get()


@contextmanager
def flash_alg_attn_mode(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Temporarily toggle staged Hopper Flash-Algebraic attention."""
    token = _FLASH_ALG_ATTN.set(enabled)
    try:
        yield
    finally:
        _FLASH_ALG_ATTN.reset(token)


def get_geom_block_fusion() -> bool:
    """Return whether fused Triton `GeometricEquivariantBlock` is enabled in Stage 2b."""
    return _GEOM_BLOCK_FUSION.get()


@contextmanager
def geom_block_fusion_mode(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Temporarily toggle fused Triton `GeometricEquivariantBlock`."""
    token = _GEOM_BLOCK_FUSION.set(enabled)
    try:
        yield
    finally:
        _GEOM_BLOCK_FUSION.reset(token)


def triton_kernels_available() -> bool:
    """Return whether Triton GPU kernels can execute in this Python environment."""
    return triton_available()


def reset_triton_launch_counts() -> None:
    """Reset per-kernel Triton execution counters for executed-path qualification."""
    for key in _TRITON_LAUNCH_COUNTS:
        _TRITON_LAUNCH_COUNTS[key] = 0


def get_triton_launch_counts() -> dict[str, int]:
    """Return a snapshot of per-kernel Triton execution counts."""
    return dict(_TRITON_LAUNCH_COUNTS)


def _record_triton_launch(name: str) -> None:  # pragma: no cover
    if not torch.compiler.is_compiling():
        _TRITON_LAUNCH_COUNTS[name] = _TRITON_LAUNCH_COUNTS.get(name, 0) + 1


def is_non_compiler_dispatch_active() -> bool:  # pragma: no cover
    """Return True when a user `TorchDispatchMode` (e.g. pure-op audit) is active outside compile."""
    if torch.compiler.is_compiling():
        return False
    return _GET_CURRENT_DISPATCH_MODE() is not None


def _can_use_triton_fp32_cuda(tensor: Tensor) -> bool:
    """Return whether `tensor` is eligible for Stage 2b CUDA Triton execution."""
    return (
        get_aro_runtime_mode() == "stage2b"
        and triton_available()
        and tensor.is_cuda
        and tensor.dtype == torch.float32
        and not is_non_compiler_dispatch_active()
    )


# ---------------------------------------------------------------------------
# Custom-op registrations (zero graph breaks under `torch.compile` + CUDAGraph)
# ---------------------------------------------------------------------------


def _impl_segment_scan(  # pragma: no cover
    x: torch.Tensor, starts: torch.Tensor, reverse: bool  # noqa: FBT001
) -> torch.Tensor:
    return launch_segment_scan(x.contiguous(), starts.contiguous(), reverse=reverse)


def _fake_segment_scan(x: Tensor, starts: Tensor, reverse: bool) -> Tensor:  # noqa: FBT001
    _ = starts, reverse
    return x.new_empty(x.shape)


def _setup_segment_scan(
    ctx: object, inputs: tuple[Tensor, Tensor, bool], output: Tensor
) -> None:
    _ = output
    state = cast("_SegmentScanCtx", ctx)
    state.save_for_backward(inputs[1])
    state.reverse = inputs[2]


def _back_segment_scan(ctx: object, grad: Tensor) -> tuple[Tensor, None, None]:
    state = cast("_SegmentScanCtx", ctx)
    (starts,) = state.saved_tensors
    return _SCAN(grad, starts, not state.reverse), None, None


_SCAN = cast(
    "Callable[..., Tensor]",
    _register_custom_op(
        "aro::segment_scan",
        _impl_segment_scan,
        _fake_segment_scan,
        setup_ctx=_setup_segment_scan,
        bwd_impl=_back_segment_scan,
    ),
)


def _segmented_prefix_sum_pure(rows: Tensor, starts: Tensor) -> Tensor:
    """Exact O(L log L)-time, O(L)-memory segmented inclusive prefix sum with zero cross-doc leakage."""
    length = int(rows.shape[-1])
    acc = rows
    seg = starts.unsqueeze(1)
    step = 1
    while step < length:
        same = seg[..., step:] == seg[..., :-step]
        shifted = torch.where(same, acc[..., :-step], 0.0)
        acc = torch.cat([acc[..., :step], acc[..., step:] + shifted], dim=-1)
        step <<= 1
    return acc


def document_mean(x: Tensor, starts: Tensor) -> Tensor:
    """Inclusive document means for `(batch, ..., time, features)`, without subtracting global sums."""
    length = x.shape[-2]
    positions = torch.arange(length, device=x.device)
    counts = (positions + 1 - starts).to(x.dtype)
    rows = x.transpose(-1, -2).reshape(x.shape[0], -1, length)
    if _can_use_triton_fp32_cuda(x) and length <= 8192:  # pragma: no cover
        sums = _SCAN(rows, starts, False)  # noqa: FBT003
    else:
        sums = _segmented_prefix_sum_pure(rows, starts)
    return (sums / counts[:, None]).view_as(x.transpose(-1, -2)).transpose(-1, -2)


class _BF16RoundKeepFP32Grad(torch.autograd.Function):
    """Round forward operands to BF16 (matching mixed GEMM inputs) while keeping FP32 gradients."""

    @staticmethod
    @override
    def forward(ctx: _AutogradCtx, x: Tensor) -> Tensor:
        _ = ctx
        return x.bfloat16().float()

    @staticmethod
    @override
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor]:
        _ = ctx
        return (grad_outputs[0],)


def document_distances(
    q: Tensor, k: Tensor | None, starts: Tensor, *, fast_hopper: bool = False
) -> Tensor:
    """Pairwise Gram distances anchored independently per document, keeping FP32 gradients."""
    anchor = anchor_to_starts(q if k is None else k, starts, time_dim=2).detach()
    left = (q - anchor).flatten(-2)
    right = left if k is None else (k - anchor).flatten(-2)
    if fast_hopper and left.dtype == torch.float32:
        round_fn = cast("Callable[[Tensor], Tensor]", _BF16RoundKeepFP32Grad.apply)
        # Match `_flash_norms`: compute norms from the same BF16-rounded operands as the dot
        # product so identical points satisfy d^2(a, a) == 0 while keeping FP32 gradients.
        left_r = round_fn(left)
        right_r = left_r if k is None else round_fn(right)
        dot = mixed_attention_product(left, right.transpose(-1, -2))
        q2 = left_r.square().sum(-1, keepdim=True)
        k2 = q2.transpose(-1, -2) if k is None else right_r.square().sum(-1).unsqueeze(-2)
    else:
        dot = left @ right.transpose(-1, -2)
        q2 = left.square().sum(-1, keepdim=True)
        k2 = q2.transpose(-1, -2) if k is None else right.square().sum(-1).unsqueeze(-2)
    dist = (q2 + k2 - 2.0 * dot).clamp_min(0.0)
    if k is None:
        return dist.masked_fill(cached_eye_bool(dist.shape[-1], q.device), 0.0)
    return dist


def document_center(x: Tensor, starts: Tensor) -> Tensor:
    """Center channels on their causal document centroid in local coordinates."""
    origin = anchor_to_starts(x[:, :, :1, :], starts, time_dim=1)
    local = x - origin
    return local - document_mean(local.mean(2), starts).unsqueeze(2)


def _panel_forward(
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], power: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return `(loss, raw, dist, low, gap, inv, w, z)` for one reference readout panel."""
    dot, p2, e2, den, target, gamma = inputs
    raw = p2[:, None] + e2 - 2 * dot
    dist = safe_div(raw.clamp_min(0), den)
    low = dist.amin(1, keepdim=True)
    gap = dist - low
    scaled = gap * (gamma / (1 << power))
    inv = (1 + scaled).reciprocal()
    w = inv
    for _ in range(power):
        w = w.square()
    z = w.sum(1, keepdim=True)
    loss = ((1 << power) * scaled.gather(1, target[:, None]).log1p() + z.log()).mean()
    return loss, raw, dist, low, gap, inv, w, z


def _panel_reference(  # noqa: PLR0914
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    weight: Tensor,
    power: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    dot, _, _, den, target, gamma = inputs
    loss, raw, dist, low, gap, inv, w, z = _panel_forward(inputs, power)
    delta = (-w / z).scatter_add_(1, target[:, None], torch.ones_like(z))
    dg = weight / dot.shape[0] * delta * inv
    tied = dist == low
    # Match clamp_min at equality and redistribute active gap gradients across tied minima
    # (matching the Triton readout NLL kernel; totals agree with eager autograd, and per-entry
    # splits only differ on the measure-zero case where the target ties another minimum).
    active = dg.masked_fill(tied, 0)
    grad = gamma * (
        active - tied * (active.sum(1, keepdim=True) / tied.sum(1, keepdim=True))
    )
    gd = safe_div(grad, den)
    g = gd * (raw > 0)
    return (
        loss,
        -2 * g,
        g.sum(1),
        g.sum(0),
        -(gd * dist).sum(),
        (dg * gap).sum(),
    )


def _panel_plan(points: Tensor, vocab: Tensor) -> tuple[bool, int, bool, bool, Tensor]:
    """Return `(gpu, panel_rows, native_bf16, fast_hopper, vocab_operand)` shared by panel losses."""
    gpu = _can_use_triton_fp32_cuda(points)
    fast = fast_hopper_enabled()
    size = vocab.shape[0]
    # Match the precision of the fast probability path. Keep norms, minima,
    # ties, normalizers and all reductions (including dVocab) in FP32.
    native = (
        fast and points.dtype == torch.float32
        and (gpu or points.device.type == "cpu")
        and size >= 8192 and size % 128 == 0 and vocab.shape[1] % 64 == 0
    )
    # Tiled readout backward eliminates the full `(panel, V)` `g_e_mat` scratch, so
    # native BF16 panels can safely widen to 256M pairs (5376 rows at V=49152) on
    # <=32k-token batches while keeping 65k batches bounded at 128M pairs (2688 rows).
    native_budget = (128 << 20) if points.shape[0] > 32768 else (256 << 20)
    budget = native_budget if (gpu and native) else (64 << 20 if gpu else 1 << 20)
    panel = max(1, budget // size)
    if gpu and panel >= 128:  # pragma: no cover
        # Keep both reduction and output dimensions aligned for the gradient GEMMs.
        panel -= panel % 128
    e_mm = (
        vocab.bfloat16()
        if native
        else pack_readout(vocab, fast_hopper=fast)
        if gpu
        else vocab
    )
    if native and not gpu:
        e_mm = e_mm.float()
    return gpu, panel, native, fast, e_mm


def _panel_dot(
    x: Tensor, e_mm: Tensor, *, gpu: bool, native: bool, fast_hopper: bool
) -> tuple[Tensor, Tensor]:
    """Return one panel's `(points @ vocab^T, points operand)` in the planned precision."""
    x_mm = x.bfloat16() if native else pack_readout(x, fast_hopper=fast_hopper) if gpu else x
    if gpu and native:  # pragma: no cover
        _require_fp32_reduction(x)
        return _bf16_mm(x_mm, e_mm.t()), x_mm
    dot = x.new_empty((x.shape[0], e_mm.shape[-2]))
    if gpu:  # pragma: no cover
        launch_readout_mm(x_mm, e_mm, dot, trans_b=True, fast_hopper=fast_hopper)
    else:
        _ = torch.mm(x_mm.to(x.dtype), e_mm.to(x.dtype).t(), out=dot)
    return dot, x_mm


def _impl_panel_loss(  # noqa: PLR0913, PLR0914, PLR0917
    points: torch.Tensor,
    vocab: torch.Tensor,
    norms: torch.Tensor,
    den: torch.Tensor,
    targets: torch.Tensor,
    gamma: torch.Tensor,
    power: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    # Compute the scalar loss and its first derivatives together. Only the
    # point/vocabulary gradients survive the panel loop, even under AOTAutograd.
    gpu, panel, native, fast, e_mm = _panel_plan(points, vocab)
    rows = points.shape[0]
    gp, ge = torch.empty_like(points), torch.zeros_like(vocab)
    gn, gd, gg = torch.zeros_like(norms), torch.zeros_like(den), torch.zeros_like(gamma)
    total = points.new_zeros(())
    for start in range(0, rows, panel):
        sl = slice(start, start + panel)
        x = points[sl]
        fraction = x.shape[0] / rows
        weight = points.new_full((), fraction)
        dot, x_mm = _panel_dot(x, e_mm, gpu=gpu, native=native, fast_hopper=fast)
        inputs = (dot, x.square().sum(1), norms, den, targets[sl], gamma)
        if gpu:  # pragma: no cover
            _record_triton_launch("vocab_nll_fwd")
            tie_grad = x.new_empty(x.shape[0]) if native else None
            loss, low, z, count = launch_vocab_alg_gap_nll_fwd(
                inputs, log2_power=power, tie_grad=tie_grad, fast_hopper=fast
            )
            _record_triton_launch("vocab_nll_bwd")
            g, px, ne, ds, gs = launch_vocab_alg_gap_nll_bwd(
                (*inputs, low, z, count),
                weight,
                tie_grad=tie_grad,
                log2_power=power,
                fast_hopper=fast,
            )
            del inputs, dot
            g_mm = g if native else pack_readout(g, fast_hopper=fast)
            del g
            if native:
                gp[sl] = _bf16_mm(g_mm, e_mm)
                _ = ge.add_(_bf16_mm(g_mm.t(), x_mm))
            else:
                launch_readout_mm(g_mm, e_mm, gp[sl], fast_hopper=fast)
                launch_readout_mm(g_mm, x_mm, ge, trans_a=True, accumulate=True, fast_hopper=fast)
            del g_mm
        else:
            loss, g, px, ne, ds, gs = _panel_reference(inputs, weight, power)
            if native:
                g = g.bfloat16().float()
            _ = torch.mm(g, e_mm.to(g.dtype), out=gp[sl])
            _ = ge.addmm_(g.t(), x_mm.to(g.dtype))
            del inputs, dot, g
        gp[sl] += (2 * px[:, None]) * x
        total += loss * fraction
        gn += ne
        gd += ds
        gg += gs
    return total, gp, ge, gn, gd, gg


def _fake_panel_loss(  # noqa: PLR0913, PLR0917
    points: Tensor,
    vocab: Tensor,
    norms: Tensor,
    den: Tensor,
    targets: Tensor,
    gamma: Tensor,
    power: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = targets, power
    return (
        points.new_empty(()),
        torch.empty_like(points),
        torch.empty_like(vocab),
        torch.empty_like(norms),
        torch.empty_like(den),
        torch.empty_like(gamma),
    )


def _setup_panel(
    ctx: object, inputs: tuple[object, ...], output: tuple[Tensor, ...]
) -> None:
    _ = inputs
    cast("_AutogradCtx", ctx).save_for_backward(*output[1:])


def _back_panel(
    ctx: object, grad: Tensor, *_unused: Tensor
) -> tuple[Tensor | None, ...]:
    gp, ge, gn, gd, gg = cast("_AutogradCtx", ctx).saved_tensors
    return grad * gp, grad * ge, grad * gn, grad * gd, None, grad * gg, None


_PANEL_LOSS = cast(
    "Callable[..., tuple[Tensor, ...]]",
    _register_custom_op(
        "aro::panel_loss",
        _impl_panel_loss,
        _fake_panel_loss,
        setup_ctx=_setup_panel,
        bwd_impl=_back_panel,
    ),
)


def _impl_panel_loss_only(  # noqa: PLR0913, PLR0917
    points: torch.Tensor,
    vocab: torch.Tensor,
    norms: torch.Tensor,
    den: torch.Tensor,
    targets: torch.Tensor,
    gamma: torch.Tensor,
    power: int,
) -> torch.Tensor:
    # Evaluation needs only the loss: skip every derivative, its GEMMs and its scratch.
    gpu, panel, native, fast, e_mm = _panel_plan(points, vocab)
    rows = points.shape[0]
    total = points.new_zeros(())
    for start in range(0, rows, panel):
        sl = slice(start, start + panel)
        x = points[sl]
        dot, _ = _panel_dot(x, e_mm, gpu=gpu, native=native, fast_hopper=fast)
        inputs = (dot, x.square().sum(1), norms, den, targets[sl], gamma)
        if gpu:  # pragma: no cover
            _record_triton_launch("vocab_nll_fwd")
            # Same launch configuration as training, so the loss matches it bitwise.
            tie_grad = x.new_empty(x.shape[0]) if native else None
            loss = launch_vocab_alg_gap_nll_fwd(
                inputs, log2_power=power, tie_grad=tie_grad, fast_hopper=fast
            )[0]
        else:
            loss = _panel_forward(inputs, power)[0]
        del inputs, dot
        total += loss * (x.shape[0] / rows)
    return total


def _fake_panel_loss_only(  # noqa: PLR0913, PLR0917
    points: Tensor,
    vocab: Tensor,
    norms: Tensor,
    den: Tensor,
    targets: Tensor,
    gamma: Tensor,
    power: int,
) -> Tensor:
    _ = vocab, norms, den, targets, gamma, power
    return points.new_empty(())


_PANEL_LOSS_ONLY = cast(
    "Callable[..., Tensor]",
    _register_custom_op("aro::panel_loss_only", _impl_panel_loss_only, _fake_panel_loss_only),
)


def panel_vocab_nll(  # noqa: PLR0913
    points: Tensor,
    vocab: Tensor,
    norms: Tensor,
    den: Tensor,
    *,
    targets: Tensor,
    gamma: Tensor,
    log2_power: int,
) -> Tensor:
    """Bound algebraic training scratch to a panel of at most 64M pairs (or one vocabulary row).

    Without autograd (`torch.no_grad` or no input requiring grad) only the loss is computed.
    """
    if targets.shape != points.shape[:-1] or targets.dtype not in _INT_TARGET_DTYPES:
        raise ValueError("Expected one integer target per prediction")
    if vocab.ndim != 2 or points.ndim < 2 or vocab.shape[1] != points.shape[-1]:
        raise ValueError("Vocabulary and points must have matching feature widths")
    if norms.shape != (vocab.shape[0],) or not vocab.numel() or not points.numel():
        raise ValueError("Expected nonempty points and one norm per vocabulary entry")
    if targets.device != points.device or den.numel() != 1 or gamma.numel() != 1:
        raise ValueError("Expected colocated targets and scalar scale and sharpness")
    if any(
        t.device != points.device or t.dtype != points.dtype
        for t in (vocab, norms, den, gamma)
    ):
        raise ValueError("Readout tensors must share dtype and device")
    args = (
        points.flatten(0, -2).contiguous(),
        vocab.contiguous(),
        norms.contiguous(),
        den,
        targets.flatten().to(torch.long).contiguous(),
        gamma,
        log2_power,
    )
    trainable = (points, vocab, norms, den, gamma)
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in trainable):
        return _PANEL_LOSS_ONLY(*args)
    return _PANEL_LOSS(*args)[0]


def fused_causal_prefix_rms_scale(
    u: Tensor,
    *,
    ref_scale: Tensor | None = None,
    ref_weight: float | None = None,
    starts: Tensor | None = None,
    already_anchored: bool = False,
) -> Tensor:
    """Compute exact O(L) causal Sim(N)-equivariant RMS pairwise scale via document-mean scan."""
    work_dtype = work_float_dtype(u.dtype)
    if u.numel() == 0:
        mean_d2 = u.new_empty(u.shape[:-2], dtype=work_dtype)
        return rms_scale_from_mean_d2(mean_d2, ref_scale=ref_scale, ref_weight=ref_weight)
    u_flat = u.flatten(-2).to(work_dtype)
    eff_starts = (
        torch.zeros((u_flat.shape[0], u_flat.shape[-2]), device=u.device, dtype=torch.long)
        if starts is None
        else starts
    )
    y = u_flat if already_anchored else u_flat - anchor_to_starts(u_flat, eff_starts, time_dim=u_flat.ndim - 2)
    mean = document_mean(y, eff_starts)
    second = document_mean(y.square().sum(-1, keepdim=True), eff_starts)
    variance = (second.squeeze(-1) - mean.square().sum(-1)).clamp_min(0.0)
    return rms_scale_from_mean_d2(2.0 * variance, ref_scale=ref_scale, ref_weight=ref_weight)


def _impl_geom_equiv_block_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    x_3d: torch.Tensor,
    vc_3d: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    g1_w: torch.Tensor,
    g1_b: torch.Tensor,
    g2_w: torch.Tensor,
    res_alpha: torch.Tensor,
    dg1_2d: torch.Tensor,
    dg2_2d: torch.Tensor,
    mixed: bool,  # noqa: FBT001
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _record_triton_launch("geom_block_fwd")
    vc_op = vc_3d.bfloat16().contiguous() if mixed else vc_3d.contiguous()
    return launch_geom_equiv_block_fwd(
        (
            x_3d.contiguous(),
            vc_op,
            w1.contiguous(),
            w2.contiguous(),
            w3.contiguous(),
            g1_w.contiguous(),
            g1_b.contiguous(),
            g2_w.contiguous(),
            res_alpha.reshape(()).contiguous(),
            dg1_2d.contiguous(),
            dg2_2d.contiguous(),
        ),
    )


def _fake_geom_equiv_block_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    x_3d: Tensor,
    vc_3d: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Tensor,
    g1_w: Tensor,
    g1_b: Tensor,
    g2_w: Tensor,
    res_alpha: Tensor,
    dg1_2d: Tensor,
    dg2_2d: Tensor,
    mixed: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (vc_3d, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d, mixed)
    n_tok = x_3d.shape[0]
    hid_ch = w1.shape[0]
    return x_3d.new_empty(x_3d.shape), x_3d.new_empty((n_tok, hid_ch)), x_3d.new_empty((n_tok, hid_ch))


def _impl_geom_equiv_block_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    vc_3d: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    g1_w: torch.Tensor,
    g1_b: torch.Tensor,
    g2_w: torch.Tensor,
    res_alpha: torch.Tensor,
    dg1_2d: torch.Tensor,
    dg2_2d: torch.Tensor,
    gx_out_3d: torch.Tensor,
    g_cos_2d: torch.Tensor | None,
    g_nu_2d: torch.Tensor | None,
    mixed: bool,  # noqa: FBT001
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _record_triton_launch("geom_block_bwd")
    vc_op = vc_3d.bfloat16().contiguous() if mixed else vc_3d.contiguous()
    return launch_geom_equiv_block_bwd(
        (
            vc_op,
            w1.contiguous(),
            w2.contiguous(),
            w3.contiguous(),
            g1_w.contiguous(),
            g1_b.contiguous(),
            g2_w.contiguous(),
            res_alpha.reshape(()).contiguous(),
            dg1_2d.contiguous(),
            dg2_2d.contiguous(),
        ),
        (gx_out_3d, g_cos_2d, g_nu_2d),
    )


def _fake_geom_equiv_block_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    vc_3d: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Tensor,
    g1_w: Tensor,
    g1_b: Tensor,
    g2_w: Tensor,
    res_alpha: Tensor,
    dg1_2d: Tensor,
    dg2_2d: Tensor,
    gx_out_3d: Tensor,
    g_cos_2d: Tensor | None,
    g_nu_2d: Tensor | None,
    mixed: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (gx_out_3d, g_cos_2d, g_nu_2d, mixed)
    return (
        torch.empty(vc_3d.shape, device=vc_3d.device, dtype=torch.float32),
        w1.new_empty(w1.shape),
        w2.new_empty(w2.shape),
        w3.new_empty(w3.shape),
        g1_w.new_empty(g1_w.shape),
        g1_b.new_empty(g1_b.shape),
        g2_w.new_empty(g2_w.shape),
        res_alpha.new_empty(res_alpha.shape),
        dg1_2d.new_empty(dg1_2d.shape),
        dg2_2d.new_empty(dg2_2d.shape),
    )


_OP_GEOM_BLOCK_BWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::geom_equiv_block_bwd",
        _impl_geom_equiv_block_bwd,
        _fake_geom_equiv_block_bwd,
    ),
)


def _setup_geom_equiv_block(  # pragma: no cover
    ctx: object,
    inputs: tuple[
        Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, bool
    ],
    output: tuple[Tensor, Tensor, Tensor],
) -> None:
    _ = output
    _, vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d, mixed = inputs
    state = cast("_GeomBlockBwdCtx", ctx)
    state.save_for_backward(vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d)
    state.mixed = mixed


def _bwd_geom_equiv_block(  # noqa: PLR0914 # pragma: no cover
    ctx: object,
    g_x_out: Tensor | None,
    g_cos: Tensor | None,
    g_nu: Tensor | None,
) -> tuple[
    Tensor | None,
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
    None,
]:
    state = cast("_GeomBlockBwdCtx", ctx)
    vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d = state.saved_tensors
    eff_gx = torch.zeros_like(vc_3d, dtype=torch.float32) if g_x_out is None else g_x_out
    g_vc, g_w1, g_w2, g_w3, g_g1w, g_g1b, g_g2w, g_ra, g_dg1, g_dg2 = _OP_GEOM_BLOCK_BWD(
        vc_3d,
        w1,
        w2,
        w3,
        g1_w,
        g1_b,
        g2_w,
        res_alpha,
        dg1_2d,
        dg2_2d,
        eff_gx,
        g_cos,
        g_nu,
        state.mixed,
    )
    return (
        g_x_out,
        g_vc,
        g_w1,
        g_w2,
        g_w3,
        g_g1w,
        g_g1b,
        g_g2w,
        g_ra.reshape_as(res_alpha),
        g_dg1,
        g_dg2,
        None,
    )


_OP_GEOM_BLOCK_FWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::geom_equiv_block_fwd",
        _impl_geom_equiv_block_fwd,
        _fake_geom_equiv_block_fwd,
        bwd_impl=_bwd_geom_equiv_block,
        setup_ctx=_setup_geom_equiv_block,
    ),
)


def can_use_geom_block_fusion(x: Tensor, *, num_ch: int, hid_ch: int, dim_n: int) -> bool:
    """Return whether `x` is eligible for fused Triton `GeometricEquivariantBlock`."""
    return (
        get_geom_block_fusion()
        and (not fast_hopper_enabled() or (num_ch, hid_ch, dim_n) in _HOPPER_GEOM_BLOCK_DIMS)
        and _can_use_triton_fp32_cuda(x)
        and x.numel() > 0
        and num_ch <= 16
        and hid_ch <= 32
        and dim_n <= 128
    )


def can_use_flash_alg_attn(x: Tensor) -> bool:
    """Return whether `x` is eligible for staged Hopper Flash-Algebraic attention."""
    return get_flash_alg_attn() and fast_hopper_enabled() and _can_use_triton_fp32_cuda(x) and x.numel() > 0


def _geom_block_shapes_valid(  # pragma: no cover
    x: Tensor,
    vc: Tensor,
    weights: tuple[Tensor, Tensor, Tensor],
    gates: tuple[Tensor, Tensor, Tensor, Tensor],
) -> bool:
    if x.ndim != 4 or vc.shape != x.shape:
        return False
    _, _, num_ch, dim_n = x.shape
    w1, w2, w3 = weights
    g1_w, g1_b, g2_w, res_alpha = gates
    if w1.ndim != 2:
        return False
    hid_ch = int(w1.shape[0])
    if not can_use_geom_block_fusion(x, num_ch=num_ch, hid_ch=hid_ch, dim_n=dim_n):
        return False
    shapes_ok = (
        w1.shape == (hid_ch, num_ch)
        and w2.shape == (hid_ch, num_ch)
        and w3.shape == (num_ch, hid_ch)
    )
    gates_ok = (
        g1_w.shape == (hid_ch,)
        and g1_b.shape == (hid_ch,)
        and g2_w.shape == (hid_ch,)
        and res_alpha.numel() == 1
    )
    return shapes_ok and gates_ok


def try_fused_geom_equiv_block(  # noqa: PLR0914
    x: Tensor,
    vc: Tensor,
    weights: tuple[Tensor, Tensor, Tensor],
    gates: tuple[Tensor, Tensor, Tensor, Tensor],
    dg: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Run fused register-resident Triton `GeometricEquivariantBlock` when eligible on Stage 2b CUDA."""
    if not _geom_block_shapes_valid(x, vc, weights, gates):
        return None
    w1, w2, w3 = weights  # pragma: no cover
    g1_w, g1_b, g2_w, res_alpha = gates  # pragma: no cover
    dg1, dg2 = dg  # pragma: no cover
    bsz, seq_len, num_ch, dim_n = x.shape  # pragma: no cover
    hid_ch = int(w1.shape[0])  # pragma: no cover
    if not all(  # pragma: no cover
        t.is_cuda and t.device == x.device and t.dtype == torch.float32
        for t in (vc, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1, dg2)
    ):
        return None
    if dg1.shape != (bsz, seq_len, hid_ch) or dg2.shape != (bsz, seq_len, hid_ch):  # pragma: no cover
        return None
    mixed = fast_hopper_enabled()  # pragma: no cover
    x_out_3d, cos_2d, nu_2d = _OP_GEOM_BLOCK_FWD(  # pragma: no cover
        x.reshape(bsz * seq_len, num_ch, dim_n),
        vc.reshape(bsz * seq_len, num_ch, dim_n),
        w1,
        w2,
        w3,
        g1_w,
        g1_b,
        g2_w,
        res_alpha.reshape(()),
        dg1.reshape(bsz * seq_len, hid_ch),
        dg2.reshape(bsz * seq_len, hid_ch),
        mixed,
    )
    return (  # pragma: no cover
        x_out_3d.reshape(bsz, seq_len, num_ch, dim_n),
        cos_2d.reshape(bsz, seq_len, hid_ch, 1),
        nu_2d.reshape(bsz, seq_len, hid_ch, 1),
    )


def _impl_flash_alg_attn_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    u_c: torch.Tensor,
    r_pos: torch.Tensor,
    d_scale_m: torch.Tensor,
    sq_c: torch.Tensor,
    sk_c: torch.Tensor,
    sv: torch.Tensor,
    v_vec: torch.Tensor,
    beta: torch.Tensor,
    gamma_t: torch.Tensor,
    tau: torch.Tensor,
    lam_s: torch.Tensor,
    log2_power: int,
    starts: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _record_triton_launch("flash_alg_attn_fwd")
    packed_in = (
        u_c.contiguous(),
        r_pos.contiguous(),
        d_scale_m.contiguous(),
        sq_c.contiguous(),
        sk_c.contiguous(),
        sv.contiguous(),
        v_vec.contiguous(),
        beta.contiguous(),
        gamma_t.contiguous(),
        tau.contiguous(),
        lam_s.contiguous(),
    )
    if hopper_staged_shapes(
        int(sv.shape[1]),
        int(sv.shape[2]),
        d_u=int(u_c.shape[-1]),
        d_v=int(v_vec.shape[-1]),
        d_s=int(sq_c.shape[-1]),
        d_sv=int(sv.shape[-1]),
    ):
        return launch_flash_alg_attn_fwd_cached(packed_in, log2_power=log2_power, starts=starts)
    return launch_tiled_flash_alg_attn_fwd(packed_in, log2_power=log2_power, starts=starts)


def _fake_flash_alg_attn_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    u_c: Tensor,
    r_pos: Tensor,
    d_scale_m: Tensor,
    sq_c: Tensor,
    sk_c: Tensor,
    sv: Tensor,
    v_vec: Tensor,
    beta: Tensor,
    gamma_t: Tensor,
    tau: Tensor,
    lam_s: Tensor,
    log2_power: int,
    starts: torch.Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (u_c, r_pos, d_scale_m, sq_c, sk_c, gamma_t, tau, lam_s, log2_power, starts)
    bsz, n_heads, seq_len, _ = sv.shape
    stat_shape = (bsz, n_heads, seq_len)
    return (
        beta.new_empty(sv.shape),
        beta.new_empty(v_vec.shape),
        beta.new_empty(stat_shape),
        beta.new_empty(stat_shape),
        beta.new_empty(stat_shape),
        beta.new_empty(stat_shape),
        beta.new_empty(stat_shape),
    )


def _impl_flash_alg_attn_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    u_c: torch.Tensor,
    r_pos: torch.Tensor,
    d_scale_m: torch.Tensor,
    sq_c: torch.Tensor,
    sk_c: torch.Tensor,
    sv: torch.Tensor,
    v_vec: torch.Tensor,
    beta: torch.Tensor,
    gamma_t: torch.Tensor,
    tau: torch.Tensor,
    lam_s: torch.Tensor,
    s_agg: torch.Tensor,
    v_agg: torch.Tensor,
    mean_d: torch.Tensor,
    mean_d2: torch.Tensor,
    z_out: torch.Tensor,
    d_min: torch.Tensor,
    k_min: torch.Tensor,
    g_s_agg: torch.Tensor,
    g_v_agg: torch.Tensor,
    g_md: torch.Tensor,
    g_md2: torch.Tensor,
    starts: torch.Tensor | None,
    log2_power: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _record_triton_launch("flash_alg_attn_bwd")
    packed_saved = (
        u_c.contiguous(),
        r_pos.contiguous(),
        d_scale_m.contiguous(),
        sq_c.contiguous(),
        sk_c.contiguous(),
        sv.contiguous(),
        v_vec.contiguous(),
        beta.contiguous(),
        gamma_t.contiguous(),
        tau.contiguous(),
        lam_s.contiguous(),
        s_agg.contiguous(),
        v_agg.contiguous(),
        mean_d.contiguous(),
        mean_d2.contiguous(),
        z_out.contiguous(),
        d_min.contiguous(),
        k_min.contiguous(),
    )
    packed_grads = (g_s_agg.contiguous(), g_v_agg.contiguous(), g_md.contiguous(), g_md2.contiguous())
    if hopper_staged_shapes(
        int(sv.shape[1]),
        int(sv.shape[2]),
        d_u=int(u_c.shape[-1]),
        d_v=int(v_vec.shape[-1]),
        d_s=int(sq_c.shape[-1]),
        d_sv=int(sv.shape[-1]),
    ):
        return launch_flash_alg_attn_bwd(
            packed_saved, packed_grads, log2_power=log2_power, starts=starts
        )
    return launch_tiled_flash_alg_attn_bwd(
        packed_saved, packed_grads, log2_power=log2_power, starts=starts
    )


def _fake_flash_alg_attn_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    u_c: Tensor,
    r_pos: Tensor,
    d_scale_m: Tensor,
    sq_c: Tensor,
    sk_c: Tensor,
    sv: Tensor,
    v_vec: Tensor,
    beta: Tensor,
    gamma_t: Tensor,
    tau: Tensor,
    lam_s: Tensor,
    s_agg: Tensor,
    v_agg: Tensor,
    mean_d: Tensor,
    mean_d2: Tensor,
    z_out: Tensor,
    d_min: Tensor,
    k_min: Tensor,
    g_s_agg: Tensor,
    g_v_agg: Tensor,
    g_md: Tensor,
    g_md2: Tensor,
    starts: torch.Tensor | None,
    log2_power: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (
        s_agg,
        v_agg,
        mean_d,
        mean_d2,
        z_out,
        d_min,
        k_min,
        g_s_agg,
        g_v_agg,
        g_md,
        g_md2,
        starts,
        log2_power,
    )
    return (
        beta.new_empty(u_c.shape),
        beta.new_empty(r_pos.shape),
        beta.new_empty(d_scale_m.shape),
        beta.new_empty(sq_c.shape),
        beta.new_empty(sk_c.shape),
        beta.new_empty(sv.shape),
        beta.new_empty(v_vec.shape),
        beta.new_empty(beta.shape),
        beta.new_empty(gamma_t.shape),
        beta.new_empty(tau.shape),
        beta.new_empty(lam_s.shape),
    )


_OP_FLASH_ALG_ATTN_FWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::flash_alg_attn_fwd",
        _impl_flash_alg_attn_fwd,
        _fake_flash_alg_attn_fwd,
    ),
)

_OP_FLASH_ALG_ATTN_BWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::flash_alg_attn_bwd",
        _impl_flash_alg_attn_bwd,
        _fake_flash_alg_attn_bwd,
    ),
)


class _FlashAlgAttnFn(torch.autograd.Function):  # pragma: no cover
    """Cast activations to BF16 inside autograd so saved tensors are BF16 and grads stay FP32."""

    @staticmethod
    @override
    def forward(
        ctx: _FlashAlgAttnBwdCtx,
        u_c: Tensor,
        r_pos: Tensor,
        d_scale_m: Tensor,
        sq: Tensor,
        sk: Tensor,
        sv: Tensor,
        v_vec: Tensor,
        beta: Tensor,
        gamma_t: Tensor,
        tau: Tensor,
        lam_s: Tensor,
        log2_power: int,
        starts: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        starts_c = normalize_attention_starts(starts, int(sq.shape[0]), int(sq.shape[2]), sq.device)
        # A shared document origin preserves pairwise distances without summing noise into pos 0.
        origin = (
            sq[:, :, :1].detach()
            if starts_c is None
            else anchor_to_starts(sq, starts_c, time_dim=2).detach()
        )
        u_16 = u_c.bfloat16().contiguous()
        sq_16 = (sq - origin).bfloat16().contiguous()
        sk_16 = (sk - origin).bfloat16().contiguous()
        sv_16 = sv.bfloat16().contiguous()
        v_16 = v_vec.bfloat16().contiguous()
        s_agg, v_agg, mean_d, mean_d2, z_out, d_min, k_min = _OP_FLASH_ALG_ATTN_FWD(
            u_16,
            r_pos,
            d_scale_m,
            sq_16,
            sk_16,
            sv_16,
            v_16,
            beta,
            gamma_t,
            tau,
            lam_s,
            log2_power,
            starts_c,
        )
        to_save: list[Tensor] = [
            u_16,
            r_pos,
            d_scale_m,
            sq_16,
            sk_16,
            sv_16,
            v_16,
            beta,
            gamma_t,
            tau,
            lam_s,
            s_agg,
            v_agg,
            mean_d,
            mean_d2,
            z_out,
            d_min,
            k_min,
        ]
        if starts_c is not None:
            to_save.append(starts_c)
        ctx.save_for_backward(*to_save)
        ctx.log2_power = log2_power
        return s_agg, v_agg, mean_d, mean_d2

    @staticmethod
    @override
    def backward(  # noqa: PLR0914
        ctx: _FlashAlgAttnBwdCtx,
        *grad_outputs: Tensor | None,
    ) -> tuple[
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
        None,
        None,
    ]:
        saved = ctx.saved_tensors
        (
            u_16,
            r_pos,
            d_scale_m,
            sq_16,
            sk_16,
            sv_16,
            v_16,
            beta,
            gamma_t,
            tau,
            lam_s,
            s_agg,
            v_agg,
            mean_d,
            mean_d2,
            z_out,
            d_min,
            k_min,
        ) = saved[:18]
        starts = saved[18] if len(saved) > 18 else None
        g_s_agg, g_v_agg, g_md, g_md2 = grad_outputs
        grads = _OP_FLASH_ALG_ATTN_BWD(
            u_16,
            r_pos,
            d_scale_m,
            sq_16,
            sk_16,
            sv_16,
            v_16,
            beta,
            gamma_t,
            tau,
            lam_s,
            s_agg,
            v_agg,
            mean_d,
            mean_d2,
            z_out,
            d_min,
            k_min,
            torch.zeros_like(s_agg) if g_s_agg is None else g_s_agg,
            torch.zeros_like(v_agg) if g_v_agg is None else g_v_agg,
            torch.zeros_like(mean_d) if g_md is None else g_md,
            torch.zeros_like(mean_d2) if g_md2 is None else g_md2,
            starts,
            ctx.log2_power,
        )
        return (*grads, None, None)


def can_use_flash_alg_attn_shapes(  # noqa: PLR0913
    x: Tensor,
    *,
    n_heads: int,
    d_u: int,
    d_v: int,
    d_s: int,
    d_sv: int,
) -> bool:
    """Return whether staged Hopper Flash attention supports `x`'s runtime mode and head geometry."""
    return can_use_flash_alg_attn(x) and tiled_flash_alg_attn_shapes(
        n_heads, int(x.shape[1]), d_u=d_u, d_v=d_v, d_s=d_s, d_sv=d_sv
    )


def _flash_alg_shapes_valid(  # noqa: PLR0911, PLR0914 # pragma: no cover
    geom_inputs: tuple[Tensor, Tensor, Tensor, Tensor],
    scalar_inputs: tuple[Tensor, Tensor, Tensor],
    head_params: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    log2_power: int,
) -> bool:
    u_c, r_pos, d_scale_m, v_vec = geom_inputs
    sq, sk, sv = scalar_inputs
    beta, gamma_t, tau, lam_s_scaled = head_params
    if log2_power < 0 or d_scale_m.ndim != 3:
        return False
    if any(t.ndim != 4 for t in (u_c, sq, sk, sv, v_vec)):
        return False
    bsz, h_m, seq_len, d_u = u_c.shape
    n_heads = int(sq.shape[1])
    if n_heads != 2 * h_m:
        return False
    lead = (bsz, n_heads, seq_len)
    if d_scale_m.shape != (bsz, h_m, seq_len) or sk.shape != sq.shape:
        return False
    if any(t.shape[:3] != lead for t in (sq, sv, v_vec)):
        return False
    if any(t.shape != (n_heads,) for t in (beta, gamma_t, tau, lam_s_scaled)):
        return False
    return r_pos.shape == (h_m, d_u) and tiled_flash_alg_attn_shapes(
        n_heads,
        seq_len,
        d_u=d_u,
        d_v=int(v_vec.shape[-1]),
        d_s=int(sq.shape[-1]),
        d_sv=int(sv.shape[-1]),
    )


def try_fused_flash_alg_attention(
    geom_inputs: tuple[Tensor, Tensor, Tensor, Tensor],
    scalar_inputs: tuple[Tensor, Tensor, Tensor],
    head_params: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    log2_power: int,
    starts: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Run staged Hopper causal bipolar algebraic attention on aligned mixed shapes."""
    u_c, r_pos, d_scale_m, v_vec = geom_inputs
    sq, sk, sv = scalar_inputs
    beta, gamma_t, tau, lam_s_scaled = head_params
    if not can_use_flash_alg_attn(u_c) or not _flash_alg_shapes_valid(
        geom_inputs, scalar_inputs, head_params, log2_power=log2_power
    ):
        return None
    if not all(  # pragma: no cover
        t.device == u_c.device and t.dtype == torch.float32
        for t in (r_pos, d_scale_m, sq, sk, sv, v_vec, beta, gamma_t, tau, lam_s_scaled)
    ):
        return None
    apply_fn = cast("Callable[..., tuple[Tensor, Tensor, Tensor, Tensor]]", _FlashAlgAttnFn.apply)  # pragma: no cover
    return apply_fn(  # pragma: no cover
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
        lam_s_scaled,
        log2_power,
        starts,
    )


# ---------------------------------------------------------------------------
# Public fused pure-algebraic / mixed-Hopper entry points with CPU/FP64 fallbacks
# ---------------------------------------------------------------------------


class _PackedProjection(torch.autograd.Function):
    """Zero-copy cat for disjoint parameter slices bound during graph preparation."""

    @staticmethod
    @override
    def forward(ctx: _AutogradCtx, packed: Tensor, *weights: Tensor) -> Tensor:
        ctx.save_for_backward(*weights)
        return packed

    @staticmethod
    @override
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[None, *tuple[Tensor, ...]]:
        sizes = [w.shape[0] for w in ctx.saved_tensors]
        return None, *torch.split(grad_outputs[0], sizes)


def packed_projection(packed: Tensor, weights: tuple[Tensor, ...]) -> Tensor:
    """Attach independent gradient edges to the capture-time packed weight."""
    return cast("Callable[..., Tensor]", _PackedProjection.apply)(packed, *weights)


def _require_fp32_reduction(tensor: Tensor) -> None:
    """Reject BF16 reduced-precision reductions once, when a mixed GEMM's forward runs."""
    if tensor.is_cuda and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
        raise RuntimeError("Disable BF16 reduced-precision reductions before mixed projection training")


def _bf16_mm(left: Tensor, right: Tensor) -> Tensor:
    if left.is_cuda:
        return torch.mm(left, right, out_dtype=torch.float32)
    # CPU lacks aten::mm.dtype. Preserve BF16 operand rounding and FP32 accumulation.
    return torch.mm(left.float(), right.float())


def _bf16_bmm(left: Tensor, right: Tensor) -> Tensor:
    if left.is_cuda:
        return torch.bmm(left, right, out_dtype=torch.float32)
    return torch.bmm(left.float(), right.float())


class _BmmCtx(_AutogradCtx, Protocol):
    shapes: tuple[torch.Size, torch.Size]


class _BF16Bmm(torch.autograd.Function):
    """Explicit backward for `aten::bmm.dtype`, which has no native derivative.

    Casting inside keeps FP32 inputs' gradients in FP32; a cast's ordinary backward would round them.
    """

    @staticmethod
    @override
    def forward(ctx: _BmmCtx, left: Tensor, right: Tensor) -> Tensor:
        l16, r16 = left.bfloat16().flatten(0, -3), right.bfloat16().flatten(0, -3)
        ctx.save_for_backward(l16, r16)
        ctx.shapes = (left.shape, right.shape)
        return _bf16_bmm(l16, r16)

    @staticmethod
    @override
    def backward(ctx: _BmmCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor]:
        l16, r16 = ctx.saved_tensors
        g16 = grad_outputs[0].bfloat16()
        left_shape, right_shape = ctx.shapes
        return (
            _bf16_bmm(g16, r16.transpose(1, 2)).view(left_shape),
            _bf16_bmm(l16.transpose(1, 2), g16).view(right_shape),
        )


def mixed_attention_product(left: Tensor, right: Tensor) -> Tensor:
    """Multiply head batches with BF16 operands and FP32 output and FP32 input gradients."""
    result = cast("Callable[..., Tensor]", _BF16Bmm.apply)(left, right)
    return result.view(*left.shape[:-1], right.shape[-1])


class _BF16Linear(torch.autograd.Function):
    """Round only GEMM operands. A cast's ordinary backward would round dW to BF16."""

    @staticmethod
    @override
    def forward(ctx: _AutogradCtx, x: Tensor, weight: Tensor, bf16_output: bool) -> Tensor:
        # Check backend flags here: backward follows the forward even outside its scope.
        _require_fp32_reduction(x)
        x16, w16 = x.bfloat16(), weight.bfloat16()
        ctx.save_for_backward(x16, w16)
        flat = x16.reshape(-1, x.shape[-1])
        return torch.mm(flat, w16.T) if bf16_output else _bf16_mm(flat, w16.T)

    @staticmethod
    @override
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None]:
        x16, w16 = ctx.saved_tensors
        g16 = grad_outputs[0].bfloat16()
        return _bf16_mm(g16, w16).view_as(x16), _bf16_mm(g16.T, x16.reshape(-1, x16.shape[-1])), None


def scalar_projection(x: Tensor, weight: Tensor, *, bf16_output: bool = False) -> Tensor:
    """Bias-free projection, with BF16 operands under `fast_hopper_mode` or for a BF16 output.

    FP32 inputs outside `fast_hopper_mode` use a strict FP32 `linear`. Mixed dW accumulates in FP32.
    """
    if not bf16_output and not (fast_hopper_enabled() and x.dtype == torch.float32):
        return torch.nn.functional.linear(x, weight)
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("Selective BF16 requires FP32 inputs and master weights")
    out = cast("Callable[..., Tensor]", _BF16Linear.apply)(x, weight, bf16_output)
    return out.view(*x.shape[:-1], weight.shape[0])


def _impl_rational_swiglu_fwd(ab: torch.Tensor, bf16_output: bool) -> torch.Tensor:  # noqa: FBT001 # pragma: no cover
    _record_triton_launch("rational_swiglu_fwd")
    return launch_rational_swiglu_packed(ab, bf16_output=bf16_output)


def _impl_rational_swiglu_bwd(  # pragma: no cover
    ab: torch.Tensor, grad: torch.Tensor, bf16_output: bool  # noqa: FBT001
) -> torch.Tensor:
    _record_triton_launch("rational_swiglu_bwd")
    return launch_rational_swiglu_packed(ab, grad, bf16_output=bf16_output)


def _fake_rational_swiglu_fwd(ab: Tensor, bf16_output: bool) -> Tensor:  # noqa: FBT001
    return ab.new_empty(
        (*ab.shape[:-1], ab.shape[-1] // 2),
        dtype=torch.bfloat16 if bf16_output else ab.dtype,
    )


def _fake_rational_swiglu_bwd(ab: Tensor, grad: Tensor, bf16_output: bool) -> Tensor:  # noqa: FBT001
    _ = grad
    return torch.empty_like(ab, dtype=torch.bfloat16 if bf16_output else ab.dtype)


_OP_RATIONAL_BWD = cast(
    "Callable[[Tensor, Tensor, bool], Tensor]",
    _register_custom_op(
        "aro::rational_swiglu_packed_bwd",
        _impl_rational_swiglu_bwd,
        _fake_rational_swiglu_bwd,
    ),
)


def _setup_rational_swiglu(ctx: object, inputs: tuple[Tensor, bool], output: Tensor) -> None:
    _ = output
    cast("_AutogradCtx", ctx).save_for_backward(inputs[0])


def _bwd_rational_swiglu(ctx: object, grad: Tensor) -> tuple[Tensor, None]:
    (ab,) = cast("_AutogradCtx", ctx).saved_tensors
    return _OP_RATIONAL_BWD(ab, grad.float(), False), None  # noqa: FBT003


_OP_RATIONAL_FWD = cast(
    "Callable[[Tensor, bool], Tensor]",
    _register_custom_op(
        "aro::rational_swiglu_packed_fwd",
        _impl_rational_swiglu_fwd,
        _fake_rational_swiglu_fwd,
        bwd_impl=_bwd_rational_swiglu,
        setup_ctx=_setup_rational_swiglu,
    ),
)


def rational_swiglu_packed(ab: Tensor) -> Tensor:
    """Compute `(a * rational_sigmoid(a)) * b`, saving only packed inputs on Stage 2b CUDA."""
    if (
        _can_use_triton_fp32_cuda(ab)
        and ab.ndim > 0
        and ab.numel() > 0
        and ab.shape[-1] % 2 == 0
        and ab.is_contiguous()
    ):  # pragma: no cover
        return _OP_RATIONAL_FWD(ab, False)  # noqa: FBT003
    a, b = ab.chunk(2, dim=-1)
    return (a * rational_sigmoid(a)) * b


class _BF16RationalFFN(torch.autograd.Function):  # pragma: no cover
    """Fused BF16-activation rational SwiGLU FFN keeping master weight and input grads in FP32."""

    @staticmethod
    @override
    def forward(ctx: _AutogradCtx, x: Tensor, w12: Tensor, w3: Tensor) -> Tensor:
        _require_fp32_reduction(x)
        x16, w12_16, w3_16 = x.bfloat16(), w12.bfloat16(), w3.bfloat16()
        ab = torch.mm(x16, w12_16.T)
        hidden = _OP_RATIONAL_FWD(ab, True)  # noqa: FBT003
        ctx.save_for_backward(x16, w12_16, w3_16, ab, hidden)
        return torch.mm(hidden, w3_16.T)

    @staticmethod
    @override
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x16, w12_16, w3_16, ab, hidden = ctx.saved_tensors
        dy = grad_outputs[0].bfloat16()
        dh = torch.mm(dy, w3_16)
        dab = _OP_RATIONAL_BWD(ab, dh, True)  # noqa: FBT003
        return _bf16_mm(dab, w12_16), _bf16_mm(dab.T, x16), _bf16_mm(dy.T, hidden)


def try_bf16_rational_ffn(x: Tensor, w12: Tensor, w3: Tensor) -> Tensor | None:
    """Use fused stores only on the opt-in Stage 2b mixed projection path."""
    if not _can_use_triton_fp32_cuda(x) or x.numel() == 0 or w12.shape[0] == 0 or w12.shape[0] % 2:
        return None
    if w12.dtype != torch.float32 or w3.dtype != torch.float32:  # pragma: no cover
        raise ValueError("Selective BF16 requires FP32 inputs and master weights")
    flat = x.reshape(-1, x.shape[-1])  # pragma: no cover
    if (
        hopper_fp8_safe_enabled()
        and can_use_fp8_gemm(flat.shape[0], w12.shape[0], flat.shape[1], flat.device)
        and can_use_fp8_gemm(flat.shape[0], w3.shape[0], w3.shape[1], flat.device)
    ):  # pragma: no cover
        out = fp8_rational_ffn(
            flat,
            w12,
            w3,
            swiglu_fwd=_OP_RATIONAL_FWD,
            swiglu_bwd=_OP_RATIONAL_BWD,
        )
        return out.view(*x.shape[:-1], w3.shape[0])
    out = cast("Callable[..., Tensor]", _BF16RationalFFN.apply)(flat, w12, w3)  # pragma: no cover
    return out.view(*x.shape[:-1], w3.shape[0])  # pragma: no cover


# ---------------------------------------------------------------------------
# Fused register-resident FP32 geometric channel projections (zero cutlass_80)
# ---------------------------------------------------------------------------


def _impl_channel_proj_fwd(weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
    _record_triton_launch("channel_proj_fwd")
    return launch_channel_proj_fwd(weight, x)


def _fake_channel_proj_fwd(weight: Tensor, x: Tensor) -> Tensor:  # pragma: no cover
    return x.new_empty((*x.shape[:-2], weight.shape[0], x.shape[-1]))


def _impl_channel_proj_bwd(  # pragma: no cover
    weight: torch.Tensor, x: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    _record_triton_launch("channel_proj_bwd")
    return launch_channel_proj_bwd(weight, x, grad_out)


def _fake_channel_proj_bwd(
    weight: Tensor, x: Tensor, grad_out: Tensor
) -> tuple[Tensor, Tensor]:  # pragma: no cover
    _ = grad_out
    return weight.new_empty(weight.shape), x.new_empty(x.shape)


_OP_CHANNEL_PROJ_BWD = cast(
    "Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]",
    _register_custom_op("aro::channel_proj_bwd", _impl_channel_proj_bwd, _fake_channel_proj_bwd),
)


def _setup_channel_proj(ctx: object, inputs: tuple[Tensor, Tensor], output: Tensor) -> None:  # pragma: no cover
    _ = output
    cast("_AutogradCtx", ctx).save_for_backward(inputs[0], inputs[1])


def _bwd_channel_proj(ctx: object, grad_out: Tensor) -> tuple[Tensor, Tensor]:  # pragma: no cover
    weight, x = cast("_AutogradCtx", ctx).saved_tensors
    return _OP_CHANNEL_PROJ_BWD(weight, x, grad_out)


_OP_CHANNEL_PROJ_FWD = cast(
    "Callable[[Tensor, Tensor], Tensor]",
    _register_custom_op(
        "aro::channel_proj_fwd",
        _impl_channel_proj_fwd,
        _fake_channel_proj_fwd,
        setup_ctx=_setup_channel_proj,
        bwd_impl=_bwd_channel_proj,
    ),
)


def try_fused_channel_proj(weight: Tensor, x: Tensor) -> Tensor | None:
    """Use register-resident FP32 Triton channel projection on Stage 2b CUDA."""
    if _can_use_triton_fp32_cuda(x) and can_use_channel_proj_triton(weight, x):  # pragma: no cover
        return _OP_CHANNEL_PROJ_FWD(weight, x)
    return None


def _impl_anchor_project_uv_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    x: torch.Tensor,
    starts: torch.Tensor,
    w_uv: torch.Tensor,
    n_metric_heads: int,
    metric_head_ch: int,
    n_heads: int,
    head_ch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _record_triton_launch("anchor_project_uv_fwd")
    return launch_anchor_project_uv_fwd(
        x, starts, w_uv, n_metric_heads, metric_head_ch, n_heads, head_ch
    )


def _fake_anchor_project_uv_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    n_metric_heads: int,
    metric_head_ch: int,
    n_heads: int,
    head_ch: int,
) -> tuple[Tensor, Tensor]:
    _ = starts, w_uv
    batch, seq_len, _, dim_n = x.shape
    return (
        x.new_empty((batch, n_metric_heads, seq_len, metric_head_ch * dim_n)),
        x.new_empty((batch, n_heads, seq_len, head_ch * dim_n)),
    )


def _impl_anchor_project_uv_bwd(  # pragma: no cover
    x: torch.Tensor,
    starts: torch.Tensor,
    w_uv: torch.Tensor,
    g_u_flat: torch.Tensor,
    g_v_flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _record_triton_launch("anchor_project_uv_bwd")
    return launch_anchor_project_uv_bwd(x, starts, w_uv, g_u_flat, g_v_flat)


def _fake_anchor_project_uv_bwd(  # pragma: no cover
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    g_u_flat: Tensor,
    g_v_flat: Tensor,
) -> tuple[Tensor, Tensor]:
    _ = starts, g_u_flat, g_v_flat
    return x.new_empty(x.shape), w_uv.new_empty(w_uv.shape)


_OP_ANCHOR_PROJ_UV_BWD = cast(
    "Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]",
    _register_custom_op(
        "aro::anchor_project_uv_bwd", _impl_anchor_project_uv_bwd, _fake_anchor_project_uv_bwd
    ),
)


def _setup_anchor_project_uv(
    ctx: object, inputs: tuple[object, ...], output: tuple[Tensor, Tensor]
) -> None:  # pragma: no cover
    _ = output
    x, starts, w_uv = cast("tuple[Tensor, Tensor, Tensor]", inputs[:3])
    cast("_AutogradCtx", ctx).save_for_backward(x, starts, w_uv)


def _bwd_anchor_project_uv(  # pragma: no cover
    ctx: object, g_u_flat: Tensor, g_v_flat: Tensor
) -> tuple[Tensor, None, Tensor, None, None, None, None]:
    x, starts, w_uv = cast("_AutogradCtx", ctx).saved_tensors
    g_x, g_w_uv = _OP_ANCHOR_PROJ_UV_BWD(x, starts, w_uv, g_u_flat, g_v_flat)
    return g_x, None, g_w_uv, None, None, None, None


_OP_ANCHOR_PROJ_UV_FWD = cast(
    "Callable[[Tensor, Tensor, Tensor, int, int, int, int], tuple[Tensor, Tensor]]",
    _register_custom_op(
        "aro::anchor_project_uv_fwd",
        _impl_anchor_project_uv_fwd,
        _fake_anchor_project_uv_fwd,
        setup_ctx=_setup_anchor_project_uv,
        bwd_impl=_bwd_anchor_project_uv,
    ),
)


def try_fused_anchor_project_uv(  # noqa: PLR0913
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    *,
    n_metric_heads: int,
    metric_head_ch: int,
    n_heads: int,
    head_ch: int,
) -> tuple[Tensor, Tensor] | None:
    """Use fused anchor + UV projection + head-layout store on Stage 2b CUDA."""
    if _can_use_triton_fp32_cuda(x) and can_use_anchor_project_uv_triton(
        x, w_uv, n_metric_heads, metric_head_ch, n_heads, head_ch
    ):  # pragma: no cover
        return _OP_ANCHOR_PROJ_UV_FWD(
            x, starts, w_uv, n_metric_heads, metric_head_ch, n_heads, head_ch
        )
    return None


def _impl_combine_spatial_out_fwd(  # pragma: no cover
    x: torch.Tensor,
    v_agg_flat: torch.Tensor,
    w_out: torch.Tensor,
    res_alpha: torch.Tensor,
) -> torch.Tensor:
    _record_triton_launch("combine_spatial_out_fwd")
    return launch_combine_spatial_out_fwd(x, v_agg_flat, w_out, res_alpha)


def _fake_combine_spatial_out_fwd(  # pragma: no cover
    x: Tensor, v_agg_flat: Tensor, w_out: Tensor, res_alpha: Tensor
) -> Tensor:
    _ = v_agg_flat, w_out, res_alpha
    return x.new_empty(x.shape)


def _impl_combine_spatial_out_bwd(  # pragma: no cover
    v_agg_flat: torch.Tensor,
    w_out: torch.Tensor,
    res_alpha: torch.Tensor,
    g_x_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _record_triton_launch("combine_spatial_out_bwd")
    return launch_combine_spatial_out_bwd(v_agg_flat, w_out, res_alpha, g_x_out)


def _fake_combine_spatial_out_bwd(  # pragma: no cover
    v_agg_flat: Tensor, w_out: Tensor, res_alpha: Tensor, g_x_out: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    _ = g_x_out
    return (
        v_agg_flat.new_empty(v_agg_flat.shape),
        w_out.new_empty(w_out.shape),
        res_alpha.new_empty(res_alpha.shape),
    )


_OP_COMBINE_SPATIAL_OUT_BWD = cast(
    "Callable[[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::combine_spatial_out_bwd",
        _impl_combine_spatial_out_bwd,
        _fake_combine_spatial_out_bwd,
    ),
)


def _setup_combine_spatial_out(
    ctx: object, inputs: tuple[Tensor, Tensor, Tensor, Tensor], output: Tensor
) -> None:  # pragma: no cover
    _ = output
    cast("_AutogradCtx", ctx).save_for_backward(inputs[1], inputs[2], inputs[3])


def _bwd_combine_spatial_out(  # pragma: no cover
    ctx: object, g_x_out: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    v_agg_flat, w_out, res_alpha = cast("_AutogradCtx", ctx).saved_tensors
    g_v, g_w, g_alpha = _OP_COMBINE_SPATIAL_OUT_BWD(v_agg_flat, w_out, res_alpha, g_x_out)
    return g_x_out, g_v, g_w, g_alpha


_OP_COMBINE_SPATIAL_OUT_FWD = cast(
    "Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]",
    _register_custom_op(
        "aro::combine_spatial_out_fwd",
        _impl_combine_spatial_out_fwd,
        _fake_combine_spatial_out_fwd,
        setup_ctx=_setup_combine_spatial_out,
        bwd_impl=_bwd_combine_spatial_out,
    ),
)


def try_fused_combine_spatial_out(
    x: Tensor, v_agg_flat: Tensor, w_out: Tensor, res_alpha: Tensor
) -> Tensor | None:
    """Use fused head-unpermute + w_out channel projection + residual add on Stage 2b CUDA."""
    if (
        _can_use_triton_fp32_cuda(x)
        and res_alpha.dtype == torch.float32
        and res_alpha.ndim == 0
        and can_use_combine_spatial_out_triton(x, v_agg_flat, w_out)
    ):  # pragma: no cover
        return _OP_COMBINE_SPATIAL_OUT_FWD(x, v_agg_flat, w_out, res_alpha)
    return None
