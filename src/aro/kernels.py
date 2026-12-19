"""Strict IEEE-754 opt-in Stage 2b kernels and exact analytic-backward custom ops for ARO.

Provides explicit runtime-mode separation (`ARORuntimeMode = 'reference' | 'stage2b'`, defaulting
to `'reference'` so archived Priority 3 arithmetic and unfused AdamW remain intact unless opted
in) plus strict-FP32 accelerations with zero transcendental ops in pure-forward kernels,
exact tie-aware analytic backwards, and automatic pure-PyTorch fallbacks for CPU, FP64, and
ATen dispatch auditing (`TorchDispatchMode`):

  1. `StrictFusedAdamW`: drop-in `torch.optim.AdamW` subclass executing multi-tensor Triton
     decoupled AdamW using IEEE `tl.fma` matching PyTorch CUDA unfused `_multi_tensor_adam`.
  2. `alg_swiglu_packed`: Inductor-fusible packed `(a * alg_sigmoid(a)) * b`.
  3. `fused_alg_gap_weights_and_stats`: register-resident algebraic sec. 13 gap weights plus
     optional `(mean_d, mean_d2)` without materializing `(B, H, L, L)` `d_hat = safe_sqrt(d2_hat)`.
  4. `fused_vocab_alg_gap_nll`: tiled vocabulary squared-distance + algebraic-gap NLL loss
     (loss-only `tl.log`) without materializing `(B, L, V)` distance/gap/gradient intermediates.
  5. `exact_pairwise_dist_sq`: cancellation-free direct `sum_d (q_id - k_jd)^2` (forward &
     backward) eliminating `q^2 + k^2 - 2 q^T k` precision loss at exact witness matches.
  6. `rational_swiglu_packed`: Horner gate with a recomputing analytic backward.
"""

from __future__ import annotations

import contextvars
import importlib
import itertools
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast, final, override

import torch

from aro._triton_ops import (
    ADAMW_BLOCK_SIZE,
    FAST_HOPPER,
    LOSS_ONLY_TRITON_KERNEL_NAMES,
    PURE_FORWARD_TRITON_KERNEL_NAMES,
    audit_triton_kernel_sources,
    hopper_staged,
    launch_affine_overwrite_weights_bwd,
    launch_affine_overwrite_weights_fwd,
    launch_alg_gap_weights_stats_bwd,
    launch_alg_gap_weights_stats_fwd,
    launch_causal_prefix_mean_d2_bwd,
    launch_causal_prefix_mean_d2_fwd,
    launch_exact_pairwise_dist_sq_bwd,
    launch_exact_pairwise_dist_sq_fwd,
    launch_flash_alg_attn_bwd,
    launch_flash_alg_attn_fwd,
    launch_geom_equiv_block_bwd,
    launch_geom_equiv_block_fwd,
    launch_rational_swiglu_packed,
    launch_readout_mm,
    launch_segment_scan,
    launch_strict_adamw,
    launch_vocab_alg_gap_nll_bwd,
    launch_vocab_alg_gap_nll_fwd,
    pack_readout,
    triton_available,
)
from aro._triton_ops import (
    audit_triton_ast_for_transcendentals as _audit_triton_ast_for_transcendentals,
)
from aro.geometry import (
    alg_gap_nll,
    alg_gap_weights_and_min,
    alg_sigmoid,
    cached_arange_1,
    cached_causal_mask,
    cached_pos0_mask,
    cached_valid_past_mask,
    causal_prefix_rms_scale,
    pairwise_point_dist_sq,
    rational_sigmoid,
    safe_div,
    safe_sqrt,
    work_float_dtype,
)

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable, Generator, Iterable, Sequence
    from contextlib import AbstractContextManager

    from torch import Tensor

type ARORuntimeMode = Literal["reference", "stage2b"]
type GapMaskMode = Literal["none", "causal", "strict_past"]

STAGE2B_PURE_FORWARD_CUSTOM_OPS: tuple[str, ...] = (
    "aro::segment_scan",
    "aro::rational_swiglu_packed_fwd",
    "aro::alg_gap_weights_stats_fwd",
    "aro::causal_prefix_mean_d2_fwd",
    "aro::geom_equiv_block_fwd",
    "aro::flash_alg_attn_fwd",
    "aro::exact_pairwise_dist_sq_fwd",
    "aro::affine_overwrite_weights_fwd",
)
STAGE2B_LOSS_ONLY_CUSTOM_OPS: tuple[str, ...] = ("aro::vocab_alg_gap_nll_fwd", "aro::panel_loss")

_RUNTIME_MODE: contextvars.ContextVar[ARORuntimeMode] = contextvars.ContextVar(
    "aro_runtime_mode", default="reference"
)
_FAST_DIST_BWD: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_fast_dist_bwd", default=False
)
_PREFIX_SCAN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_prefix_scan", default=True
)
_FLASH_ALG_ATTN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_flash_alg_attn", default=False
)
_GEOM_BLOCK_FUSION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_geom_block_fusion", default=False
)
_BF16_ATTN_SV: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aro_bf16_attn_sv", default=False
)
_TRITON_LAUNCH_COUNTS: dict[str, int] = {
    "rational_swiglu_fwd": 0,
    "rational_swiglu_bwd": 0,
    "alg_gap_fwd": 0,
    "alg_gap_bwd": 0,
    "causal_prefix_scale_fwd": 0,
    "causal_prefix_scale_bwd": 0,
    "geom_block_fwd": 0,
    "geom_block_bwd": 0,
    "flash_alg_attn_fwd": 0,
    "flash_alg_attn_bwd": 0,
    "vocab_nll_fwd": 0,
    "vocab_nll_bwd": 0,
    "exact_dist_fwd": 0,
    "exact_dist_bwd": 0,
    "exact_dist_bwd_fast": 0,
    "affine_ow_fwd": 0,
    "affine_ow_bwd": 0,
    "strict_adamw": 0,
}
_INT_TARGET_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8}
)
_MIN_PAIRWISE_NDIM = 3
_MIN_VOCAB_NDIM = 2
_MASK_MODE_TO_INT: dict[GapMaskMode, int] = {
    "none": 0,
    "causal": 1,
    "strict_past": 2,
}
_FALLBACK_DIST_CHUNK_ELEMS = 8_000_000

_TORCH_C_MOD = importlib.import_module("torch._C")
_INCREMENT_VERSION_FN = cast(
    "Callable[[Iterable[Tensor]], None]",
    _TORCH_C_MOD._increment_version,  # noqa: SLF001
)
_BROADCAST_SHAPES_FN = cast(
    "Callable[..., tuple[int, ...]]",
    getattr(torch, "broadcast_shapes"),  # noqa: B009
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


class _GapBwdCtx(_AutogradCtx, Protocol):
    rows_per_head: int
    log2_power: int
    mask_mode: int
    compute_stats: bool


class _DistanceBwdCtx(_AutogradCtx, Protocol):
    causal: bool


class _VocabBwdCtx(_AutogradCtx, Protocol):
    log2_power: int
    norm_bias_lambda: float


class _AffineBwdCtx(_AutogradCtx, Protocol):
    rows_per_head: int


class _GeomBlockBwdCtx(_AutogradCtx, Protocol):
    has_dg: bool


class _FlashAlgAttnBwdCtx(_AutogradCtx, Protocol):
    log2_power: int
    use_bipolar: bool
    use_subquad_time: bool
    bf16_sv: bool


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


def set_aro_runtime_mode(mode: ARORuntimeMode) -> None:
    """Set the active ARO execution mode for the current execution context."""
    _ = _RUNTIME_MODE.set(mode)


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
    return FAST_HOPPER.get() and get_aro_runtime_mode() == "stage2b"


@contextmanager
def fast_hopper_mode() -> Generator[None]:
    """Scope mixed training to model compilation, optimizer construction and updates.

    Backend flags are process-wide. Use a dedicated training process and leave
    this scope before strict evaluation. Model and optimizer storage stays FP32.
    """
    precision = torch.get_float32_matmul_precision()
    matmul = torch.backends.cuda.matmul
    reduced = matmul.allow_bf16_reduced_precision_reduction
    tf32 = torch.backends.cudnn.allow_tf32
    env = {"TRITON_DEFAULT_FP_FUSION": "1", "TORCHINDUCTOR_NUMERICS": "default"}
    saved = {key: os.environ.get(key) for key in env}
    config = importlib.import_module("torch._inductor.config")
    patch = cast("Callable[[dict[str, object]], AbstractContextManager[object]]", config.patch)
    token = FAST_HOPPER.set(True)
    try:
        os.environ.update(env)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        matmul.allow_bf16_reduced_precision_reduction = False
        with (
            patch({"numerics": "default", "triton.enable_fp_fusion": True}),
            aro_runtime_mode("stage2b"),
            fast_dist_bwd_mode(),
            flash_alg_attn_mode(),
            bf16_attn_sv_mode(),
            prefix_scan_mode(),
            geom_block_fusion_mode(enabled=True),
        ):
            yield
    finally:
        FAST_HOPPER.reset(token)
        torch.set_float32_matmul_precision(precision)
        matmul.allow_bf16_reduced_precision_reduction = reduced
        torch.backends.cudnn.allow_tf32 = tf32
        for key, value in saved.items():
            if value is None:
                _ = os.environ.pop(key, None)
            else:
                os.environ[key] = value


def get_fast_dist_bwd() -> bool:
    """Return whether opt-in centered-GEMM distance backward is active."""
    return _FAST_DIST_BWD.get()


def set_fast_dist_bwd(enabled: bool) -> None:  # noqa: FBT001
    """Enable or disable opt-in centered-GEMM distance backward (reference keeps compensated)."""
    _ = _FAST_DIST_BWD.set(enabled)


@contextmanager
def fast_dist_bwd_mode(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Temporarily toggle centered-GEMM distance backward."""
    token = _FAST_DIST_BWD.set(enabled)
    try:
        yield
    finally:
        _FAST_DIST_BWD.reset(token)


def get_prefix_scan() -> bool:
    """Return whether O(L) causal prefix RMS scale scan is enabled in Stage 2b."""
    return _PREFIX_SCAN.get()


def set_prefix_scan(enabled: bool) -> None:  # noqa: FBT001
    """Enable or disable O(L) causal prefix RMS scale scan in Stage 2b."""
    _ = _PREFIX_SCAN.set(enabled)


@contextmanager
def prefix_scan_mode(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Temporarily toggle O(L) causal prefix RMS scale scan."""
    token = _PREFIX_SCAN.set(enabled)
    try:
        yield
    finally:
        _PREFIX_SCAN.reset(token)


def get_flash_alg_attn() -> bool:
    """Return whether 2-pass tiled SRAM Flash-Algebraic attention is enabled in Stage 2b."""
    return _FLASH_ALG_ATTN.get()


def set_flash_alg_attn(enabled: bool) -> None:  # noqa: FBT001
    """Enable or disable 2-pass tiled SRAM Flash-Algebraic attention in Stage 2b."""
    _ = _FLASH_ALG_ATTN.set(enabled)


@contextmanager
def flash_alg_attn_mode(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Temporarily toggle 2-pass tiled SRAM Flash-Algebraic attention."""
    token = _FLASH_ALG_ATTN.set(enabled)
    try:
        yield
    finally:
        _FLASH_ALG_ATTN.reset(token)


def get_geom_block_fusion() -> bool:
    """Return whether fused Triton `GeometricEquivariantBlock` is enabled in Stage 2b."""
    return _GEOM_BLOCK_FUSION.get()


def set_geom_block_fusion(enabled: bool) -> None:  # noqa: FBT001
    """Enable or disable fused Triton `GeometricEquivariantBlock` in Stage 2b."""
    _ = _GEOM_BLOCK_FUSION.set(enabled)


@contextmanager
def geom_block_fusion_mode(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Temporarily toggle fused Triton `GeometricEquivariantBlock`."""
    token = _GEOM_BLOCK_FUSION.set(enabled)
    try:
        yield
    finally:
        _GEOM_BLOCK_FUSION.reset(token)


def get_bf16_attn_sv() -> bool:
    """Return whether BF16 Tensor Core scalar attention value aggregation is enabled."""
    return _BF16_ATTN_SV.get()


def set_bf16_attn_sv(enabled: bool) -> None:  # noqa: FBT001
    """Enable or disable BF16 Tensor Core scalar attention value aggregation."""
    _ = _BF16_ATTN_SV.set(enabled)


@contextmanager
def bf16_attn_sv_mode(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Temporarily toggle BF16 Tensor Core scalar attention value aggregation."""
    token = _BF16_ATTN_SV.set(enabled)
    try:
        yield
    finally:
        _BF16_ATTN_SV.reset(token)


def triton_kernels_available() -> bool:
    """Return whether Triton GPU kernels can execute in this Python environment."""
    return triton_available()


def stage2b_kernels_enabled() -> bool:
    """Return whether opt-in Stage 2b Triton kernels are active and available."""
    return get_aro_runtime_mode() == "stage2b" and triton_available()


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


@dataclass(frozen=True, slots=True)
class Stage2bKernelAuditReport:
    """Executed-path audit of Stage 2b custom ops and pure-forward Triton kernel ASTs."""

    pure_forward_custom_ops: tuple[str, ...]
    loss_only_custom_ops: tuple[str, ...]
    pure_forward_triton_kernels: tuple[str, ...]
    loss_only_triton_kernels: tuple[str, ...]
    kernel_violations: dict[str, tuple[str, ...]]
    passed: bool


def audit_triton_ast_for_transcendentals(tree: ast.AST) -> tuple[str, ...]:
    """Return sorted prohibited transcendental/FMA calls found in a parsed Triton AST."""
    return _audit_triton_ast_for_transcendentals(tree)


def audit_stage2b_forward_kernels() -> Stage2bKernelAuditReport:
    """Audit Stage 2b custom-op inventory and pure-forward Triton kernel ASTs."""
    violations = audit_triton_kernel_sources()
    passed = all(len(v) == 0 for v in violations.values()) and (
        tuple(violations.keys()) == PURE_FORWARD_TRITON_KERNEL_NAMES
    )
    return Stage2bKernelAuditReport(
        pure_forward_custom_ops=STAGE2B_PURE_FORWARD_CUSTOM_OPS,
        loss_only_custom_ops=STAGE2B_LOSS_ONLY_CUSTOM_OPS,
        pure_forward_triton_kernels=PURE_FORWARD_TRITON_KERNEL_NAMES,
        loss_only_triton_kernels=LOSS_ONLY_TRITON_KERNEL_NAMES,
        kernel_violations=violations,
        passed=passed,
    )


def is_non_compiler_dispatch_active() -> bool:  # pragma: no cover
    """Return True when a user `TorchDispatchMode` (e.g. pure-op audit) is active outside compile."""
    if torch.compiler.is_compiling():
        return False
    return _GET_CURRENT_DISPATCH_MODE() is not None


def _can_use_triton_fp32_cuda(tensor: Tensor) -> bool:
    """Return whether `tensor` is eligible for strict-FP32 Stage 2b CUDA Triton execution."""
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


def _impl_alg_gap_weights_stats_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    d2_2d: torch.Tensor,
    beta_1d: torch.Tensor,
    rows_per_head: int,
    log2_power: int,
    mask_mode: int,
    compute_stats: bool,  # noqa: FBT001
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _record_triton_launch("alg_gap_fwd")
    return launch_alg_gap_weights_stats_fwd(
        d2_2d.contiguous(),
        beta_1d.contiguous(),
        rows_per_head=rows_per_head,
        log2_power=log2_power,
        mask_mode=mask_mode,
        compute_stats=compute_stats,
    )


def _fake_alg_gap_weights_stats_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    d2_2d: Tensor,
    beta_1d: Tensor,
    rows_per_head: int,
    log2_power: int,
    mask_mode: int,
    compute_stats: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = (beta_1d, rows_per_head, log2_power, mask_mode)
    n_rows = d2_2d.shape[0]
    stat_n = n_rows if compute_stats else 0
    return (
        d2_2d.new_empty(d2_2d.shape),
        d2_2d.new_empty((n_rows,)),
        d2_2d.new_empty((stat_n,)),
        d2_2d.new_empty((stat_n,)),
    )


def _impl_alg_gap_weights_stats_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    d2_2d: torch.Tensor,
    beta_1d: torch.Tensor,
    alpha_2d: torch.Tensor,
    d2_min_1d: torch.Tensor,
    g_alpha: torch.Tensor,
    g_d2_min: torch.Tensor,
    g_mean_d: torch.Tensor,
    g_mean_d2: torch.Tensor,
    rows_per_head: int,
    log2_power: int,
    mask_mode: int,
    compute_stats: bool,  # noqa: FBT001
    has_g_min: bool,  # noqa: FBT001
    has_g_md: bool,  # noqa: FBT001
    has_g_md2: bool,  # noqa: FBT001
) -> tuple[torch.Tensor, torch.Tensor]:
    _record_triton_launch("alg_gap_bwd")
    return launch_alg_gap_weights_stats_bwd(
        (d2_2d.contiguous(), beta_1d.contiguous(), alpha_2d.contiguous(), d2_min_1d.contiguous()),
        (
            g_alpha,
            g_d2_min if has_g_min else None,
            g_mean_d if has_g_md else None,
            g_mean_d2 if has_g_md2 else None,
        ),
        (rows_per_head, log2_power, mask_mode, compute_stats),
    )


def _fake_alg_gap_weights_stats_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    d2_2d: Tensor,
    beta_1d: Tensor,
    alpha_2d: Tensor,
    d2_min_1d: Tensor,
    g_alpha: Tensor,
    g_d2_min: Tensor,
    g_mean_d: Tensor,
    g_mean_d2: Tensor,
    rows_per_head: int,
    log2_power: int,
    mask_mode: int,
    compute_stats: bool,  # noqa: FBT001
    has_g_min: bool,  # noqa: FBT001
    has_g_md: bool,  # noqa: FBT001
    has_g_md2: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor]:
    _ = (
        alpha_2d,
        d2_min_1d,
        g_alpha,
        g_d2_min,
        g_mean_d,
        g_mean_d2,
        rows_per_head,
        log2_power,
        mask_mode,
        compute_stats,
        has_g_min,
        has_g_md,
        has_g_md2,
    )
    return d2_2d.new_empty(d2_2d.shape), beta_1d.new_empty(beta_1d.shape)


_OP_ALG_GAP_BWD = cast(
    "Callable[..., tuple[Tensor, Tensor]]",
    _register_custom_op(
        "aro::alg_gap_weights_stats_bwd",
        _impl_alg_gap_weights_stats_bwd,
        _fake_alg_gap_weights_stats_bwd,
    ),
)


def _setup_alg_gap_weights_stats(  # pragma: no cover
    ctx: object,
    inputs: tuple[Tensor, Tensor, int, int, int, bool],
    output: tuple[Tensor, Tensor, Tensor, Tensor],
) -> None:
    d2_2d, beta_1d, rows_per_head, log2_power, mask_mode, compute_stats = inputs
    alpha_2d, d2_min_1d, _, _ = output
    typed_ctx = cast("_GapBwdCtx", ctx)
    typed_ctx.save_for_backward(d2_2d, beta_1d, alpha_2d, d2_min_1d)
    typed_ctx.rows_per_head = rows_per_head
    typed_ctx.log2_power = log2_power
    typed_ctx.mask_mode = mask_mode
    typed_ctx.compute_stats = compute_stats


def _bwd_alg_gap_weights_stats(  # pragma: no cover
    ctx: object,
    g_alpha: Tensor | None,
    g_d2_min: Tensor | None,
    g_mean_d: Tensor | None,
    g_mean_d2: Tensor | None,
) -> tuple[Tensor, Tensor, None, None, None, None]:
    typed_ctx = cast("_GapBwdCtx", ctx)
    d2_2d, beta_1d, alpha_2d, d2_min_1d = typed_ctx.saved_tensors
    eff_ga = torch.zeros_like(alpha_2d) if g_alpha is None else g_alpha
    g_d2, g_beta = _OP_ALG_GAP_BWD(
        d2_2d,
        beta_1d,
        alpha_2d,
        d2_min_1d,
        eff_ga,
        d2_min_1d if g_d2_min is None else g_d2_min,
        d2_min_1d if g_mean_d is None else g_mean_d,
        d2_min_1d if g_mean_d2 is None else g_mean_d2,
        typed_ctx.rows_per_head,
        typed_ctx.log2_power,
        typed_ctx.mask_mode,
        typed_ctx.compute_stats,
        g_d2_min is not None,
        g_mean_d is not None,
        g_mean_d2 is not None,
    )
    return g_d2, g_beta, None, None, None, None


_OP_ALG_GAP_FWD = cast(
    "Callable[[Tensor, Tensor, int, int, int, bool], tuple[Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::alg_gap_weights_stats_fwd",
        _impl_alg_gap_weights_stats_fwd,
        _fake_alg_gap_weights_stats_fwd,
        bwd_impl=_bwd_alg_gap_weights_stats,
        setup_ctx=_setup_alg_gap_weights_stats,
    ),
)


def _impl_vocab_alg_gap_nll_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    dot_2d: torch.Tensor,
    p_sq_1d: torch.Tensor,
    e_sq_1d: torch.Tensor,
    denom_0d: torch.Tensor,
    targets_1d: torch.Tensor,
    gamma_0d: torch.Tensor,
    log2_power: int,
    norm_bias_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _record_triton_launch("vocab_nll_fwd")
    return launch_vocab_alg_gap_nll_fwd(
        (
            dot_2d.contiguous(),
            p_sq_1d.contiguous(),
            e_sq_1d.contiguous(),
            denom_0d.reshape(()).contiguous(),
            targets_1d.contiguous(),
            gamma_0d.reshape(()).contiguous(),
        ),
        log2_power=log2_power,
        norm_bias_lambda=norm_bias_lambda,
    )


def _fake_vocab_alg_gap_nll_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    dot_2d: Tensor,
    p_sq_1d: Tensor,
    e_sq_1d: Tensor,
    denom_0d: Tensor,
    targets_1d: Tensor,
    gamma_0d: Tensor,
    log2_power: int,
    norm_bias_lambda: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = (p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d, log2_power, norm_bias_lambda)
    n_rows = dot_2d.shape[0]
    return (
        dot_2d.new_empty(()),
        dot_2d.new_empty((n_rows,)),
        dot_2d.new_empty((n_rows,)),
        dot_2d.new_empty((n_rows,)),
    )


def _impl_vocab_alg_gap_nll_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    dot_2d: torch.Tensor,
    p_sq_1d: torch.Tensor,
    e_sq_1d: torch.Tensor,
    denom_0d: torch.Tensor,
    targets_1d: torch.Tensor,
    gamma_0d: torch.Tensor,
    d2_min: torch.Tensor,
    z_out: torch.Tensor,
    k_min: torch.Tensor,
    g_out: torch.Tensor,
    log2_power: int,
    norm_bias_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _record_triton_launch("vocab_nll_bwd")
    return launch_vocab_alg_gap_nll_bwd(
        (
            dot_2d.contiguous(),
            p_sq_1d.contiguous(),
            e_sq_1d.contiguous(),
            denom_0d.reshape(()).contiguous(),
            targets_1d.contiguous(),
            gamma_0d.reshape(()).contiguous(),
            d2_min.contiguous(),
            z_out.contiguous(),
            k_min.contiguous(),
        ),
        g_out,
        log2_power=log2_power,
        norm_bias_lambda=norm_bias_lambda,
    )


def _fake_vocab_alg_gap_nll_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    dot_2d: Tensor,
    p_sq_1d: Tensor,
    e_sq_1d: Tensor,
    denom_0d: Tensor,
    targets_1d: Tensor,
    gamma_0d: Tensor,
    d2_min: Tensor,
    z_out: Tensor,
    k_min: Tensor,
    g_out: Tensor,
    log2_power: int,
    norm_bias_lambda: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (targets_1d, d2_min, z_out, k_min, g_out, log2_power, norm_bias_lambda)
    return (
        dot_2d.new_empty(dot_2d.shape),
        p_sq_1d.new_empty(p_sq_1d.shape),
        e_sq_1d.new_empty(e_sq_1d.shape),
        denom_0d.new_empty(denom_0d.shape),
        gamma_0d.new_empty(gamma_0d.shape),
    )


_OP_VOCAB_NLL_BWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::vocab_alg_gap_nll_bwd", _impl_vocab_alg_gap_nll_bwd, _fake_vocab_alg_gap_nll_bwd
    ),
)


def _setup_vocab_alg_gap_nll(  # pragma: no cover
    ctx: object,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, float],
    output: tuple[Tensor, Tensor, Tensor, Tensor],
) -> None:
    dot_2d, p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d, log2_power, norm_bias_lambda = inputs
    _, d2_min, z_out, k_min = output
    typed_ctx = cast("_VocabBwdCtx", ctx)
    typed_ctx.save_for_backward(
        dot_2d, p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d, d2_min, z_out, k_min
    )
    typed_ctx.log2_power = log2_power
    typed_ctx.norm_bias_lambda = norm_bias_lambda


def _bwd_vocab_alg_gap_nll(  # pragma: no cover
    ctx: object,
    g_loss: Tensor,
    _g_d2_min: Tensor | None,
    _g_z: Tensor | None,
    _g_k: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, None, Tensor, None, None]:
    typed_ctx = cast("_VocabBwdCtx", ctx)
    dot_2d, p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d, d2_min, z_out, k_min = (
        typed_ctx.saved_tensors
    )
    g_dot, g_p_sq, g_e_sq, g_denom, g_gamma = _OP_VOCAB_NLL_BWD(
        dot_2d,
        p_sq_1d,
        e_sq_1d,
        denom_0d,
        targets_1d,
        gamma_0d,
        d2_min,
        z_out,
        k_min,
        g_loss,
        typed_ctx.log2_power,
        typed_ctx.norm_bias_lambda,
    )
    return (
        g_dot,
        g_p_sq,
        g_e_sq,
        g_denom.reshape_as(denom_0d),
        None,
        g_gamma.reshape_as(gamma_0d),
        None,
        None,
    )


_OP_VOCAB_NLL_FWD = cast(
    "Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, float], tuple[Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::vocab_alg_gap_nll_fwd",
        _impl_vocab_alg_gap_nll_fwd,
        _fake_vocab_alg_gap_nll_fwd,
        bwd_impl=_bwd_vocab_alg_gap_nll,
        setup_ctx=_setup_vocab_alg_gap_nll,
    ),
)


def exact_pairwise_dist_sq_bwd_centered_ref(
    q_3d: Tensor,
    k_3d: Tensor,
    grad_out: Tensor,
) -> tuple[Tensor, Tensor]:
    """Legacy centered-BMM backward retained as a benchmark and numerical diagnostic reference."""
    center = 0.5 * (q_3d.mean(dim=1, keepdim=True) + k_3d.mean(dim=1, keepdim=True))
    q_c = q_3d - center
    k_c = k_3d - center
    g_q = 2.0 * (grad_out.sum(dim=-1, keepdim=True) * q_c - torch.bmm(grad_out, k_c))
    g_k = 2.0 * (
        grad_out.sum(dim=-2).unsqueeze(-1) * k_c - torch.bmm(grad_out.transpose(-1, -2), q_c)
    )
    return g_q, g_k


def _compensated_direct_bwd_one(tgt: Tensor, src: Tensor, weights: Tensor) -> Tensor:
    """Pure target-dtype TwoDiff + TwoProd + Neumaier direct sum `2 * sum_s w[s,i]*(tgt[i]-src[s])`."""
    acc = torch.zeros_like(tgt)
    comp = torch.zeros_like(tgt)
    for s in range(int(src.shape[1])):
        w_col = weights[:, s, :].unsqueeze(-1)
        s_row = src[:, s, :].unsqueeze(1)
        diff_hi = tgt - s_row
        v_diff = diff_hi - tgt
        diff_lo = (tgt - (diff_hi - v_diff)) - (s_row + v_diff)
        prod_hi = w_col * diff_hi
        prod_lo = torch.addcmul(-prod_hi, w_col, diff_hi) + w_col * diff_lo
        t = acc + prod_hi
        c_step = torch.where(acc.abs() >= prod_hi.abs(), (acc - t) + prod_hi, (prod_hi - t) + acc)
        comp += c_step + prod_lo
        acc = t
    return 2.0 * (acc + comp)


def exact_pairwise_dist_sq_bwd_direct_ref(
    q_3d: Tensor,
    k_3d: Tensor,
    grad_out: Tensor,
) -> tuple[Tensor, Tensor]:
    """Direct cancellation-free PyTorch reference backward `2 * sum G * (q - k)` (compensated)."""
    g_q = _compensated_direct_bwd_one(q_3d, k_3d, grad_out.transpose(1, 2))
    g_k = _compensated_direct_bwd_one(k_3d, q_3d, grad_out)
    return g_q, g_k


def _impl_exact_pairwise_dist_sq_fwd(
    q_3d: torch.Tensor, k_3d: torch.Tensor, causal: bool  # noqa: FBT001
) -> torch.Tensor:  # pragma: no cover
    _record_triton_launch("exact_dist_fwd")
    return launch_exact_pairwise_dist_sq_fwd(q_3d.contiguous(), k_3d.contiguous(), causal=causal)


def _fake_exact_pairwise_dist_sq_fwd(q_3d: Tensor, k_3d: Tensor, causal: bool) -> Tensor:  # pragma: no cover  # noqa: FBT001
    _ = causal
    return q_3d.new_empty((q_3d.shape[0], q_3d.shape[1], k_3d.shape[1]))


def _impl_causal_prefix_mean_d2_fwd(u_3d: torch.Tensor) -> torch.Tensor:  # pragma: no cover
    _record_triton_launch("causal_prefix_scale_fwd")
    return launch_causal_prefix_mean_d2_fwd(u_3d.contiguous())


def _fake_causal_prefix_mean_d2_fwd(u_3d: Tensor) -> Tensor:  # pragma: no cover
    return u_3d.new_empty((u_3d.shape[0], u_3d.shape[1]))


def _impl_causal_prefix_mean_d2_bwd(
    u_3d: torch.Tensor, g_out_2d: torch.Tensor
) -> torch.Tensor:  # pragma: no cover
    _record_triton_launch("causal_prefix_scale_bwd")
    return launch_causal_prefix_mean_d2_bwd(u_3d.contiguous(), g_out_2d.contiguous())


def _fake_causal_prefix_mean_d2_bwd(u_3d: Tensor, g_out_2d: Tensor) -> Tensor:  # pragma: no cover
    _ = g_out_2d
    return u_3d.new_empty(u_3d.shape)


_OP_CAUSAL_PREFIX_D2_BWD = cast(
    "Callable[[Tensor, Tensor], Tensor]",
    _register_custom_op(
        "aro::causal_prefix_mean_d2_bwd",
        _impl_causal_prefix_mean_d2_bwd,
        _fake_causal_prefix_mean_d2_bwd,
    ),
)


def _setup_causal_prefix_mean_d2(  # pragma: no cover
    ctx: object, inputs: tuple[Tensor], output: Tensor
) -> None:
    _ = output
    _ = output
    cast("_AutogradCtx", ctx).save_for_backward(inputs[0])


def _bwd_causal_prefix_mean_d2(ctx: object, g_out: Tensor) -> tuple[Tensor]:  # pragma: no cover
    (u_3d,) = cast("_AutogradCtx", ctx).saved_tensors
    return (_OP_CAUSAL_PREFIX_D2_BWD(u_3d, g_out),)


_OP_CAUSAL_PREFIX_D2_FWD = cast(
    "Callable[[Tensor], Tensor]",
    _register_custom_op(
        "aro::causal_prefix_mean_d2_fwd",
        _impl_causal_prefix_mean_d2_fwd,
        _fake_causal_prefix_mean_d2_fwd,
        bwd_impl=_bwd_causal_prefix_mean_d2,
        setup_ctx=_setup_causal_prefix_mean_d2,
    ),
)


def _impl_segment_scan(
    x: torch.Tensor, starts: torch.Tensor, reverse: bool  # noqa: FBT001
) -> torch.Tensor:
    return launch_segment_scan(x.contiguous(), starts, reverse=reverse)


def _fake_segment_scan(x: Tensor, starts: Tensor, reverse: bool) -> Tensor:  # noqa: FBT001
    _ = starts, reverse
    return x.new_empty(x.shape)


def _setup_segment_scan(
    ctx: object, inputs: tuple[Tensor, Tensor, bool], output: Tensor
) -> None:
    _ = output
    cast("_AutogradCtx", ctx).save_for_backward(inputs[1])


def _back_segment_scan(ctx: object, grad: Tensor) -> tuple[Tensor, None, None]:
    (starts,) = cast("_AutogradCtx", ctx).saved_tensors
    return _SCAN(grad, starts, True), None, None  # noqa: FBT003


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


def document_mean(x: Tensor, starts: Tensor) -> Tensor:
    """Inclusive document means for (batch, ..., time, features), without subtracting global sums."""
    length = x.shape[-2]
    positions = torch.arange(length, device=x.device)
    counts = (positions + 1 - starts).to(x.dtype)
    rows = x.transpose(-1, -2).reshape(x.shape[0], -1, length)
    if _can_use_triton_fp32_cuda(x) and length <= 8192:
        sums = _SCAN(rows, starts, False)  # noqa: FBT003
    else:
        valid = (positions >= starts.unsqueeze(-1)) & (positions <= positions[:, None])
        sums = rows @ valid.to(x.dtype).transpose(1, 2)
    return (sums / counts[:, None]).view_as(x.transpose(-1, -2)).transpose(-1, -2)


def document_distances(q: Tensor, k: Tensor, starts: Tensor) -> Tensor:
    """Pairwise Gram distances anchored independently per document, including in backward."""
    anchor = k.gather(2, starts[:, None, :, None, None].expand_as(k))
    left, right = (q - anchor).flatten(-2), (k - anchor).flatten(-2)
    dot = left @ right.transpose(-1, -2)
    return (
        left.square().sum(-1, keepdim=True)
        + right.square().sum(-1).unsqueeze(-2)
        - 2 * dot
    ).clamp_min(0)


def document_center(x: Tensor, starts: Tensor) -> Tensor:
    """Center channels on their causal document centroid in local coordinates."""
    origin = x.gather(1, starts[(..., None, None)].expand(-1, -1, 1, x.shape[-1]))
    local = x - origin
    return local - document_mean(local.mean(2), starts).unsqueeze(2)


def _panel_reference(  # noqa: PLR0914
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    weight: Tensor,
    power: int,
    bias: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    dot, p2, e2, den, target, gamma = inputs
    raw = p2[:, None] + e2 - 2 * dot
    dist = safe_div(raw.clamp_min(0), den) - bias * safe_div(e2, den)
    low = dist.amin(1, keepdim=True)
    gap = dist - low
    scaled = gap * (gamma / (1 << power))
    inv = (1 + scaled).reciprocal()
    w = inv
    for _ in range(power):
        w = w.square()
    z = w.sum(1, keepdim=True)
    loss = ((1 << power) * scaled.gather(1, target[:, None]).log1p() + z.log()).mean()
    delta = (-w / z).scatter_add_(1, target[:, None], torch.ones_like(z))
    dg = weight / dot.shape[0] * delta * inv
    tied = dist == low
    # Match clamp_min at equality and distribute amin over every tied entry.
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
        (g - bias * gd).sum(0),
        -(gd * dist).sum(),
        (dg * gap).sum(),
    )


def _impl_panel_loss(  # noqa: PLR0913, PLR0914, PLR0917
    points: torch.Tensor,
    vocab: torch.Tensor,
    norms: torch.Tensor,
    den: torch.Tensor,
    targets: torch.Tensor,
    gamma: torch.Tensor,
    power: int,
    bias: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    # Compute the scalar loss and its first derivatives together. Only the
    # point/vocabulary gradients survive the panel loop, even under AOTAutograd.
    gpu = _can_use_triton_fp32_cuda(points)
    rows, size = points.shape[0], vocab.shape[0]
    panel = max(1, (64 << 20 if gpu else 1 << 20) // size)
    if gpu and panel >= 128:
        # Keep both reduction and output dimensions aligned for the gradient GEMMs.
        panel -= panel % 128
    gp, ge = torch.empty_like(points), torch.zeros_like(vocab)
    gn, gd, gg = torch.zeros_like(norms), torch.zeros_like(den), torch.zeros_like(gamma)
    total = points.new_zeros(())
    # Match the precision of the fast probability path. Keep norms, minima,
    # ties, normalizers and all reductions (including dVocab) in FP32.
    native = (
        fast_hopper_enabled() and points.dtype == torch.float32
        and (gpu or points.device.type == "cpu")
        and size >= 8192 and size % 128 == 0 and vocab.shape[1] % 64 == 0
    )
    e_mm = vocab.bfloat16() if native else pack_readout(vocab) if gpu else vocab
    if native and not gpu:
        e_mm = e_mm.float()
    for start in range(0, rows, panel):
        sl = slice(start, start + panel)
        x = points[sl]
        fraction = x.shape[0] / rows
        weight = points.new_full((), fraction)
        dot = points.new_empty((x.shape[0], size))
        x_mm = x.bfloat16() if native else pack_readout(x) if gpu else x
        if gpu:
            launch_readout_mm(x_mm, e_mm, dot, trans_b=True)
        else:
            _ = torch.mm(x_mm.to(x.dtype), e_mm.to(x.dtype).t(), out=dot)
        inputs = (dot, x.square().sum(1), norms, den, targets[sl], gamma)
        if gpu:
            _record_triton_launch("vocab_nll_fwd")
            tie_grad = x.new_empty(x.shape[0]) if native else None
            loss, low, z, count = launch_vocab_alg_gap_nll_fwd(
                inputs, log2_power=power, norm_bias_lambda=bias, tie_grad=tie_grad
            )
            _record_triton_launch("vocab_nll_bwd")
            g, px, ne, ds, gs = launch_vocab_alg_gap_nll_bwd(
                (*inputs, low, z, count),
                weight,
                tie_grad=tie_grad,
                log2_power=power,
                norm_bias_lambda=bias,
            )
            del inputs, dot
            g_mm = g if native else pack_readout(g)
            del g
            launch_readout_mm(g_mm, e_mm, gp[sl])
            launch_readout_mm(g_mm, x_mm, ge, trans_a=True, accumulate=True)
            del g_mm
        else:
            loss, g, px, ne, ds, gs = _panel_reference(inputs, weight, power, bias)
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
    bias: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = targets, power, bias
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
    return grad * gp, grad * ge, grad * gn, grad * gd, None, grad * gg, None, None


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


def panel_vocab_nll(  # noqa: PLR0913
    points: Tensor,
    vocab: Tensor,
    norms: Tensor,
    den: Tensor,
    *,
    targets: Tensor,
    gamma: Tensor,
    log2_power: int,
    norm_bias_lambda: float,
) -> Tensor:
    """Bound algebraic training scratch to a panel of at most 64M pairs (or one vocabulary row)."""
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
    return _PANEL_LOSS(
        points.flatten(0, -2).contiguous(),
        vocab.contiguous(),
        norms.contiguous(),
        den,
        targets.flatten().to(torch.long).contiguous(),
        gamma,
        log2_power,
        norm_bias_lambda,
    )[0]


def fused_causal_prefix_rms_scale(
    u: Tensor,
    *,
    causal: bool = False,
    ref_scale: Tensor | None = None,
    ref_weight: float = 1e-4,
    starts: Tensor | None = None,
) -> Tensor:
    """Compute exact O(L) Sim(N)-equivariant RMS pairwise scale using Triton Welford on CUDA FP32."""
    if causal and u.numel() > 0:
        work_dtype = work_float_dtype(u.dtype)
        u_flat = u.flatten(-2).to(work_dtype)
        if starts is not None:
            # u is projected from document-local displacements, zero at every start.
            mean = document_mean(u_flat, starts)
            second = document_mean(u_flat.square().sum(-1, keepdim=True), starts)
            variance = (second.squeeze(-1) - mean.square().sum(-1)).clamp_min(0)
            return causal_prefix_rms_scale(
                u, causal=True, ref_scale=ref_scale, ref_weight=ref_weight, mean_d2_override=2 * variance
            )
        if fast_hopper_enabled() and work_dtype == torch.float32:
            # Parallel scans over contiguous time rows, one per coordinate.
            # Anchor before summing so offsets and all-identical prefixes cancel.
            y = (u_flat - u_flat[..., :1, :]).transpose(-1, -2).contiguous()
            count = cached_arange_1(y.shape[-1], y.device, work_dtype)
            mean = y.cumsum(-1) / count
            second = y.square().sum(-2).cumsum(-1) / count
            mean_d2 = 2.0 * (second - mean.square().sum(-2)).clamp_min(0.0)
            return causal_prefix_rms_scale(
                u, causal=True, ref_scale=ref_scale, ref_weight=ref_weight, mean_d2_override=mean_d2
            )
        if _can_use_triton_fp32_cuda(u_flat):  # pragma: no cover
            lead = u_flat.shape[:-2]
            seq_len, d_dim = int(u_flat.shape[-2]), int(u_flat.shape[-1])
            mean_d2 = _OP_CAUSAL_PREFIX_D2_FWD(u_flat.reshape(-1, seq_len, d_dim)).reshape(
                *lead, seq_len
            )
            return causal_prefix_rms_scale(
                u,
                causal=True,
                ref_scale=ref_scale,
                ref_weight=ref_weight,
                mean_d2_override=mean_d2,
            )
    return causal_prefix_rms_scale(u, causal=causal, ref_scale=ref_scale, ref_weight=ref_weight)


def _impl_exact_pairwise_dist_sq_bwd(  # pragma: no cover
    q_3d: torch.Tensor,
    k_3d: torch.Tensor,
    grad_out: torch.Tensor,
    causal: bool,  # noqa: FBT001
) -> tuple[torch.Tensor, torch.Tensor]:
    if get_fast_dist_bwd():
        _record_triton_launch("exact_dist_bwd_fast")
        g_eff = grad_out.tril() if causal else grad_out
        return exact_pairwise_dist_sq_bwd_centered_ref(q_3d, k_3d, g_eff)
    _record_triton_launch("exact_dist_bwd")
    return launch_exact_pairwise_dist_sq_bwd(
        q_3d.contiguous(), k_3d.contiguous(), grad_out.resolve_neg(), causal=causal
    )


def _fake_exact_pairwise_dist_sq_bwd(  # pragma: no cover
    q_3d: Tensor,
    k_3d: Tensor,
    grad_out: Tensor,
    causal: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor]:
    _ = grad_out, causal
    return q_3d.new_empty(q_3d.shape), k_3d.new_empty(k_3d.shape)


_OP_EXACT_DIST_BWD = cast(
    "Callable[[Tensor, Tensor, Tensor, bool], tuple[Tensor, Tensor]]",
    _register_custom_op(
        "aro::exact_pairwise_dist_sq_bwd",
        _impl_exact_pairwise_dist_sq_bwd,
        _fake_exact_pairwise_dist_sq_bwd,
    ),
)


def _setup_exact_pairwise_dist_sq(  # pragma: no cover
    ctx: object, inputs: tuple[Tensor, Tensor, bool], output: Tensor
) -> None:
    _ = output
    state = cast("_DistanceBwdCtx", ctx)
    state.save_for_backward(inputs[0], inputs[1])
    state.causal = inputs[2]


def _bwd_exact_pairwise_dist_sq(ctx: object, grad_out: Tensor) -> tuple[Tensor, Tensor, None]:  # pragma: no cover
    state = cast("_DistanceBwdCtx", ctx)
    q_3d, k_3d = state.saved_tensors
    gq, gk = _OP_EXACT_DIST_BWD(q_3d, k_3d, grad_out, state.causal)
    return gq, gk, None


_OP_EXACT_DIST_FWD = cast(
    "Callable[[Tensor, Tensor, bool], Tensor]",
    _register_custom_op(
        "aro::exact_pairwise_dist_sq_fwd",
        _impl_exact_pairwise_dist_sq_fwd,
        _fake_exact_pairwise_dist_sq_fwd,
        bwd_impl=_bwd_exact_pairwise_dist_sq,
        setup_ctx=_setup_exact_pairwise_dist_sq,
    ),
)


def _impl_affine_overwrite_weights_fwd(  # pragma: no cover
    d2_2d: torch.Tensor,
    beta_1d: torch.Tensor,
    tau_0d: torch.Tensor,
    rows_per_head: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _record_triton_launch("affine_ow_fwd")
    return launch_affine_overwrite_weights_fwd(
        d2_2d.contiguous(),
        beta_1d.contiguous(),
        tau_0d.reshape(()).contiguous(),
        rows_per_head=rows_per_head,
    )


def _fake_affine_overwrite_weights_fwd(  # pragma: no cover
    d2_2d: Tensor,
    beta_1d: Tensor,
    tau_0d: Tensor,
    rows_per_head: int,
) -> tuple[Tensor, Tensor]:
    _ = (beta_1d, tau_0d, rows_per_head)
    return d2_2d.new_empty(d2_2d.shape), d2_2d.new_empty(d2_2d.shape)


def _impl_affine_overwrite_weights_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    d2_2d: torch.Tensor,
    beta_1d: torch.Tensor,
    tau_0d: torch.Tensor,
    w_2d: torch.Tensor,
    suf_2d: torch.Tensor,
    g_w_2d: torch.Tensor,
    rows_per_head: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _record_triton_launch("affine_ow_bwd")
    return launch_affine_overwrite_weights_bwd(
        (
            d2_2d.contiguous(),
            beta_1d.contiguous(),
            tau_0d.reshape(()).contiguous(),
            w_2d.contiguous(),
            suf_2d.contiguous(),
        ),
        g_w_2d,
        rows_per_head=rows_per_head,
    )


def _fake_affine_overwrite_weights_bwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    d2_2d: Tensor,
    beta_1d: Tensor,
    tau_0d: Tensor,
    w_2d: Tensor,
    suf_2d: Tensor,
    g_w_2d: Tensor,
    rows_per_head: int,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (w_2d, suf_2d, g_w_2d, rows_per_head)
    return d2_2d.new_empty(d2_2d.shape), beta_1d.new_empty(beta_1d.shape), tau_0d.new_empty(tau_0d.shape)


_OP_AFFINE_OW_BWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::affine_overwrite_weights_bwd",
        _impl_affine_overwrite_weights_bwd,
        _fake_affine_overwrite_weights_bwd,
    ),
)


def _setup_affine_overwrite_weights(  # pragma: no cover
    ctx: object,
    inputs: tuple[Tensor, Tensor, Tensor, int],
    output: tuple[Tensor, Tensor],
) -> None:
    d2_2d, beta_1d, tau_0d, rows_per_head = inputs
    w_2d, suf_2d = output
    typed_ctx = cast("_AffineBwdCtx", ctx)
    typed_ctx.save_for_backward(d2_2d, beta_1d, tau_0d, w_2d, suf_2d)
    typed_ctx.rows_per_head = rows_per_head


def _bwd_affine_overwrite_weights(  # pragma: no cover
    ctx: object,
    g_w: Tensor | None,
    _g_suf: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, None]:
    typed_ctx = cast("_AffineBwdCtx", ctx)
    d2_2d, beta_1d, tau_0d, w_2d, suf_2d = typed_ctx.saved_tensors
    eff_gw = torch.zeros_like(w_2d) if g_w is None else g_w
    g_d2, g_beta, g_tau = _OP_AFFINE_OW_BWD(
        d2_2d, beta_1d, tau_0d, w_2d, suf_2d, eff_gw, typed_ctx.rows_per_head
    )
    return g_d2, g_beta, g_tau.reshape_as(tau_0d), None


_OP_AFFINE_OW_FWD = cast(
    "Callable[[Tensor, Tensor, Tensor, int], tuple[Tensor, Tensor]]",
    _register_custom_op(
        "aro::affine_overwrite_weights_fwd",
        _impl_affine_overwrite_weights_fwd,
        _fake_affine_overwrite_weights_fwd,
        bwd_impl=_bwd_affine_overwrite_weights,
        setup_ctx=_setup_affine_overwrite_weights,
    ),
)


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
    has_dg: bool,  # noqa: FBT001
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _record_triton_launch("geom_block_fwd")
    return launch_geom_equiv_block_fwd(
        (
            x_3d.contiguous(),
            vc_3d.contiguous(),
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
        has_dg=has_dg,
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
    has_dg: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (vc_3d, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d, has_dg)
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
    g_cos_2d: torch.Tensor,
    g_nu_2d: torch.Tensor,
    has_dg: bool,  # noqa: FBT001
    has_g_cos: bool,  # noqa: FBT001
    has_g_nu: bool,  # noqa: FBT001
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
    return launch_geom_equiv_block_bwd(
        (
            vc_3d.contiguous(),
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
        (
            gx_out_3d,
            g_cos_2d if has_g_cos else None,
            g_nu_2d if has_g_nu else None,
        ),
        has_dg=has_dg,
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
    g_cos_2d: Tensor,
    g_nu_2d: Tensor,
    has_dg: bool,  # noqa: FBT001
    has_g_cos: bool,  # noqa: FBT001
    has_g_nu: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (gx_out_3d, g_cos_2d, g_nu_2d, has_g_cos, has_g_nu)
    g_dg1 = dg1_2d.new_empty(dg1_2d.shape) if has_dg else vc_3d.new_empty((0, w1.shape[0]))
    g_dg2 = dg2_2d.new_empty(dg2_2d.shape) if has_dg else vc_3d.new_empty((0, w1.shape[0]))
    return (
        vc_3d.new_empty(vc_3d.shape),
        w1.new_empty(w1.shape),
        w2.new_empty(w2.shape),
        w3.new_empty(w3.shape),
        g1_w.new_empty(g1_w.shape),
        g1_b.new_empty(g1_b.shape),
        g2_w.new_empty(g2_w.shape),
        res_alpha.new_empty(res_alpha.shape),
        g_dg1,
        g_dg2,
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
    _, vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d, has_dg = inputs
    state = cast("_GeomBlockBwdCtx", ctx)
    state.save_for_backward(vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d)
    state.has_dg = has_dg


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
    Tensor | None,
    Tensor | None,
    None,
]:
    state = cast("_GeomBlockBwdCtx", ctx)
    vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d = state.saved_tensors
    eff_gx = torch.zeros_like(vc_3d) if g_x_out is None else g_x_out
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
        g1_w if g_cos is None else g_cos,
        g1_w if g_nu is None else g_nu,
        state.has_dg,
        g_cos is not None,
        g_nu is not None,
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
        g_dg1 if state.has_dg else None,
        g_dg2 if state.has_dg else None,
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
        and (not fast_hopper_enabled() or (num_ch, hid_ch, dim_n) == (8, 16, 64))
        and _can_use_triton_fp32_cuda(x)
        and x.numel() > 0
        and num_ch <= 16
        and hid_ch <= 32
        and dim_n <= 128
    )


def can_use_flash_alg_attn(x: Tensor) -> bool:
    """Return whether `x` is eligible for 2-pass tiled SRAM Flash-Algebraic attention."""
    return get_flash_alg_attn() and _can_use_triton_fp32_cuda(x) and x.numel() > 0


def _geom_block_shapes_valid(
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
    if num_ch > 16 or hid_ch > 32 or dim_n > 128:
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
    dg: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Run fused register-resident Triton `GeometricEquivariantBlock` when eligible on Stage 2b CUDA."""
    if not get_geom_block_fusion() or not _can_use_triton_fp32_cuda(x) or x.numel() == 0:
        return None
    if not _geom_block_shapes_valid(x, vc, weights, gates):
        return None
    w1, w2, w3 = weights
    g1_w, g1_b, g2_w, res_alpha = gates
    bsz, seq_len, num_ch, dim_n = x.shape
    hid_ch = int(w1.shape[0])
    if not all(
        t.is_cuda and t.device == x.device and t.dtype == torch.float32
        for t in (vc, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha)
    ):
        return None
    has_dg = dg is not None
    if dg is not None:
        dg1, dg2 = dg
        dg_ok = (
            dg1.shape == (bsz, seq_len, hid_ch)
            and dg2.shape == (bsz, seq_len, hid_ch)
            and all(
                t.is_cuda and t.device == x.device and t.dtype == torch.float32
                for t in (dg1, dg2)
            )
        )
        if not dg_ok:
            return None
        dg1_2d = dg1.reshape(bsz * seq_len, hid_ch)
        dg2_2d = dg2.reshape(bsz * seq_len, hid_ch)
    else:
        dg1_2d = g1_w.new_empty((0, hid_ch))
        dg2_2d = g1_w.new_empty((0, hid_ch))
    if fast_hopper_enabled() and (num_ch, hid_ch, dim_n) == (8, 16, 64):
        # Round only the centered channel operands. The residual and all
        # geometric statistics remain FP32, including the origin subtraction.
        vc = vc.bfloat16()
    x_out_3d, cos_2d, nu_2d = _OP_GEOM_BLOCK_FWD(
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
    use_bipolar: bool,  # noqa: FBT001
    use_subquad_time: bool,  # noqa: FBT001
    bf16_sv: bool,  # noqa: FBT001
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
    return launch_flash_alg_attn_fwd(
        (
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
        ),
        log2_power=log2_power,
        use_bipolar=use_bipolar,
        use_subquad_time=use_subquad_time,
        bf16_sv=bf16_sv,
        starts=starts,
    )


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
    use_bipolar: bool,  # noqa: FBT001
    use_subquad_time: bool,  # noqa: FBT001
    bf16_sv: bool,  # noqa: FBT001
    starts: torch.Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (
        u_c,
        r_pos,
        d_scale_m,
        sq_c,
        sk_c,
        beta,
        gamma_t,
        tau,
        lam_s,
        starts,
        log2_power,
        use_bipolar,
        use_subquad_time,
        bf16_sv,
    )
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
    d2_min: torch.Tensor,
    z_out: torch.Tensor,
    k_min: torch.Tensor,
    g_s_agg: torch.Tensor,
    g_v_agg: torch.Tensor,
    g_md: torch.Tensor,
    g_md2: torch.Tensor,
    starts: torch.Tensor,
    log2_power: int,
    use_bipolar: bool,  # noqa: FBT001
    use_subquad_time: bool,  # noqa: FBT001
    bf16_sv: bool,  # noqa: FBT001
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
    return launch_flash_alg_attn_bwd(
        (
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
            d2_min.contiguous(),
            z_out.contiguous(),
            k_min.contiguous(),
        ),
        (g_s_agg.contiguous(), g_v_agg.contiguous(), g_md.contiguous(), g_md2.contiguous()),
        log2_power=log2_power,
        use_bipolar=use_bipolar,
        use_subquad_time=use_subquad_time,
        bf16_sv=bf16_sv,
        starts=starts if starts.numel() else None,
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
    d2_min: Tensor,
    z_out: Tensor,
    k_min: Tensor,
    g_s_agg: Tensor,
    g_v_agg: Tensor,
    g_md: Tensor,
    g_md2: Tensor,
    starts: torch.Tensor,
    log2_power: int,
    use_bipolar: bool,  # noqa: FBT001
    use_subquad_time: bool,  # noqa: FBT001
    bf16_sv: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (
        s_agg,
        v_agg,
        mean_d,
        mean_d2,
        d2_min,
        z_out,
        k_min,
        g_s_agg,
        g_v_agg,
        g_md,
        g_md2,
        starts,
        log2_power,
        use_bipolar,
        use_subquad_time,
        bf16_sv,
    )
    return (
        u_c.new_empty(u_c.shape),
        r_pos.new_empty(r_pos.shape),
        d_scale_m.new_empty(d_scale_m.shape),
        sq_c.new_empty(sq_c.shape),
        sk_c.new_empty(sk_c.shape),
        sv.new_empty(sv.shape),
        v_vec.new_empty(v_vec.shape),
        beta.new_empty(beta.shape),
        gamma_t.new_empty(gamma_t.shape),
        tau.new_empty(tau.shape),
        lam_s.new_empty(lam_s.shape),
    )


_OP_FLASH_ALG_ATTN_BWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::flash_alg_attn_bwd",
        _impl_flash_alg_attn_bwd,
        _fake_flash_alg_attn_bwd,
    ),
)


def _setup_flash_alg_attn(  # noqa: PLR0914 # pragma: no cover
    ctx: object,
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
        int,
        bool,
        bool,
        bool,
        Tensor | None,
    ],
    output: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
) -> None:
    (
        u_c,
        r_pos,
        d_scale_m,
        sq_c,
        sk_c,
        sv,
        v_vec,
        beta,
        gamma_t,
        tau,
        lam_s,
        log2_power,
        use_bipolar,
        use_subquad_time,
        bf16_sv,
        starts,
    ) = inputs
    s_agg, v_agg, mean_d, mean_d2, d2_min, z_out, k_min = output
    state = cast("_FlashAlgAttnBwdCtx", ctx)
    state.save_for_backward(
        u_c,
        r_pos,
        d_scale_m,
        sq_c,
        sk_c,
        sv,
        v_vec,
        beta,
        gamma_t,
        tau,
        lam_s,
        s_agg,
        v_agg,
        mean_d,
        mean_d2,
        d2_min,
        z_out,
        k_min,
        starts if starts is not None else u_c.new_empty(0),
    )
    state.log2_power = log2_power
    state.use_bipolar = use_bipolar
    state.use_subquad_time = use_subquad_time
    state.bf16_sv = bf16_sv


def _bwd_flash_alg_attn(  # noqa: PLR0914 # pragma: no cover
    ctx: object,
    g_s_agg: Tensor | None,
    g_v_agg: Tensor | None,
    g_md: Tensor | None,
    g_md2: Tensor | None,
    _g_min: Tensor | None,
    _g_z: Tensor | None,
    _g_k: Tensor | None,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor | None,
    Tensor,
    None,
    None,
    None,
    None,
    None,
]:
    state = cast("_FlashAlgAttnBwdCtx", ctx)
    (
        u_c,
        r_pos,
        d_scale_m,
        sq_c,
        sk_c,
        sv,
        v_vec,
        beta,
        gamma_t,
        tau,
        lam_s,
        s_agg,
        v_agg,
        mean_d,
        mean_d2,
        d2_min,
        z_out,
        k_min,
        starts,
    ) = state.saved_tensors
    eff_gs = torch.zeros_like(s_agg) if g_s_agg is None else g_s_agg
    eff_gv = torch.zeros_like(v_agg) if g_v_agg is None else g_v_agg
    eff_gmd = torch.zeros_like(mean_d) if g_md is None else g_md
    eff_gmd2 = torch.zeros_like(mean_d2) if g_md2 is None else g_md2
    g_u_c, g_r_pos, g_ds, g_sq, g_sk, g_sv, g_vv, g_beta, g_gt, g_tau, g_lams = (
        _OP_FLASH_ALG_ATTN_BWD(
            u_c,
            r_pos,
            d_scale_m,
            sq_c,
            sk_c,
            sv,
            v_vec,
            beta,
            gamma_t,
            tau,
            lam_s,
            s_agg,
            v_agg,
            mean_d,
            mean_d2,
            d2_min,
            z_out,
            k_min,
            eff_gs,
            eff_gv,
            eff_gmd,
            eff_gmd2,
            starts,
            state.log2_power,
            state.use_bipolar,
            state.use_subquad_time,
            state.bf16_sv,
        )
    )
    return (
        g_u_c,
        g_r_pos if state.use_bipolar else None,
        g_ds,
        g_sq,
        g_sk,
        g_sv,
        g_vv,
        g_beta,
        g_gt,
        g_tau if state.use_subquad_time else None,
        g_lams,
        None,
        None,
        None,
        None,
        None,
    )


_OP_FLASH_ALG_ATTN_FWD = cast(
    "Callable[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]",
    _register_custom_op(
        "aro::flash_alg_attn_fwd",
        _impl_flash_alg_attn_fwd,
        _fake_flash_alg_attn_fwd,
        bwd_impl=_bwd_flash_alg_attn,
        setup_ctx=_setup_flash_alg_attn,
    ),
)


def _flash_alg_shapes_valid(  # noqa: PLR0911, PLR0914
    geom_inputs: tuple[Tensor, Tensor | None, Tensor, Tensor],
    scalar_inputs: tuple[Tensor, Tensor, Tensor],
    head_params: tuple[Tensor, Tensor, Tensor | None, Tensor],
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
    d_s, d_sv, d_v = int(sq.shape[-1]), int(sv.shape[-1]), int(v_vec.shape[-1])
    expected_heads = 2 * h_m if r_pos is not None else h_m
    if n_heads != expected_heads:
        return False
    dims_ok = (0 < d_u <= 256) and (0 < d_s <= 256) and (0 < d_sv <= 512) and (0 < d_v <= 256)
    if not dims_ok:
        return False
    lead = (bsz, n_heads, seq_len)
    if d_scale_m.shape != (bsz, h_m, seq_len) or sk.shape != sq.shape:
        return False
    if any(t.shape[:3] != lead for t in (sq, sv, v_vec)):
        return False
    if any(t.shape != (n_heads,) for t in (beta, gamma_t, lam_s_scaled)):
        return False
    if r_pos is not None and r_pos.shape != (h_m, d_u):
        return False
    return tau is None or tau.shape == (n_heads,)


def try_fused_flash_alg_attention(  # noqa: PLR0913, PLR0914
    geom_inputs: tuple[Tensor, Tensor | None, Tensor, Tensor],
    scalar_inputs: tuple[Tensor, Tensor, Tensor],
    head_params: tuple[Tensor, Tensor, Tensor | None, Tensor],
    *,
    log2_power: int,
    bf16_sv: bool = False,
    starts: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Run causal algebraic attention with bounded pair scratch on aligned mixed shapes."""
    u_c, r_pos, d_scale_m, v_vec = geom_inputs
    sq, sk, sv = scalar_inputs
    beta, gamma_t, tau, lam_s_scaled = head_params
    if not get_flash_alg_attn() or not _can_use_triton_fp32_cuda(u_c) or u_c.numel() == 0:
        return None
    if not _flash_alg_shapes_valid(geom_inputs, scalar_inputs, head_params, log2_power=log2_power):
        return None
    d_u = int(u_c.shape[-1])
    use_bipolar = r_pos is not None
    use_subquad = tau is not None
    r_eff = r_pos if r_pos is not None else u_c.new_empty((0, d_u))
    tau_eff = tau if tau is not None else beta.new_zeros(beta.shape)
    if not all(
        t.device == u_c.device and t.dtype == torch.float32
        for t in (r_eff, d_scale_m, sq, sk, sv, v_vec, beta, gamma_t, tau_eff, lam_s_scaled)
    ):
        return None
    if fast_hopper_enabled():
        # A shared origin preserves pairwise distances. Its derivative cancels
        # analytically, so avoid summing rounding noise back into query zero.
        origin = sq[:, :, :1].detach() if starts is None else sq.gather(2, starts[:, None, :, None].expand_as(sq)).detach()
        sq = (sq - origin).bfloat16().contiguous()
        sk = (sk - origin).bfloat16().contiguous()
        u_c = u_c.bfloat16().contiguous()
        sv = sv.bfloat16().contiguous()
        v_vec = v_vec.bfloat16().contiguous()
        bf16_sv = True
    if starts is not None and not hopper_staged(
        u_c, sq, sv, v_vec, bipolar=use_bipolar, subquad=use_subquad, mixed=bf16_sv,
    ):
        return None
    s_agg, v_agg, mean_d, mean_d2, _, _, _ = _OP_FLASH_ALG_ATTN_FWD(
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
        starts,
    )
    return s_agg, v_agg, mean_d, mean_d2


# ---------------------------------------------------------------------------
# Public fused pure-algebraic / strict-FP32 entry points with CPU/FP64 fallbacks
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


def _bf16_mm(left: Tensor, right: Tensor) -> Tensor:
    if left.is_cuda:
        if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
            raise RuntimeError("Disable BF16 reduced-precision reductions before mixed projection training")
        return torch.mm(left, right, out_dtype=torch.float32)
    # CPU lacks aten::mm.dtype. Preserve BF16 operand rounding and FP32 accumulation.
    return torch.mm(left.float(), right.float())


class _BF16Bmm(torch.autograd.Function):
    """Explicit backward for aten::bmm.dtype, which has no native derivative."""

    @staticmethod
    @override
    def forward(ctx: _AutogradCtx, left: Tensor, right: Tensor) -> Tensor:
        ctx.save_for_backward(left, right)
        if left.is_cuda:
            return torch.bmm(left, right, out_dtype=torch.float32)
        return torch.bmm(left.float(), right.float())

    @staticmethod
    @override
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor]:
        left, right = ctx.saved_tensors
        grad = grad_outputs[0].bfloat16()
        return torch.bmm(grad, right.transpose(1, 2)), torch.bmm(left.transpose(1, 2), grad)


def mixed_attention_product(left: Tensor, right: Tensor) -> Tensor:
    """Multiply head batches with BF16 operands and FP32 output."""
    a = left.bfloat16().flatten(0, -3)
    b = right.bfloat16().flatten(0, -3)
    result = cast("Callable[..., Tensor]", _BF16Bmm.apply)(a, b)
    return result.view(*left.shape[:-1], right.shape[-1])


class _BF16Linear(torch.autograd.Function):
    """Round only GEMM operands. A cast's ordinary backward would round dW to BF16."""

    @staticmethod
    @override
    def forward(ctx: _AutogradCtx, x: Tensor, weight: Tensor) -> Tensor:
        x16, w16 = x.bfloat16(), weight.bfloat16()
        ctx.save_for_backward(x16, w16)
        return _bf16_mm(x16.reshape(-1, x.shape[-1]), w16.T)

    @staticmethod
    @override
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor]:
        x16, w16 = ctx.saved_tensors
        g16 = grad_outputs[0].bfloat16()
        return _bf16_mm(g16, w16).view_as(x16), _bf16_mm(g16.T, x16.reshape(-1, x16.shape[-1]))


def scalar_projection(x: Tensor, weight: Tensor, *, bf16: bool) -> Tensor:
    """Bias-free scalar projection with optional BF16 operands and FP32 results."""
    if not bf16 and not (fast_hopper_enabled() and x.dtype == torch.float32):
        return torch.nn.functional.linear(x, weight)
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("Selective BF16 requires FP32 inputs and master weights")
    out = cast("Callable[..., Tensor]", _BF16Linear.apply)(x, weight)
    return out.view(*x.shape[:-1], weight.shape[0])


def alg_swiglu_packed(ab: Tensor) -> Tensor:
    """Compute `(a * alg_sigmoid(a)) * b` on packed `(..., 2 * H)` tensor (Inductor-fusible)."""
    a, b = ab.chunk(2, dim=-1)
    return (a * alg_sigmoid(a)) * b


def _impl_rational_swiglu_fwd(ab: torch.Tensor, bf16_output: bool) -> torch.Tensor:  # noqa: FBT001
    _record_triton_launch("rational_swiglu_fwd")
    return launch_rational_swiglu_packed(ab, bf16_output=bf16_output)


def _impl_rational_swiglu_bwd(ab: torch.Tensor, grad: torch.Tensor, bf16_output: bool) -> torch.Tensor:  # noqa: FBT001
    _record_triton_launch("rational_swiglu_bwd")
    return launch_rational_swiglu_packed(ab, grad, bf16_output=bf16_output)


def _fake_rational_swiglu_fwd(ab: Tensor, bf16_output: bool) -> Tensor:  # noqa: FBT001
    return ab.new_empty((*ab.shape[:-1], ab.shape[-1] // 2), dtype=torch.bfloat16 if bf16_output else ab.dtype)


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
    ):
        return _OP_RATIONAL_FWD(ab, False)  # noqa: FBT003
    a, b = ab.chunk(2, dim=-1)
    return (a * rational_sigmoid(a)) * b


class _BF16RationalFFN(torch.autograd.Function):
    """Fuse GEMM operand casts into the gate stores without rounding the incoming gate gradient."""

    @staticmethod
    @override
    def forward(ctx: _AutogradCtx, x: Tensor, w12: Tensor, w3: Tensor) -> Tensor:
        x16, w12_16, w3_16 = x.bfloat16(), w12.bfloat16(), w3.bfloat16()
        ab = torch.mm(x16, w12_16.T) if fast_hopper_enabled() else _bf16_mm(x16, w12_16.T)
        hidden = _OP_RATIONAL_FWD(ab, True)  # noqa: FBT003
        ctx.save_for_backward(x16, w12_16, w3_16, ab, hidden)
        return _bf16_mm(hidden, w3_16.T)

    @staticmethod
    @override
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x16, w12_16, w3_16, ab, hidden = ctx.saved_tensors
        dy = grad_outputs[0].bfloat16()
        dh = torch.mm(dy, w3_16) if ab.dtype == torch.bfloat16 else _bf16_mm(dy, w3_16)
        dab = _OP_RATIONAL_BWD(ab, dh, True)  # noqa: FBT003
        return _bf16_mm(dab, w12_16), _bf16_mm(dab.T, x16), _bf16_mm(dy.T, hidden)


def try_bf16_rational_ffn(x: Tensor, w12: Tensor, w3: Tensor) -> Tensor | None:
    """Use fused stores only on the opt-in Stage 2b mixed projection path."""
    if not _can_use_triton_fp32_cuda(x) or x.numel() == 0 or w12.shape[0] == 0 or w12.shape[0] % 2:
        return None
    if w12.dtype != torch.float32 or w3.dtype != torch.float32:
        raise ValueError("Selective BF16 requires FP32 inputs and master weights")
    out = cast("Callable[..., Tensor]", _BF16RationalFFN.apply)(x.reshape(-1, x.shape[-1]), w12, w3)
    return out.view(*x.shape[:-1], w3.shape[0])


def fused_affine_overwrite_weights(
    d2: Tensor,
    beta_m: Tensor,
    tau_write: Tensor,
    valid_past: Tensor,
) -> Tensor:
    """Compute exact affine-overwrite weights `m_{ij} prod_{k=j+1}^{i-1} (1 - m_{ik})` safely."""
    seq_len = int(d2.shape[-1])
    is_square = d2.ndim >= _MIN_VOCAB_NDIM and int(d2.shape[-2]) == seq_len
    canonical_mask = valid_past is cached_valid_past_mask(seq_len, d2.device)
    cuda_params_ok = (
        beta_m.is_cuda
        and tau_write.is_cuda
        and beta_m.device == d2.device
        and tau_write.device == d2.device
        and beta_m.dtype == torch.float32
        and tau_write.dtype == torch.float32
    )
    if (
        _can_use_triton_fp32_cuda(d2)
        and cuda_params_ok
        and is_square
        and canonical_mask
        and d2.numel() > 0
    ):  # pragma: no cover
        lead = d2.shape[:-1]
        beta_1d = beta_m.reshape(-1)
        rows_per_head = int(d2.shape[-2]) if (d2.ndim >= 4 and beta_1d.numel() > 1) else 1
        w_2d, _ = _OP_AFFINE_OW_FWD(
            d2.reshape(-1, seq_len), beta_1d, tau_write.reshape(()), rows_per_head
        )
        return w_2d.reshape(*lead, seq_len)

    pos0_col = cached_pos0_mask(seq_len, d2.device).unsqueeze(-1)
    strict_past = valid_past & (~pos0_col)
    m_val = (
        alg_sigmoid(beta_m * (tau_write - d2))
        .masked_fill(~strict_past, 0.0)
        .clamp_max(1.0 - 1e-5)
    )
    one_minus = 1.0 - m_val
    suffix_incl = torch.cumprod(one_minus.flip(-1), dim=-1).flip(-1)
    strict_suffix = torch.cat(
        [suffix_incl[..., 1:], torch.ones_like(suffix_incl[..., :1])], dim=-1
    )
    return m_val * strict_suffix


def _mask_for_mode(mask_mode: GapMaskMode, seq_len: int, device: torch.device) -> Tensor | None:
    if mask_mode == "causal":
        return cached_causal_mask(seq_len, device)
    if mask_mode == "strict_past":
        return cached_valid_past_mask(seq_len, device)
    return None


def fused_alg_gap_weights_and_stats(  # noqa: PLR0914
    d2: Tensor,
    beta: Tensor,
    *,
    log2_power: int,
    mask_mode: GapMaskMode = "none",
    compute_stats: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    """Compute `(alpha, d2_min, mean_d, mean_d2)` in one SRAM pass without materializing `d_hat`.

    `d2` has shape `(..., L_q, L_k)`; for `mask_mode in {'causal', 'strict_past'}`, requires
    square `L_q == L_k`. `beta` broadcasts over `(1, H, 1, 1)` or scalar `()`.
    """
    seq_len = int(d2.shape[-1])
    is_square = d2.ndim >= 2 and int(d2.shape[-2]) == seq_len
    valid_shape = seq_len > 0 and (mask_mode == "none" or is_square) and d2.numel() > 0
    if (
        _can_use_triton_fp32_cuda(d2)
        and beta.is_cuda
        and beta.dtype == torch.float32
        and valid_shape
    ):  # pragma: no cover
        lead = d2.shape[:-1]
        beta_1d = beta.reshape(-1)
        rows_per_head = int(d2.shape[-2]) if (d2.ndim >= 4 and beta_1d.numel() > 1) else 1
        alpha_2d, d2_min_1d, mean_d_1d, mean_d2_1d = _OP_ALG_GAP_FWD(
            d2.reshape(-1, seq_len),
            beta_1d,
            rows_per_head,
            log2_power,
            _MASK_MODE_TO_INT[mask_mode],
            compute_stats,
        )
        alpha = alpha_2d.reshape(*lead, seq_len)
        d2_min = d2_min_1d.reshape(*lead, 1)
        if compute_stats:
            return alpha, d2_min, mean_d_1d.reshape(*lead), mean_d2_1d.reshape(*lead)
        return alpha, d2_min, None, None

    mask = _mask_for_mode(mask_mode, seq_len, d2.device)
    alpha, d2_min = alg_gap_weights_and_min(
        d2,
        beta,
        log2_power=log2_power,
        mask=mask,
        assume_nonempty_rows=True,
    )
    if not compute_stats:
        return alpha, d2_min, None, None
    d2_eff = d2.masked_fill(~mask, 0.0) if mask is not None else d2
    mean_d = (alpha * safe_sqrt(d2_eff)).sum(dim=-1)
    mean_d2 = (alpha * d2_eff).sum(dim=-1)
    return alpha, d2_min, mean_d, mean_d2


def _validate_vocab_nll_inputs(
    tensors: tuple[Tensor, Tensor, Tensor],
    *,
    denom: Tensor,
    targets: Tensor,
    gamma: Tensor,
) -> None:
    dot, p_sq, e_sq = tensors
    if dot.ndim < _MIN_VOCAB_NDIM:
        msg = f"dot must have at least 2 dims (..., V), got shape {tuple(dot.shape)}"
        raise ValueError(msg)
    lead = dot.shape[:-1]
    vocab_size = int(dot.shape[-1])
    if p_sq.shape != lead:
        msg = f"p_sq shape {tuple(p_sq.shape)} must match dot leading shape {tuple(lead)}"
        raise ValueError(msg)
    if e_sq.shape != (vocab_size,):
        msg = f"e_sq shape {tuple(e_sq.shape)} must match vocab_size ({vocab_size},)"
        raise ValueError(msg)
    if targets.shape != lead:
        msg = f"targets shape {tuple(targets.shape)} must match dot leading shape {tuple(lead)}"
        raise ValueError(msg)
    if targets.dtype not in _INT_TARGET_DTYPES:
        msg = f"targets must have integer dtype, got {targets.dtype}"
        raise ValueError(msg)
    if targets.device != dot.device:
        msg = f"targets device {targets.device} must match dot device {dot.device}"
        raise ValueError(msg)
    if denom.numel() != 1 or gamma.numel() != 1:
        msg = f"denom and gamma must be scalar tensors, got {tuple(denom.shape)} and {tuple(gamma.shape)}"
        raise ValueError(msg)


def fused_vocab_alg_gap_nll(  # noqa: PLR0913
    dot: Tensor,
    p_sq: Tensor,
    e_sq: Tensor,
    denom: Tensor,
    *,
    targets: Tensor,
    gamma: Tensor,
    log2_power: int,
    norm_bias_lambda: float = 0.0,
) -> Tensor:
    """Compute exact mean algebraic-gap vocabulary NLL directly from `(dot, p_sq, e_sq, denom)`.

    Invalid targets (`target < 0` or `target >= vocab_size`) are graph-safely poisoned to `NaN`
    inside the Triton kernel and rejected by `gather` on the pure-PyTorch fallback path.
    """
    _validate_vocab_nll_inputs((dot, p_sq, e_sq), denom=denom, targets=targets, gamma=gamma)
    vocab_size = int(dot.shape[-1])
    n_rows = dot.numel() // max(1, vocab_size)
    cuda_ready = all(
        t.device == dot.device and t.dtype == torch.float32 for t in (p_sq, e_sq, denom, gamma)
    )
    if _can_use_triton_fp32_cuda(dot) and cuda_ready and n_rows > 0 and vocab_size > 0:  # pragma: no cover
        loss, _, _, _ = _OP_VOCAB_NLL_FWD(
            dot.reshape(n_rows, vocab_size),
            p_sq.reshape(n_rows),
            e_sq.reshape(vocab_size),
            denom.reshape(()),
            targets.to(torch.int64).reshape(n_rows),
            gamma.reshape(()),
            log2_power,
            float(norm_bias_lambda),
        )
        return loss

    e_view = e_sq.reshape(*([1] * (dot.ndim - 1)), vocab_size)
    dist_sq = (p_sq.unsqueeze(-1) + e_view - 2.0 * dot).clamp_min(0.0)
    d2_hat = safe_div(dist_sq, denom)
    if abs(norm_bias_lambda) > 0.0:
        d2_hat = torch.sub(d2_hat, norm_bias_lambda * safe_div(e_view, denom))
    return alg_gap_nll(d2_hat, targets.to(torch.int64), gamma, log2_power=log2_power)


def _can_launch_exact_dist_triton(q_w: Tensor, k_w: Tensor) -> bool:
    return (
        _can_use_triton_fp32_cuda(q_w)
        and k_w.device == q_w.device
        and k_w.dtype == torch.float32
        and q_w.shape[:-2] == k_w.shape[:-2]
        and q_w.numel() > 0
        and k_w.numel() > 0
    )


def exact_pairwise_dist_sq(query: Tensor, keys: Tensor, *, causal: bool = False) -> Tensor:
    """Compute cancellation-free `||keys_j - query_i||_F^2 = sum_d (q_id - k_jd)^2`.

    Accepts `(..., L_q, C, N)` and `(..., L_k, C, N)` with matching feature dimension `C * N`
    and compatible leading batch dimensions, preserving exact `Sim(N)` invariance without
    `q^2 + k^2 - 2 q^T k` catastrophic cancellation when `q_i ~= k_j`.
    With `causal=True`, entries above the diagonal are constant zeros.
    """
    if query.ndim < _MIN_PAIRWISE_NDIM or keys.ndim < _MIN_PAIRWISE_NDIM:
        msg = (
            "query and keys must have at least 3 dims (..., L, C, N), "
            + f"got {tuple(query.shape)} and {tuple(keys.shape)}"
        )
        raise ValueError(msg)
    work_dtype = work_float_dtype(query.dtype)
    q_w = query.flatten(-2).to(work_dtype)
    k_w = keys.flatten(-2).to(work_dtype)
    if int(q_w.shape[-1]) != int(k_w.shape[-1]):
        msg = (
            f"Flattened feature dim mismatch: query has {int(q_w.shape[-1])}, "
            + f"keys has {int(k_w.shape[-1])}"
        )
        raise ValueError(msg)
    out_lead: tuple[int, ...] = tuple(
        int(dim) for dim in _BROADCAST_SHAPES_FN(tuple(q_w.shape[:-2]), tuple(k_w.shape[:-2]))
    )
    l_q, d_dim = int(q_w.shape[-2]), int(q_w.shape[-1])
    l_k = int(k_w.shape[-2])
    if _can_launch_exact_dist_triton(q_w, k_w):  # pragma: no cover
        out_3d = _OP_EXACT_DIST_FWD(q_w.reshape(-1, l_q, d_dim), k_w.reshape(-1, l_k, d_dim), causal)
        return out_3d.reshape(*out_lead, l_q, l_k)

    batch_flat = math.prod(out_lead) if out_lead else 1
    if batch_flat * l_q * l_k * d_dim <= _FALLBACK_DIST_CHUNK_ELEMS:
        diff = q_w.unsqueeze(-2) - k_w.unsqueeze(-3)
        out = (diff * diff).sum(dim=-1)
        return out.tril() if causal else out
    chunk_q = max(1, _FALLBACK_DIST_CHUNK_ELEMS // max(1, batch_flat * l_k * d_dim))
    parts = [
        ((q_w[..., s : s + chunk_q, None, :] - k_w[..., None, :, :]) ** 2).sum(dim=-1)
        for s in range(0, l_q, chunk_q)
    ]
    out = torch.cat(parts, dim=-2)
    return out.tril() if causal else out


def stage2b_pairwise_dist_sq(query: Tensor, keys: Tensor) -> Tensor:
    """Compute pairwise squared distance via cancellation-free kernel in Stage 2b, else legacy."""
    if get_aro_runtime_mode() == "stage2b":
        return exact_pairwise_dist_sq(query, keys)
    return pairwise_point_dist_sq(query, keys)


def witness_pairwise_dist_sq(query: Tensor, keys: Tensor) -> Tensor:
    """Compute witness pairwise squared distance using the active ARO runtime mode."""
    return stage2b_pairwise_dist_sq(query, keys)


# ---------------------------------------------------------------------------
# Strict IEEE-754 multi-tensor Triton AdamW (`torch.optim.AdamW` subclass)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _AdamWLaunchTable:
    """Cached GPU pointer and chunk-index layout for one `StrictFusedAdamW` parameter group."""

    key: tuple[tuple[int, int, int, int, int], ...]
    tables: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
    total_chunks: int


@dataclass(slots=True)
class _CachedAdamWPlan:
    """Cached validated multi-group launch plan eliminating per-step overlap & state checks."""

    groups: list[
        tuple[
            int,
            dict[str, object],
            list[tuple[Tensor, Tensor, Tensor, Tensor]],
            list[Tensor],
            tuple[tuple[int, int, int, int, int], ...],
        ]
    ]
    steps: list[int]


def compute_grad_clip_scale(
    params: Sequence[Tensor],
    max_norm: float,
) -> tuple[Tensor, Tensor]:
    """Compute `(total_norm, clip_scale)` matching PyTorch `clip_grad_norm_` without mutating grads."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        dev = params[0].device if params else torch.device("cpu")
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        one = torch.ones((), device=dev, dtype=torch.float32)
        return zero, one
    work_dtype = torch.float64 if any(g.dtype == torch.float64 for g in grads) else torch.float32
    dev = grads[0].device
    foreach_norm = cast("Callable[[list[Tensor], float], list[Tensor]]", getattr(torch, "_foreach_norm"))  # noqa: B009
    norms = foreach_norm(grads, 2.0)
    vec_norm_fn = cast("Callable[[Tensor, float], Tensor]", torch.linalg.vector_norm)
    total_norm = vec_norm_fn(
        torch.stack([n.to(device=dev, dtype=work_dtype) for n in norms]), 2.0
    )
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    clip_scale = torch.clamp(clip_coef, max=1.0)
    return total_norm, clip_scale


def has_overlapping_storage(tensors: Sequence[Tensor]) -> bool:
    """Return True if any two non-empty tensors overlap in memory on the same device."""
    by_dev: dict[torch.device, list[tuple[int, int]]] = {}
    for t in tensors:
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            continue
        start = int(t.data_ptr())
        by_dev.setdefault(t.device, []).append((start, start + nbytes))
    for intervals in by_dev.values():
        intervals.sort()
        for prev, curr in itertools.pairwise(intervals):
            if curr[0] < prev[1]:
                return True
    return False


def _has_cross_storage_overlap(
    reads: Sequence[Tensor],
    writes: Sequence[Tensor],
) -> bool:
    """Return True if any tensor in `reads` overlaps any tensor in `writes` on the same device."""
    write_by_dev: dict[torch.device, list[tuple[int, int]]] = {}
    for t in writes:
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            continue
        start = int(t.data_ptr())
        write_by_dev.setdefault(t.device, []).append((start, start + nbytes))
    for intervals in write_by_dev.values():
        intervals.sort()
    for t in reads:
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            continue
        intervals = write_by_dev.get(t.device)
        if not intervals:
            continue
        r_start = int(t.data_ptr())
        r_end = r_start + nbytes
        for w_start, w_end in intervals:
            if w_start >= r_end:
                break
            if w_end > r_start:
                return True
    return False


def _is_triton_adamw_tensor_pair(p: Tensor, grad: Tensor) -> bool:  # pragma: no cover
    return (
        p.is_cuda
        and grad.device == p.device
        and p.dtype == torch.float32
        and grad.dtype == torch.float32
        and grad.shape == p.shape
        and p.is_contiguous()
        and grad.is_contiguous()
        and not grad.is_sparse
    )


def _is_valid_moment_tensor(moment: object, param: Tensor) -> bool:  # pragma: no cover
    return (
        isinstance(moment, torch.Tensor)
        and moment.device == param.device
        and moment.dtype == torch.float32
        and moment.shape == param.shape
        and moment.is_contiguous()
    )


def _build_adamw_launch_table(  # pragma: no cover
    active: list[tuple[Tensor, Tensor, Tensor, Tensor]],
    device: torch.device,
) -> _AdamWLaunchTable:
    key = tuple(
        (p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel())
        for p, g, m, v in active
    )
    p_ptrs = [row[0] for row in key]
    g_ptrs = [row[1] for row in key]
    m_ptrs = [row[2] for row in key]
    v_ptrs = [row[3] for row in key]
    numels = [row[4] for row in key]
    chunk_tidx: list[int] = []
    chunk_offs: list[int] = []
    for idx, numel in enumerate(numels):
        offsets = range(0, numel, ADAMW_BLOCK_SIZE)
        chunk_tidx.extend([idx] * len(offsets))
        chunk_offs.extend(offsets)
    tables = (
        torch.tensor(p_ptrs, device=device, dtype=torch.int64),
        torch.tensor(g_ptrs, device=device, dtype=torch.int64),
        torch.tensor(m_ptrs, device=device, dtype=torch.int64),
        torch.tensor(v_ptrs, device=device, dtype=torch.int64),
        torch.tensor(numels, device=device, dtype=torch.int64),
        torch.tensor(chunk_tidx, device=device, dtype=torch.int32),
        torch.tensor(chunk_offs, device=device, dtype=torch.int64),
    )
    return _AdamWLaunchTable(key=key, tables=tables, total_chunks=len(chunk_tidx))


@final
class StrictFusedAdamW(torch.optim.AdamW):
    """Strict IEEE-754 multi-tensor Triton AdamW matching PyTorch unfused `_multi_tensor_adam`.

    Subclasses `torch.optim.AdamW` with identical `state_dict` schema (CPU scalar `step`,
    device `exp_avg` & `exp_avg_sq`), executing one multi-tensor Triton kernel per group on
    CUDA FP32 (using IEEE `tl.fma` matching NVCC-compiled `_multi_tensor_adam`, explicitly
    bumping autograd tensor version counters, and validating storage/moment invariants), while
    falling back cleanly to `super().step()` on CPU, FP64, overlapping storage, or special modes.
    """

    strict_fused_enabled: bool
    last_step_used_triton: bool
    triton_step_count: int
    fallback_step_count: int
    _launch_cache: dict[int, _AdamWLaunchTable]
    _plan_cache: _CachedAdamWPlan | None

    def __init__(  # noqa: PLR0913
        self,
        params: Iterable[torch.nn.Parameter] | Sequence[dict[str, object]],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        strict_fused: bool = True,
    ) -> None:
        """Initialize `StrictFusedAdamW` with base unfused storage layout."""
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=False,
        )
        self.strict_fused_enabled = strict_fused and triton_available()
        self.last_step_used_triton = False
        self.triton_step_count = 0
        self.fallback_step_count = 0
        self._launch_cache = {}
        self._plan_cache = None

    def _collect_group_plan(  # noqa: PLR0911 # pragma: no cover
        self, group: dict[str, object]
    ) -> tuple[list[tuple[Tensor, Tensor, Tensor, Tensor]], int | None] | None:
        if any(
            bool(group.get(flag))
            for flag in ("amsgrad", "maximize", "capturable", "differentiable")
        ) or isinstance(group["lr"], torch.Tensor):
            return None
        active: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        step_val: int | None = None
        dev: torch.device | None = None
        for p in cast("list[Tensor]", group["params"]):
            grad = p.grad
            if grad is None or p.numel() == 0:
                continue
            if not _is_triton_adamw_tensor_pair(p, grad):
                return None
            if dev is None:
                dev = p.device
            elif p.device != dev:
                return None
            st = cast("dict[str, object]", self.state[p])
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32)
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            step_t = st.get("step")
            if not isinstance(step_t, torch.Tensor) or step_t.numel() != 1:
                return None
            if step_t.is_cuda:
                step_t = step_t.cpu()
                st["step"] = step_t
            cur_step = int(step_t.item())
            if step_val is None:
                step_val = cur_step
            elif cur_step != step_val:
                return None
            m_obj = st.get("exp_avg")
            v_obj = st.get("exp_avg_sq")
            if not _is_valid_moment_tensor(m_obj, p) or not _is_valid_moment_tensor(v_obj, p):
                return None
            active.append((p, grad, cast("Tensor", m_obj), cast("Tensor", v_obj)))
        return active, step_val

    def _collect_triton_groups(
        self,
    ) -> list[tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]] | None:
        if not self.strict_fused_enabled or not triton_available():
            return None
        return self._collect_triton_groups_cuda()  # pragma: no cover

    def _cached_entry_valid(  # pragma: no cover
        self,
        p_cur: Tensor,
        entry: tuple[Tensor, Tensor, Tensor, Tensor],
        st_t: Tensor,
        key_row: tuple[int, int, int, int, int],
        exp_step: int,
    ) -> bool:
        p_old, g_old, m_old, v_old = entry
        grad = p_cur.grad
        if p_cur is not p_old or grad is None or grad is not g_old:
            return False
        if not _is_triton_adamw_tensor_pair(p_cur, grad):
            return False
        if not _is_valid_moment_tensor(m_old, p_cur) or not _is_valid_moment_tensor(v_old, p_cur):
            return False
        ptrs_ok = (
            p_cur.data_ptr(),
            grad.data_ptr(),
            m_old.data_ptr(),
            v_old.data_ptr(),
            p_cur.numel(),
        ) == key_row
        st = cast("dict[str, object]", self.state.get(p_cur, {}))
        return (
            ptrs_ok
            and st.get("exp_avg") is m_old
            and st.get("exp_avg_sq") is v_old
            and st.get("step") is st_t
            and not st_t.is_cuda
            and int(st_t.item()) == exp_step
        )

    def _try_reuse_cached_plan(  # pragma: no cover
        self,
    ) -> list[tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]] | None:
        cached = self._plan_cache
        if cached is None or len(self.param_groups) != len(cached.groups):
            return None
        plan: list[
            tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]
        ] = []
        for idx, (g_idx, grp_saved, active, step_tensors, key) in enumerate(cached.groups):
            group = self.param_groups[g_idx]
            if group is not grp_saved:
                return None
            if any(
                bool(group.get(flag))
                for flag in ("amsgrad", "maximize", "capturable", "differentiable")
            ) or isinstance(group["lr"], torch.Tensor):
                return None
            grp_params = cast("list[Tensor]", group["params"])
            if len(grp_params) != len(active):
                return None
            exp_step = cached.steps[idx]
            if not all(
                self._cached_entry_valid(p_cur, entry, st_t, key_row, exp_step)
                for p_cur, entry, st_t, key_row in zip(
                    grp_params, active, step_tensors, key, strict=True
                )
            ):
                return None
            plan.append((g_idx, group, active, exp_step))
        return plan

    def _collect_triton_groups_cuda(  # pragma: no cover
        self,
    ) -> list[tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]] | None:
        reused = self._try_reuse_cached_plan()
        if reused is not None:
            return reused
        self._plan_cache = None
        plan: list[
            tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]
        ] = []
        mutated: list[Tensor] = []
        grads_read: list[Tensor] = []
        cache_entries: list[
            tuple[
                int,
                dict[str, object],
                list[tuple[Tensor, Tensor, Tensor, Tensor]],
                list[Tensor],
                tuple[tuple[int, int, int, int, int], ...],
            ]
        ] = []
        cache_steps: list[int] = []
        all_groups_active = True
        for g_idx, group in enumerate(self.param_groups):
            grp_res = self._collect_group_plan(group)
            if grp_res is None:
                return None
            active, step_val = grp_res
            if len(active) != len(cast("list[Tensor]", group["params"])):
                all_groups_active = False
            if active and step_val is not None:
                for p, g, m, v in active:
                    mutated.extend((p, m, v))
                    grads_read.append(g)
                plan.append((g_idx, group, active, step_val))
                key = tuple(
                    (p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel())
                    for p, g, m, v in active
                )
                step_tensors = [
                    cast("Tensor", cast("dict[str, object]", self.state[p])["step"])
                    for p, _, _, _ in active
                ]
                cache_entries.append((g_idx, group, active, step_tensors, key))
                cache_steps.append(step_val)
        if has_overlapping_storage(mutated) or _has_cross_storage_overlap(grads_read, mutated):
            return None
        if all_groups_active and len(cache_entries) == len(self.param_groups):
            self._plan_cache = _CachedAdamWPlan(groups=cache_entries, steps=cache_steps)
        return plan

    def _run_triton_plan_cuda(  # pragma: no cover
        self,
        plan: list[tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]],
        *,
        grad_scale: Tensor | None = None,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            msg = (
                "StrictFusedAdamW.step() must run outside CUDA Graph capture while using CPU "
                + "step counters and Python-computed bias corrections."
            )
            raise RuntimeError(msg)
        for plan_idx, (g_idx, group, active, prev_step) in enumerate(plan):
            next_step = prev_step + 1
            for p, _, _, _ in active:
                st = cast("dict[str, object]", self.state[p])
                _ = cast("Tensor", st["step"]).add_(1.0)
            if self._plan_cache is not None and plan_idx < len(self._plan_cache.steps):
                self._plan_cache.steps[plan_idx] = next_step
            cached = self._launch_cache.get(g_idx)
            key = (
                self._plan_cache.groups[plan_idx][4]
                if (self._plan_cache is not None and plan_idx < len(self._plan_cache.groups))
                else tuple(
                    (p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel())
                    for p, g, m, v in active
                )
            )
            if cached is None or cached.key != key:
                cached = _build_adamw_launch_table(active, active[0][0].device)
                self._launch_cache[g_idx] = cached
            lr = float(cast("float", group["lr"]))
            beta1, beta2 = cast("tuple[float, float]", group["betas"])
            eps = float(cast("float", group["eps"]))
            wd = float(cast("float", group["weight_decay"]))
            bc1 = 1.0 - (beta1**next_step)
            bc2 = 1.0 - (beta2**next_step)
            gs_dev = (
                grad_scale.to(device=active[0][0].device, dtype=torch.float32)
                if grad_scale is not None
                else None
            )
            _record_triton_launch("strict_adamw")
            launch_strict_adamw(
                cached.tables,
                cached.total_chunks,
                (
                    1.0 - lr * wd,
                    1.0 - beta1,
                    beta1,
                    beta2,
                    1.0 - beta2,
                    math.sqrt(bc2),
                    eps,
                    -(lr / bc1),
                ),
                use_wd=wd > 0.0,
                b1_small=(1.0 - beta1) < 0.5,
                grad_scale=gs_dev,
            )
            _INCREMENT_VERSION_FN([t for p, _, m, v in active for t in (p, m, v)])

    @torch.no_grad()
    def step_with_grad_clip(self, max_norm: float) -> Tensor:
        """Compute L2 norm over optimizer grads and apply clip-fused AdamW without extra grad HBM write."""
        all_params = [
            p
            for group in self.param_groups
            for p in cast("list[Tensor]", group["params"])
        ]
        plan = self._collect_triton_groups()
        single_device = plan is not None and (
            not plan or len({active[0][0].device for _, _, active, _ in plan}) == 1
        )
        if plan is None or not single_device:
            total_norm = torch.nn.utils.clip_grad_norm_(all_params, max_norm)
            base_step = cast("Callable[[Callable[[], float] | None], float | None]", super().step)
            _ = base_step(None)
            self.last_step_used_triton = False
            self.fallback_step_count += 1
            return total_norm
        if not plan:
            dev = all_params[0].device if all_params else torch.device("cpu")
            self.last_step_used_triton = False
            return torch.zeros((), device=dev, dtype=torch.float32)
        active_params = [p for _, _, active, _ in plan for p, _, _, _ in active]
        total_norm, clip_scale = compute_grad_clip_scale(active_params, max_norm)
        self._run_triton_plan_cuda(plan, grad_scale=clip_scale)  # pragma: no cover
        self.last_step_used_triton = True  # pragma: no cover
        self.triton_step_count += 1  # pragma: no cover
        return total_norm  # pragma: no cover

    @torch.no_grad()
    @override
    def step(
        self,
        closure: Callable[[], float] | None = None,
        *,
        grad_scale: Tensor | None = None,
    ) -> float | None:
        """Execute one strict IEEE-754 decoupled AdamW update with optional fused `grad_scale`."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        plan = self._collect_triton_groups()
        if plan is None:
            if grad_scale is not None:
                for group in self.param_groups:
                    for p in cast("list[Tensor]", group["params"]):
                        if p.grad is not None:
                            _ = p.grad.mul_(grad_scale.to(device=p.grad.device, dtype=p.grad.dtype))
            base_step = cast("Callable[[Callable[[], float] | None], float | None]", super().step)
            _ = base_step(None)
            self.last_step_used_triton = False
            self.fallback_step_count += 1
            return loss
        self._run_triton_plan_cuda(plan, grad_scale=grad_scale)  # pragma: no cover
        self.last_step_used_triton = bool(plan)  # pragma: no cover
        self.triton_step_count += int(bool(plan))  # pragma: no cover
        return loss  # pragma: no cover
