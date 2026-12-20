"""Strict IEEE-754 opt-in Stage 2b kernels and exact analytic-backward custom ops for ARO.

Provides explicit runtime-mode separation (`ARORuntimeMode = 'reference' | 'stage2b'`, defaulting
to `'reference'` so archived Priority 3 arithmetic remains intact unless opted in) plus
strict-FP32 accelerations with zero transcendental ops in pure-forward kernels,
exact tie-aware analytic backwards, and automatic pure-PyTorch fallbacks for CPU, FP64, and
ATen dispatch auditing (`TorchDispatchMode`):

  1. `alg_swiglu_packed`: Inductor-fusible packed `(a * alg_sigmoid(a)) * b`.
  2. `fused_alg_gap_weights_and_stats`: register-resident algebraic sec. 13 gap weights plus
     optional `(mean_d, mean_d2)` without materializing `(B, H, L, L)` `d_hat = safe_sqrt(d2_hat)`.
  3. `fused_vocab_alg_gap_nll`: tiled vocabulary squared-distance + algebraic-gap NLL loss
     (loss-only `tl.log`) without materializing `(B, L, V)` distance/gap/gradient intermediates.
  4. `exact_pairwise_dist_sq`: cancellation-free direct `sum_d (q_id - k_jd)^2` (forward &
     backward) eliminating `q^2 + k^2 - 2 q^T k` precision loss at exact witness matches.
  5. `rational_swiglu_packed`: Horner gate with a recomputing analytic backward.
"""

from __future__ import annotations

import contextvars
import importlib
import math
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import torch

from aro._triton_ops import (
    FAST_HOPPER,
    hopper_staged,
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
    launch_vocab_alg_gap_nll_bwd,
    launch_vocab_alg_gap_nll_fwd,
    pack_readout,
    triton_available,
)
from aro.geometry import (
    alg_gap_nll,
    alg_gap_weights_and_min,
    alg_sigmoid,
    cached_arange_1,
    cached_causal_mask,
    cached_valid_past_mask,
    causal_prefix_rms_scale,
    pairwise_point_dist_sq,
    rational_sigmoid,
    safe_div,
    safe_sqrt,
    work_float_dtype,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from contextlib import AbstractContextManager

    from torch import Tensor

type ARORuntimeMode = Literal["reference", "stage2b"]
type GapMaskMode = Literal["none", "causal", "strict_past"]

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
# `(channels, hidden channels, N)` shapes accepted by the fused geometric FFN under `fast_hopper_mode`.
_HOPPER_GEOM_BLOCK_DIMS: frozenset[tuple[int, int, int]] = frozenset(
    {
        (8, 16, 64),
        (6, 12, 128),
        (4, 8, 128),
    }
)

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
    fast_bwd: bool


class _VocabBwdCtx(_AutogradCtx, Protocol):
    log2_power: int
    norm_bias_lambda: float
    fast_hopper: bool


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
    fast_hopper: bool,  # noqa: FBT001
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
        fast_hopper=fast_hopper,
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
    fast_hopper: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (targets_1d, d2_min, z_out, k_min, g_out, log2_power, norm_bias_lambda, fast_hopper)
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
    typed_ctx.fast_hopper = FAST_HOPPER.get()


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
        typed_ctx.fast_hopper,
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
    """Centered-BMM distance backward used by `fast_dist_bwd_mode` (enabled by `fast_hopper_mode`).

    Subtracting the shared query/key centroid before the GEMMs keeps the expansion
    `2 * (rowsum(G) * q - G @ k)` accurate under large common translations.
    """
    center = 0.5 * (q_3d.mean(dim=1, keepdim=True) + k_3d.mean(dim=1, keepdim=True))
    q_c = q_3d - center
    k_c = k_3d - center
    g_q = 2.0 * (grad_out.sum(dim=-1, keepdim=True) * q_c - torch.bmm(grad_out, k_c))
    g_k = 2.0 * (
        grad_out.sum(dim=-2).unsqueeze(-1) * k_c - torch.bmm(grad_out.transpose(-1, -2), q_c)
    )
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
    return launch_segment_scan(x.contiguous(), starts.contiguous(), reverse=reverse)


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


def _panel_forward(
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], power: int, bias: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return `(loss, raw, dist, low, gap, inv, w, z)` for one reference readout panel."""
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
    return loss, raw, dist, low, gap, inv, w, z


def _panel_reference(  # noqa: PLR0914
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    weight: Tensor,
    power: int,
    bias: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    dot, _, _, den, target, gamma = inputs
    loss, raw, dist, low, gap, inv, w, z = _panel_forward(inputs, power, bias)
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


def _panel_plan(points: Tensor, vocab: Tensor) -> tuple[bool, int, bool, Tensor]:
    """Return `(gpu, panel_rows, native_bf16, vocab_operand)` shared by both panel losses."""
    gpu = _can_use_triton_fp32_cuda(points)
    size = vocab.shape[0]
    panel = max(1, (64 << 20 if gpu else 1 << 20) // size)
    if gpu and panel >= 128:
        # Keep both reduction and output dimensions aligned for the gradient GEMMs.
        panel -= panel % 128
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
    return gpu, panel, native, e_mm


def _panel_dot(x: Tensor, e_mm: Tensor, *, gpu: bool, native: bool) -> tuple[Tensor, Tensor]:
    """Return one panel's `(points @ vocab^T, points operand)` in the planned precision."""
    dot = x.new_empty((x.shape[0], e_mm.shape[-2]))
    x_mm = x.bfloat16() if native else pack_readout(x) if gpu else x
    if gpu:
        launch_readout_mm(x_mm, e_mm, dot, trans_b=True)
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
    bias: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    # Compute the scalar loss and its first derivatives together. Only the
    # point/vocabulary gradients survive the panel loop, even under AOTAutograd.
    gpu, panel, native, e_mm = _panel_plan(points, vocab)
    rows = points.shape[0]
    gp, ge = torch.empty_like(points), torch.zeros_like(vocab)
    gn, gd, gg = torch.zeros_like(norms), torch.zeros_like(den), torch.zeros_like(gamma)
    total = points.new_zeros(())
    for start in range(0, rows, panel):
        sl = slice(start, start + panel)
        x = points[sl]
        fraction = x.shape[0] / rows
        weight = points.new_full((), fraction)
        dot, x_mm = _panel_dot(x, e_mm, gpu=gpu, native=native)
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


def _impl_panel_loss_only(  # noqa: PLR0913, PLR0917
    points: torch.Tensor,
    vocab: torch.Tensor,
    norms: torch.Tensor,
    den: torch.Tensor,
    targets: torch.Tensor,
    gamma: torch.Tensor,
    power: int,
    bias: float,
) -> torch.Tensor:
    # Evaluation needs only the loss: skip every derivative, its GEMMs and its scratch.
    gpu, panel, native, e_mm = _panel_plan(points, vocab)
    rows = points.shape[0]
    total = points.new_zeros(())
    for start in range(0, rows, panel):
        sl = slice(start, start + panel)
        x = points[sl]
        dot, _ = _panel_dot(x, e_mm, gpu=gpu, native=native)
        inputs = (dot, x.square().sum(1), norms, den, targets[sl], gamma)
        if gpu:
            _record_triton_launch("vocab_nll_fwd")
            # Same launch configuration as training, so the loss matches it bitwise.
            tie_grad = x.new_empty(x.shape[0]) if native else None
            loss = launch_vocab_alg_gap_nll_fwd(
                inputs, log2_power=power, norm_bias_lambda=bias, tie_grad=tie_grad
            )[0]
        else:
            loss = _panel_forward(inputs, power, bias)[0]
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
    bias: float,
) -> Tensor:
    _ = vocab, norms, den, targets, gamma, power, bias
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
    norm_bias_lambda: float,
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
        norm_bias_lambda,
    )
    trainable = (points, vocab, norms, den, gamma)
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in trainable):
        return _PANEL_LOSS_ONLY(*args)
    return _PANEL_LOSS(*args)[0]


def fused_causal_prefix_rms_scale(
    u: Tensor,
    *,
    causal: bool = False,
    ref_scale: Tensor | None = None,
    ref_weight: float = 1e-4,
    starts: Tensor | None = None,
) -> Tensor:
    """Compute exact O(L) Sim(N)-equivariant RMS pairwise scale using Triton Welford on CUDA FP32.

    `starts` (per-position document starts) requires `causal=True`.
    """
    if starts is not None and not causal:
        raise ValueError("Document starts require causal=True")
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
    fast_bwd: bool,  # noqa: FBT001
) -> tuple[torch.Tensor, torch.Tensor]:
    if fast_bwd:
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
    fast_bwd: bool,  # noqa: FBT001
) -> tuple[Tensor, Tensor]:
    _ = grad_out, causal, fast_bwd
    return q_3d.new_empty(q_3d.shape), k_3d.new_empty(k_3d.shape)


_OP_EXACT_DIST_BWD = cast(
    "Callable[[Tensor, Tensor, Tensor, bool, bool], tuple[Tensor, Tensor]]",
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
    # Backward follows the forward's mode even when it runs outside the mode's scope.
    state.fast_bwd = get_fast_dist_bwd()


def _bwd_exact_pairwise_dist_sq(ctx: object, grad_out: Tensor) -> tuple[Tensor, Tensor, None]:  # pragma: no cover
    state = cast("_DistanceBwdCtx", ctx)
    q_3d, k_3d = state.saved_tensors
    gq, gk = _OP_EXACT_DIST_BWD(q_3d, k_3d, grad_out, state.causal, state.fast_bwd)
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
        and (not fast_hopper_enabled() or (num_ch, hid_ch, dim_n) in _HOPPER_GEOM_BLOCK_DIMS)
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
    dg: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Run fused register-resident Triton `GeometricEquivariantBlock` when eligible on Stage 2b CUDA."""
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
    if fast_hopper_enabled():
        # Eligibility admits only `_HOPPER_GEOM_BLOCK_DIMS` here. Round only the centered channel operands. The residual and all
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
    if not can_use_flash_alg_attn(u_c) or not _flash_alg_shapes_valid(
        geom_inputs, scalar_inputs, head_params, log2_power=log2_power
    ):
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
    """Explicit backward for aten::bmm.dtype, which has no native derivative.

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
        _require_fp32_reduction(x)
        x16, w12_16, w3_16 = x.bfloat16(), w12.bfloat16(), w3.bfloat16()
        ab = torch.mm(x16, w12_16.T) if fast_hopper_enabled() else _bf16_mm(x16, w12_16.T)
        hidden = _OP_RATIONAL_FWD(ab, True)  # noqa: FBT003
        ctx.save_for_backward(x16, w12_16, w3_16, ab, hidden)
        return torch.mm(hidden, w3_16.T) if ab.dtype == torch.bfloat16 else _bf16_mm(hidden, w3_16.T)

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
