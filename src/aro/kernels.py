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
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast, final, override

import torch

from aro._triton_ops import (
    ADAMW_BLOCK_SIZE,
    LOSS_ONLY_TRITON_KERNEL_NAMES,
    PURE_FORWARD_TRITON_KERNEL_NAMES,
    audit_triton_kernel_sources,
    launch_affine_overwrite_weights_bwd,
    launch_affine_overwrite_weights_fwd,
    launch_alg_gap_weights_stats_bwd,
    launch_alg_gap_weights_stats_fwd,
    launch_exact_pairwise_dist_sq_bwd,
    launch_exact_pairwise_dist_sq_fwd,
    launch_rational_swiglu_packed,
    launch_strict_adamw,
    launch_vocab_alg_gap_nll_bwd,
    launch_vocab_alg_gap_nll_fwd,
    triton_available,
)
from aro._triton_ops import (
    audit_triton_ast_for_transcendentals as _audit_triton_ast_for_transcendentals,
)
from aro.geometry import (
    alg_gap_nll,
    alg_gap_weights_and_min,
    alg_sigmoid,
    cached_causal_mask,
    cached_pos0_mask,
    cached_valid_past_mask,
    pairwise_point_dist_sq,
    rational_sigmoid,
    safe_div,
    safe_sqrt,
    work_float_dtype,
)

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable, Generator, Iterable, Sequence

    from torch import Tensor

type ARORuntimeMode = Literal["reference", "stage2b"]
type GapMaskMode = Literal["none", "causal", "strict_past"]

STAGE2B_PURE_FORWARD_CUSTOM_OPS: tuple[str, ...] = (
    "aro::rational_swiglu_packed_fwd",
    "aro::alg_gap_weights_stats_fwd",
    "aro::exact_pairwise_dist_sq_fwd",
    "aro::affine_overwrite_weights_fwd",
)
STAGE2B_LOSS_ONLY_CUSTOM_OPS: tuple[str, ...] = ("aro::vocab_alg_gap_nll_fwd",)

_RUNTIME_MODE: contextvars.ContextVar[ARORuntimeMode] = contextvars.ContextVar(
    "aro_runtime_mode", default="reference"
)
_TRITON_LAUNCH_COUNTS: dict[str, int] = {
    "rational_swiglu_fwd": 0,
    "rational_swiglu_bwd": 0,
    "alg_gap_fwd": 0,
    "alg_gap_bwd": 0,
    "vocab_nll_fwd": 0,
    "vocab_nll_bwd": 0,
    "exact_dist_fwd": 0,
    "exact_dist_bwd": 0,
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
_MAX_TRITON_GAP_SEQ_LEN = 2048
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
        torch.empty_like(d2_2d),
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
    return torch.empty_like(d2_2d), torch.empty_like(beta_1d)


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
        torch.empty_like(dot_2d),
        torch.empty_like(p_sq_1d),
        torch.empty_like(e_sq_1d),
        torch.empty_like(denom_0d),
        torch.empty_like(gamma_0d),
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
    q_3d: torch.Tensor, k_3d: torch.Tensor, causal: bool
) -> torch.Tensor:  # pragma: no cover
    _record_triton_launch("exact_dist_fwd")
    return launch_exact_pairwise_dist_sq_fwd(q_3d.contiguous(), k_3d.contiguous(), causal=causal)


def _fake_exact_pairwise_dist_sq_fwd(q_3d: Tensor, k_3d: Tensor, causal: bool) -> Tensor:  # pragma: no cover
    return q_3d.new_empty((q_3d.shape[0], q_3d.shape[1], k_3d.shape[1]))


def _impl_exact_pairwise_dist_sq_bwd(  # pragma: no cover
    q_3d: torch.Tensor,
    k_3d: torch.Tensor,
    grad_out: torch.Tensor,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _record_triton_launch("exact_dist_bwd")
    return launch_exact_pairwise_dist_sq_bwd(
        q_3d.contiguous(), k_3d.contiguous(), grad_out.resolve_neg(), causal=causal
    )


def _fake_exact_pairwise_dist_sq_bwd(  # pragma: no cover
    q_3d: Tensor,
    k_3d: Tensor,
    grad_out: Tensor,
    causal: bool,
) -> tuple[Tensor, Tensor]:
    _ = grad_out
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
    return torch.empty_like(d2_2d), torch.empty_like(d2_2d)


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
    return torch.empty_like(d2_2d), torch.empty_like(beta_1d), torch.empty_like(tau_0d)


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


# ---------------------------------------------------------------------------
# Public fused pure-algebraic / strict-FP32 entry points with CPU/FP64 fallbacks
# ---------------------------------------------------------------------------


class _PackedProjection(torch.autograd.Function):
    """Zero-copy cat for disjoint parameter slices bound during graph preparation."""

    @staticmethod
    def forward(ctx: _AutogradCtx, packed: Tensor, *weights: Tensor) -> Tensor:
        ctx.save_for_backward(*weights)
        return packed

    @staticmethod
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[None, *tuple[Tensor, ...]]:
        sizes = [w.shape[0] for w in ctx.saved_tensors]
        return None, *grad_outputs[0].split(sizes)


def packed_projection(packed: Tensor, weights: tuple[Tensor, ...]) -> Tensor:
    """Attach independent gradient edges to the capture-time packed weight."""
    return cast("Tensor", _PackedProjection.apply(packed, *weights))


def _bf16_mm(left: Tensor, right: Tensor) -> Tensor:
    if left.is_cuda:
        if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
            raise RuntimeError("Disable BF16 reduced-precision reductions before mixed projection training")
        return torch.mm(left, right, out_dtype=torch.float32)
    # CPU lacks aten::mm.dtype. Preserve BF16 operand rounding and FP32 accumulation.
    return torch.mm(left.float(), right.float())


class _BF16Linear(torch.autograd.Function):
    """Round only GEMM operands. A cast's ordinary backward would round dW to BF16."""

    @staticmethod
    def forward(ctx: _AutogradCtx, x: Tensor, weight: Tensor) -> Tensor:
        x16, w16 = x.bfloat16(), weight.bfloat16()
        ctx.save_for_backward(x16, w16)
        return _bf16_mm(x16, w16.T)

    @staticmethod
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor]:
        x16, w16 = ctx.saved_tensors
        g16 = grad_outputs[0].bfloat16()
        return _bf16_mm(g16, w16), _bf16_mm(g16.T, x16)


def scalar_projection(x: Tensor, weight: Tensor, *, bf16: bool) -> Tensor:
    """Bias-free scalar projection with optional BF16 operands and FP32 results."""
    if not bf16:
        return torch.nn.functional.linear(x, weight)
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("Selective BF16 requires FP32 inputs and master weights")
    out = cast("Tensor", _BF16Linear.apply(x.reshape(-1, x.shape[-1]), weight))
    return out.view(*x.shape[:-1], weight.shape[0])


def alg_swiglu_packed(ab: Tensor) -> Tensor:
    """Compute `(a * alg_sigmoid(a)) * b` on packed `(..., 2 * H)` tensor (Inductor-fusible)."""
    a, b = ab.chunk(2, dim=-1)
    return (a * alg_sigmoid(a)) * b


def _impl_rational_swiglu_fwd(ab: torch.Tensor, bf16_output: bool) -> torch.Tensor:
    _record_triton_launch("rational_swiglu_fwd")
    return launch_rational_swiglu_packed(ab, bf16_output=bf16_output)


def _impl_rational_swiglu_bwd(ab: torch.Tensor, grad: torch.Tensor, bf16_output: bool) -> torch.Tensor:
    _record_triton_launch("rational_swiglu_bwd")
    return launch_rational_swiglu_packed(ab, grad, bf16_output=bf16_output)


def _fake_rational_swiglu_fwd(ab: Tensor, bf16_output: bool) -> Tensor:
    return ab.new_empty((*ab.shape[:-1], ab.shape[-1] // 2), dtype=torch.bfloat16 if bf16_output else ab.dtype)


def _fake_rational_swiglu_bwd(ab: Tensor, grad: Tensor, bf16_output: bool) -> Tensor:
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
    cast("_AutogradCtx", ctx).save_for_backward(inputs[0])


def _bwd_rational_swiglu(ctx: object, grad: Tensor) -> tuple[Tensor, None]:
    (ab,) = cast("_AutogradCtx", ctx).saved_tensors
    return _OP_RATIONAL_BWD(ab, grad.float(), False), None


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
        return _OP_RATIONAL_FWD(ab, False)
    a, b = ab.chunk(2, dim=-1)
    return (a * rational_sigmoid(a)) * b


class _BF16RationalFFN(torch.autograd.Function):
    """Fuse GEMM operand casts into the gate stores without rounding the incoming gate gradient."""

    @staticmethod
    def forward(ctx: _AutogradCtx, x: Tensor, w12: Tensor, w3: Tensor) -> Tensor:
        x16, w12_16, w3_16 = x.bfloat16(), w12.bfloat16(), w3.bfloat16()
        ab = _bf16_mm(x16, w12_16.T)
        hidden = _OP_RATIONAL_FWD(ab, True)
        ctx.save_for_backward(x16, w12_16, w3_16, ab, hidden)
        return _bf16_mm(hidden, w3_16.T)

    @staticmethod
    def backward(ctx: _AutogradCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x16, w12_16, w3_16, ab, hidden = ctx.saved_tensors
        dy = grad_outputs[0].bfloat16()
        dh = _bf16_mm(dy, w3_16)
        dab = _OP_RATIONAL_BWD(ab, dh, True)
        return _bf16_mm(dab, w12_16), _bf16_mm(dab.T, x16), _bf16_mm(dy.T, hidden)


def try_bf16_rational_ffn(x: Tensor, w12: Tensor, w3: Tensor) -> Tensor | None:
    """Use fused stores only on the opt-in Stage 2b mixed projection path."""
    if not _can_use_triton_fp32_cuda(x) or x.numel() == 0 or w12.shape[0] == 0 or w12.shape[0] % 2:
        return None
    if w12.dtype != torch.float32 or w3.dtype != torch.float32:
        raise ValueError("Selective BF16 requires FP32 inputs and master weights")
    out = cast("Tensor", _BF16RationalFFN.apply(x.reshape(-1, x.shape[-1]), w12, w3))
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


def fused_alg_gap_weights_and_stats(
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
    valid_shape = (
        0 < seq_len <= _MAX_TRITON_GAP_SEQ_LEN and (mask_mode == "none" or is_square) and d2.numel() > 0
    )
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
    mean_d = (alpha * safe_sqrt(d2)).sum(dim=-1)
    mean_d2 = (alpha * d2).sum(dim=-1)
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


def _is_triton_adamw_tensor_pair(p: Tensor, grad: Tensor) -> bool:  # pragma: no cover
    return (
        p.is_cuda
        and grad.device == p.device
        and p.dtype == torch.float32
        and grad.dtype == torch.float32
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

    def _collect_triton_groups_cuda(  # pragma: no cover
        self,
    ) -> list[tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]] | None:
        plan: list[
            tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]
        ] = []
        mutated: list[Tensor] = []
        for g_idx, group in enumerate(self.param_groups):
            grp_res = self._collect_group_plan(group)
            if grp_res is None:
                return None
            active, step_val = grp_res
            if active and step_val is not None:
                for p, _, m, v in active:
                    mutated.extend((p, m, v))
                plan.append((g_idx, group, active, step_val))
        if has_overlapping_storage(mutated):
            return None
        return plan

    def _run_triton_plan_cuda(  # pragma: no cover
        self,
        plan: list[tuple[int, dict[str, object], list[tuple[Tensor, Tensor, Tensor, Tensor]], int]],
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            msg = (
                "StrictFusedAdamW.step() must run outside CUDA Graph capture while using CPU "
                + "step counters and Python-computed bias corrections."
            )
            raise RuntimeError(msg)
        for g_idx, group, active, prev_step in plan:
            next_step = prev_step + 1
            for p, _, _, _ in active:
                st = cast("dict[str, object]", self.state[p])
                _ = cast("Tensor", st["step"]).add_(1.0)
            key = tuple(
                (p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel())
                for p, g, m, v in active
            )
            cached = self._launch_cache.get(g_idx)
            if cached is None or cached.key != key:
                cached = _build_adamw_launch_table(active, active[0][0].device)
                self._launch_cache[g_idx] = cached
            lr = float(cast("float", group["lr"]))
            beta1, beta2 = cast("tuple[float, float]", group["betas"])
            eps = float(cast("float", group["eps"]))
            wd = float(cast("float", group["weight_decay"]))
            bc1 = 1.0 - (beta1**next_step)
            bc2 = 1.0 - (beta2**next_step)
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
            )
            _INCREMENT_VERSION_FN([t for p, _, m, v in active for t in (p, m, v)])

    @torch.no_grad()
    @override
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Execute one strict IEEE-754 decoupled AdamW update."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        plan = self._collect_triton_groups()
        if plan is None:
            base_step = cast("Callable[[Callable[[], float] | None], float | None]", super().step)
            _ = base_step(None)
            self.last_step_used_triton = False
            self.fallback_step_count += 1
            return loss
        self._run_triton_plan_cuda(plan)  # pragma: no cover
        self.last_step_used_triton = bool(plan)  # pragma: no cover
        self.triton_step_count += int(bool(plan))  # pragma: no cover
        return loss  # pragma: no cover
