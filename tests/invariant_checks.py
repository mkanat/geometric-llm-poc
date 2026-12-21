"""Test-only invariant checks: transcendental-free forward audit and future-token causality."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast, final, override

import torch
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC2701

from aro.geometry import cached_eye_bool, work_float_dtype

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel

_ALLOWED_PURE_ALGEBRAIC_OP_BASES: frozenset[str] = frozenset(
    {
        # Exact Euclidean / algebraic arithmetic & linear algebra
        "_fused_rms_norm",
        "abs",
        "abs_",
        "add",
        "add_",
        "addmm",
        "amax",
        "amin",
        "baddbmm",
        "bmm",
        "clamp",
        "clamp_",
        "clamp_max",
        "clamp_max_",
        "clamp_min",
        "clamp_min_",
        "cummax",
        "cumprod",
        "cumsum",
        "div",
        "div_",
        "dot",
        "fmod",
        "geqrf",
        "linalg_cholesky",
        "linalg_cholesky_ex",
        "linalg_eigh",
        "linalg_householder_product",
        "linalg_qr",
        "linalg_svd",
        "linear",
        "matmul",
        "max",
        "maximum",
        "mean",
        "min",
        "minimum",
        "mm",
        "mul",
        "mul_",
        "mv",
        "neg",
        "neg_",
        "orgqr",
        "ormqr",
        "prod",
        "reciprocal",
        "reciprocal_",
        "relu",
        "relu_",
        "remainder",
        "rms_norm",
        "rsqrt",
        "rsqrt_",
        "rsub",
        "sign",
        "sqrt",
        "sqrt_",
        "square",
        "square_",
        "std",
        "sub",
        "sub_",
        "sum",
        "trace",
        "var",
        # Comparisons, masks, ordering, & boolean predicates
        "__and__",
        "__or__",
        "__xor__",
        "all",
        "any",
        "argmax",
        "argmin",
        "bitwise_and",
        "bitwise_not",
        "bitwise_or",
        "bitwise_xor",
        "eq",
        "ge",
        "gt",
        "isfinite",
        "isinf",
        "isnan",
        "le",
        "logical_and",
        "logical_not",
        "logical_or",
        "lt",
        "masked_fill",
        "masked_fill_",
        "masked_select",
        "ne",
        "sort",
        "topk",
        "where",
        # Structural views, indexing, tensor allocation, & dtype/device casts
        "_local_scalar_dense",
        "_to_copy",
        "_unsafe_view",
        "alias",
        "arange",
        "as_strided",
        "cat",
        "chunk",
        "clone",
        "constant_pad_nd",
        "contiguous",
        "copy_",
        "detach",
        "diag",
        "diagonal",
        "embedding",
        "empty",
        "empty_like",
        "empty_strided",
        "expand",
        "expand_as",
        "eye",
        "fill_",
        "flatten",
        "flip",
        "full",
        "full_like",
        "gather",
        "index",
        "index_add",
        "index_add_",
        "index_copy",
        "index_copy_",
        "index_put",
        "index_put_",
        "index_select",
        "item",
        "lift_fresh",
        "lift_fresh_copy",
        "narrow",
        "new_empty",
        "new_full",
        "new_ones",
        "new_zeros",
        "ones",
        "ones_like",
        "pad",
        "permute",
        "repeat",
        "repeat_interleave",
        "reshape",
        "resolve_conj",
        "resolve_neg",
        "roll",
        "scalar_tensor",
        "scatter",
        "scatter_",
        "scatter_add",
        "scatter_add_",
        "select",
        "slice",
        "split",
        "split_with_sizes",
        "squeeze",
        "stack",
        "t",
        "to",
        "transpose",
        "tril",
        "triu",
        "unbind",
        "unflatten",
        "unsqueeze",
        "view",
        "view_as",
        "zero_",
        "zeros",
        "zeros_like",
    }
)


@dataclass(frozen=True, slots=True)
class OpAuditResult:
    """Runtime ATen dispatch audit results for one pure-geometry forward pass."""

    transcendental_ops: tuple[str, ...]
    unexpected_dtypes: tuple[str, ...]
    total_ops: int


_ALLOWED_NORM_ORDERS: frozenset[float] = frozenset(
    {0.0, 1.0, 2.0, float("inf"), float("-inf")}
)


def _is_allowed_norm_ord(ord_arg: object) -> bool:
    return ord_arg is None or (
        isinstance(ord_arg, (int, float))
        and not isinstance(ord_arg, bool)
        and float(ord_arg) in _ALLOWED_NORM_ORDERS
    )


def _is_transcendental_op(
    op_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object] | None = None,
) -> bool:
    """Fail-closed allowlist: flag ANY op outside strict Euclidean/algebraic/structural primitives."""
    parts = op_name.split(".")
    base = parts[1] if len(parts) >= 2 and parts[0] == "aten" else op_name
    if base in _ALLOWED_PURE_ALGEBRAIC_OP_BASES:
        return False
    if base in {"linalg_vector_norm", "norm"}:
        ord_arg = (
            args[1]
            if len(args) >= 2
            else (None if kwargs is None else kwargs.get("ord", kwargs.get("p")))
        )
        return not _is_allowed_norm_ord(ord_arg)
    if (
        op_name.startswith(("aten.pow.Tensor_Scalar", "aten.pow_.Scalar"))
        and len(args) >= 2
    ):
        exp_arg = args[1]
        if (
            isinstance(exp_arg, (int, float))
            and not isinstance(exp_arg, bool)
            and float(exp_arg).is_integer()
        ):
            return False
    return True


def _collect_unexpected_dtypes(
    val: object,
    expected_dtype: torch.dtype,
    op_name: str,
    seen: list[str],
) -> None:
    if isinstance(val, torch.Tensor):
        if val.is_floating_point() and val.dtype != expected_dtype:
            seen.append(f"{op_name}:{val.dtype}")
    elif isinstance(val, (tuple, list)):
        for item in cast("Sequence[object]", val):
            _collect_unexpected_dtypes(item, expected_dtype, op_name, seen)


@dataclass(slots=True)
class _AuditState:
    expected_dtype: torch.dtype
    transcendental: list[str] = field(default_factory=list)
    unexpected_dtypes: list[str] = field(default_factory=list)
    total_ops: int = 0


def audit_pure_forward_ops(
    fn: Callable[[], Tensor],
    *,
    expected_dtype: torch.dtype,
) -> tuple[Tensor, OpAuditResult]:
    """Execute `fn()` under runtime ATen dispatch auditing for transcendentals and float dtype."""
    state = _AuditState(expected_dtype=expected_dtype)

    @final
    class _Mode(TorchDispatchMode):
        @override
        def __torch_dispatch__(
            self,
            func: object,
            types: tuple[type, ...],
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            op_name = str(func)
            state.total_ops += 1
            if _is_transcendental_op(op_name, args, kwargs):
                state.transcendental.append(op_name)
            callable_fn = cast("Callable[..., object]", func)
            out = callable_fn(*args, **({} if kwargs is None else kwargs))
            _collect_unexpected_dtypes(
                out, state.expected_dtype, op_name, state.unexpected_dtypes
            )
            return out

    with _Mode():
        out = fn()
    return (
        out,
        OpAuditResult(
            transcendental_ops=tuple(sorted(set(state.transcendental))),
            unexpected_dtypes=tuple(sorted(set(state.unexpected_dtypes))),
            total_ops=state.total_ops,
        ),
    )


@torch.no_grad()
def measure_causal_leakage(
    model: AROLanguageModel,
    sample_ids: Tensor,
) -> float:
    """Perturb future tokens after `seq_len // 2` and measure max output drift at earlier slots."""
    was_train = model.training
    _ = model.eval()
    try:
        dev = model.token_emb.device
        ids = sample_ids.to(dev)
        seq_len = int(ids.shape[1])
        if seq_len < 2:
            raise ValueError(
                f"sample_ids requires seq_len >= 2 for causality check, got {seq_len}"
            )
        split = seq_len // 2
        pert = ids.clone()
        pert[:, split + 1 :] = (pert[:, split + 1 :] + 1) % model.cfg.vocab_size
        out_base = model.forward_pure_probs(ids)[:, : split + 1, :]
        out_pert = model.forward_pure_probs(pert)[:, : split + 1, :]
        return float((out_base - out_pert).abs().max().item())
    finally:
        _ = model.train(was_train)


def channel_pairwise_dist_sq(u: Tensor) -> Tensor:
    """Compute exact pairwise squared Frobenius distances for `(..., n, C, N)` points."""
    work_dtype = work_float_dtype(u.dtype)
    u_w = (u - u[..., :1, :, :]).flatten(-2).to(work_dtype)
    sq = (u_w * u_w).sum(dim=-1)
    gram = torch.matmul(u_w, u_w.transpose(-1, -2))
    d2 = (sq.unsqueeze(-1) + sq.unsqueeze(-2) - 2.0 * gram).clamp_min(0.0)
    return d2.masked_fill(cached_eye_bool(u.shape[-3], u.device), 0.0)


def pairwise_rms_scale_oracle(
    d2: Tensor,
    *,
    ref_scale: Tensor | None = None,
    ref_weight: float = 1e-3,
) -> Tensor:
    """Test-only O(L^2) causal RMS pairwise distance oracle from squared distances `d2`."""
    seq_len = d2.shape[-1]
    prefix_sum = d2.cumsum(dim=-2).cumsum(dim=-1).diagonal(dim1=-2, dim2=-1)
    counts = torch.arange(1, seq_len + 1, device=d2.device, dtype=d2.dtype)
    mean_d2 = (prefix_sum / (counts * counts)).unsqueeze(-1)
    if ref_scale is not None:
        ref_d2 = (ref_scale.to(d2.dtype) ** 2) * ref_weight
        while ref_d2.ndim < mean_d2.ndim:
            ref_d2 = ref_d2.unsqueeze(-1)
        mean_d2 = torch.add(mean_d2, ref_d2)
    return torch.sqrt(mean_d2.clamp_min(1e-30))
