"""Test-only invariant checks: transcendental-free forward audit and future-token causality."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast, final, override

import torch
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC2701

from aro.geometry import anchor_to_starts, cached_eye_bool, work_float_dtype
from aro.kernels import fused_causal_prefix_rms_scale

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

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


def anchored_prefix_rms_scale(
    u: Tensor, *, ref_scale: Tensor, starts: Tensor | None = None, ref_weight: float = 1e-3
) -> Tensor:
    """Anchor `(B, ..., L, C, N)` points to their document starts, then take the causal RMS scale."""
    time_dim = u.ndim - 3
    if starts is None:
        starts = torch.zeros((u.shape[0], u.shape[time_dim]), device=u.device, dtype=torch.long)
    return fused_causal_prefix_rms_scale(
        u - anchor_to_starts(u, starts, time_dim=time_dim),
        ref_scale=ref_scale,
        ref_weight=ref_weight,
        starts=starts,
    )


def ref_channel_proj_fwd(weight: Tensor, x: Tensor) -> Tensor:
    """Pure-PyTorch reference for `launch_channel_proj_fwd`."""
    c_out, c_in = weight.shape
    dim_n = x.shape[-1]
    out = torch.matmul(weight, x.reshape(-1, c_in, dim_n))
    return out.reshape(*x.shape[:-2], c_out, dim_n)


def ref_channel_proj_bwd(weight: Tensor, x: Tensor, grad_out: Tensor) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_channel_proj_bwd`, returning `(g_w, g_x)`."""
    c_out, c_in = weight.shape
    dim_n = x.shape[-1]
    x_3d = x.reshape(-1, c_in, dim_n)
    go_3d = grad_out.reshape(-1, c_out, dim_n)
    g_w = torch.einsum("tcd,tid->ci", go_3d, x_3d)
    g_x = torch.matmul(weight.transpose(0, 1), go_3d).reshape_as(x)
    return g_w, g_x


def ref_anchor_project_uv_fwd(  # noqa: PLR0913, PLR0917
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    n_metric_heads: int,
    metric_head_ch: int,
    n_heads: int,
    head_ch: int,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_anchor_project_uv_fwd`."""
    batch, seq_len, _, dim_n = x.shape
    anchor = x.gather(1, starts[:, :, None, None].expand_as(x))
    x_rel = x - anchor
    uv = ref_channel_proj_fwd(w_uv, x_rel)
    m_total = n_metric_heads * metric_head_ch
    v_total = n_heads * head_ch
    u_raw, v_raw = torch.split(uv, [m_total, v_total], dim=2)
    u_flat = (
        u_raw.view(batch, seq_len, n_metric_heads, metric_head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, n_metric_heads, seq_len, metric_head_ch * dim_n)
    )
    v_flat = (
        v_raw.view(batch, seq_len, n_heads, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, n_heads, seq_len, head_ch * dim_n)
    )
    return u_flat, v_flat


def ref_anchor_project_uv_bwd(
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    g_u_flat: Tensor,
    g_v_flat: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_anchor_project_uv_bwd`, returning `(g_x, g_w_uv)`."""
    batch, seq_len, _, dim_n = x.shape
    x_rel = x - x.gather(1, starts[:, :, None, None].expand_as(x))
    g_u_ch = (
        g_u_flat.view(batch, g_u_flat.shape[1], seq_len, g_u_flat.shape[3] // dim_n, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, -1, dim_n)
    )
    g_v_ch = (
        g_v_flat.view(batch, g_v_flat.shape[1], seq_len, g_v_flat.shape[3] // dim_n, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, -1, dim_n)
    )
    g_w_uv, g_x_rel = ref_channel_proj_bwd(w_uv, x_rel, torch.cat([g_u_ch, g_v_ch], dim=2))
    g_x = g_x_rel.clone()
    _ = g_x.scatter_add_(1, starts[:, :, None, None].expand_as(g_x_rel), -g_x_rel)
    return g_x, g_w_uv


def ref_combine_spatial_out_fwd(
    x: Tensor,
    v_agg_flat: Tensor,
    w_out: Tensor,
    res_alpha: Tensor,
) -> Tensor:
    """Pure-PyTorch reference for `launch_combine_spatial_out_fwd`."""
    batch, seq_len, _, dim_n = x.shape
    n_heads = v_agg_flat.shape[1]
    head_ch = v_agg_flat.shape[3] // dim_n
    agg = (
        v_agg_flat.view(batch, n_heads, seq_len, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, n_heads * head_ch, dim_n)
    )
    return x + res_alpha.reshape(()) * ref_channel_proj_fwd(w_out, agg)


def ref_combine_spatial_out_bwd(
    v_agg_flat: Tensor,
    w_out: Tensor,
    res_alpha: Tensor,
    g_x_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_combine_spatial_out_bwd`."""
    batch, seq_len, _, dim_n = g_x_out.shape
    n_heads = v_agg_flat.shape[1]
    head_ch = v_agg_flat.shape[3] // dim_n
    agg = (
        v_agg_flat.view(batch, n_heads, seq_len, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, n_heads * head_ch, dim_n)
    )
    raw_gw, g_agg_unscaled = ref_channel_proj_bwd(w_out, agg, g_x_out)
    alpha = res_alpha.reshape(())
    g_v_agg_flat = (
        (alpha * g_agg_unscaled)
        .view(batch, seq_len, n_heads, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape_as(v_agg_flat)
    )
    return g_v_agg_flat, alpha * raw_gw, (w_out * raw_gw).sum()


PURE_FORWARD_TRITON_KERNEL_NAMES: tuple[str, ...] = (
    "_segment_combine",
    "_segment_scan_kernel",
    "_readout_mm_kernel",
    "_readout_mm_pack_kernel",
    "_readout_mm_bf16_kernel",
    "_rational_horner",
    "_rational_swiglu_packed_fwd_kernel",
    "_geom_channel_inputs",
    "_geom_equiv_block_fwd_kernel",
    "_hopper_query_stop",
    "_hopper_gram_kernel",
    "_hopper_apply_kernel",
    "_hopper_rows_tiled_kernel",
    "_hopper_dot_acc",
    "_flash_norms_kernel",
)
PURE_GEOM_TRITON_KERNEL_NAMES: tuple[str, ...] = (
    "_channel_proj_fwd_kernel",
    "_channel_proj_bwd_kernel",
    "_anchor_project_uv_fwd_kernel",
    "_anchor_project_uv_bwd_kernel",
    "_anchor_carry_apply_kernel",
    "_combine_spatial_out_fwd_kernel",
    "_combine_spatial_out_bwd_kernel",
)
PURE_FORWARD_TRITON_ATTN_KERNEL_NAMES: tuple[str, ...] = (
    "_tiled_query_stop",
    "_tiled_pair_terms",
    "_tiled_pair_weights",
    "_tiled_flash_fwd_kernel",
)
# Transcendental math, matched on the last name of any call chain (`tl.exp`, `tl.math.exp2`,
# `libdevice.expf`, `tl.extra.cuda.libdevice.fast_logf`, a bare imported `exp`, ...).
_PROHIBITED_TRITON_OP = re.compile(
    r"(?:fast_)?(?:exp|exp2|exp10|expm1|log|log2|log10|log1p|logb|pow|"
    + r"sin|cos|tan|sinpi|cospi|sinh|cosh|tanh|asin|acos|atan|atan2|asinh|acosh|atanh|"
    + r"sigmoid|softmax|erf|erfc|erfinv|erfcinv|lgamma|tgamma)f?"
)


def _dotted_name(node: ast.expr) -> str | None:
    """Return `a.b.c` for a pure name/attribute chain, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def audit_triton_ast_for_transcendentals(tree: ast.AST) -> tuple[str, ...]:
    """Return sorted prohibited transcendental calls (full dotted names) found in AST `tree`."""
    found: set[str] = set()
    for sub in ast.walk(tree):
        # Any reference `<chain>.exp` (called or aliased), or a call of a bare imported `exp`.
        if isinstance(sub, ast.Attribute) and _PROHIBITED_TRITON_OP.fullmatch(sub.attr):
            found.add(_dotted_name(sub) or f"<expr>.{sub.attr}")
        elif (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and _PROHIBITED_TRITON_OP.fullmatch(sub.func.id)
        ):
            found.add(sub.func.id)
    return tuple(sorted(found))


def audit_triton_kernel_sources(module: ModuleType, kernel_names: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Return the prohibited transcendental calls in each named kernel defined in the source of `module`."""
    tree = ast.parse(Path(str(module.__file__)).read_text(encoding="utf-8"))
    funcs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    return {name: audit_triton_ast_for_transcendentals(funcs[name]) for name in kernel_names}
