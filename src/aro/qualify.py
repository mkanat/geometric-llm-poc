"""Strict IEEE FP32/FP64 numerical qualification and parity gates for ARO optimizations.

Verifies zero-loss optimization equivalence before any runtime optimization is promoted:
  - Runtime ATen dispatch audit proving zero transcendental operations and exact floating dtype
    during pure-geometry inference (`audit_pure_forward_ops`).
  - Individual & joint Sim(N) equivariance breakdown (rotation, reflection, translation, scaling,
    and orthogonal test-matrix quality) (`measure_sim_invariance_breakdown`).
  - Strict future-token causality verification (`measure_causal_leakage`).
  - Multi-step training + optimizer parity comparing eager FP32 against compiled / CUDA-graphed /
    fused-AdamW execution across losses, gradients, exact `None` gradient presence, updated
    weights, and AdamW first/second moments (`verify_training_parity`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast, final, override

import torch
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC2701

from aro.geometry import random_orthogonal, safe_div, safe_sqrt
from aro.kernels import StrictFusedAdamW, audit_stage2b_forward_kernels
from aro.models.aro_lm import AROLanguageModel
from aro.nn_utils import (
    PerPointRMSAdamW,
    adamw_is_fused,
    backward_loss,
    ensure_adamw_fused_flag,
    step_optimizer,
)
from aro.telemetry import run_with_preserved_rng_and_mode

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor, nn

    from aro.kernels import Stage2bKernelAuditReport
    from aro.models.baselines import StandardGPTBaseline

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
class QualificationThresholds:
    """Strict IEEE FP32 qualification ceilings for zero-loss runtime optimizations."""

    max_loss_diff: float = 1e-6
    max_grad_diff: float = 1e-5
    max_grad_rel_l2: float = 1e-5
    max_same_grad_param_diff: float = 1e-6
    max_same_grad_moment_diff: float = 1e-6
    max_unexplained_param_diff: float = 1e-6
    max_optimizer_oracle_residual: float = 1e-6
    max_param_diff: float | None = None
    max_moment_diff: float = 1e-5
    max_prob_diff: float = 1e-6
    max_post_step_prob_diff: float = 1e-4
    max_sim_error: float = 1e-4
    hard_sim_ceiling: float = 1e-3
    max_causal_diff: float = 1e-6


@dataclass(frozen=True, slots=True)
class WorstParamDiff:
    """Diagnostic record for the worst coordinate divergence observed during parity checks."""

    name: str
    flat_index: int
    ref_grad: float
    cand_grad: float
    ref_val: float
    cand_val: float
    param_diff: float
    unexplained_diff: float


@dataclass(frozen=True, slots=True)
class OpAuditResult:
    """Runtime ATen dispatch audit results for one pure-geometry forward pass."""

    transcendental_ops: tuple[str, ...]
    unexpected_dtypes: tuple[str, ...]
    total_ops: int


_ALLOWED_NORM_ORDERS: frozenset[float] = frozenset({0.0, 1.0, 2.0, float("inf"), float("-inf")})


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
    if op_name.startswith(("aten.pow.Tensor_Scalar", "aten.pow_.Scalar")) and len(args) >= 2:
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
            _collect_unexpected_dtypes(out, state.expected_dtype, op_name, state.unexpected_dtypes)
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


def audit_stage2b_pure_forward_path() -> Stage2bKernelAuditReport:
    """Audit executed-path Stage 2b custom-op inventory and pure-forward Triton kernel ASTs."""
    return audit_stage2b_forward_kernels()


@dataclass(frozen=True, slots=True)
class SimInvarianceBreakdown:
    """Individual and joint Sim(N) invariance errors plus orthogonal test-matrix defect."""

    rotation_error: float
    reflection_error: float
    translation_error: float
    scale_error: float
    joint_error: float
    ortho_matrix_error: float
    max_error: float


def _householder_reflection(dim: int, dtype: torch.dtype, gen: torch.Generator) -> Tensor:
    axis = torch.randn((dim,), dtype=dtype, generator=gen)
    unit = safe_div(axis, safe_sqrt((axis * axis).sum()))
    return torch.eye(dim, dtype=dtype) - 2.0 * torch.outer(unit, unit)


def _max_override_diff(
    eval_fn: Callable[..., Tensor],
    ids: Tensor,
    base: Tensor,
    emb_override: Tensor,
    output_emb_override: Tensor | None = None,
) -> float:
    if output_emb_override is None:
        return float((base - eval_fn(ids, emb_override=emb_override)).abs().max().item())
    return float(
        (base - eval_fn(ids, emb_override=emb_override, output_emb_override=output_emb_override))
        .abs()
        .max()
        .item()
    )


@torch.no_grad()
def measure_sim_invariance_breakdown(
    model: AROLanguageModel,
    sample_ids: Tensor,
    *,
    seed: int = 1234,
) -> SimInvarianceBreakdown:
    """Measure rotation, reflection, translation, scale, and joint Sim(N) invariance errors."""
    was_train = model.training
    _ = model.eval()
    try:
        emb = model.token_emb
        out_emb = model.output_emb
        ids = sample_ids.to(emb.device)
        eval_fn = model.forward_pure_probs
        base = eval_fn(ids)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        dim = model.cfg.spatial_dim
        rot = random_orthogonal(dim, include_reflection=False, dtype=emb.dtype, generator=gen).to(emb.device)
        ortho_err = float(
            (rot @ rot.transpose(0, 1) - torch.eye(dim, device=emb.device, dtype=emb.dtype)).abs().max().item()
        )
        refl = _householder_reflection(dim, emb.dtype, gen).to(emb.device)
        shift = torch.randn((1, 1, dim), dtype=emb.dtype, generator=gen).to(emb.device) * 100.0
        errs = (
            _max_override_diff(
                eval_fn, ids, base, emb @ rot.T, None if out_emb is None else out_emb @ rot.T
            ),
            _max_override_diff(
                eval_fn, ids, base, emb @ refl.T, None if out_emb is None else out_emb @ refl.T
            ),
            _max_override_diff(
                eval_fn, ids, base, emb + shift, None if out_emb is None else out_emb + shift
            ),
            _max_override_diff(
                eval_fn, ids, base, emb * 50.0, None if out_emb is None else out_emb * 50.0
            ),
            _max_override_diff(
                eval_fn,
                ids,
                base,
                (emb * 50.0) @ (rot @ refl).T + shift,
                None if out_emb is None else (out_emb * 50.0) @ (rot @ refl).T + shift,
            ),
        )
        all_finite = math.isfinite(ortho_err) and all(math.isfinite(v) for v in errs)
        return SimInvarianceBreakdown(
            rotation_error=errs[0],
            reflection_error=errs[1],
            translation_error=errs[2],
            scale_error=errs[3],
            joint_error=errs[4],
            ortho_matrix_error=ortho_err,
            max_error=max(errs) if all_finite else float("inf"),
        )
    finally:
        _ = model.train(was_train)


@dataclass(frozen=True, slots=True)
class MatchedFp64SimDiagnostic:
    """Matched FP32-vs-FP64 Sim(N) diagnostic separating input rounding from downstream FP32 math."""

    seed: int
    relative_translation_magnitude: float
    fp32_breakdown: SimInvarianceBreakdown
    matched_fp32_draws_in_fp64: SimInvarianceBreakdown
    fp32_rounded_translated_emb_in_fp64: float
    native_fp64_breakdown: SimInvarianceBreakdown


def _draw_fp32_sim_transforms(
    dim: int,
    seed: int,
    dev: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rot32 = random_orthogonal(dim, include_reflection=False, dtype=torch.float32, generator=gen).to(dev)
    refl32 = _householder_reflection(dim, torch.float32, gen).to(dev)
    shift32 = torch.randn((1, 1, dim), dtype=torch.float32, generator=gen).to(dev) * 100.0
    return rot32, refl32, shift32


def _eval_matched_fp64_breakdown(
    model64: AROLanguageModel,
    ids: Tensor,
    transforms32: tuple[Tensor, Tensor, Tensor],
) -> tuple[SimInvarianceBreakdown, Tensor]:
    eval64 = model64.forward_pure_probs
    base64 = eval64(ids)
    emb64 = model64.token_emb.detach()
    out64 = None if model64.output_emb is None else model64.output_emb.detach()
    rot32, refl32, shift32 = transforms32
    rot64 = rot32.to(torch.float64)
    refl64 = refl32.to(torch.float64)
    joint64 = (rot32 @ refl32).to(torch.float64)
    shift64 = shift32.to(torch.float64)
    eye = torch.eye(model64.cfg.spatial_dim, device=emb64.device, dtype=torch.float64)
    ortho64 = float((rot64 @ rot64.transpose(0, 1) - eye).abs().max().item())
    errs = (
        _max_override_diff(
            eval64, ids, base64, emb64 @ rot64.T, None if out64 is None else out64 @ rot64.T
        ),
        _max_override_diff(
            eval64, ids, base64, emb64 @ refl64.T, None if out64 is None else out64 @ refl64.T
        ),
        _max_override_diff(
            eval64, ids, base64, emb64 + shift64, None if out64 is None else out64 + shift64
        ),
        _max_override_diff(
            eval64, ids, base64, emb64 * 50.0, None if out64 is None else out64 * 50.0
        ),
        _max_override_diff(
            eval64,
            ids,
            base64,
            (emb64 * 50.0) @ joint64.T + shift64,
            None if out64 is None else (out64 * 50.0) @ joint64.T + shift64,
        ),
    )
    brk = SimInvarianceBreakdown(
        rotation_error=errs[0],
        reflection_error=errs[1],
        translation_error=errs[2],
        scale_error=errs[3],
        joint_error=errs[4],
        ortho_matrix_error=ortho64,
        max_error=max(errs),
    )
    return brk, base64


@torch.no_grad()
def measure_relative_translation_magnitude(token_emb: Tensor, *, seed: int = 1234) -> float:
    """Measure registered FP32 translation shift norm divided by centered vocabulary RMS scale."""
    emb32 = token_emb.detach()
    centered64 = emb32.to(torch.float64) - emb32.to(torch.float64).mean(dim=0, keepdim=True)
    v_scale = math.sqrt(
        max(1e-30, float((2.0 * (centered64 * centered64).sum(dim=(-2, -1)).mean()).item()))
    )
    transforms32 = _draw_fp32_sim_transforms(int(emb32.shape[-1]), seed, emb32.device)
    return math.sqrt(float((transforms32[2].to(torch.float64).pow(2).sum()).item())) / v_scale


@torch.no_grad()
def _compute_matched_fp64_sim(
    model: AROLanguageModel,
    sample_ids: Tensor,
    seed: int,
) -> MatchedFp64SimDiagnostic:
    fp32_brk = measure_sim_invariance_breakdown(model, sample_ids, seed=seed)
    emb32 = model.token_emb.detach()
    dev = emb32.device
    transforms32 = _draw_fp32_sim_transforms(model.cfg.spatial_dim, seed, dev)
    rel_trans_mag = measure_relative_translation_magnitude(emb32, seed=seed)

    sd_raw = cast("dict[str, Tensor]", model.state_dict())
    model64 = type(model)(model.cfg).to(device=dev, dtype=torch.float64)
    _ = model64.load_state_dict({k: v.detach().to(torch.float64) for k, v in sd_raw.items()})
    _ = model64.eval()
    ids = sample_ids.to(dev)
    matched_brk, base64 = _eval_matched_fp64_breakdown(model64, ids, transforms32)
    out32 = None if model.output_emb is None else model.output_emb.detach()
    rounded_trans_in_fp64 = _max_override_diff(
        model64.forward_pure_probs,
        ids,
        base64,
        (emb32.to(torch.float32) + transforms32[2]).to(torch.float64),
        None
        if out32 is None
        else (out32.to(torch.float32) + transforms32[2]).to(torch.float64),
    )
    return MatchedFp64SimDiagnostic(
        seed=seed,
        relative_translation_magnitude=rel_trans_mag,
        fp32_breakdown=fp32_brk,
        matched_fp32_draws_in_fp64=matched_brk,
        fp32_rounded_translated_emb_in_fp64=rounded_trans_in_fp64,
        native_fp64_breakdown=measure_sim_invariance_breakdown(model64, sample_ids, seed=seed),
    )


@torch.no_grad()
def measure_matched_fp64_sim_diagnostic(
    model: AROLanguageModel,
    sample_ids: Tensor,
    *,
    seed: int = 1234,
) -> MatchedFp64SimDiagnostic:
    """Compare FP32 `Sim(N)` against exact matched FP32 draws and FP32-rounded input in FP64."""
    return run_with_preserved_rng_and_mode(
        model, lambda: _compute_matched_fp64_sim(model, sample_ids, seed)
    )


@torch.no_grad()
def measure_causal_leakage(
    model: AROLanguageModel | StandardGPTBaseline,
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
            raise ValueError(f"sample_ids requires seq_len >= 2 for causality check, got {seq_len}")
        split = seq_len // 2
        pert = ids.clone()
        pert[:, split + 1 :] = (pert[:, split + 1 :] + 1) % model.cfg.vocab_size
        if isinstance(model, AROLanguageModel) and model.cfg.readout_mode == "alg_gap":
            out_base = model.forward_pure_probs(ids)[:, : split + 1, :]
            out_pert = model.forward_pure_probs(pert)[:, : split + 1, :]
        else:
            out_base = model.forward(ids)[:, : split + 1, :]
            out_pert = model.forward(pert)[:, : split + 1, :]
        return float((out_base - out_pert).abs().max().item())
    finally:
        _ = model.train(was_train)


def verify_prob_parity(
    ref_probs: Tensor,
    cand_probs: Tensor,
    *,
    max_diff: float = 1e-6,
) -> tuple[bool, float]:
    """Check finite probabilities and max absolute difference `<= max_diff`."""
    if not bool(torch.isfinite(ref_probs).all().item()) or not bool(
        torch.isfinite(cand_probs).all().item()
    ):
        return False, float("inf")
    diff = float((ref_probs - cand_probs).abs().max().item())
    return diff <= max_diff, diff


type OptimizerFamily = Literal["adamw", "per_point_rms_adamw", "other"]


@dataclass(frozen=True, slots=True)
class StepParityTrace:
    """Per-step parity telemetry across multi-step numerical qualification."""

    step_idx: int
    loss_diff: float
    grad_diff: float
    clipped_grad_diff: float
    grad_rel_l2: float
    same_grad_param_diff: float | None
    unexplained_param_diff: float | None
    param_diff: float
    moment_diff: float
    post_step_prob_diff: float
    optimizer_family: OptimizerFamily = "other"
    adamw_check_applicable: bool = False
    same_grad_opt_applicable: bool = False
    same_grad_moment_diff: float | None = None
    same_grad_first_moment_diff: float | None = None
    same_grad_second_moment_diff: float | None = None
    same_grad_step_counter_ok: bool | None = None
    shadow_expected_fused: bool | None = None
    shadow_actual_fused: bool | None = None
    shadow_triton_step_count: int | None = None
    shadow_fallback_step_count: int | None = None
    oracle_applicable: bool = False
    oracle_residual: float | None = None
    oracle_param_diff: float | None = None
    oracle_first_moment_diff: float | None = None
    oracle_second_moment_diff: float | None = None
    oracle_step_counter_ok: bool | None = None


@dataclass(frozen=True, slots=True)
class CrossEvalProbMatrix:
    """Separates kernel evaluation drift (same weights) from training drift (eager evaluator)."""

    ref_w_kernel_diff: float
    cand_w_kernel_diff: float
    eager_weight_drift: float
    cand_weight_drift: float


@torch.no_grad()
def cross_eval_prob_matrix(
    ref_eager_fn: Callable[[Tensor], Tensor],
    cand_eager_fn: Callable[[Tensor], Tensor],
    ref_cand_impl_fn: Callable[[Tensor], Tensor],
    cand_cand_impl_fn: Callable[[Tensor], Tensor],
    eval_ids: Tensor,
) -> CrossEvalProbMatrix:
    """Evaluate `(ref_w, cand_w) x (eager, cand_impl)` probability max-abs differences."""
    p_re = ref_eager_fn(eval_ids)
    p_ce = cand_eager_fn(eval_ids)
    p_rc = ref_cand_impl_fn(eval_ids)
    p_cc = cand_cand_impl_fn(eval_ids)
    return CrossEvalProbMatrix(
        ref_w_kernel_diff=float((p_rc - p_re).abs().max().item()),
        cand_w_kernel_diff=float((p_cc - p_ce).abs().max().item()),
        eager_weight_drift=float((p_ce - p_re).abs().max().item()),
        cand_weight_drift=float((p_cc - p_rc).abs().max().item()),
    )


@dataclass(frozen=True, slots=True)
class StepParityReport:
    """Comprehensive multi-step eager vs. optimized training and optimizer parity report."""

    passed: bool
    failures: tuple[str, ...]
    loss_diff: float
    max_grad_diff: float
    grad_none_mismatches: tuple[str, ...]
    max_param_diff: float
    max_moment_diff: float
    nonfinite_count: int
    tf32_disabled: bool
    max_clipped_grad_diff: float = 0.0
    max_grad_rel_l2: float = 0.0
    max_same_grad_param_diff: float | None = None
    max_same_grad_moment_diff: float | None = None
    max_unexplained_param_diff: float | None = None
    max_post_step_prob_diff: float = 0.0
    worst_param: WorstParamDiff | None = None
    per_step_traces: tuple[StepParityTrace, ...] = ()
    optimizer_family: OptimizerFamily = "other"
    adamw_check_applicable: bool = False
    same_grad_opt_applicable: bool = False
    oracle_applicable: bool = False
    max_same_grad_first_moment_diff: float | None = None
    max_same_grad_second_moment_diff: float | None = None
    same_grad_step_counter_ok: bool | None = None
    shadow_expected_fused: bool | None = None
    shadow_actual_fused_all_eligible: bool | None = None
    shadow_triton_steps_total: int | None = None
    shadow_fallback_steps_total: int | None = None
    max_optimizer_oracle_residual: float | None = None
    max_oracle_param_diff: float | None = None
    max_oracle_first_moment_diff: float | None = None
    max_oracle_second_moment_diff: float | None = None
    oracle_step_counter_ok: bool | None = None


@dataclass(frozen=True, slots=True)
class ParityExecutionPair:
    """Paired reference (eager) and candidate (optimized) model/optimizer/step callables."""

    ref_model: nn.Module
    cand_model: nn.Module
    ref_opt: torch.optim.Optimizer
    cand_opt: torch.optim.Optimizer
    ref_step_fb: Callable[[Sequence[tuple[Tensor, Tensor]]], Tensor]
    cand_step_fb: Callable[[Sequence[tuple[Tensor, Tensor]]], Tensor]
    grad_clip: float = 1.0


def _count_nonfinite_tensor(t: Tensor) -> int:
    return int((~torch.isfinite(t)).sum().item())


def _compare_grads(
    ref_model: nn.Module,
    cand_model: nn.Module,
) -> tuple[float, float, list[str], int, list[str]]:
    max_gdiff = 0.0
    max_rel_l2 = 0.0
    mismatches: list[str] = []
    missing_both: list[str] = []
    nonfinite = 0
    for (name, p_ref), (_, p_cand) in zip(
        ref_model.named_parameters(), cand_model.named_parameters(), strict=True
    ):
        g_ref = p_ref.grad
        g_cand = p_cand.grad
        if (g_ref is None) != (g_cand is None):
            mismatches.append(name)
            continue
        if g_ref is not None and g_cand is not None:
            nonfinite += _count_nonfinite_tensor(g_ref) + _count_nonfinite_tensor(g_cand)
            diff = g_cand - g_ref
            max_gdiff = max(max_gdiff, float(diff.abs().max().item()))
            ref_norm = math.sqrt(float(g_ref.square().sum().item()))
            max_rel_l2 = max(
                max_rel_l2,
                math.sqrt(float(diff.square().sum().item())) / max(ref_norm, 1e-2),
            )
        elif p_ref.requires_grad or p_cand.requires_grad:
            missing_both.append(name)
    return max_gdiff, max_rel_l2, mismatches, nonfinite, missing_both


def _clone_state_tensors(state_dict: dict[str, object]) -> dict[int, dict[str, object]]:
    raw_state = cast("dict[int, dict[str, object]]", state_dict["state"])
    cloned_state: dict[int, dict[str, object]] = {}
    for idx, entry in raw_state.items():
        cloned_state[idx] = {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in entry.items()
        }
    return cloned_state


def _detect_optimizer_family(
    ref_opt: torch.optim.Optimizer,
    cand_opt: torch.optim.Optimizer,
) -> OptimizerFamily:
    if isinstance(ref_opt, torch.optim.AdamW) and isinstance(cand_opt, torch.optim.AdamW):
        return "adamw"
    if isinstance(ref_opt, PerPointRMSAdamW) and isinstance(cand_opt, PerPointRMSAdamW):
        return "per_point_rms_adamw"
    return "other"


def _clone_adamw_shadow(
    param_src_opt: torch.optim.Optimizer,
    hparam_src_opt: torch.optim.Optimizer,
    *,
    fused: bool,
) -> tuple[list[Tensor], torch.optim.AdamW]:
    cloned_params: list[Tensor] = []
    cloned_groups: list[dict[str, object]] = []
    for pg_p, pg_h in zip(param_src_opt.param_groups, hparam_src_opt.param_groups, strict=True):
        grp_p: list[Tensor] = []
        for p in cast("list[Tensor]", pg_p["params"]):
            p_clone = p.detach().clone()
            p_clone.requires_grad = True
            grp_p.append(p_clone)
        cloned_params.extend(grp_p)
        cloned_groups.append(
            {
                "params": grp_p,
                "lr": float(cast("float", pg_h["lr"])),
                "betas": cast("tuple[float, float]", pg_h["betas"]),
                "eps": float(cast("float", pg_h["eps"])),
                "weight_decay": float(cast("float", pg_h["weight_decay"])),
            }
        )
    shadow: torch.optim.AdamW = (
        StrictFusedAdamW(cloned_groups, strict_fused=fused)
        if isinstance(hparam_src_opt, StrictFusedAdamW)
        else torch.optim.AdamW(cloned_groups, fused=fused)
    )
    shadow.load_state_dict(
        {
            "state": _clone_state_tensors(param_src_opt.state_dict()),
            "param_groups": shadow.state_dict()["param_groups"],
        }
    )
    ensure_adamw_fused_flag(shadow, expected_fused=fused)
    return cloned_params, shadow


def _clone_per_point_rms_shadow(
    param_src_opt: torch.optim.Optimizer,
    hparam_src_opt: torch.optim.Optimizer,
) -> tuple[list[Tensor], PerPointRMSAdamW]:
    cloned_params: list[Tensor] = []
    cloned_groups: list[dict[str, object]] = []
    for pg_p, pg_h in zip(param_src_opt.param_groups, hparam_src_opt.param_groups, strict=True):
        grp_p: list[Tensor] = []
        for p in cast("list[Tensor]", pg_p["params"]):
            p_clone = p.detach().clone()
            p_clone.requires_grad = True
            grp_p.append(p_clone)
        cloned_params.extend(grp_p)
        cloned_groups.append(
            {
                "params": grp_p,
                "lr": float(cast("float", pg_h["lr"])),
                "betas": cast("tuple[float, float]", pg_h["betas"]),
                "eps": float(cast("float", pg_h["eps"])),
                "weight_decay": float(cast("float", pg_h["weight_decay"])),
                "per_point_rms": bool(cast("object", pg_h.get("per_point_rms", False))),
            }
        )
    shadow = PerPointRMSAdamW(cloned_groups)
    shadow.load_state_dict(
        {
            "state": _clone_state_tensors(param_src_opt.state_dict()),
            "param_groups": shadow.state_dict()["param_groups"],
        }
    )
    return cloned_params, shadow


def _copy_grads_to_shadow(src_opt: torch.optim.Optimizer, shadow_params: list[Tensor]) -> None:
    src_params = [
        p for pg in src_opt.param_groups for p in cast("list[Tensor]", pg["params"])
    ]
    for p_src, p_sh in zip(src_params, shadow_params, strict=True):
        p_sh.grad = None if p_src.grad is None else p_src.grad.detach().clone()


def _compare_opt_state_breakdown(
    ref_opt: torch.optim.Optimizer,
    cand_opt: torch.optim.Optimizer,
) -> tuple[float, float, float, bool, int]:
    """Compare all state buffers, `exp_avg`, `exp_avg_sq`, and `step` across two optimizers."""
    s_ref = cast("dict[int, dict[str, object]]", ref_opt.state_dict()["state"])
    s_cand = cast("dict[int, dict[str, object]]", cand_opt.state_dict()["state"])
    if set(s_ref) != set(s_cand):
        return float("inf"), float("inf"), float("inf"), False, 1
    max_all, max_m, max_v = 0.0, 0.0, 0.0
    step_ok = True
    nonfinite = 0
    for idx, st_ref in s_ref.items():
        st_cand = s_cand[idx]
        if set(st_ref) != set(st_cand):
            return float("inf"), float("inf"), float("inf"), False, nonfinite + 1
        for key, v_ref in st_ref.items():
            t_ref = torch.as_tensor(v_ref)
            t_cand = torch.as_tensor(st_cand[key], device=t_ref.device, dtype=t_ref.dtype)
            if tuple(t_ref.shape) != tuple(t_cand.shape):
                return float("inf"), float("inf"), float("inf"), False, nonfinite + 1
            nonfinite += _count_nonfinite_tensor(t_ref) + _count_nonfinite_tensor(t_cand)
            diff = float((t_cand - t_ref).abs().max().item())
            max_all = max(max_all, diff)
            if key == "exp_avg":
                max_m = max(max_m, diff)
            elif key == "exp_avg_sq":
                max_v = max(max_v, diff)
            elif key == "step" and int(t_cand.item()) != int(t_ref.item()):
                step_ok = False
    return max_all, max_m, max_v, step_ok, nonfinite


@dataclass(frozen=True, slots=True)
class _SameGradOptResult:
    family: OptimizerFamily
    adamw_applicable: bool
    applicable: bool
    param_diff: float | None = None
    moment_diff: float | None = None
    first_moment_diff: float | None = None
    second_moment_diff: float | None = None
    step_counter_ok: bool | None = None
    expected_fused: bool | None = None
    actual_fused: bool | None = None
    eligible_for_fused: bool = False
    triton_step_count: int | None = None
    fallback_step_count: int | None = None
    nonfinite: int = 0
    failures: tuple[str, ...] = ()


def _compare_shadow_params(ref_p: list[Tensor], cand_p: list[Tensor]) -> tuple[float, int]:
    max_pdiff = 0.0
    nonfinite = 0
    for pr, pc in zip(ref_p, cand_p, strict=True):
        nonfinite += _count_nonfinite_tensor(pr) + _count_nonfinite_tensor(pc)
        max_pdiff = max(max_pdiff, float((pc - pr).abs().max().item()))
    return max_pdiff, nonfinite


def _shadow_steps_advanced(
    params: list[Tensor],
    before: tuple[int, ...],
    after: tuple[int, ...],
) -> bool:
    for p, b, a in zip(params, before, after, strict=True):
        expected = b + (1 if p.grad is not None else 0)
        if a != expected:
            return False
    return True


def _inspect_adamw_shadow_dispatch(cand_sh: torch.optim.AdamW) -> tuple[bool, int, int]:
    if isinstance(cand_sh, StrictFusedAdamW):
        return cand_sh.last_step_used_triton, cand_sh.triton_step_count, cand_sh.fallback_step_count
    return adamw_is_fused(cand_sh), 0, 0


def _run_same_grad_adamw_check(pair: ParityExecutionPair) -> _SameGradOptResult:
    failures: list[str] = []
    ref_p, ref_sh = _clone_adamw_shadow(pair.ref_opt, pair.ref_opt, fused=False)
    expected_fused = adamw_is_fused(pair.cand_opt)
    cand_p, cand_sh = _clone_adamw_shadow(pair.ref_opt, pair.cand_opt, fused=expected_fused)
    if expected_fused and not adamw_is_fused(cand_sh):
        failures.append("Requested fused shadow optimizer was disabled before stepping")
    _copy_grads_to_shadow(pair.ref_opt, ref_p)
    _copy_grads_to_shadow(pair.ref_opt, cand_p)
    eligible_cuda = any(p.is_cuda and p.dtype == torch.float32 and p.grad is not None for p in cand_p)
    steps_before = (_opt_step_counters(ref_sh), _opt_step_counters(cand_sh))
    step_optimizer(ref_sh)
    step_optimizer(cand_sh)
    actual_fused, triton_cnt, fb_cnt = _inspect_adamw_shadow_dispatch(cand_sh)
    if expected_fused and eligible_cuda and not actual_fused:
        failures.append(
            "Requested fused shadow optimizer unexpectedly fell back during same-gradient check"
        )
    max_pdiff, p_nf = _compare_shadow_params(ref_p, cand_p)
    st_res = _compare_opt_state_breakdown(ref_sh, cand_sh)
    adv_ok = (
        st_res[3]
        and _shadow_steps_advanced(ref_p, steps_before[0], _opt_step_counters(ref_sh))
        and _shadow_steps_advanced(cand_p, steps_before[1], _opt_step_counters(cand_sh))
    )
    if not adv_ok:
        failures.append("Same-gradient AdamW shadow step counters failed to advance cleanly")
    return _SameGradOptResult(
        family="adamw",
        adamw_applicable=True,
        applicable=True,
        param_diff=max_pdiff,
        moment_diff=st_res[0],
        first_moment_diff=st_res[1],
        second_moment_diff=st_res[2],
        step_counter_ok=adv_ok,
        expected_fused=expected_fused,
        actual_fused=actual_fused,
        eligible_for_fused=eligible_cuda,
        triton_step_count=triton_cnt,
        fallback_step_count=fb_cnt,
        nonfinite=p_nf + st_res[4],
        failures=tuple(failures),
    )


def _run_same_grad_per_point_rms_check(pair: ParityExecutionPair) -> _SameGradOptResult:
    ref_p, ref_sh = _clone_per_point_rms_shadow(pair.ref_opt, pair.ref_opt)
    cand_p, cand_sh = _clone_per_point_rms_shadow(pair.ref_opt, pair.cand_opt)
    _copy_grads_to_shadow(pair.ref_opt, ref_p)
    _copy_grads_to_shadow(pair.ref_opt, cand_p)
    ref_before = _opt_step_counters(ref_sh)
    cand_before = _opt_step_counters(cand_sh)
    step_optimizer(ref_sh)
    step_optimizer(cand_sh)
    max_pdiff, p_nf = _compare_shadow_params(ref_p, cand_p)
    mdiff, m1_diff, m2_diff, state_step_ok, m_nf = _compare_opt_state_breakdown(ref_sh, cand_sh)
    adv_ok = (
        state_step_ok
        and _shadow_steps_advanced(ref_p, ref_before, _opt_step_counters(ref_sh))
        and _shadow_steps_advanced(cand_p, cand_before, _opt_step_counters(cand_sh))
    )
    failures = (
        ()
        if adv_ok
        else ("Same-gradient PerPointRMSAdamW shadow step counters failed to advance cleanly",)
    )
    return _SameGradOptResult(
        family="per_point_rms_adamw",
        adamw_applicable=False,
        applicable=True,
        param_diff=max_pdiff,
        moment_diff=mdiff,
        first_moment_diff=m1_diff,
        second_moment_diff=m2_diff,
        step_counter_ok=adv_ok,
        expected_fused=None,
        actual_fused=None,
        eligible_for_fused=False,
        triton_step_count=None,
        fallback_step_count=None,
        nonfinite=p_nf + m_nf,
        failures=failures,
    )


def _run_same_grad_opt_check(pair: ParityExecutionPair) -> _SameGradOptResult:
    """Test B: feed identical post-clip gradients to unfused ref vs. candidate optimizer."""
    family = _detect_optimizer_family(pair.ref_opt, pair.cand_opt)
    if family == "adamw":
        return _run_same_grad_adamw_check(pair)
    if family == "per_point_rms_adamw":
        return _run_same_grad_per_point_rms_check(pair)
    return _SameGradOptResult(family="other", adamw_applicable=False, applicable=False)


@dataclass(slots=True)
class _OracleParamState:
    p: Tensor
    m: Tensor
    v: Tensor
    step: int
    per_point_rms: bool
    group_idx: int


@dataclass(frozen=True, slots=True)
class _OracleStepReport:
    param_diff: float
    first_moment_diff: float
    second_moment_diff: float
    residual: float
    step_counter_ok: bool
    nonfinite: int
    oracle_params: tuple[list[Tensor], list[Tensor]]


def _build_oracle_branch(
    src_opt: torch.optim.Optimizer,
    family: OptimizerFamily,
) -> list[_OracleParamState]:
    branch: list[_OracleParamState] = []
    for g_idx, pg in enumerate(src_opt.param_groups):
        use_pp = family == "per_point_rms_adamw" and bool(
            cast("object", pg.get("per_point_rms", False))
        )
        for p in cast("list[Tensor]", pg["params"]):
            p_copy = p.detach().clone()
            st = cast("dict[str, object]", src_opt.state.get(p, {}))
            sq_shape = (*p.shape[:-1], 1) if (use_pp and p.ndim >= 2) else tuple(p.shape)
            m_obj = st.get("exp_avg")
            v_obj = st.get("exp_avg_sq")
            step_obj = st.get("step")
            m_copy = (
                m_obj.detach().to(device=p.device, dtype=p.dtype).clone()
                if isinstance(m_obj, torch.Tensor)
                else torch.zeros_like(p_copy)
            )
            v_copy = (
                v_obj.detach().to(device=p.device, dtype=p.dtype).clone()
                if isinstance(v_obj, torch.Tensor)
                else torch.zeros(sq_shape, device=p.device, dtype=p.dtype)
            )
            step_n = int(torch.as_tensor(step_obj).item()) if step_obj is not None else 0
            branch.append(
                _OracleParamState(
                    p=p_copy, m=m_copy, v=v_copy, step=step_n, per_point_rms=use_pp, group_idx=g_idx
                )
            )
    return branch


def _step_oracle_slot(
    slot: _OracleParamState,
    grad: Tensor | None,
    hparams: tuple[float, float, float, float, float],
) -> None:
    if grad is None:
        return
    lr, beta1, beta2, eps, wd = hparams
    g_t = grad.detach().to(device=slot.p.device, dtype=slot.p.dtype)
    slot.step += 1
    if wd > 0.0:
        slot.p *= 1.0 - lr * wd
    slot.m = beta1 * slot.m + (1.0 - beta1) * g_t
    g_sq = (
        g_t.square().mean(dim=-1, keepdim=True)
        if (slot.per_point_rms and slot.p.ndim >= 2)
        else g_t.square()
    )
    slot.v = beta2 * slot.v + (1.0 - beta2) * g_sq
    bc1 = 1.0 - (beta1**slot.step)
    bc2 = 1.0 - (beta2**slot.step)
    denom = slot.v.sqrt() / math.sqrt(bc2) + eps
    slot.p -= (lr / bc1) * (slot.m / denom)


def _compare_opt_to_oracle_branch(
    opt: torch.optim.Optimizer,
    branch: list[_OracleParamState],
) -> tuple[float, float, float, bool, int]:
    params = [p for pg in opt.param_groups for p in cast("list[Tensor]", pg["params"])]
    max_p, max_m, max_v = 0.0, 0.0, 0.0
    step_ok = True
    nonfinite = 0
    for p, slot in zip(params, branch, strict=True):
        nonfinite += _count_nonfinite_tensor(p) + _count_nonfinite_tensor(slot.p)
        max_p = max(max_p, float((p.detach() - slot.p).abs().max().item()))
        if slot.step == 0:
            continue
        st = cast("dict[str, object]", opt.state.get(p, {}))
        m_obj, v_obj, step_obj = st.get("exp_avg"), st.get("exp_avg_sq"), st.get("step")
        if not isinstance(m_obj, torch.Tensor) or not isinstance(v_obj, torch.Tensor) or step_obj is None:
            return float("inf"), float("inf"), float("inf"), False, nonfinite + 1
        if tuple(m_obj.shape) != tuple(slot.m.shape) or tuple(v_obj.shape) != tuple(slot.v.shape):
            return float("inf"), float("inf"), float("inf"), False, nonfinite + 1
        nonfinite += _count_nonfinite_tensor(m_obj) + _count_nonfinite_tensor(v_obj)
        max_m = max(max_m, float((m_obj.detach() - slot.m).abs().max().item()))
        max_v = max(max_v, float((v_obj.detach() - slot.v).abs().max().item()))
        if int(torch.as_tensor(step_obj).item()) != slot.step:
            step_ok = False
    return max_p, max_m, max_v, step_ok, nonfinite


@final
class _IndependentOptOracle:
    """Closed-form target-dtype mathematical oracle for both AdamW and `PerPointRMSAdamW`."""

    def __init__(self, ref_opt: torch.optim.Optimizer, family: OptimizerFamily) -> None:
        self.family = family
        self.ref_branch = _build_oracle_branch(ref_opt, family)
        self.cand_branch = _build_oracle_branch(ref_opt, family)

    def advance(
        self,
        ref_opt: torch.optim.Optimizer,
        ref_grads: Sequence[Tensor | None],
        cand_grads: Sequence[Tensor | None],
    ) -> None:
        hparams_by_group: list[tuple[float, float, float, float, float]] = []
        for pg in ref_opt.param_groups:
            b1, b2 = cast("tuple[float, float]", pg["betas"])
            hparams_by_group.append(
                (
                    float(cast("float", pg["lr"])),
                    float(b1),
                    float(b2),
                    float(cast("float", pg["eps"])),
                    float(cast("float", pg["weight_decay"])),
                )
            )
        for r_slot, c_slot, gr, gc in zip(
            self.ref_branch, self.cand_branch, ref_grads, cand_grads, strict=True
        ):
            hp = hparams_by_group[r_slot.group_idx]
            _step_oracle_slot(r_slot, gr, hp)
            _step_oracle_slot(c_slot, gc, hp)

    def compare_after_step(self, pair: ParityExecutionPair) -> _OracleStepReport:
        r_res = _compare_opt_to_oracle_branch(pair.ref_opt, self.ref_branch)
        c_res = _compare_opt_to_oracle_branch(pair.cand_opt, self.cand_branch)
        mp, mm, mv = max(r_res[0], c_res[0]), max(r_res[1], c_res[1]), max(r_res[2], c_res[2])
        return _OracleStepReport(
            param_diff=mp,
            first_moment_diff=mm,
            second_moment_diff=mv,
            residual=max(mp, mm, mv),
            step_counter_ok=r_res[3] and c_res[3],
            nonfinite=r_res[4] + c_res[4],
            oracle_params=([s.p for s in self.ref_branch], [s.p for s in self.cand_branch]),
        )


def _oracle_residual_stats(
    delta_obs: Tensor,
    o_pair: tuple[Tensor, Tensor] | None,
    flat_idx: int,
) -> tuple[float, float]:
    if o_pair is None:
        return 0.0, 0.0
    resid_abs = (delta_obs - (o_pair[1] - o_pair[0]).detach()).abs()
    return float(resid_abs.max().item()), float(resid_abs.reshape(-1)[flat_idx].item())


def _build_worst_param_diff(
    name: str,
    flat_idx: int,
    params: tuple[Tensor, Tensor],
    grads: tuple[Tensor | None, Tensor | None],
    diffs: tuple[float, float],
) -> WorstParamDiff:
    p_ref, p_cand = params
    gr, gc = grads
    return WorstParamDiff(
        name=name,
        flat_index=flat_idx,
        ref_grad=0.0 if gr is None else float(gr.reshape(-1)[flat_idx].item()),
        cand_grad=0.0 if gc is None else float(gc.reshape(-1)[flat_idx].item()),
        ref_val=float(p_ref.detach().reshape(-1)[flat_idx].item()),
        cand_val=float(p_cand.detach().reshape(-1)[flat_idx].item()),
        param_diff=diffs[0],
        unexplained_diff=diffs[1],
    )


def _compare_params_and_oracle(
    pair: ParityExecutionPair,
    oracle_params: tuple[list[Tensor], list[Tensor]] | None,
    saved_grads: tuple[dict[str, Tensor | None], dict[str, Tensor | None]],
) -> tuple[float, float | None, int, WorstParamDiff | None]:
    max_pdiff, nonfinite = 0.0, 0
    max_unexplained: float | None = 0.0 if oracle_params is not None else None
    worst: WorstParamDiff | None = None
    oracle_by_id: dict[int, tuple[Tensor, Tensor]] = {}
    if oracle_params is not None:
        ref_opt_params = [
            p for pg in pair.ref_opt.param_groups for p in cast("list[Tensor]", pg["params"])
        ]
        oracle_by_id = {
            id(p_src): (p_or, p_oc)
            for p_src, p_or, p_oc in zip(
                ref_opt_params, oracle_params[0], oracle_params[1], strict=True
            )
        }
    for (name, p_ref), (_, p_cand) in zip(
        pair.ref_model.named_parameters(), pair.cand_model.named_parameters(), strict=True
    ):
        nonfinite += _count_nonfinite_tensor(p_ref) + _count_nonfinite_tensor(p_cand)
        delta_obs = (p_cand - p_ref).detach()
        abs_obs = delta_obs.abs()
        flat_idx = int(abs_obs.argmax().item())
        p_diff = float(abs_obs.reshape(-1)[flat_idx].item())
        unexpl, unexpl_at = _oracle_residual_stats(delta_obs, oracle_by_id.get(id(p_ref)), flat_idx)
        if max_unexplained is not None:
            max_unexplained = max(max_unexplained, unexpl)
        if p_diff >= max_pdiff:
            max_pdiff = p_diff
            worst = _build_worst_param_diff(
                name,
                flat_idx,
                (p_ref, p_cand),
                (saved_grads[0][name], saved_grads[1][name]),
                (p_diff, unexpl_at),
            )
    return max_pdiff, max_unexplained, nonfinite, worst


def _post_step_prob_diff(
    ref_model: nn.Module,
    cand_model: nn.Module,
    eval_ids: Tensor,
) -> tuple[float, int]:
    was_ref_train, was_cand_train = ref_model.training, cand_model.training
    _ = ref_model.eval()
    _ = cand_model.eval()
    try:
        with torch.no_grad():
            if isinstance(ref_model, AROLanguageModel) and isinstance(cand_model, AROLanguageModel):
                p_ref = ref_model.forward_pure_probs(eval_ids)
                p_cand = cand_model.forward_pure_probs(eval_ids)
            else:
                p_ref = torch.softmax(cast("Tensor", ref_model(eval_ids)), dim=-1)
                p_cand = torch.softmax(cast("Tensor", cand_model(eval_ids)), dim=-1)
            bad = _count_nonfinite_tensor(p_ref) + _count_nonfinite_tensor(p_cand)
            if bad == 0:
                sum_err_ref = float((p_ref.sum(dim=-1) - 1.0).abs().max().item())
                sum_err_cand = float((p_cand.sum(dim=-1) - 1.0).abs().max().item())
                if max(sum_err_ref, sum_err_cand) > 1e-4 or min(float(p_ref.min().item()), float(p_cand.min().item())) < -1e-6:
                    bad += 1
            return float((p_cand - p_ref).abs().max().item()), bad
    finally:
        _ = ref_model.train(was_ref_train)
        _ = cand_model.train(was_cand_train)


def compare_optimizer_states(
    ref_opt: torch.optim.Optimizer,
    cand_opt: torch.optim.Optimizer,
) -> tuple[float, int]:
    """Compare optimizer moment buffers (`exp_avg`, `exp_avg_sq`, `step`) across two optimizers."""
    max_all, _, _, _, nonfinite = _compare_opt_state_breakdown(ref_opt, cand_opt)
    return max_all, nonfinite


def eager_accum_fb(
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    opt: torch.optim.Optimizer,
    microbatches: Sequence[tuple[Tensor, Tensor]],
    dev: torch.device,
) -> Tensor:
    """Run reference eager microbatch forward-backward returning detached scalar loss."""
    if not microbatches:
        raise ValueError("microbatches must be non-empty")
    opt.zero_grad(set_to_none=True)
    scale = 1.0 / float(len(microbatches))
    xb0, yb0 = microbatches[0]
    first = loss_fn(xb0.to(dev), yb0.to(dev)) * scale
    backward_loss(first)
    total = first.detach().clone()
    for xb, yb in microbatches[1:]:
        scaled = loss_fn(xb.to(dev), yb.to(dev)) * scale
        backward_loss(scaled)
        total += scaled.detach()
    return total


def _max_opt(cur: float | None, val: float | None) -> float | None:
    if val is None:
        return cur
    return val if cur is None else max(cur, val)


@dataclass(slots=True)
class _ParityAccum:
    optimizer_family: OptimizerFamily = "other"
    adamw_check_applicable: bool = False
    same_grad_opt_applicable: bool = False
    oracle_applicable: bool = False
    loss_diff: float = 0.0
    grad_diff: float = 0.0
    clipped_grad_diff: float = 0.0
    grad_rel_l2: float = 0.0
    same_grad_param_diff: float | None = None
    same_grad_moment_diff: float | None = None
    same_grad_first_moment_diff: float | None = None
    same_grad_second_moment_diff: float | None = None
    same_grad_step_counter_ok: bool | None = None
    shadow_expected_fused: bool | None = None
    shadow_actual_fused_all_eligible: bool | None = None
    shadow_triton_steps_total: int | None = None
    shadow_fallback_steps_total: int | None = None
    unexplained_param_diff: float | None = None
    oracle_residual: float | None = None
    oracle_param_diff: float | None = None
    oracle_first_moment_diff: float | None = None
    oracle_second_moment_diff: float | None = None
    oracle_step_counter_ok: bool | None = None
    param_diff: float = 0.0
    moment_diff: float = 0.0
    post_step_prob_diff: float = 0.0
    nonfinite: int = 0
    step_idx: int = 0
    eval_ids: Tensor | None = None
    mismatches: set[str] = field(default_factory=set)
    missing_grads: set[str] = field(default_factory=set)
    opt_step_failures: list[str] = field(default_factory=list)
    worst_param: WorstParamDiff | None = None
    traces: list[StepParityTrace] = field(default_factory=list)


def _opt_step_counters(opt: torch.optim.Optimizer) -> tuple[int, ...]:
    """Return per-trainable-parameter step counters in exact `param_groups` order."""
    counts: list[int] = []
    for pg in opt.param_groups:
        for p in cast("list[Tensor]", pg["params"]):
            if not p.requires_grad:
                continue
            st = cast("dict[str, object]", opt.state.get(p, {}))
            counts.append(int(torch.as_tensor(st["step"]).item()) if "step" in st else 0)
    return tuple(counts)


def _collect_parity_failures(
    acc: _ParityAccum,
    none_mismatches: tuple[str, ...],
    thresholds: QualificationThresholds,
    *,
    tf32_disabled: bool,
) -> tuple[str, ...]:
    failures: list[str] = []
    if not tf32_disabled:
        failures.append("TF32 must be disabled for strict IEEE qualification")
    if acc.nonfinite > 0:
        failures.append(f"Detected {acc.nonfinite} non-finite values")
    if none_mismatches:
        failures.append(f"Gradient None mismatches: {none_mismatches}")
    if acc.missing_grads:
        failures.append(f"Missing trainable gradients: {tuple(sorted(acc.missing_grads))}")
    failures.extend(acc.opt_step_failures)
    checks: tuple[tuple[str, float | None, float], ...] = (
        ("loss_diff", acc.loss_diff, thresholds.max_loss_diff),
        ("max_grad_diff", acc.grad_diff, thresholds.max_grad_diff),
        ("max_clipped_grad_diff", acc.clipped_grad_diff, thresholds.max_grad_diff),
        ("max_grad_rel_l2", acc.grad_rel_l2, thresholds.max_grad_rel_l2),
        ("max_same_grad_param_diff", acc.same_grad_param_diff, thresholds.max_same_grad_param_diff),
        (
            "max_same_grad_moment_diff",
            acc.same_grad_moment_diff,
            thresholds.max_same_grad_moment_diff,
        ),
        (
            "max_unexplained_param_diff",
            acc.unexplained_param_diff,
            thresholds.max_unexplained_param_diff,
        ),
        (
            "max_optimizer_oracle_residual",
            acc.oracle_residual,
            thresholds.max_optimizer_oracle_residual,
        ),
        ("max_moment_diff", acc.moment_diff, thresholds.max_moment_diff),
        ("max_post_step_prob_diff", acc.post_step_prob_diff, thresholds.max_post_step_prob_diff),
    )
    for label, val, limit in checks:
        if val is not None and val > limit:
            failures.append(f"{label}={val:.3e} > {limit:.3e}")
    if thresholds.max_param_diff is not None and acc.param_diff > thresholds.max_param_diff:
        failures.append(f"max_param_diff={acc.param_diff:.3e} > {thresholds.max_param_diff:.3e}")
    return tuple(failures)


def _record_same_grad_telemetry(sg: _SameGradOptResult, acc: _ParityAccum) -> None:
    acc.nonfinite += sg.nonfinite
    acc.opt_step_failures.extend(sg.failures)
    if not sg.applicable:
        return
    acc.same_grad_param_diff = _max_opt(acc.same_grad_param_diff, sg.param_diff)
    acc.same_grad_moment_diff = _max_opt(acc.same_grad_moment_diff, sg.moment_diff)
    acc.same_grad_first_moment_diff = _max_opt(
        acc.same_grad_first_moment_diff, sg.first_moment_diff
    )
    acc.same_grad_second_moment_diff = _max_opt(
        acc.same_grad_second_moment_diff, sg.second_moment_diff
    )
    if sg.step_counter_ok is not None:
        acc.same_grad_step_counter_ok = (
            sg.step_counter_ok
            if acc.same_grad_step_counter_ok is None
            else (acc.same_grad_step_counter_ok and sg.step_counter_ok)
        )
    if sg.adamw_applicable:
        acc.shadow_expected_fused = sg.expected_fused
        if sg.eligible_for_fused and sg.actual_fused is not None:
            acc.shadow_actual_fused_all_eligible = (
                sg.actual_fused
                if acc.shadow_actual_fused_all_eligible is None
                else (acc.shadow_actual_fused_all_eligible and sg.actual_fused)
            )
        if sg.triton_step_count is not None:
            acc.shadow_triton_steps_total = (acc.shadow_triton_steps_total or 0) + sg.triton_step_count
        if sg.fallback_step_count is not None:
            acc.shadow_fallback_steps_total = (acc.shadow_fallback_steps_total or 0) + sg.fallback_step_count


def _step_counters_advanced(opt: torch.optim.Optimizer, before: tuple[int, ...] | None) -> bool:
    if before is None:
        return True
    return bool(before) and all(
        after == prev + 1 for prev, after in zip(before, _opt_step_counters(opt), strict=True)
    )


def _record_oracle_report(o_rep: _OracleStepReport, acc: _ParityAccum) -> None:
    acc.oracle_residual = _max_opt(acc.oracle_residual, o_rep.residual)
    acc.oracle_param_diff = _max_opt(acc.oracle_param_diff, o_rep.param_diff)
    acc.oracle_first_moment_diff = _max_opt(acc.oracle_first_moment_diff, o_rep.first_moment_diff)
    acc.oracle_second_moment_diff = _max_opt(acc.oracle_second_moment_diff, o_rep.second_moment_diff)
    acc.oracle_step_counter_ok = (
        o_rep.step_counter_ok
        if acc.oracle_step_counter_ok is None
        else (acc.oracle_step_counter_ok and o_rep.step_counter_ok)
    )
    if not o_rep.step_counter_ok:
        acc.opt_step_failures.append(
            f"Independent optimizer oracle step counter mismatch at step {acc.step_idx}"
        )
    acc.nonfinite += o_rep.nonfinite


def _step_and_record_post_opt(
    pair: ParityExecutionPair,
    oracle: _IndependentOptOracle | None,
    acc: _ParityAccum,
) -> tuple[float, float | None, float, _OracleStepReport | None]:
    saved_ref = {
        n: (None if p.grad is None else p.grad.detach().clone())
        for n, p in pair.ref_model.named_parameters()
    }
    saved_cand = {
        n: (None if p.grad is None else p.grad.detach().clone())
        for n, p in pair.cand_model.named_parameters()
    }
    if oracle is not None:
        ref_g_list = [
            None if p.grad is None else p.grad.detach().clone()
            for pg in pair.ref_opt.param_groups
            for p in cast("list[Tensor]", pg["params"])
        ]
        cand_g_list = [
            None if p.grad is None else p.grad.detach().clone()
            for pg in pair.cand_opt.param_groups
            for p in cast("list[Tensor]", pg["params"])
        ]
        oracle.advance(pair.ref_opt, ref_g_list, cand_g_list)
    tracked_types = (torch.optim.AdamW, PerPointRMSAdamW)
    ref_before = _opt_step_counters(pair.ref_opt) if isinstance(pair.ref_opt, tracked_types) else None
    cand_before = _opt_step_counters(pair.cand_opt) if isinstance(pair.cand_opt, tracked_types) else None
    step_optimizer(pair.ref_opt)
    step_optimizer(pair.cand_opt)
    if not _step_counters_advanced(pair.ref_opt, ref_before) or not _step_counters_advanced(
        pair.cand_opt, cand_before
    ):
        acc.opt_step_failures.append(
            f"Optimizer step counter did not advance for all params at step {acc.step_idx}"
        )
    o_rep = None if oracle is None else oracle.compare_after_step(pair)
    if o_rep is not None:
        _record_oracle_report(o_rep, acc)
    pdiff, unexpl, p_nf, worst = _compare_params_and_oracle(
        pair, None if o_rep is None else o_rep.oracle_params, (saved_ref, saved_cand)
    )
    mdiff, m_nf = compare_optimizer_states(pair.ref_opt, pair.cand_opt)
    if pdiff >= acc.param_diff and worst is not None:
        acc.worst_param = worst
    acc.param_diff = max(acc.param_diff, pdiff)
    acc.unexplained_param_diff = _max_opt(acc.unexplained_param_diff, unexpl)
    acc.moment_diff = max(acc.moment_diff, mdiff)
    acc.nonfinite += p_nf + m_nf
    return pdiff, unexpl, mdiff, o_rep


def _run_one_parity_step(
    pair: ParityExecutionPair,
    mbs: Sequence[tuple[Tensor, Tensor]],
    trainables: tuple[Sequence[Tensor], Sequence[Tensor]],
    oracle: _IndependentOptOracle | None,
    acc: _ParityAccum,
) -> None:
    l_ref = pair.ref_step_fb(mbs)
    l_cand = pair.cand_step_fb(mbs)
    acc.nonfinite += _count_nonfinite_tensor(l_ref) + _count_nonfinite_tensor(l_cand)
    step_ldiff = abs(float(l_cand.item()) - float(l_ref.item()))
    g_res = _compare_grads(pair.ref_model, pair.cand_model)
    acc.mismatches.update(g_res[2])
    acc.missing_grads.update(g_res[4])
    acc.nonfinite += g_res[3]

    _ = torch.nn.utils.clip_grad_norm_(trainables[0], pair.grad_clip)
    _ = torch.nn.utils.clip_grad_norm_(trainables[1], pair.grad_clip)
    clipped_gdiff = _compare_grads(pair.ref_model, pair.cand_model)[0]
    acc.loss_diff = max(acc.loss_diff, step_ldiff)
    acc.grad_diff = max(acc.grad_diff, g_res[0])
    acc.grad_rel_l2 = max(acc.grad_rel_l2, g_res[1])
    acc.clipped_grad_diff = max(acc.clipped_grad_diff, clipped_gdiff)

    sg = _run_same_grad_opt_check(pair)
    _record_same_grad_telemetry(sg, acc)

    pdiff, unexpl, mdiff, o_rep = _step_and_record_post_opt(pair, oracle, acc)
    prob_d, prob_bad = (
        (0.0, 0)
        if acc.eval_ids is None
        else _post_step_prob_diff(pair.ref_model, pair.cand_model, acc.eval_ids)
    )
    acc.nonfinite += prob_bad
    acc.post_step_prob_diff = max(acc.post_step_prob_diff, prob_d)
    acc.traces.append(
        StepParityTrace(
            step_idx=acc.step_idx,
            loss_diff=step_ldiff,
            grad_diff=g_res[0],
            clipped_grad_diff=clipped_gdiff,
            grad_rel_l2=g_res[1],
            same_grad_param_diff=sg.param_diff,
            unexplained_param_diff=unexpl,
            param_diff=pdiff,
            moment_diff=mdiff,
            post_step_prob_diff=prob_d,
            optimizer_family=sg.family,
            adamw_check_applicable=sg.adamw_applicable,
            same_grad_opt_applicable=sg.applicable,
            same_grad_moment_diff=sg.moment_diff,
            same_grad_first_moment_diff=sg.first_moment_diff,
            same_grad_second_moment_diff=sg.second_moment_diff,
            same_grad_step_counter_ok=sg.step_counter_ok,
            shadow_expected_fused=sg.expected_fused,
            shadow_actual_fused=sg.actual_fused,
            shadow_triton_step_count=sg.triton_step_count,
            shadow_fallback_step_count=sg.fallback_step_count,
            oracle_applicable=o_rep is not None,
            oracle_residual=None if o_rep is None else o_rep.residual,
            oracle_param_diff=None if o_rep is None else o_rep.param_diff,
            oracle_first_moment_diff=None if o_rep is None else o_rep.first_moment_diff,
            oracle_second_moment_diff=None if o_rep is None else o_rep.second_moment_diff,
            oracle_step_counter_ok=None if o_rep is None else o_rep.step_counter_ok,
        )
    )
    acc.step_idx += 1


def verify_training_parity(
    pair: ParityExecutionPair,
    step_batches: Sequence[Sequence[tuple[Tensor, Tensor]]],
    *,
    thresholds: QualificationThresholds | None = None,
    eval_ids: Tensor | None = None,
) -> StepParityReport:
    """Run multi-step parity (raw/clipped grads, same-grad shadow, independent FP64 oracle)."""
    if not step_batches:
        raise ValueError("step_batches must contain at least one step")
    if eval_ids is not None and eval_ids.numel() == 0:
        raise ValueError("eval_ids must be non-empty when provided")
    thr = QualificationThresholds() if thresholds is None else thresholds
    tf32_disabled = (
        not bool(torch.backends.cuda.matmul.allow_tf32)
        and not bool(torch.backends.cudnn.allow_tf32)
    )
    trainables: tuple[Sequence[Tensor], Sequence[Tensor]] = (
        [p for p in pair.ref_model.parameters() if p.requires_grad],
        [p for p in pair.cand_model.parameters() if p.requires_grad],
    )
    family = _detect_optimizer_family(pair.ref_opt, pair.cand_opt)
    oracle = (
        _IndependentOptOracle(pair.ref_opt, family)
        if family in {"adamw", "per_point_rms_adamw"}
        else None
    )
    acc = _ParityAccum(
        optimizer_family=family,
        adamw_check_applicable=family == "adamw",
        same_grad_opt_applicable=family in {"adamw", "per_point_rms_adamw"},
        oracle_applicable=oracle is not None,
        eval_ids=eval_ids,
    )
    for mbs in step_batches:
        _run_one_parity_step(pair, mbs, trainables, oracle, acc)

    none_tuple = tuple(sorted(acc.mismatches))
    failures = _collect_parity_failures(acc, none_tuple, thr, tf32_disabled=tf32_disabled)
    return StepParityReport(
        passed=not failures,
        failures=failures,
        loss_diff=acc.loss_diff,
        max_grad_diff=acc.grad_diff,
        grad_none_mismatches=none_tuple,
        max_param_diff=acc.param_diff,
        max_moment_diff=acc.moment_diff,
        nonfinite_count=acc.nonfinite,
        tf32_disabled=tf32_disabled,
        max_clipped_grad_diff=acc.clipped_grad_diff,
        max_grad_rel_l2=acc.grad_rel_l2,
        max_same_grad_param_diff=acc.same_grad_param_diff,
        max_same_grad_moment_diff=acc.same_grad_moment_diff,
        max_unexplained_param_diff=acc.unexplained_param_diff,
        max_post_step_prob_diff=acc.post_step_prob_diff,
        worst_param=acc.worst_param,
        per_step_traces=tuple(acc.traces),
        optimizer_family=acc.optimizer_family,
        adamw_check_applicable=acc.adamw_check_applicable,
        same_grad_opt_applicable=acc.same_grad_opt_applicable,
        oracle_applicable=acc.oracle_applicable,
        max_same_grad_first_moment_diff=acc.same_grad_first_moment_diff,
        max_same_grad_second_moment_diff=acc.same_grad_second_moment_diff,
        same_grad_step_counter_ok=acc.same_grad_step_counter_ok,
        shadow_expected_fused=acc.shadow_expected_fused,
        shadow_actual_fused_all_eligible=acc.shadow_actual_fused_all_eligible,
        shadow_triton_steps_total=acc.shadow_triton_steps_total,
        shadow_fallback_steps_total=acc.shadow_fallback_steps_total,
        max_optimizer_oracle_residual=acc.oracle_residual,
        max_oracle_param_diff=acc.oracle_param_diff,
        max_oracle_first_moment_diff=acc.oracle_first_moment_diff,
        max_oracle_second_moment_diff=acc.oracle_second_moment_diff,
        oracle_step_counter_ok=acc.oracle_step_counter_ok,
    )
