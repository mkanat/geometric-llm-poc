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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast, final, override

import torch
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC2701

from aro.geometry import random_orthogonal, safe_div, safe_sqrt
from aro.models.aro_lm import AROLanguageModel
from aro.nn_utils import backward_loss, step_optimizer

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor, nn

    from aro.models.baselines import StandardGPTBaseline

_FORBIDDEN_TRANSCENDENTAL_PREFIXES: tuple[str, ...] = (
    "aten.exp.",
    "aten.exp2.",
    "aten.expm1.",
    "aten.log.",
    "aten.log2.",
    "aten.log10.",
    "aten.log1p.",
    "aten._softmax.",
    "aten.softmax.",
    "aten._log_softmax.",
    "aten.log_softmax.",
    "aten.sigmoid.",
    "aten.tanh.",
    "aten.silu.",
    "aten.gelu.",
    "aten.erf.",
    "aten.erfc.",
    "aten.sin.",
    "aten.cos.",
    "aten.tan.",
    "aten.sinh.",
    "aten.cosh.",
    "aten.asin.",
    "aten.acos.",
    "aten.atan.",
    "aten.atan2.",
    "aten.pow.Tensor_Tensor",
)


@dataclass(frozen=True, slots=True)
class QualificationThresholds:
    """Strict IEEE FP32 qualification ceilings for zero-loss runtime optimizations."""

    max_loss_diff: float = 1e-6
    max_grad_diff: float = 1e-5
    max_param_diff: float = 1e-5
    max_moment_diff: float = 1e-5
    max_prob_diff: float = 1e-6
    max_sim_error: float = 1e-4
    hard_sim_ceiling: float = 1e-3
    max_causal_diff: float = 1e-6


@dataclass(frozen=True, slots=True)
class OpAuditResult:
    """Runtime ATen dispatch audit results for one pure-geometry forward pass."""

    transcendental_ops: tuple[str, ...]
    unexpected_dtypes: tuple[str, ...]
    total_ops: int


def _is_transcendental_op(op_name: str, args: tuple[object, ...]) -> bool:
    if any(op_name.startswith(pref) for pref in _FORBIDDEN_TRANSCENDENTAL_PREFIXES):
        return True
    if op_name.startswith("aten.pow.Tensor_Scalar") and len(args) >= 2:
        exp_arg = args[1]
        if isinstance(exp_arg, float) and not exp_arg.is_integer():
            return True
    return False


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
            if _is_transcendental_op(op_name, args):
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
) -> float:
    return float((base - eval_fn(ids, emb_override=emb_override)).abs().max().item())


@torch.no_grad()
def measure_sim_invariance_breakdown(
    model: AROLanguageModel,
    sample_ids: Tensor,
    *,
    seed: int = 1234,
) -> SimInvarianceBreakdown:
    """Measure rotation, reflection, translation, scale, and joint Sim(N) invariance errors."""
    _ = model.eval()
    emb = model.token_emb
    dev, dtype, dim = emb.device, emb.dtype, model.cfg.spatial_dim
    ids = sample_ids.to(dev)
    eval_fn = model.forward_pure_probs if model.cfg.readout_mode == "alg_gap" else model.forward
    base = eval_fn(ids)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    rot = random_orthogonal(dim, include_reflection=False, dtype=dtype, generator=gen).to(dev)
    ortho_err = float((rot @ rot.transpose(0, 1) - torch.eye(dim, device=dev, dtype=dtype)).abs().max().item())
    refl = _householder_reflection(dim, dtype, gen).to(dev)
    shift = torch.randn((1, 1, dim), dtype=dtype, generator=gen).to(dev) * 100.0
    errs = (
        _max_override_diff(eval_fn, ids, base, emb @ rot.T),
        _max_override_diff(eval_fn, ids, base, emb @ refl.T),
        _max_override_diff(eval_fn, ids, base, emb + shift),
        _max_override_diff(eval_fn, ids, base, emb * 50.0),
        _max_override_diff(eval_fn, ids, base, (emb * 50.0) @ (rot @ refl).T + shift),
    )
    return SimInvarianceBreakdown(
        rotation_error=errs[0],
        reflection_error=errs[1],
        translation_error=errs[2],
        scale_error=errs[3],
        joint_error=errs[4],
        ortho_matrix_error=ortho_err,
        max_error=max(errs),
    )


@torch.no_grad()
def measure_causal_leakage(
    model: AROLanguageModel | StandardGPTBaseline,
    sample_ids: Tensor,
) -> float:
    """Perturb future tokens after `seq_len // 2` and measure max output drift at earlier slots."""
    _ = model.eval()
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
) -> tuple[float, list[str], int]:
    max_gdiff = 0.0
    mismatches: list[str] = []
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
            max_gdiff = max(max_gdiff, float((g_cand - g_ref).abs().max().item()))
    return max_gdiff, mismatches, nonfinite


def _compare_params(ref_model: nn.Module, cand_model: nn.Module) -> tuple[float, int]:
    max_pdiff = 0.0
    nonfinite = 0
    for p_ref, p_cand in zip(ref_model.parameters(), cand_model.parameters(), strict=True):
        nonfinite += _count_nonfinite_tensor(p_ref) + _count_nonfinite_tensor(p_cand)
        max_pdiff = max(max_pdiff, float((p_cand - p_ref).abs().max().item()))
    return max_pdiff, nonfinite


def compare_optimizer_states(
    ref_opt: torch.optim.Optimizer,
    cand_opt: torch.optim.Optimizer,
) -> tuple[float, int]:
    """Compare optimizer moment buffers (`exp_avg`, `exp_avg_sq`, `step`) across two optimizers."""
    s_ref = cast("dict[int, dict[str, object]]", ref_opt.state_dict()["state"])
    s_cand = cast("dict[int, dict[str, object]]", cand_opt.state_dict()["state"])
    if set(s_ref) != set(s_cand):
        return float("inf"), 1
    max_diff = 0.0
    nonfinite = 0
    for idx, st_ref in s_ref.items():
        st_cand = s_cand[idx]
        for key, v_ref in st_ref.items():
            t_ref = torch.as_tensor(v_ref)
            t_cand = torch.as_tensor(st_cand[key], device=t_ref.device, dtype=t_ref.dtype)
            nonfinite += _count_nonfinite_tensor(t_ref) + _count_nonfinite_tensor(t_cand)
            max_diff = max(max_diff, float((t_cand - t_ref).abs().max().item()))
    return max_diff, nonfinite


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


def _collect_parity_failures(
    metrics: tuple[float, float, float, float, int, bool],
    none_mismatches: tuple[str, ...],
    thresholds: QualificationThresholds,
) -> tuple[str, ...]:
    loss_diff, max_gdiff, max_pdiff, max_mdiff, nonfinite, tf32_disabled = metrics
    failures: list[str] = []
    if not tf32_disabled:
        failures.append("TF32 must be disabled for strict IEEE qualification")
    if nonfinite > 0:
        failures.append(f"Detected {nonfinite} non-finite values")
    if none_mismatches:
        failures.append(f"Gradient None mismatches: {none_mismatches}")
    if loss_diff > thresholds.max_loss_diff:
        failures.append(f"loss_diff={loss_diff:.3e} > {thresholds.max_loss_diff:.3e}")
    if max_gdiff > thresholds.max_grad_diff:
        failures.append(f"max_grad_diff={max_gdiff:.3e} > {thresholds.max_grad_diff:.3e}")
    if max_pdiff > thresholds.max_param_diff:
        failures.append(f"max_param_diff={max_pdiff:.3e} > {thresholds.max_param_diff:.3e}")
    if max_mdiff > thresholds.max_moment_diff:
        failures.append(f"max_moment_diff={max_mdiff:.3e} > {thresholds.max_moment_diff:.3e}")
    return tuple(failures)


@dataclass(slots=True)
class _ParityAccum:
    loss_diff: float = 0.0
    grad_diff: float = 0.0
    param_diff: float = 0.0
    moment_diff: float = 0.0
    nonfinite: int = 0
    mismatches: set[str] = field(default_factory=set)


def _run_one_parity_step(
    pair: ParityExecutionPair,
    mbs: Sequence[tuple[Tensor, Tensor]],
    trainables: tuple[Sequence[Tensor], Sequence[Tensor]],
    acc: _ParityAccum,
) -> None:
    l_ref = pair.ref_step_fb(mbs)
    l_cand = pair.cand_step_fb(mbs)
    acc.nonfinite += _count_nonfinite_tensor(l_ref) + _count_nonfinite_tensor(l_cand)
    acc.loss_diff = max(acc.loss_diff, abs(float(l_cand.item()) - float(l_ref.item())))

    gdiff, g_mis, g_nf = _compare_grads(pair.ref_model, pair.cand_model)
    acc.grad_diff = max(acc.grad_diff, gdiff)
    acc.mismatches.update(g_mis)
    acc.nonfinite += g_nf

    _ = torch.nn.utils.clip_grad_norm_(trainables[0], pair.grad_clip)
    _ = torch.nn.utils.clip_grad_norm_(trainables[1], pair.grad_clip)
    step_optimizer(pair.ref_opt)
    step_optimizer(pair.cand_opt)

    pdiff, p_nf = _compare_params(pair.ref_model, pair.cand_model)
    mdiff, m_nf = compare_optimizer_states(pair.ref_opt, pair.cand_opt)
    acc.param_diff = max(acc.param_diff, pdiff)
    acc.moment_diff = max(acc.moment_diff, mdiff)
    acc.nonfinite += p_nf + m_nf


def verify_training_parity(
    pair: ParityExecutionPair,
    step_batches: Sequence[Sequence[tuple[Tensor, Tensor]]],
    *,
    thresholds: QualificationThresholds | None = None,
) -> StepParityReport:
    """Run multi-step eager vs. optimized parity across losses, grads, weights, and AdamW states."""
    if not step_batches:
        raise ValueError("step_batches must contain at least one step")
    thr = QualificationThresholds() if thresholds is None else thresholds
    tf32_disabled = (
        not bool(torch.backends.cuda.matmul.allow_tf32)
        and not bool(torch.backends.cudnn.allow_tf32)
    )
    trainables: tuple[Sequence[Tensor], Sequence[Tensor]] = (
        [p for p in pair.ref_model.parameters() if p.requires_grad],
        [p for p in pair.cand_model.parameters() if p.requires_grad],
    )
    acc = _ParityAccum()
    for mbs in step_batches:
        _run_one_parity_step(pair, mbs, trainables, acc)

    none_tuple = tuple(sorted(acc.mismatches))
    failures = _collect_parity_failures(
        (acc.loss_diff, acc.grad_diff, acc.param_diff, acc.moment_diff, acc.nonfinite, tf32_disabled),
        none_tuple,
        thr,
    )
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
    )
