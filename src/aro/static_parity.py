"""Two-tier trained `StaticInferenceSession` parity contract (`trained_static_parity_v2`).

Promotes the empirically calibrated static-vs-eager numerical qualification contract into `src/aro/`:
  - **Tier 1 (Exact-math FP64):** `prob <= 1e-12`, `log_prob <= 1e-11`, `prob_sum <= 1e-12`.
  - **Tier 2 (Strict IEEE FP32):** `prob <= 2e-5`, `log_prob <= 1e-4`, `prob_sum <= 1e-5`,
    `target_nll_mean_abs <= 2e-5`, plus FP32-vs-FP64-reference ceilings (`2e-5` prob / `1e-4` log-prob).
  - Evaluates both `witness_on` and `witness_off` modes across supplied sequence lengths, testing
    `B=1` tail-`N`, `B=1` tail-`1`, and batched `B>=2` tail-`1`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

import torch

from aro.inference import StaticInferenceSession
from aro.models.aro_lm import to_lm_log_probs

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel

STATIC_PARITY_CONTRACT_VERSION = "trained_static_parity_v2"
FP64_PROB_CEILING = 1e-12
FP64_LOG_PROB_CEILING = 1e-11
FP64_PROB_SUM_CEILING = 1e-12
FP32_PROB_CEILING = 2e-5
FP32_LOG_PROB_CEILING = 1e-4
FP32_PROB_SUM_CEILING = 1e-5
FP32_TARGET_NLL_MAE_CEILING = 2e-5
_MIN_TAIL_PAIRS = 2


@dataclass(frozen=True, slots=True)
class ParityTierMetrics:
    """Worst-case residuals for one `(precision, witness_mode, length_key)` static parity cell."""

    max_prob_err: float
    max_log_prob_err: float
    max_prob_sum_err: float
    target_nll_mean_abs: float | None
    passed: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _TierSpec:
    expected_dtype: torch.dtype
    prob_ceiling: float
    log_prob_ceiling: float
    prob_sum_ceiling: float
    compute_mae: bool


_FP64_SPEC = _TierSpec(
    expected_dtype=torch.float64,
    prob_ceiling=FP64_PROB_CEILING,
    log_prob_ceiling=FP64_LOG_PROB_CEILING,
    prob_sum_ceiling=FP64_PROB_SUM_CEILING,
    compute_mae=False,
)
_FP32_SPEC = _TierSpec(
    expected_dtype=torch.float32,
    prob_ceiling=FP32_PROB_CEILING,
    log_prob_ceiling=FP32_LOG_PROB_CEILING,
    prob_sum_ceiling=FP32_PROB_SUM_CEILING,
    compute_mae=True,
)


def tensor_pair_errors(
    ref_pair: tuple[Tensor, Tensor],
    stat_pair: tuple[Tensor, Tensor],
    *,
    expected_shape: tuple[int, int, int],
    expected_dtype: torch.dtype,
) -> tuple[bool, float, float, float]:
    """Compare `(probs, log_probs)` pairs against expected shape, dtype, finiteness, and norm."""
    ref_p, ref_lp = ref_pair
    stat_p, stat_lp = stat_pair
    shape_ok = tuple(stat_p.shape) == expected_shape and tuple(stat_lp.shape) == expected_shape
    dtype_ok = stat_p.dtype == expected_dtype and stat_lp.dtype == expected_dtype
    finite_ok = bool(
        torch.isfinite(ref_p).all().item()
        and torch.isfinite(ref_lp).all().item()
        and torch.isfinite(stat_p).all().item()
        and torch.isfinite(stat_lp).all().item()
    )
    if not (shape_ok and dtype_ok and finite_ok):
        return False, float("inf"), float("inf"), float("inf")
    p_err = float((stat_p - ref_p).abs().max().item())
    lp_err = float((stat_lp - ref_lp).abs().max().item())
    sum_err = max(
        float((stat_p.sum(dim=-1) - 1.0).abs().max().item()),
        float((ref_p.sum(dim=-1) - 1.0).abs().max().item()),
    )
    return True, p_err, lp_err, sum_err


def _eager_forward_pair(
    model: AROLanguageModel,
    ids: Tensor,
    *,
    disable_witness: bool,
) -> tuple[Tensor, Tensor]:
    orig_w = model.witness_layer
    if disable_witness:
        model.witness_layer = None
    try:
        probs = model.forward_pure_probs(ids)
        log_probs = to_lm_log_probs(model.forward(ids), already_log_probs=model.outputs_log_probs)
    finally:
        model.witness_layer = orig_w
    return probs, log_probs


def _target_nll_mae(ref_lp: Tensor, stat_lp: Tensor, ids_1: Tensor, n_tail: int) -> float:
    tail_ref = ref_lp[0, -n_tail:-1, :]
    tail_stat = stat_lp[0, :-1, :]
    targets = ids_1[0, -(n_tail - 1) :].unsqueeze(-1)
    ref_nll = -tail_ref.gather(dim=-1, index=targets).squeeze(-1)
    stat_nll = -tail_stat.gather(dim=-1, index=targets).squeeze(-1)
    return float((stat_nll - ref_nll).abs().mean().item())


@dataclass(frozen=True, slots=True)
class _EvalCellInputs:
    model: AROLanguageModel
    session: StaticInferenceSession
    disable_witness: bool
    n_tail: int
    spec: _TierSpec


def _eval_tier_cell(
    inp: _EvalCellInputs,
    p_tens: Tensor,
) -> tuple[ParityTierMetrics, tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    vocab_size = int(inp.model.cfg.vocab_size)
    ids_1 = p_tens[:1]
    ref_p, ref_lp = _eager_forward_pair(inp.model, ids_1, disable_witness=inp.disable_witness)
    ref_pb, ref_lpb = _eager_forward_pair(inp.model, p_tens, disable_witness=inp.disable_witness)
    stat_tail = (
        inp.session.forward_tail_probs(ids_1, n_tail=inp.n_tail),
        inp.session.forward_tail_log_probs(ids_1, n_tail=inp.n_tail),
    )
    ref_tail = (ref_p[:, -inp.n_tail :].detach().clone(), ref_lp[:, -inp.n_tail :].detach().clone())
    checks = (
        tensor_pair_errors(
            ref_tail,
            stat_tail,
            expected_shape=(1, inp.n_tail, vocab_size),
            expected_dtype=inp.spec.expected_dtype,
        ),
        tensor_pair_errors(
            (ref_p[:, -1:], ref_lp[:, -1:]),
            (inp.session.forward_tail_probs(ids_1, n_tail=1), inp.session.forward_tail_log_probs(ids_1, n_tail=1)),
            expected_shape=(1, 1, vocab_size),
            expected_dtype=inp.spec.expected_dtype,
        ),
        tensor_pair_errors(
            (ref_pb[:, -1:], ref_lpb[:, -1:]),
            (inp.session.forward_tail_probs(p_tens, n_tail=1), inp.session.forward_tail_log_probs(p_tens, n_tail=1)),
            expected_shape=(int(p_tens.shape[0]), 1, vocab_size),
            expected_dtype=inp.spec.expected_dtype,
        ),
    )
    errs = (max(c[1] for c in checks), max(c[2] for c in checks), max(c[3] for c in checks))
    mae = _target_nll_mae(ref_lp, stat_tail[1], ids_1, inp.n_tail) if inp.spec.compute_mae else None
    passed = (
        all(c[0] for c in checks)
        and errs[0] <= inp.spec.prob_ceiling
        and errs[1] <= inp.spec.log_prob_ceiling
        and errs[2] <= inp.spec.prob_sum_ceiling
        and (mae is None or mae <= FP32_TARGET_NLL_MAE_CEILING)
    )
    metrics = ParityTierMetrics(
        max_prob_err=errs[0],
        max_log_prob_err=errs[1],
        max_prob_sum_err=errs[2],
        target_nll_mean_abs=mae,
        passed=passed,
    )
    return metrics, ref_tail, stat_tail


def _eval_fp64_ref_cell(
    ref64_tail: tuple[Tensor, Tensor],
    ref32_tail: tuple[Tensor, Tensor],
    stat32_tail: tuple[Tensor, Tensor],
) -> tuple[bool, dict[str, float]]:
    ref64_tp, ref64_tlp = ref64_tail
    ref32_tp, ref32_tlp = ref32_tail
    stat32_tp, stat32_tlp = stat32_tail
    eag_p = float((ref32_tp.to(torch.float64) - ref64_tp).abs().max().item())
    eag_lp = float((ref32_tlp.to(torch.float64) - ref64_tlp).abs().max().item())
    stat_p = float((stat32_tp.to(torch.float64) - ref64_tp).abs().max().item())
    stat_lp = float((stat32_tlp.to(torch.float64) - ref64_tlp).abs().max().item())
    ok = max(eag_p, stat_p) <= FP32_PROB_CEILING and max(eag_lp, stat_lp) <= FP32_LOG_PROB_CEILING
    return ok, {
        "eager_f32_vs_f64_prob": eag_p,
        "eager_f32_vs_f64_log_prob": eag_lp,
        "static_f32_vs_f64_prob": stat_p,
        "static_f32_vs_f64_log_prob": stat_lp,
    }


def _eval_witness_mode(
    models: tuple[AROLanguageModel, AROLanguageModel],
    probes: Mapping[str, Tensor],
    *,
    disable_witness: bool,
    tail_len: int,
) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]], dict[str, dict[str, float]], tuple[bool, bool, bool]]:
    sess = (
        StaticInferenceSession(models[0], disable_witness=disable_witness),
        StaticInferenceSession(models[1], disable_witness=disable_witness),
    )
    out64: dict[str, dict[str, object]] = {}
    out32: dict[str, dict[str, object]] = {}
    out_ref: dict[str, dict[str, float]] = {}
    flags = [True, True, True]
    for l_key, raw_probe in probes.items():
        p_tens = raw_probe.to(device=models[0].token_emb.device, dtype=torch.long)
        n_tail = min(tail_len, int(p_tens.shape[1]))
        if n_tail < _MIN_TAIL_PAIRS:
            raise ValueError(f"Probe {l_key!r} sequence length must be >= {_MIN_TAIL_PAIRS}")
        m64, ref64_tail, _ = _eval_tier_cell(
            _EvalCellInputs(models[1], sess[1], disable_witness, n_tail, _FP64_SPEC), p_tens
        )
        m32, ref32_tail, stat32_tail = _eval_tier_cell(
            _EvalCellInputs(models[0], sess[0], disable_witness, n_tail, _FP32_SPEC), p_tens
        )
        r_ok, out_ref[l_key] = _eval_fp64_ref_cell(ref64_tail, ref32_tail, stat32_tail)
        flags = [flags[0] and m64.passed, flags[1] and m32.passed, flags[2] and r_ok]
        out64[l_key] = m64.to_dict()
        out32[l_key] = m32.to_dict()
    return out64, out32, out_ref, (flags[0], flags[1], flags[2])


def _tier_copy(model: AROLanguageModel, dtype: torch.dtype) -> AROLanguageModel:
    """Return `model` itself if it is already `dtype`, else an eval-mode copy cast to `dtype`."""
    if model.token_emb.dtype == dtype:
        return model
    return copy.deepcopy(model).to(dtype=dtype).eval()


@torch.no_grad()
def verify_trained_static_parity_v2(
    model: AROLanguageModel,
    probes: Mapping[str, Tensor],
    *,
    tail_len: int = 32,
) -> dict[str, object]:
    """Run two-tier FP64 + strict-FP32 `trained_static_parity_v2` across `probes` and witness modes."""
    if not probes:
        raise ValueError("probes mapping must be non-empty")
    if not model.supports_static_session:
        raise ValueError("Model does not support StaticInferenceSession")

    was_train = model.training
    _ = model.eval()
    model_f32 = _tier_copy(model, torch.float32)
    model_f64 = _tier_copy(model, torch.float64)

    try:
        fp64_out: dict[str, dict[str, dict[str, object]]] = {}
        fp32_out: dict[str, dict[str, dict[str, object]]] = {}
        ref_out: dict[str, dict[str, dict[str, float]]] = {}
        flags = [True, True, True]
        for dis_w in (False, True):
            w_key = "witness_off" if dis_w else "witness_on"
            m64, m32, mref, mflags = _eval_witness_mode(
                (model_f32, model_f64), probes, disable_witness=dis_w, tail_len=tail_len
            )
            fp64_out[w_key] = m64
            fp32_out[w_key] = m32
            ref_out[w_key] = mref
            flags = [a and b for a, b in zip(flags, mflags, strict=True)]
    finally:
        _ = model.train(was_train)

    return {
        "contract_version": STATIC_PARITY_CONTRACT_VERSION,
        "checked_lengths": sorted(probes.keys()),
        "checked_witness_modes": ["witness_on", "witness_off"],
        "fp64_passed": flags[0],
        "fp32_passed": flags[1],
        "fp64_ref_passed": flags[2],
        "passed": all(flags),
        "fp64": fp64_out,
        "fp32": fp32_out,
        "fp64_ref": ref_out,
    }


def validate_static_parity_v2_payload(
    payload: Mapping[str, object],
    *,
    required_lengths: tuple[str, ...] = ("l128",),
) -> list[str]:
    """Fail-closed schema and threshold validator for a `trained_static_parity_v2` record."""
    errors: list[str] = []
    if payload.get("contract_version") != STATIC_PARITY_CONTRACT_VERSION:
        errors.append(f"Unexpected contract_version: {payload.get('contract_version')!r}")
    if payload.get("passed") is not True:
        errors.append("Top-level passed flag is not True")
    for tier_key, p_ceil, lp_ceil, s_ceil, need_mae in (
        ("fp64", FP64_PROB_CEILING, FP64_LOG_PROB_CEILING, FP64_PROB_SUM_CEILING, False),
        ("fp32", FP32_PROB_CEILING, FP32_LOG_PROB_CEILING, FP32_PROB_SUM_CEILING, True),
    ):
        tier_data = payload.get(tier_key)
        if not isinstance(tier_data, dict):
            errors.append(f"Missing tier dict {tier_key!r}")
            continue
        tier_map = cast("dict[str, object]", tier_data)
        for w_key in ("witness_on", "witness_off"):
            w_data = tier_map.get(w_key)
            if not isinstance(w_data, dict):
                errors.append(f"Missing {tier_key}.{w_key}")
                continue
            w_map = cast("dict[str, object]", w_data)
            for l_key in required_lengths:
                cell = w_map.get(l_key)
                if not isinstance(cell, dict):
                    errors.append(f"Missing {tier_key}.{w_key}.{l_key}")
                    continue
                c_map = cast("dict[str, object]", cell)
                p_err = c_map.get("max_prob_err")
                lp_err = c_map.get("max_log_prob_err")
                s_err = c_map.get("max_prob_sum_err")
                if not (
                    isinstance(p_err, (int, float))
                    and isinstance(lp_err, (int, float))
                    and isinstance(s_err, (int, float))
                    and math.isfinite(p_err)
                    and math.isfinite(lp_err)
                    and math.isfinite(s_err)
                ):
                    errors.append(f"Non-numeric or non-finite residuals in {tier_key}.{w_key}.{l_key}")
                    continue
                if p_err > p_ceil or lp_err > lp_ceil or s_err > s_ceil:
                    errors.append(f"Threshold exceeded in {tier_key}.{w_key}.{l_key}")
                if need_mae:
                    mae = c_map.get("target_nll_mean_abs")
                    if not isinstance(mae, (int, float)) or not math.isfinite(mae) or mae > FP32_TARGET_NLL_MAE_CEILING:
                        errors.append(f"Invalid or excessive target_nll_mean_abs in {tier_key}.{w_key}.{l_key}")
    return errors
