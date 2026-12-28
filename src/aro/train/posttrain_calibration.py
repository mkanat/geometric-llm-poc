"""Disposable qualification on the exact CD2 optimizer, masks and distributed schedule."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch

from aro.train.posttrain_observability import validate_sft_boundary
from aro.train.posttrain_state import capture_local_rng_state, resume_boundary

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel

TRIAL_STEPS = 4
PARITY_LIMITS = {
    "max_action_probability_error": 1e-4, "max_logp_error": 1e-3,
    "relative_gradient_error": 1e-3, "relative_update_error": 2e-2,
}


def _relative_l2(pairs: Sequence[tuple[Tensor, Tensor]]) -> float:
    if not pairs:
        raise ValueError("Missing parity tensors")
    ratios = torch.stack([
        torch.stack((
            (actual - expected).double().square().sum().sqrt(),
            expected.double().square().sum().sqrt(),
        ))
        for actual, expected in pairs
    ])
    error, scale = ratios.square().sum(dim=0).sqrt().unbind()
    if not float(scale) > 0:
        raise ValueError("Zero reference signal in SFT qualification")
    return float(error / scale)


def _check_rng(expected: Mapping[str, object], dev: torch.device) -> None:
    actual = capture_local_rng_state(dev)
    for key, value in expected.items():
        other = actual[key]
        if isinstance(value, torch.Tensor):
            if not isinstance(other, torch.Tensor) or not torch.equal(value, other):
                raise ValueError(f"Changed {key} during SFT qualification")
        elif value != other:
            raise ValueError(f"Changed {key} during SFT qualification")


def _gradients(params: Sequence[Tensor], clip: float) -> list[Tensor]:
    if not math.isfinite(clip) or not 0 < clip <= 1:
        raise ValueError("Invalid clipping coefficient in SFT qualification")
    entries: list[Tensor] = []
    for param in params:
        if param.grad is None:
            raise ValueError("Incomplete gradient during SFT qualification")
        entries.append(param.grad.detach() / clip)
    return entries


@dataclass(frozen=True, slots=True)
class ExactUpdate:
    """Save parameter values, AdamW states and RNG for a subsequent exact cross-check."""

    values: list[Tensor]
    states: list[dict[str, Tensor]]
    rng: dict[str, object]

    @classmethod
    def capture(cls, params: Sequence[Tensor], opt: torch.optim.Optimizer) -> ExactUpdate:
        """Hold independent values for all trainable tensors in their original precision."""
        states: list[dict[str, Tensor]] = []
        for param in params:
            state = cast("dict[str, Tensor]", opt.state[param])
            if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("Expected initialized AdamW state for every parameter")
            states.append({k: v.detach().clone() for k, v in state.items()})
        return cls([p.detach().clone() for p in params], states, capture_local_rng_state(params[0].device))

    def verify(self, params: Sequence[Tensor], opt: torch.optim.Optimizer) -> None:
        """Require identical values after telemetry or a full production checkpoint reload."""
        for p, ref, expected in zip(params, self.values, self.states, strict=True):
            current = cast("dict[str, Tensor]", opt.state[p])
            if not torch.equal(p, ref) or set(current) != set(expected):
                raise ValueError("SFT parameter or optimizer structure diverged")
            if any(not torch.equal(current[k], v) for k, v in expected.items()):
                raise ValueError("SFT AdamW state diverged")
        _check_rng(self.rng, params[0].device)


@dataclass(slots=True)
class UpdateParity:
    """Compare selected-action updates from the same parent or verified optimizer cursor."""

    params: Sequence[Tensor]
    opt: torch.optim.Optimizer
    resume_step: int = 0
    original_state: list[dict[str, Tensor]] = field(default_factory=list, init=False)
    initial: list[Tensor] = field(init=False)
    rng: dict[str, object] = field(init=False)
    eager_logp: list[Tensor] = field(default_factory=list)
    gradients: list[Tensor] = field(default_factory=list)
    deltas: list[Tensor] = field(default_factory=list)

    def __post_init__(self) -> None:
        """For a continuation, rewind the moments as well as the weights after each control."""
        if not self.params or (self.opt.state and not self.resume_step):
            raise ValueError("SFT qualification requires fresh AdamW or an explicit continuation")
        if self.resume_step:
            for p in self.params:
                state = cast("dict[str, Tensor]", self.opt.state.get(p, {}))
                if set(state) != {"step", "exp_avg", "exp_avg_sq"} or state["step"].item() != self.resume_step:
                    raise ValueError("SFT optimizer cursor differs from the continuation")
                self.original_state.append({k: v.to("cpu", copy=True) for k, v in state.items()})
        self.initial = [p.detach().clone() for p in self.params]
        self.rng = capture_local_rng_state(self.params[0].device)

    @torch.no_grad()
    def _reset(self) -> None:
        for dest, original in zip(self.params, self.initial, strict=True):
            _ = dest.copy_(original)
        if self.original_state:
            for p, original in zip(self.params, self.original_state, strict=True):
                current = cast("dict[str, Tensor]", self.opt.state[p])
                for key, value in original.items():
                    _ = current[key].copy_(value)
        else:
            self.opt.state.clear()
        self.opt.zero_grad(set_to_none=True)
        _check_rng(self.rng, self.params[0].device)

    @torch.no_grad()
    def finish_eager(self, *, clip: float) -> None:
        """Record the gradient before clipping and the step after optimizer application."""
        self.gradients = _gradients(self.params, clip)
        self.deltas = [p - w for p, w in zip(self.params, self.initial, strict=True)]
        self._reset()

    @torch.no_grad()
    def compare(self, logp: Sequence[Tensor], *, clip: float) -> tuple[dict[str, float], ExactUpdate]:
        """Compare action scores, gradients, and actual parameter deltas before rewinding."""
        if len(logp) != len(self.eager_logp) or not logp:
            raise ValueError("Mismatched SFT parity microbatches")
        for actual, expected in zip(logp, self.eager_logp, strict=True):
            if actual.shape != expected.shape:
                raise ValueError("Mismatched SFT action count")
        left, right = torch.cat(list(logp)), torch.cat(self.eager_logp)
        if not left.numel():
            raise ValueError("No scored actions in SFT parity update")
        errors = {
            "max_logp_error": float((left - right).abs().max()),
            "max_action_probability_error": float((left.exp() - right.exp()).abs().max()),
            "relative_gradient_error": _relative_l2(list(zip(_gradients(self.params, clip), self.gradients, strict=True))),
            "relative_update_error": _relative_l2([
                (p - w, delta) for p, w, delta in zip(self.params, self.initial, self.deltas, strict=True)
            ]),
        }
        for key, error in errors.items():
            if not math.isfinite(error) or error > PARITY_LIMITS[key]:
                raise ValueError(f"Control vs compiled SFT {key} failed at {error}")
        self.gradients.clear()
        self.deltas.clear()
        ref = ExactUpdate.capture(self.params, self.opt)
        self._reset()
        return errors, ref


@dataclass(slots=True)
class SftCalibration:
    """Time real updates and checkpoint publication separately from disposable controls."""

    start: float
    start_step: int = 0
    startup_s: float = 0.0
    excluded_s: float = 0.0
    step_s: list[float] = field(default_factory=list)
    boundary_s: float = 0.0
    errors: dict[str, float] = field(default_factory=dict)
    expected: ExactUpdate | None = None
    diagnostics_exact: bool = False
    reload_s: float = 0.0

    def check_trajectory(self, params: Sequence[Tensor], opt: torch.optim.Optimizer) -> None:
        """Assert bitwise identity with the same compiled update without monitoring."""
        if self.expected is None:
            raise ValueError("Missing diagnostic-free trajectory")
        self.expected.verify(params, opt)
        self.expected = None
        self.diagnostics_exact = True

    def reload(  # noqa: PLR0913
        self, path: Path, model: AROLanguageModel, opt: torch.optim.Optimizer, *,
        rank: int, lineage: str, parent: str, inputs: str,
    ) -> None:
        """Restore the exact saved training state on each replica. Discard afterwards."""
        dev = model.token_emb.device
        params = [p for p in model.parameters() if p.requires_grad]
        before = ExactUpdate.capture(params, opt)
        opt.state.clear()
        start = time.perf_counter()
        snap = resume_boundary(
            path, model, opt, dev=dev, expected_stage="sft", expected_lineage_sha256=lineage,
            expected_parent_sha256=parent, expected_input_sha256=inputs, rank=rank,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.reload_s = time.perf_counter() - start
        end = self.start_step + TRIAL_STEPS
        if snap.step != end or snap.data_cursor != end or snap.consumed_tokens != end * 65_536:
            raise ValueError("Incomplete SFT calibration boundary")
        before.verify(params, opt)

    def evidence(self) -> dict[str, object]:
        """Reject unmeasured overhead or an incomplete distributed trial."""
        timings = [self.startup_s, self.boundary_s, self.reload_s, *self.step_s]
        if len(self.step_s) != TRIAL_STEPS or any(not math.isfinite(v) or v <= 0 for v in timings):
            raise ValueError("Invalid SFT calibration timings")
        if not self.diagnostics_exact or self.expected is not None or set(self.errors) != set(PARITY_LIMITS):
            raise ValueError("Missing SFT calibration evidence")
        return {
            "startup_s": self.startup_s, "step_s": self.step_s, "boundary_s": self.boundary_s,
            "reload_s": self.reload_s, "errors": self.errors, "diagnostics_exact": self.diagnostics_exact,
            "control_s": self.excluded_s,
        }


def _measurement(value: object, *, positive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Missing or invalid rank measurement")
    if value < 0 or (positive and value == 0):
        raise ValueError("Invalid rank measurement")
    return float(value)


def rank_summary(records: object) -> dict[str, object]:
    """Reconstruct the price inputs and verify parity and peak memory for each GPU."""
    if not isinstance(records, list) or len(cast("list[object]", records)) != 4:
        raise ValueError("Missing calibration ranks")
    ranks = cast("list[dict[str, object]]", records)
    steps: list[list[float]] = []
    for index, record in enumerate(ranks):
        if not isinstance(cast("object", record), dict) or type(record.get("rank")) is not int or record["rank"] != index:
            raise ValueError("Expected one calibration report per rank in rank order")
        raw_steps = record.get("step_s")
        if not isinstance(raw_steps, list) or len(cast("list[object]", raw_steps)) != TRIAL_STEPS:
            raise ValueError("Incomplete rank timings")
        steps.append([_measurement(s) for s in cast("list[object]", raw_steps)])
        raw_errors = record.get("errors")
        if not isinstance(raw_errors, dict) or set(cast("dict[str, object]", raw_errors)) != set(PARITY_LIMITS):
            raise ValueError("Missing rank parity checks")
        errors = cast("dict[str, object]", raw_errors)
        if record.get("diagnostics_exact") is not True or any(
            _measurement(errors[k], positive=False) > limit for k, limit in PARITY_LIMITS.items()
        ):
            raise ValueError("Unqualified rank parity checks")
        allocated, reserved, capacity = (
            _measurement(record.get(k)) for k in ("peak_allocated_bytes", "peak_reserved_bytes", "device_bytes")
        )
        if not allocated <= reserved <= capacity:
            raise ValueError("Inconsistent peak memory counters")
    slowest = [max(group) for group in zip(*steps, strict=True)]
    warm_s = slowest[1:]
    return {
        "short_sft_pos_per_s": (TRIAL_STEPS - 1) * 16_384 / sum(warm_s),
        "startup_s": max(_measurement(r.get("startup_s")) for r in ranks) + slowest[0],
        "boundary_s": max(_measurement(r.get("boundary_s")) for r in ranks),
        "resume_s": max(_measurement(r.get("reload_s")) for r in ranks),
        "warm_steps_s": warm_s, "rank_count": len(ranks), "parity_limits": PARITY_LIMITS,
    }


def trial_summary(path: Path, rank_records: Sequence[dict[str, object]], *, start_step: int = 0) -> dict[str, object]:
    """Require actual endpoint probes and use the slowest rank for every warm step."""
    summary = rank_summary(list(rank_records))
    log = validate_sft_boundary(path)
    lineage = cast("dict[str, str]", log["lineage"])
    if not lineage["execution"].startswith("hopper-bf16-"):
        raise ValueError("SFT trial did not use the Hopper execution policy")
    reports = cast("list[dict[str, object]]", log["probe_reports"])
    if [r["step"] for r in reports] != [start_step, start_step + TRIAL_STEPS]:
        raise ValueError("Missing SFT calibration probes")
    maximum = 0.0
    for report in reports:
        filename = path.parent / "probes" / str(log["segment_id"]) / str(report["path"])
        content = cast("dict[str, dict[str, float]]", json.loads(filename.read_bytes()))
        value = content["sim"]["max_error"]
        if not 0 <= value <= 1e-4:
            raise ValueError("Unqualified SFT Sim(N) probe")
        maximum = max(maximum, value)
    return {
        **summary,
        "probe_s": max(float(str(r["elapsed_s"])) for r in reports),
        "sim_max": maximum, "rank_measurements": list(rank_records), "segment_id": log["segment_id"],
        "fast_hopper": True, "gradient_parity": True, "update_parity": True,
        "diagnostics_exact": True, "reload_exact": True,
    }
