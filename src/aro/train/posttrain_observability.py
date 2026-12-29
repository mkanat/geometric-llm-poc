"""Training diagnostics for packed assistant targets, preference pairs and committed boundaries."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch

from aro.data.chat_format import EOD_ID
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train.distributed import allreduce_sum_tensor_

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from torch import Tensor

    from aro.train.distributed import DistributedContext

SFT_DOMAINS = ("chat", "code", "math", "tools", "grounded", "reasoning")
SFT_TELEMETRY_VERSION = "sft-3"
PREF_TELEMETRY_VERSION = "pref-1"
PREF_COUNTERS = ("pairs", "wins", "chosen_tokens", "rejected_tokens", "chosen_nll_sum", "rejected_nll_sum")


def _check_preference_counts(counts: dict[str, float], step: int) -> None:
    if (
        counts.get("pairs", 0) != 32 * step or counts.get("wins", 0) > 32 * step
        or counts.get("chosen_tokens", 0) + counts.get("rejected_tokens", 0) != counts.get("tokens", 0)
    ):
        raise ValueError("Targeted preference counters disagree with the committed schedule")


def quarter_steps(steps: int) -> tuple[int, ...]:
    """Return distinct completed update numbers, rounding each fractional quarter up."""
    return tuple(sorted({(steps * quarter + 3) // 4 for quarter in range(1, 5) if steps > 0}))


def action_domains(y: Tensor, mask: Tensor, metadata: Sequence[dict[str, object]]) -> Tensor:
    """Assign domains in boolean-index order. Verify every shifted record against its own closing EOD."""
    if y.ndim != 2 or mask.shape != y.shape or mask.dtype != torch.bool or len(metadata) != y.size(0):
        raise ValueError("Inconsistent shifted SFT batch or metadata shape")
    result: list[int] = []
    for tokens, actions, meta in zip(y, mask, metadata, strict=True):
        ends = tokens == EOD_ID
        if bool((actions & ends).any().item()):
            raise ValueError("Scored SFT document delimiter")
        cumulative = actions.cumsum(0)[ends]
        counts = cast("list[int]", cumulative.tolist())  # pyright: ignore[reportUnknownMemberType]
        expected = cast("list[int]", meta["record_scored_tokens"])
        domains = cast("list[str]", meta["domains"])
        total = 0
        for count, size, domain in zip(counts, expected, domains, strict=True):
            if type(size) is not int or size <= 0 or count - total != size:
                raise ValueError("SFT record target count differs from metadata")
            result.extend([SFT_DOMAINS.index(domain)] * size)
            total = count
        if total != meta["scored_tokens"] or total != int(actions.sum().item()):
            raise ValueError("SFT window target count differs from metadata")
    return torch.tensor(result, dtype=torch.long)


@dataclass(slots=True)
class DomainLoss:
    """Accumulate detached per-domain sums without affecting the differentiated reduction."""

    parts: list[Tensor] = field(default_factory=list)

    def add(self, lp: Tensor, labels: Tensor) -> None:
        """Use the same selected log probabilities as masked_nll."""
        if labels.shape != lp.shape or labels.ndim != 1:
            raise ValueError("Mismatched domain labels and selected log probabilities")
        partition = torch.arange(len(SFT_DOMAINS), device=lp.device)[:, None] == labels.to(lp.device)
        totals = -(partition * lp.detach().to(torch.float64)).sum(dim=1)
        self.parts.append(torch.stack((partition.sum(dim=1), totals)))

    def reduce(self, ctx: DistributedContext, *, count: float, loss: float) -> dict[str, float]:
        """Check loss and mask accounting against the optimizer's global numerator and denominator."""
        sums = torch.stack(self.parts).sum(dim=0)
        _ = allreduce_sum_tensor_(sums, ctx)
        tokens, nll = cast("list[list[float]]", sums.tolist())  # pyright: ignore[reportUnknownMemberType]
        if sum(tokens) != count or not math.isclose(sum(nll), count * loss, rel_tol=2e-6, abs_tol=1e-8):
            raise ValueError("SFT domain reductions do not reconcile with the objective")
        result: dict[str, float] = {}
        for name, n, value in zip(SFT_DOMAINS, tokens, nll, strict=True):
            result[f"{name}_tokens"] = n
            result[f"{name}_nll_sum"] = value
        self.parts.clear()
        return result


def _module(name: str) -> str:
    if name == "token_emb" or name.startswith("init_s."):
        return "embedding"
    if name == "log_gamma" or name.startswith("readout."):
        return "readout"
    if ".attn." in name:
        return "backbone_attn"
    if ".geom_ffn." in name:
        return "backbone_ffn"
    raise ValueError(f"Unclassified trainable parameter {name}")


def _norms(tensors: list[Tensor]) -> list[float]:
    norms = torch._foreach_norm(tensors, 2, dtype=torch.float64)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
    return cast("list[float]", torch.stack(norms).tolist())  # pyright: ignore[reportUnknownMemberType]


@dataclass(slots=True)
class UpdateSample:
    """One sampled update on the primary replica after global gradient synchronization."""

    model: torch.nn.Module
    before: dict[str, Tensor] = field(default_factory=dict)
    gradients: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0

    @torch.no_grad()
    def capture(self) -> None:
        """Snapshot parameters and global gradients immediately before clipping."""
        start = time.perf_counter()
        grads: list[Tensor] = []
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.before[name] = param.detach().clone()
                grads.append(param.grad)
        for key, norm in zip(self.before, _norms(grads), strict=True):
            group = _module(key)
            self.gradients[group] = math.hypot(self.gradients.get(group, 0.0), norm)
        self.seconds += time.perf_counter() - start

    @torch.no_grad()
    def finish(self, opt: torch.optim.Optimizer, clip: float) -> dict[str, float]:
        """Split measured deltas into decoupled weight decay and the remaining Adam update."""
        start = time.perf_counter()
        decay: dict[int, float] = {}
        for raw in opt.param_groups:
            group = cast("dict[str, object]", raw)
            scale = float(str(group["lr"])) * float(str(group["weight_decay"]))
            for param in cast("list[Tensor]", group["params"]):
                decay[id(param)] = scale
        samples: dict[str, list[Tensor]] = {}
        for name, param in self.model.named_parameters():
            if name in self.before:
                previous = self.before.pop(name)
                change = param.detach() - previous
                shrink = -decay[id(param)] * previous
                adam = change - shrink
                module = _module(name)
                norms = torch._foreach_norm([previous, change, shrink, adam], 2, dtype=torch.float64)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                samples.setdefault(module, []).append(torch.stack(norms))
        metrics: dict[str, float] = {}
        for module, values in samples.items():
            total = torch.stack(values).square().sum(dim=0).sqrt()
            weight, delta, wd, adam = cast("list[float]", total.tolist())  # pyright: ignore[reportUnknownMemberType]
            metrics[f"{module}_grad_pre"] = self.gradients[module]
            metrics[f"{module}_grad_post"] = self.gradients[module] * clip
            metrics[f"{module}_param_norm"] = weight
            metrics[f"{module}_delta_norm"] = delta
            if weight > 0:
                metrics[f"{module}_relative_delta"] = delta / weight
            metrics[f"{module}_decay_norm"] = wd
            metrics[f"{module}_adam_norm"] = adam
        self.seconds += time.perf_counter() - start
        metrics["update_diagnostic_seconds"] = self.seconds
        return metrics


@dataclass(slots=True)
class SftJournal:
    """Reconcile committed progress on every worker segment and preserve its own history."""

    root: Path
    lineage: dict[str, str]
    planned: int
    start_step: int
    cumulative: dict[str, float]
    predecessor: str
    segment: dict[str, float] = field(default_factory=dict)
    interval: dict[str, float] = field(default_factory=dict)
    measurements: list[int] = field(default_factory=list)
    intervals: list[dict[str, object]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    phase: str = ""
    segment_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    probes: list[dict[str, object]] = field(default_factory=list)
    last_boundary: str = ""
    last_inference: str = ""
    failure: str = ""
    preference: bool = False

    def add_probe(self, entry: dict[str, object]) -> None:
        """Account for the diagnostic separately from optimization and data exposure."""
        if entry["panel_sha256"] != self.lineage["probe"] or entry["step"] != self.cumulative.get("steps", 0):
            raise ValueError("Probe does not match the SFT panel or cursor")
        self.probes.append(entry)
        for warning in cast("list[str]", entry["warnings"]):
            self.warnings.append(f"{warning}_{entry['step']}")
        for counts in (self.segment, self.cumulative):
            counts["probe_seconds"] = counts.get("probe_seconds", 0.0) + float(str(entry["elapsed_s"]))

    def validate(self, step: int, consumed: int, scored: int) -> None:
        """Reject a stale or disconnected progress record, even if its final step matches."""
        total = self.cumulative
        if any(not math.isfinite(v) or v < 0 for v in total.values()):
            raise ValueError("Nonfinite SFT telemetry")
        if total.get("clips", 0) > step:
            raise ValueError("SFT clip count exceeds completed steps")
        for key in ("steps", "clips"):
            if sum(total.get(f"{phase}_{key}", 0) for phase in ("warmup", "stable", "cooldown")) != total.get(key, 0):
                raise ValueError("SFT phase counts disagree")
        if self.preference:
            _check_preference_counts(total, step)
        elif sum(total.get(f"{d}_tokens", 0) for d in SFT_DOMAINS) != scored:
            raise ValueError("SFT telemetry and boundary counters disagree")
        if (
            total.get("steps", 0) != step
            or total.get("positions", 0) != consumed
            or total.get("tokens", 0) != scored
            or step != self.start_step + self.segment.get("steps", 0)
        ):
            raise ValueError("SFT telemetry and boundary counters disagree")

    def close_interval(self) -> None:
        """End a reduction interval at a phase change, a milestone or 50 updates."""
        if not self.interval:
            return
        end = int(self.cumulative["steps"])
        steps = int(self.interval["steps"])
        frac = self.interval["clips"] / steps
        if steps >= 50 and self.phase != "warmup" and frac > 0.05:
            self.warnings.append(f"frequent_clipping_{self.phase}_{end}")
        self.intervals.append({
            "first": end - steps + 1, "last": end, "phase": self.phase, "clip_fraction": frac, **self.interval,
        })
        self.interval = {}

    def update(self, step: int, metrics: dict[str, float], phase: str, opt: torch.optim.Optimizer) -> None:
        """Accumulate additive counts and exact cumulative decay survival separately."""
        if phase != self.phase:
            self.close_interval()
            self.phase = phase
        if "update_diagnostic_seconds" in metrics:
            self.measurements.append(step)
        values = {
            "steps": 1.0, "positions": metrics["consumed_tokens"], "tokens": metrics["scored_tokens"],
            "clips": float(metrics["clip_coefficient"] < 1.0),
            "diagnostic_seconds": metrics.get("update_diagnostic_seconds", 0.0) + metrics.get("attribution_seconds", 0.0),
        }
        if self.preference:
            pairs = metrics["pair_count"]
            values.update({
                "pairs": pairs, "wins": metrics["win_rate"] * pairs,
                "chosen_tokens": metrics["chosen_tokens"], "rejected_tokens": metrics["rejected_tokens"],
                "chosen_nll_sum": metrics["chosen_nll"] * pairs,
                "rejected_nll_sum": metrics["rejected_nll"] * pairs,
            })
        else:
            for d in SFT_DOMAINS:
                for key in (f"{d}_tokens", f"{d}_nll_sum"):
                    values[key] = metrics[key]
        for counts in (self.interval, self.segment, self.cumulative):
            for key, value in values.items():
                counts[key] = counts.get(key, 0.0) + value
            for raw in opt.param_groups:
                group = cast("dict[str, object]", raw)
                key = f"survival_{group['name']}"
                counts[key] = counts.get(key, 1.0) * (1.0 - float(str(group["lr"])) * float(str(group["weight_decay"])))
            for key in ("clips", "steps"):
                counts[f"{phase}_{key}"] = counts.get(f"{phase}_{key}", 0.0) + values[key]
        if self.interval["steps"] == 50:
            self.close_interval()

    def persist(self, status: str, *, checkpoint: str = "", inference: str = "") -> None:
        """Publish an atomic receipt at milestones, failure and completion."""
        self.close_interval()
        if checkpoint:
            self.last_boundary = checkpoint
            self.last_inference = inference
        data = {
            "schema": PREF_TELEMETRY_VERSION if self.preference else SFT_TELEMETRY_VERSION,
            "status": status,
            "attempt": self.root.name,
            "segment_id": self.segment_id,
            "failure": self.failure,
            "predecessor": self.predecessor,
            "lineage": self.lineage,
            "scheduled_steps": self.planned,
            "quarter_steps": quarter_steps(self.planned),
            "start_step": self.start_step,
            "segment": self.segment,
            "cumulative": self.cumulative,
            "intervals": self.intervals,
            "sampled_updates": self.measurements,
            "warnings": self.warnings,
            "probe_reports": self.probes,
            "resume_sha256": self.last_boundary,
            "inference_sha256": self.last_inference,
            "applicability": {
                "optimization": "failed" if self.failure else "applicable",
                "assistant_nll": "applicable", "witness": "inapplicable",
                "recursive": "inapplicable", "multi_loss": "deferred" if self.preference else "inapplicable",
                "architecture_change": "inapplicable",
                "geometry": "applicable" if self.probes else "deferred" if self.lineage.get("probe") else "inapplicable",
                "memory": "inapplicable", "locked_eval": "deferred",
            },
        }
        _ = atomic_write_json(self.root / f"segment_{self.start_step:06d}_{self.segment_id}.json", data)
        if checkpoint and status in {"complete", "committed"}:
            step = int(self.cumulative["steps"])
            _ = atomic_write_json(self.root / "milestones" / f"{step:06d}_{self.segment_id}.json", data)
        _ = atomic_write_json(self.root / "telemetry.json", data)


def _document(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_bytes()))


def _reconcile_interval_records(log: dict[str, object], step: int) -> None:
    segment = cast("dict[str, float]", log["segment"])
    counters = cast("dict[str, float]", log["cumulative"])
    intervals = cast("list[dict[str, float]]", log["intervals"])
    cursor = int(str(log["start_step"]))
    for item in intervals:
        if item["first"] != cursor + 1 or item["last"] != cursor + item["steps"]:
            raise ValueError("Noncontiguous SFT telemetry intervals")
        cursor = int(item["last"])
    if cursor != step or counters["steps"] != step:
        raise ValueError("SFT telemetry has a different committed step")
    keys = PREF_COUNTERS if log["schema"] == PREF_TELEMETRY_VERSION else tuple(
        f"{d}_{suffix}" for d in SFT_DOMAINS for suffix in ("nll_sum", "tokens")
    )
    for key in ("steps", "positions", "tokens", "clips", *keys):
        if not math.isclose(sum(i[key] for i in intervals), segment[key], rel_tol=1e-11, abs_tol=1e-10):
            raise ValueError(f"Inconsistent SFT interval counters for {key}")
        if not 0 <= segment[key] <= counters[key] or not math.isfinite(counters[key]):
            raise ValueError(f"Invalid SFT cumulative counters for {key}")


def validate_sft_boundary(resume: Path, *, final: bool = False, preference: bool = False) -> dict[str, object]:
    """Reconcile the committed weight pair, counters, and immutable milestone before reuse."""
    infer = resume.with_name(resume.name.replace("resume_step_", "checkpoint_step_", 1))
    return validate_sft_receipts(resume, sha256_file(resume), sha256_file(infer), final=final, preference=preference)


def validate_sft_receipts(
    resume: Path, resume_sha256: str, infer_sha256: str, *, final: bool, preference: bool = False,
) -> dict[str, object]:
    """Validate receipts against independently streamed local or volume checkpoint bytes."""
    root = resume.parent
    meta = _document(resume.with_suffix(".meta.json"))
    snapshot = cast("dict[str, object]", meta["snapshot"])
    step = int(str(snapshot["step"]))
    infer = root / f"checkpoint_step_{step:06d}.pt"
    segment_id = str(snapshot["sft_segment_id"])
    stage = "pref" if preference else "sft"
    schema = PREF_TELEMETRY_VERSION if preference else SFT_TELEMETRY_VERSION
    if (
        snapshot["stage"] != stage or meta["resume_filename"] != resume.name or resume.name != f"resume_step_{step:06d}.pt"
        or meta["infer_checkpoint"] != infer.name or not re.fullmatch(r"[a-f0-9]{32}", segment_id)
    ):
        raise ValueError("Unexpected SFT checkpoint identity")
    if meta["resume_sha256"] != resume_sha256 or meta["infer_sha256"] != infer_sha256:
        raise ValueError("SFT checkpoint digest mismatch")
    log = _document(root / "milestones" / f"{step:06d}_{segment_id}.json")
    if (
        log["schema"] != schema or log["segment_id"] != segment_id or log["attempt"] != root.name
        or log["status"] not in {"committed", "complete"}
        or any(log[key] != meta[other] for key, other in (("resume_sha256", "resume_sha256"), ("inference_sha256", "infer_sha256")))
    ):
        raise ValueError("SFT checkpoint pair is missing its matching telemetry")
    if final and (log["status"] != "complete" or log["scheduled_steps"] != step):
        raise ValueError("SFT telemetry does not describe a completed schedule")
    actual = cast("dict[str, float]", log["cumulative"])
    if preference:
        _check_preference_counts(actual, step)
    elif sum(actual[f"{d}_tokens"] for d in SFT_DOMAINS) != actual["tokens"]:
        raise ValueError("SFT checkpoint and telemetry counters differ")
    if (
        snapshot["sft_counters"] != actual or snapshot["scored_tokens"] != actual["tokens"]
        or snapshot["consumed_tokens"] != actual["positions"]
        or any(snapshot[key] != step for key in ("executed_steps", "scheduled_steps", "data_cursor", "policy_version"))
    ):
        raise ValueError("SFT checkpoint and telemetry counters differ")
    _reconcile_interval_records(log, step)
    lineage = cast("dict[str, str]", log["lineage"])
    for key in ("tokenizer", "input", "corpus", "parent", "lineage"):
        if snapshot[f"{key}_sha256"] != lineage[key]:
            raise ValueError(f"Changed SFT {key} identity")
    if snapshot["sft_execution"] != lineage["execution"] or snapshot["sft_probe_sha256"] != lineage["probe"]:
        raise ValueError("Changed SFT policy or probe identity")
    # Read-only validation for snapshots written before the Hopper transition.
    if "-graph-" in lineage["execution"]:
        validate_graph_reports(cast("list[dict[str, object]]", log["graph_reports"]))
    if lineage["probe"]:
        _validate_probe_receipts(root / "probes" / segment_id, log, lineage["probe"], step, final=final)
    return log


def validate_graph_reports(reports: Sequence[dict[str, object]]) -> None:
    """Require each rank to have qualified its actual static shape and persistent gradients."""
    if len(reports) != 4:
        raise ValueError("Expected four SFT graph receipts")
    for report in reports:
        saved = cast("dict[str, int]", report["operand_elements"])
        if (
            set(saved) != {"torch.float32"} or saved["torch.float32"] <= 0 or report["microbatch_shape"] != [1, 2048]
            or int(str(report["gradient_buffers"])) <= 0 or report["chunk_size"] != 2048
        ):
            raise ValueError("Invalid SFT graph operands, shape or gradients")
        if (
            report["direct_vs_replay_exact"] is not True or report["consecutive_replays"] != 2
            or report["zero_grad"] != "once_before_accumulation" or report.get("checkpoint_compiled_layers") is not True
        ):
            raise ValueError("Unqualified SFT graph accumulation")


def _validate_probe_receipts(
    root: Path, log: dict[str, object], digest: str, step: int, *, final: bool
) -> None:
    panel = _document(root / "panel.json")
    raw = json.dumps(panel, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(raw.encode()).hexdigest() != digest:
        raise ValueError("SFT probe panel hash mismatch")
    seen: list[int] = []
    for entry in cast("list[dict[str, object]]", log["probe_reports"]):
        index = int(str(entry["step"]))
        path = root / f"probe_{index:06d}.json"
        if entry["path"] != path.name or entry["sha256"] != sha256_file(path):
            raise ValueError("SFT probe report hash mismatch")
        report = _document(path)
        if report["qualified"] is not True or report["step"] != index or report["panel_sha256"] != digest:
            raise ValueError("Missing or invalid SFT probe evidence")
        seen.append(index)
    if not seen or seen[0] != log["start_step"] or (final and seen[-1] != step) or sorted(set(seen)) != seen:
        raise ValueError("SFT probe chronology mismatch")
    for quarter in cast("list[int]", log["quarter_steps"]):
        if seen[0] <= quarter <= step and quarter not in seen:
            raise ValueError("Missing SFT quarter probe")
