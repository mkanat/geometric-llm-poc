"""Shared versioned telemetry schema, atomic persistence, validation, and optimization diagnostics.

Implements the mandatory observability contract in `src/aro/SCALING.md` §5:
  - Versioned per-run telemetry schema (`aro-telemetry-v1`) with immutable `attempt_id`,
    explicit applicability states (`applicable`, `inapplicable`, `missing`, `failed`, `deferred`),
    frozen probe identities, and strict separation of diagnostic warnings from eligibility gates.
  - Atomic temporary-file replacement (`flush` + `fsync` + `Path.replace`) with optional durable
    storage commit and fail-closed recovery of completed records across worker interruptions.
  - Exact-target vs. split-ratio BPB accounting (refusing exact-BPB labeling without scored
    UTF-8 byte sums) and uncapped `ppl = math.exp(mean_nll)`.
  - Cumulative, segment, and interval counter reconciliation across resumed trunks and forks.
  - Per-module gradient norms, pairwise loss gradient cosine similarity, AdamW weight-decay
    survival, parameter-step decay-vs-adaptive decomposition, and zero-perturbation verification.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from torch import Tensor

TELEMETRY_SCHEMA_VERSION = "aro-telemetry-v1"

type ApplicabilityStatus = Literal["applicable", "inapplicable", "missing", "failed", "deferred"]
type RunStatus = Literal[
    "running",
    "completed",
    "numerical_failure",
    "purity_failure",
    "infrastructure_failure",
]
type RunKind = Literal["train", "adapt", "eval"]
type ModelKind = Literal["aro", "gpt"]
type CounterPhase = Literal["frozen", "stable", "joint", "cooldown", "eval"]
type BpbAccountingKind = Literal["exact_target_bytes", "split_ratio_estimate", "inapplicable"]
type WarningSeverity = Literal["info", "warn"]

VALID_APPLICABILITY: frozenset[str] = frozenset(
    {"applicable", "inapplicable", "missing", "failed", "deferred"}
)
VALID_RUN_STATUS: frozenset[str] = frozenset(
    {"running", "completed", "numerical_failure", "purity_failure", "infrastructure_failure"}
)
VALID_RUN_KIND: frozenset[str] = frozenset({"train", "adapt", "eval"})
VALID_MODEL_KIND: frozenset[str] = frozenset({"aro", "gpt"})
VALID_COUNTER_PHASE: frozenset[str] = frozenset({"frozen", "stable", "joint", "cooldown", "eval"})
VALID_BPB_KIND: frozenset[str] = frozenset(
    {"exact_target_bytes", "split_ratio_estimate", "inapplicable"}
)
SIM_TRANSFORM_KEYS: tuple[str, ...] = (
    "rotation_error",
    "reflection_error",
    "translation_error",
    "scale_error",
    "joint_error",
)


def _safe_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _is_finite_float(val: object) -> bool:
    return _safe_float(val) is not None


def _is_nonneg_int(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def _tensor_int_list(t: Tensor) -> list[int]:
    flat = t.detach().cpu().reshape(-1)
    return [int(flat[i].item()) for i in range(flat.numel())]


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp with second precision."""
    return dt.datetime.now(tz=dt.UTC).isoformat(timespec="seconds")


def hash_token_ids(token_ids: Sequence[int] | Tensor) -> str:
    """Return canonical SHA-256 digest of a 1D/2D integer token tensor or sequence."""
    if isinstance(token_ids, torch.Tensor):
        flat = [int(v) for v in _tensor_int_list(token_ids)]
        shape = tuple(int(s) for s in token_ids.shape)
    else:
        flat = [int(v) for v in token_ids]
        shape = (len(flat),)
    payload = json.dumps({"shape": shape, "ids": flat}, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ProbeIdentity:
    """Frozen provenance identity for one diagnostic or evaluation probe."""

    probe_name: str
    probe_token_ids_sha256: str
    mask_rule: str
    position_selection: str
    tokenizer_sha256: str
    panel_sha256: str
    frequency_bucket_def: str
    model_mode: str
    precision: str
    transform_seed: int | None = None
    attribution_condition: str | None = None


@dataclass(frozen=True, slots=True)
class CounterAccounting:
    """Interval, segment, and cumulative step/clip counters with predecessor lineage."""

    phase: CounterPhase
    interval_steps: int
    interval_clips: int
    segment_steps: int
    segment_clips: int
    cumulative_steps: int
    cumulative_clips: int
    predecessor_run_id: str | None = None
    predecessor_cumulative_steps: int = 0
    predecessor_cumulative_clips: int = 0
    fork_ancestry: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExactBpbAccounting:
    """Scored-target LM accounting explicitly distinguishing exact vs. estimated BPB."""

    scored_targets: int
    scored_utf8_bytes: int | None
    sum_nll: float
    mean_nll: float
    ppl: float
    bpb: float | None
    bpb_kind: BpbAccountingKind
    num_docs: int | None = None


@dataclass(frozen=True, slots=True)
class ObservableSlot:
    """Single telemetry observable tagged with explicit applicability status."""

    status: ApplicabilityStatus
    value: object | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class DiagnosticWarning:
    """Informational early-warning signal (strictly separate from pass/fail gates)."""

    code: str
    severity: WarningSeverity
    message: str
    observed: float
    threshold: float


@dataclass(frozen=True, slots=True)
class WarningCheckInputs:
    """Optional scalar measurements checked against calibrated diagnostic warning bands."""

    interval_steps: int | None = None
    interval_clips: int | None = None
    sim_max_err: float | None = None
    frame_sigma_min: float | None = None
    scale_norm_sigma_min: float | None = None
    radial_update_frac: float | None = None
    signed_radial_delta_frac: float | None = None
    final_layer_rel_displacement: float | None = None
    loss_grad_ratio: float | None = None
    backbone_grad_cosine: float | None = None
    step0_upgrade_delta_nll: float | None = None
    answerable_eff_gate: float | None = None


@dataclass(frozen=True, slots=True)
class RunTelemetryRecord:
    """Top-level versioned telemetry payload persisted atomically per run."""

    schema_version: str
    run_name: str
    attempt_id: str
    is_diagnostic_repro: bool
    model_kind: ModelKind
    run_kind: RunKind
    status: RunStatus
    created_utc: str
    updated_utc: str
    checkpoint_sha256: str | None
    parent_checkpoint_sha256: str | None
    config_sha256: str | None
    probe_identities: dict[str, dict[str, object]]
    counters: dict[str, object] | None
    bpb_accounting: dict[str, dict[str, object]]
    observables: dict[str, dict[str, object]]
    warnings: tuple[dict[str, object], ...]
    instrumentation_overhead_s: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Convert record to a JSON-serializable plain dictionary."""
        raw = asdict(self)
        raw["warnings"] = list(self.warnings)
        return raw


def uncapped_ppl(mean_nll: float) -> float:
    """Return exact uncapped `math.exp(mean_nll)` (`inf` only on true float overflow)."""
    if not math.isfinite(mean_nll):
        return float("inf")
    try:
        return math.exp(mean_nll)
    except OverflowError:
        return float("inf")


def build_bpb_accounting(
    sum_nll: float,
    scored_targets: int,
    *,
    scored_utf8_bytes: int | None = None,
    split_ratio: tuple[int, int] | None = None,
    num_docs: int | None = None,
) -> ExactBpbAccounting:
    """Construct `ExactBpbAccounting`, refusing exact-BPB labels without scored UTF-8 bytes.

    Pass `split_ratio=(split_tokens, split_utf8_bytes)` only when whole-split estimation is needed.
    """
    if scored_targets <= 0:
        raise ValueError(f"scored_targets must be positive, got {scored_targets}")
    if not math.isfinite(sum_nll) or sum_nll < 0.0:
        raise ValueError(f"sum_nll must be finite and non-negative, got {sum_nll}")
    mean_nll = sum_nll / float(scored_targets)
    ppl = uncapped_ppl(mean_nll)

    if scored_utf8_bytes is not None:
        if scored_utf8_bytes <= 0:
            raise ValueError(f"scored_utf8_bytes must be positive, got {scored_utf8_bytes}")
        bpb = sum_nll / (math.log(2.0) * float(scored_utf8_bytes))
        return ExactBpbAccounting(
            scored_targets=scored_targets,
            scored_utf8_bytes=scored_utf8_bytes,
            sum_nll=sum_nll,
            mean_nll=mean_nll,
            ppl=ppl,
            bpb=bpb,
            bpb_kind="exact_target_bytes",
            num_docs=num_docs,
        )

    if split_ratio is not None:
        split_tokens, split_utf8_bytes = split_ratio
        if split_tokens <= 0 or split_utf8_bytes <= 0:
            raise ValueError(
                f"split_tokens and split_utf8_bytes must be positive, got {split_tokens}, {split_utf8_bytes}"
            )
        bpb = (mean_nll * float(split_tokens)) / (math.log(2.0) * float(split_utf8_bytes))
        return ExactBpbAccounting(
            scored_targets=scored_targets,
            scored_utf8_bytes=None,
            sum_nll=sum_nll,
            mean_nll=mean_nll,
            ppl=ppl,
            bpb=bpb,
            bpb_kind="split_ratio_estimate",
            num_docs=num_docs,
        )

    return ExactBpbAccounting(
        scored_targets=scored_targets,
        scored_utf8_bytes=None,
        sum_nll=sum_nll,
        mean_nll=mean_nll,
        ppl=ppl,
        bpb=None,
        bpb_kind="inapplicable",
        num_docs=num_docs,
    )


def exact_target_utf8_bytes(
    target_ids: Sequence[int] | Tensor,
    token_byte_lengths: Sequence[int],
) -> int:
    """Sum exact UTF-8 byte lengths across scored `target_ids`."""
    ids_iter = (
        (int(v) for v in _tensor_int_list(target_ids))
        if isinstance(target_ids, torch.Tensor)
        else (int(v) for v in target_ids)
    )
    total = 0
    v_len = len(token_byte_lengths)
    for tid in ids_iter:
        if tid < 0 or tid >= v_len:
            raise ValueError(f"target token id {tid} out of range [0, {v_len})")
        total += int(token_byte_lengths[tid])
    return total


def make_observable_slot(
    status: ApplicabilityStatus,
    value: object | None = None,
    *,
    reason: str | None = None,
) -> dict[str, object]:
    """Build and validate a serialized `ObservableSlot` dictionary."""
    if status == "applicable" and value is None:
        raise ValueError("applicable observable slot must carry a non-None value")
    if status != "applicable" and value is not None:
        raise ValueError(f"non-applicable ({status}) observable slot must have value=None")
    return asdict(ObservableSlot(status=status, value=value, reason=reason))


def reconcile_counters_dict(counters: Mapping[str, object]) -> tuple[str, ...]:
    """Validate interval, segment, and cumulative counter arithmetic."""
    errs: list[str] = []
    phase = counters.get("phase")
    if not isinstance(phase, str) or phase not in VALID_COUNTER_PHASE:
        errs.append(f"counters.phase invalid: {phase!r}")

    req_ints = (
        "interval_steps",
        "interval_clips",
        "segment_steps",
        "segment_clips",
        "cumulative_steps",
        "cumulative_clips",
        "predecessor_cumulative_steps",
        "predecessor_cumulative_clips",
    )
    vals: dict[str, int] = {}
    for key in req_ints:
        raw = counters.get(key)
        if not _is_nonneg_int(raw):
            errs.append(f"counters.{key} must be non-negative int, got {raw!r}")
        else:
            vals[key] = int(cast("int", raw))
    if len(vals) < len(req_ints):
        return tuple(errs)

    if vals["interval_clips"] > vals["interval_steps"]:
        errs.append("counters.interval_clips exceeds interval_steps")
    if vals["segment_clips"] > vals["segment_steps"]:
        errs.append("counters.segment_clips exceeds segment_steps")
    if vals["interval_steps"] > vals["segment_steps"]:
        errs.append("counters.interval_steps exceeds segment_steps")
    if vals["cumulative_steps"] != vals["predecessor_cumulative_steps"] + vals["segment_steps"]:
        errs.append("counters.cumulative_steps != predecessor_cumulative_steps + segment_steps")
    if vals["cumulative_clips"] != vals["predecessor_cumulative_clips"] + vals["segment_clips"]:
        errs.append("counters.cumulative_clips != predecessor_cumulative_clips + segment_clips")

    pred_id = counters.get("predecessor_run_id")
    if pred_id is not None and (not isinstance(pred_id, str) or not pred_id):
        errs.append(f"counters.predecessor_run_id invalid: {pred_id!r}")
    if pred_id is None and (
        vals["predecessor_cumulative_steps"] > 0 or vals["predecessor_cumulative_clips"] > 0
    ):
        errs.append("non-zero predecessor totals require predecessor_run_id")
    return tuple(errs)


def _validate_bpb_kind_value(panel: str, kind: str, ed: Mapping[str, object], sum_nll: float) -> list[str]:
    scored_bytes = ed.get("scored_utf8_bytes")
    bpb = ed.get("bpb")
    err: str | None = None
    if kind == "exact_target_bytes":
        bytes_f = _safe_float(scored_bytes)
        if not _is_nonneg_int(scored_bytes) or bytes_f is None or bytes_f <= 0.0:
            err = f"bpb_accounting[{panel!r}] exact_target_bytes requires positive scored_utf8_bytes"
        elif not _is_finite_float(bpb):
            err = f"bpb_accounting[{panel!r}] exact_target_bytes requires finite bpb"
        elif abs(float(cast("float", bpb)) - sum_nll / (math.log(2.0) * bytes_f)) > 1e-7:
            err = f"bpb_accounting[{panel!r}].bpb != sum_nll / (ln(2) * scored_utf8_bytes)"
    elif kind == "split_ratio_estimate":
        if not _is_finite_float(bpb) or float(cast("float", bpb)) < 0.0:
            err = f"bpb_accounting[{panel!r}] split_ratio_estimate requires non-negative finite bpb"
    elif bpb is not None:
        err = f"bpb_accounting[{panel!r}] inapplicable must have bpb=None"
    return [err] if err is not None else []


def _validate_bpb_entry(panel: str, entry: object) -> list[str]:
    if not isinstance(entry, dict):
        return [f"bpb_accounting[{panel!r}] must be a dict"]
    ed = cast("dict[str, object]", entry)
    kind = ed.get("bpb_kind")
    if not isinstance(kind, str) or kind not in VALID_BPB_KIND:
        return [f"bpb_accounting[{panel!r}].bpb_kind invalid: {kind!r}"]

    tgts, sum_nll, mean_nll, ppl = (
        ed.get("scored_targets"),
        ed.get("sum_nll"),
        ed.get("mean_nll"),
        ed.get("ppl"),
    )
    tgts_f = _safe_float(tgts)
    if not _is_nonneg_int(tgts) or tgts_f is None or tgts_f <= 0.0:
        return [f"bpb_accounting[{panel!r}].scored_targets must be positive int"]
    if not _is_finite_float(sum_nll) or float(cast("float", sum_nll)) < 0.0:
        return [f"bpb_accounting[{panel!r}].sum_nll invalid"]
    if not _is_finite_float(mean_nll):
        return [f"bpb_accounting[{panel!r}].mean_nll invalid"]

    errs: list[str] = []
    sum_f = float(cast("float", sum_nll))
    exp_mean = sum_f / tgts_f
    if abs(float(cast("float", mean_nll)) - exp_mean) > 1e-7:
        errs.append(f"bpb_accounting[{panel!r}].mean_nll != sum_nll / scored_targets")
    exp_ppl = uncapped_ppl(exp_mean)
    if not _is_finite_float(ppl) or abs(float(cast("float", ppl)) - exp_ppl) > max(1e-6, 1e-6 * exp_ppl):
        errs.append(f"bpb_accounting[{panel!r}].ppl != exp(mean_nll)")
    errs.extend(_validate_bpb_kind_value(panel, kind, ed, sum_f))
    return errs


def _validate_sim_observable(val: object) -> list[str]:
    if not isinstance(val, dict):
        return ["observables['sim_invariance'].value must be a dict"]
    sd = cast("dict[str, object]", val)
    errs: list[str] = []
    t_vals: list[float] = []
    for k in (*SIM_TRANSFORM_KEYS, "ortho_matrix_error", "max_error"):
        v = sd.get(k)
        if not _is_finite_float(v) or float(cast("float", v)) < 0.0:
            errs.append(f"sim_invariance.{k} invalid: {v!r}")
        elif k in SIM_TRANSFORM_KEYS:
            t_vals.append(float(cast("float", v)))
    if (
        len(t_vals) == len(SIM_TRANSFORM_KEYS)
        and _is_finite_float(sd.get("max_error"))
        and abs(float(cast("float", sd["max_error"])) - max(t_vals)) > 1e-12
    ):
        errs.append("sim_invariance.max_error != max(5 transforms)")
    return errs


_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")


def _is_sha256_hex(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in _HEX_CHARS for ch in val)


def _find_nonfinite_paths(obj: object, prefix: str = "") -> list[str]:
    if isinstance(obj, float) and not math.isfinite(obj):
        return [f"non-finite float at {prefix or '<root>'}: {obj!r}"]
    if isinstance(obj, dict):
        out: list[str] = []
        for k, v in cast("dict[object, object]", obj).items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_find_nonfinite_paths(v, sub))
        return out
    if isinstance(obj, (list, tuple)):
        out_seq: list[str] = []
        for idx, item in enumerate(cast("Sequence[object]", obj)):
            out_seq.extend(_find_nonfinite_paths(item, f"{prefix}[{idx}]"))
        return out_seq
    return []


def _validate_header_fields(record: Mapping[str, object]) -> list[str]:
    errs: list[str] = []
    if record.get("schema_version") != TELEMETRY_SCHEMA_VERSION:
        errs.append(f"schema_version mismatch: {record.get('schema_version')!r}")
    for key in ("run_name", "attempt_id", "created_utc", "updated_utc"):
        val = record.get(key)
        if not isinstance(val, str) or not val.strip():
            errs.append(f"{key} must be a non-empty string")
    status = record.get("status")
    if not isinstance(status, str) or status not in VALID_RUN_STATUS:
        errs.append(f"status invalid: {status!r}")
    cfg = record.get("config_sha256")
    if (status == "completed" or cfg is not None) and not _is_sha256_hex(cfg):
        errs.append(f"config_sha256 must be 64-hex SHA-256: {cfg!r}")
    if not isinstance(record.get("is_diagnostic_repro"), bool):
        errs.append("is_diagnostic_repro must be bool")
    model_kind = record.get("model_kind")
    if not isinstance(model_kind, str) or model_kind not in VALID_MODEL_KIND:
        errs.append(f"model_kind invalid: {model_kind!r}")
    run_kind = record.get("run_kind")
    if not isinstance(run_kind, str) or run_kind not in VALID_RUN_KIND:
        errs.append(f"run_kind invalid: {run_kind!r}")
    ck = record.get("checkpoint_sha256")
    if (status == "completed" or ck is not None) and not _is_sha256_hex(ck):
        errs.append(f"checkpoint_sha256 must be 64-hex SHA-256: {ck!r}")
    pck = record.get("parent_checkpoint_sha256")
    if pck is not None and not _is_sha256_hex(pck):
        errs.append(f"parent_checkpoint_sha256 must be 64-hex SHA-256: {pck!r}")
    oh = record.get("instrumentation_overhead_s")
    if not _is_finite_float(oh) or float(cast("float", oh)) < 0.0:
        errs.append(f"instrumentation_overhead_s invalid: {oh!r}")
    return errs


def _validate_probe_identities(obj: object, *, require_nonempty: bool) -> list[str]:
    if not isinstance(obj, dict):
        return ["probe_identities must be a dict"]
    pd = cast("dict[str, object]", obj)
    if require_nonempty and not pd:
        return ["completed telemetry record requires non-empty probe_identities"]
    return [f"probe_identities[{k!r}] must be a dict" for k, v in pd.items() if not isinstance(v, dict)]


def _validate_observables_map(obs_obj: object) -> list[str]:
    if not isinstance(obs_obj, dict):
        return ["observables must be a dict"]
    errs: list[str] = []
    for name, slot in cast("dict[str, object]", obs_obj).items():
        if not isinstance(slot, dict):
            errs.append(f"observables[{name!r}] must be a dict")
            continue
        sd = cast("dict[str, object]", slot)
        st = sd.get("status")
        if not isinstance(st, str) or st not in VALID_APPLICABILITY:
            errs.append(f"observables[{name!r}].status invalid: {st!r}")
            continue
        val = sd.get("value")
        if st == "applicable" and val is None:
            errs.append(f"observables[{name!r}] status='applicable' requires non-None value")
        if st != "applicable" and val is not None:
            errs.append(f"observables[{name!r}] status={st!r} must have value=None")
        if name == "sim_invariance" and st == "applicable":
            errs.extend(_validate_sim_observable(val))
    return errs


def validate_telemetry_record(record: Mapping[str, object]) -> tuple[str, ...]:
    """Fail-closed validation of a versioned `aro-telemetry-v1` record."""
    errs = _validate_header_fields(record)

    counters = record.get("counters")
    if record.get("run_kind") == "eval":
        if counters is not None:
            errs.append("eval run must set counters=None")
    elif not isinstance(counters, dict):
        errs.append("train/adapt run must include counters dict")
    else:
        errs.extend(reconcile_counters_dict(cast("Mapping[str, object]", counters)))

    bpb_map = record.get("bpb_accounting")
    if not isinstance(bpb_map, dict):
        errs.append("bpb_accounting must be a dict")
    else:
        for panel, entry in cast("dict[str, object]", bpb_map).items():
            errs.extend(_validate_bpb_entry(panel, entry))

    errs.extend(_validate_observables_map(record.get("observables")))
    errs.extend(
        _validate_probe_identities(
            record.get("probe_identities"),
            require_nonempty=record.get("status") == "completed",
        )
    )
    if not isinstance(record.get("warnings"), list):
        errs.append("warnings must be a list")
    errs.extend(_find_nonfinite_paths(record))
    return tuple(errs)


def write_telemetry_atomic(
    path: Path,
    record: Mapping[str, object],
    *,
    commit_fn: Callable[[], None] | None = None,
    overwrite: bool = False,
) -> str:
    """Validate and atomically persist `record` to `path` (`fsync` + exclusive link or replace)."""
    errs = validate_telemetry_record(record)
    if errs:
        raise ValueError("Invalid telemetry record: " + "; ".join(errs))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()

    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = path.parent / Path(tmp_str).name
    try:
        with os.fdopen(fd, "wb") as handle:
            _ = handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            _ = tmp_path.replace(path)
        else:
            # Kernel-atomic exclusive publication (safe against concurrent racing writers).
            os.link(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    if commit_fn is not None:
        commit_fn()
    return digest


def load_telemetry_record(path: Path) -> dict[str, object]:
    """Load and validate a single `aro-telemetry-v1` JSON file."""
    raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(raw, dict):
        raise TypeError(f"Telemetry file {path} does not contain a JSON object")
    rec = cast("dict[str, object]", raw)
    errs = validate_telemetry_record(rec)
    if errs:
        raise ValueError(f"Invalid telemetry file {path}: " + "; ".join(errs))
    return rec


def recover_telemetry_records(
    directory: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[tuple[Path, str]]]:
    """Recover `(completed, failed_structured, corrupt_or_invalid)` telemetry files independently."""
    completed: list[dict[str, object]] = []
    failed: list[dict[str, object]] = []
    errors: list[tuple[Path, str]] = []
    if not directory.exists():
        return completed, failed, errors
    for path in sorted(directory.glob("*.json")):
        try:
            rec = load_telemetry_record(path)
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            errors.append((path, str(exc)))
            continue
        if rec["status"] == "completed":
            completed.append(rec)
        else:
            failed.append(rec)
    return completed, failed, errors


def recover_completed_telemetry_records(
    directory: Path,
) -> tuple[list[dict[str, object]], list[tuple[Path, str]]]:
    """Independently recover `status=='completed'` telemetry files, isolating failures & corrupt files."""
    completed, failed, errors = recover_telemetry_records(directory)
    for rec in failed:
        errors.append((directory / f"{rec['run_name']}.json", f"non-completed status: {rec['status']!r}"))
    return completed, errors


def _check_predecessor_continuity(
    rec_d: dict[str, object],
    by_run: dict[str, dict[str, object]],
    external_predecessors: frozenset[str],
    errs: list[str],
) -> None:
    c_obj = rec_d.get("counters")
    if not isinstance(c_obj, dict):
        return
    c_dict = cast("dict[str, object]", c_obj)
    pred = c_dict.get("predecessor_run_id")
    if not isinstance(pred, str):
        return
    if pred not in by_run:
        if pred not in external_predecessors:
            errs.append(f"{rec_d['run_name']}: missing predecessor_run_id {pred!r}")
        return
    pred_c_obj = by_run[pred].get("counters")
    if not isinstance(pred_c_obj, dict):
        errs.append(f"{rec_d['run_name']}: predecessor {pred} has no counters")
        return
    pred_c = cast("dict[str, object]", pred_c_obj)
    if c_dict["predecessor_cumulative_steps"] != pred_c["cumulative_steps"]:
        errs.append(f"{rec_d['run_name']}: predecessor_cumulative_steps mismatch against {pred}")
    if c_dict["predecessor_cumulative_clips"] != pred_c["cumulative_clips"]:
        errs.append(f"{rec_d['run_name']}: predecessor_cumulative_clips mismatch against {pred}")


_EMPTY_STR_SET: frozenset[str] = frozenset()


def reconcile_telemetry_lineage(
    records: Sequence[Mapping[str, object]],
    *,
    external_predecessors: frozenset[str] = _EMPTY_STR_SET,
) -> tuple[list[dict[str, object]], list[dict[str, object]], tuple[str, ...]]:
    """Separate primary vs. diagnostic-repro records and verify unique attempts, runs & continuity."""
    errs: list[str] = []
    seen_attempts: set[str] = set()
    primary: list[dict[str, object]] = []
    diagnostic: list[dict[str, object]] = []
    by_run: dict[str, dict[str, object]] = {}

    for rec in records:
        r_errs = validate_telemetry_record(rec)
        if r_errs:
            errs.extend(r_errs)
            continue
        rec_d = dict(rec)
        aid = str(rec_d["attempt_id"])
        if aid in seen_attempts:
            errs.append(f"duplicate attempt_id: {aid!r}")
            continue
        seen_attempts.add(aid)
        if bool(rec_d["is_diagnostic_repro"]):
            diagnostic.append(rec_d)
        else:
            rname = str(rec_d["run_name"])
            if rname in by_run:
                errs.append(f"duplicate primary run_name: {rname!r}")
                continue
            primary.append(rec_d)
            by_run[rname] = rec_d

    for rec_d in primary:
        _check_predecessor_continuity(rec_d, by_run, external_predecessors, errs)
    return primary, diagnostic, tuple(errs)


def _check_upper_warning(
    val: float | None,
    threshold: float,
    spec: tuple[str, WarningSeverity, str],
    out: list[DiagnosticWarning],
) -> None:
    if val is not None and val > threshold:
        code, sev, label = spec
        out.append(DiagnosticWarning(code, sev, f"{label} ({val:.4g} > {threshold:.4g})", val, threshold))


def _check_lower_warning(
    val: float | None,
    threshold: float,
    spec: tuple[str, WarningSeverity, str],
    out: list[DiagnosticWarning],
) -> None:
    if val is not None and val < threshold:
        code, sev, label = spec
        out.append(DiagnosticWarning(code, sev, f"{label} ({val:.4g} < {threshold:.4g})", val, threshold))


def evaluate_diagnostic_warnings(inputs: WarningCheckInputs) -> tuple[DiagnosticWarning, ...]:
    """Evaluate calibrated informational warning bands (separate from pass/fail gates)."""
    out: list[DiagnosticWarning] = []
    if (
        inputs.interval_steps is not None
        and inputs.interval_clips is not None
        and inputs.interval_steps >= 50
    ):
        clip_frac = float(inputs.interval_clips) / float(inputs.interval_steps)
        _check_upper_warning(clip_frac, 0.05, ("sustained_clip_frac", "warn", "Sustained clipping"), out)
    _check_upper_warning(inputs.sim_max_err, 5e-5, ("sim_warning_band", "warn", "FP32 Sim(N) warning band"), out)
    _check_lower_warning(inputs.frame_sigma_min, 0.02, ("frame_sigma_min_low", "warn", "Frame sigma_min low"), out)
    _check_lower_warning(
        inputs.scale_norm_sigma_min,
        0.005,
        ("frame_scale_norm_sigma_min_low", "warn", "Scale-normalized frame sigma_min low"),
        out,
    )
    _check_upper_warning(
        inputs.radial_update_frac, 0.70, ("cumulative_radial_drift_high", "info", "Cumulative radial alignment"), out
    )
    _check_lower_warning(
        inputs.signed_radial_delta_frac, -0.15, ("signed_radial_contraction", "warn", "Signed radial contraction"), out
    )
    _check_upper_warning(
        inputs.final_layer_rel_displacement,
        0.80,
        ("final_layer_rel_displacement_high", "info", "Final-layer relative displacement"),
        out,
    )
    _check_upper_warning(
        inputs.loss_grad_ratio, 5.0, ("multi_loss_grad_imbalance", "warn", "Per-loss gradient norm ratio"), out
    )
    _check_lower_warning(
        inputs.backbone_grad_cosine, -0.20, ("backbone_grad_conflict", "warn", "Backbone loss gradient conflict"), out
    )
    _check_upper_warning(
        inputs.step0_upgrade_delta_nll, 0.02, ("step0_upgrade_shock", "warn", "Step-0 upgrade LM shift"), out
    )
    _check_lower_warning(
        inputs.answerable_eff_gate, 0.02, ("answerable_gate_collapsed", "warn", "Answerable suite eff_gate low"), out
    )
    return tuple(out)


def classify_param_module(name: str) -> str:
    """Map an ARO or GPT parameter name to a canonical observability module bucket."""
    rules: tuple[tuple[str, bool], ...] = (
        ("embedding", name == "token_emb" or name.startswith(("token_emb.", "init_s."))),
        ("recursive", "recursive" in name or "adaptive_halt" in name),
        ("witness", "witness" in name),
        ("readout", "readout" in name or name == "log_gamma" or name.startswith("norm_out.")),
        ("backbone_attn", any(tok in name for tok in (".attn.", ".w_qkv.", ".w_o.", ".norm1."))),
        (
            "backbone_ffn",
            any(tok in name for tok in (".geom_ffn.", ".ffn.", ".scalar_ffn.", ".w12.", ".w3.", ".norm2.")),
        ),
    )
    for bucket, matched in rules:
        if matched:
            return bucket
    return "other"


@torch.no_grad()
def compute_module_grad_norms(
    named_params: Iterable[tuple[str, Tensor]],
) -> dict[str, float]:
    """Compute L2 gradient norm per canonical module bucket across `named_params`."""
    sq_sums: dict[str, float] = {}
    for name, param in named_params:
        if param.grad is None:
            continue
        bucket = classify_param_module(name)
        g = param.grad.detach().to(torch.float64)
        sq_sums[bucket] = sq_sums.get(bucket, 0.0) + float((g * g).sum().item())
    return {bucket: math.sqrt(val) for bucket, val in sorted(sq_sums.items())}


def compute_grad_cosine_from_norms(
    norm_a: float,
    norm_b: float,
    norm_sum: float,
) -> float:
    """Reconstruct exact cosine similarity `cos(g_a, g_b)` from `||g_a||`, `||g_b||`, `||g_a+g_b||`."""
    denom = 2.0 * norm_a * norm_b
    if denom <= 1e-30:
        return 0.0
    cos_v = (norm_sum * norm_sum - norm_a * norm_a - norm_b * norm_b) / denom
    return max(-1.0, min(1.0, cos_v))


@torch.no_grad()
def compute_grad_inner_and_cosine(
    grads_a: Sequence[Tensor],
    grads_b: Sequence[Tensor],
) -> tuple[float, float]:
    """Return exact `(inner_product, cosine_similarity)` for two aligned gradient lists."""
    if len(grads_a) != len(grads_b):
        raise ValueError(f"Gradient list length mismatch: {len(grads_a)} vs {len(grads_b)}")
    dot = 0.0
    na_sq = 0.0
    nb_sq = 0.0
    for ga, gb in zip(grads_a, grads_b, strict=True):
        a64 = ga.detach().to(torch.float64)
        b64 = gb.detach().to(torch.float64)
        dot += float((a64 * b64).sum().item())
        na_sq += float((a64 * a64).sum().item())
        nb_sq += float((b64 * b64).sum().item())
    denom = math.sqrt(na_sq) * math.sqrt(nb_sq)
    if denom <= 1e-30:
        return dot, 0.0
    return dot, max(-1.0, min(1.0, dot / denom))


def compute_adamw_wd_survival(lrs: Sequence[float], weight_decay: float) -> float:
    """Compute exact unpushed AdamW multiplicative weight-decay survival `prod_t (1 - lr_t * wd)`."""
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
    surv = 1.0
    for lr in lrs:
        surv *= 1.0 - float(lr) * float(weight_decay)
    return surv


@dataclass(frozen=True, slots=True)
class ParamStepDecomposition:
    """Decomposition of one optimizer step into total, weight-decay, and adaptive components."""

    param_norm: float
    total_step_norm: float
    rel_step_norm: float
    wd_component_norm: float
    adaptive_component_norm: float


@torch.no_grad()
def decompose_param_step(
    prev_params: Sequence[Tensor],
    curr_params: Sequence[Tensor],
    *,
    lr: float,
    weight_decay: float,
) -> ParamStepDecomposition:
    """Separate `curr - prev` into decoupled weight decay `(-lr * wd * prev)` and adaptive update."""
    if len(prev_params) != len(curr_params):
        raise ValueError(f"Param list length mismatch: {len(prev_params)} vs {len(curr_params)}")
    p_sq = tot_sq = wd_sq = ad_sq = 0.0
    scale_wd = float(lr) * float(weight_decay)
    for prev_t, curr_t in zip(prev_params, curr_params, strict=True):
        p64 = prev_t.detach().to(torch.float64)
        delta = curr_t.detach().to(torch.float64) - p64
        wd_part = -scale_wd * p64
        ad_part = delta - wd_part
        p_sq += float((p64 * p64).sum().item())
        tot_sq += float((delta * delta).sum().item())
        wd_sq += float((wd_part * wd_part).sum().item())
        ad_sq += float((ad_part * ad_part).sum().item())
    p_norm = math.sqrt(p_sq)
    tot_norm = math.sqrt(tot_sq)
    return ParamStepDecomposition(
        param_norm=p_norm,
        total_step_norm=tot_norm,
        rel_step_norm=tot_norm / max(p_norm, 1e-30),
        wd_component_norm=math.sqrt(wd_sq),
        adaptive_component_norm=math.sqrt(ad_sq),
    )


def run_with_preserved_rng_and_mode[T](
    model: torch.nn.Module,
    fn: Callable[[], T],
) -> T:
    """Execute diagnostic `fn()` while strictly preserving CPU/CUDA RNG state and `model.training`."""
    was_train = model.training
    cpu_state = torch.get_rng_state()
    has_cuda = torch.cuda.is_available()
    cuda_states = torch.cuda.get_rng_state_all() if has_cuda else []
    try:
        _ = model.eval()
        return fn()
    finally:
        torch.set_rng_state(cpu_state)
        if has_cuda:
            torch.cuda.set_rng_state_all(cuda_states)
        _ = model.train(was_train)
