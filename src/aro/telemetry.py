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


def classify_param_fine_group(name: str) -> str:
    """Map an ARO or GPT parameter name to a fine-grained clipping-attribution group."""
    rules: tuple[tuple[str, bool], ...] = (
        ("token_emb", name == "token_emb" or name.startswith("token_emb.")),
        ("scalar_init", name.startswith("init_s.")),
        ("time_ruler", name.endswith(".log_gamma_time") or ".time_ruler" in name),
        ("readout_sharpness", name == "log_gamma"),
        ("readout_other", name.startswith(("readout.", "norm_out.", "lm_head."))),
        ("recursive", "recursive" in name or "adaptive_halt" in name),
        ("witness", "witness" in name),
        (
            "scalar_attn_qk",
            ".attn.scalar_branch." in name
            and any(tok in name for tok in (".w_s_q.", ".w_s_k.", ".log_lambda_s")),
        ),
        ("scalar_attn_other", ".attn.scalar_branch." in name),
        ("geom_attn", any(tok in name for tok in (".attn.", ".w_qkv.", ".w_o.", ".norm1."))),
        ("scalar_ffn", ".geom_ffn.scalar_branch." in name or ".scalar_ffn." in name),
        (
            "geom_ffn",
            any(tok in name for tok in (".geom_ffn.", ".ffn.", ".w12.", ".w3.", ".norm2.")),
        ),
    )
    for bucket, matched in rules:
        if matched:
            return bucket
    return "other"


def classify_scalar_ffn_submodule(name: str) -> str | None:
    """Map a `_ScalarFFNBranch` parameter name to its submodule key (`s_norm`, `s_w12`, etc.)."""
    marker = ".geom_ffn.scalar_branch."
    pos = name.find(marker)
    if pos < 0:
        return None
    tail = name[pos + len(marker) :]
    head = tail.split(".", 1)[0]
    if head in {"s_norm", "s_to_gates", "inv_proj", "s_w12", "s_w3", "res_alpha_s"}:
        return head
    return "other"


def classify_residual_gain_family(name: str) -> str | None:
    """Map any residual-gain scalar parameter to its canonical family key."""
    if name.endswith(".attn.res_alpha_vec"):
        return "attn_res_alpha_vec"
    if name.endswith(".attn.scalar_branch.res_alpha_s"):
        return "attn_res_alpha_s"
    if name.endswith(".geom_ffn.res_alpha_vec"):
        return "ffn_res_alpha_vec"
    if name.endswith(".geom_ffn.scalar_branch.res_alpha_s"):
        return "ffn_res_alpha_s"
    return None


def _layer_index_from_name(name: str) -> int | None:
    marker = "layers."
    pos = name.find(marker)
    if pos < 0:
        return None
    rest = name[pos + len(marker) :]
    dot = rest.find(".")
    if dot <= 0:
        return None
    tok = rest[:dot]
    if not tok.isascii() or not tok.isdigit():
        return None
    return int(tok)


def classify_param_layer_branch(name: str) -> str | None:
    """Map a per-layer parameter name to `L{idx}.{fine_group}` (or `None` if non-layer)."""
    l_idx = _layer_index_from_name(name)
    if l_idx is None:
        return None
    return f"L{l_idx}.{classify_param_fine_group(name)}"


def _percentile_sorted(sorted_vals: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted non-empty float sequence."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    idx = (pct / 100.0) * float(n - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _summarize_scalar_dist(vals: Sequence[float]) -> dict[str, float] | None:
    if not vals:
        return None
    ordered = sorted(float(v) for v in vals)
    return {
        "count": float(len(ordered)),
        "mean": float(sum(ordered) / float(len(ordered))),
        "p50": _percentile_sorted(ordered, 50.0),
        "p95": _percentile_sorted(ordered, 95.0),
        "p99": _percentile_sorted(ordered, 99.0),
        "max": float(ordered[-1]),
    }


def _compute_param_grad_norms_device(
    params: Sequence[Tensor],
    zero_scalar: Tensor,
) -> tuple[Tensor, Tensor | None]:
    """Return FP64 squares for attribution and unrounded reduction inputs for clipping."""
    grads: list[Tensor] = [p.grad.detach() if p.grad is not None else zero_scalar for p in params]
    foreach_norm = cast(
        "Callable[[Sequence[Tensor], float], Sequence[Tensor]] | None",
        getattr(torch, "_foreach_norm", None),
    )
    if foreach_norm is not None:
        norms = torch.stack(list(foreach_norm(grads, 2.0)))
        return norms.to(torch.float64).square(), norms
    return torch.stack([g.to(torch.float64).square().sum() for g in grads]), None


@dataclass(frozen=True, slots=True)
class _FlushedGradBatch:
    steps: list[int]
    lrs: list[float]
    phases: list[str]
    capture_lb: list[bool]
    total_sq: list[float]
    norms: list[float]
    clipped_mask: list[bool]
    group_sq: list[list[float]]
    lb_sq: list[list[float]]
    sffn_sq: list[list[float]]
    res_gain_sq: list[list[float]]
    nonfinite: list[bool]
    losses: list[float]


def _summarize_group_attribution(
    group_names: Sequence[str],
    batch: _FlushedGradBatch,
    max_norm_sq: float,
) -> dict[str, object]:
    """Summarize per-group squared-gradient shares, clipped tails, and single-group unclipping."""
    n = len(batch.total_sq)
    n_g = len(group_names)
    share_all = [0.0] * n_g
    share_clip = [0.0] * n_g
    share_unclip = [0.0] * n_g
    g_norms_clip: list[list[float]] = [[] for _ in range(n_g)]
    rem_cnt = [0] * n_g
    n_clip = sum(1 for c in batch.clipped_mask if c)
    n_unclip = n - n_clip

    for row, tot_sq, is_clip in zip(batch.group_sq, batch.total_sq, batch.clipped_mask, strict=True):
        denom = max(tot_sq, 1e-30) if math.isfinite(tot_sq) else 1e-30
        for gi, gsq in enumerate(row):
            share = (gsq / denom) if math.isfinite(gsq) else 0.0
            share_all[gi] += share
            if is_clip:
                share_clip[gi] += share
                g_norms_clip[gi].append(math.sqrt(max(0.0, gsq)) if math.isfinite(gsq) else float("inf"))
                if math.isfinite(tot_sq) and math.isfinite(gsq) and (tot_sq - gsq) < max_norm_sq:
                    rem_cnt[gi] += 1
            else:
                share_unclip[gi] += share

    return {
        "group_sq_share_all": {group_names[i]: share_all[i] / float(n) for i in range(n_g)},
        "group_sq_share_clipped": (
            {group_names[i]: share_clip[i] / float(n_clip) for i in range(n_g)} if n_clip > 0 else None
        ),
        "group_sq_share_unclipped": (
            {group_names[i]: share_unclip[i] / float(n_unclip) for i in range(n_g)}
            if n_unclip > 0
            else None
        ),
        "group_norm_p95_clipped": (
            {group_names[i]: _percentile_sorted(sorted(g_norms_clip[i]), 95.0) for i in range(n_g)}
            if n_clip > 0
            else None
        ),
        "group_norm_max_clipped": (
            {group_names[i]: float(max(g_norms_clip[i])) for i in range(n_g)} if n_clip > 0 else None
        ),
        "single_group_removal_unclips_count": {group_names[i]: rem_cnt[i] for i in range(n_g)},
        "single_group_removal_unclips_frac": (
            {group_names[i]: float(rem_cnt[i]) / float(n_clip) for i in range(n_g)}
            if n_clip > 0
            else None
        ),
    }


def _summarize_layer_branch_attribution(
    lb_names: Sequence[str],
    batch: _FlushedGradBatch,
    max_norm_sq: float,
) -> dict[str, object] | None:
    """Summarize per-layer branch gradient shares for active windows and clipped updates."""
    n_lb = len(lb_names)
    if n_lb == 0:
        return None
    all_sum = [0.0] * n_lb
    clip_sum = [0.0] * n_lb
    rem_cnt = [0] * n_lb
    active_n = 0
    clip_n = 0
    for row, tot_sq, is_clip, cap in zip(
        batch.lb_sq, batch.total_sq, batch.clipped_mask, batch.capture_lb, strict=True
    ):
        denom = max(tot_sq, 1e-30) if math.isfinite(tot_sq) else 1e-30
        if cap:
            active_n += 1
            for li, lsq in enumerate(row):
                all_sum[li] += (lsq / denom) if math.isfinite(lsq) else 0.0
        if is_clip:
            clip_n += 1
            for li, lsq in enumerate(row):
                clip_sum[li] += (lsq / denom) if math.isfinite(lsq) else 0.0
                if math.isfinite(tot_sq) and math.isfinite(lsq) and (tot_sq - lsq) < max_norm_sq:
                    rem_cnt[li] += 1
    if active_n == 0 and clip_n == 0:
        return None
    return {
        "active_steps": active_n,
        "clipped_steps": clip_n,
        "all_sq_share": (
            {lb_names[i]: all_sum[i] / float(active_n) for i in range(n_lb)} if active_n > 0 else None
        ),
        "clipped_sq_share": (
            {lb_names[i]: clip_sum[i] / float(clip_n) for i in range(n_lb)} if clip_n > 0 else None
        ),
        "clipped_removal_unclips_count": (
            {lb_names[i]: rem_cnt[i] for i in range(n_lb) if rem_cnt[i] > 0} if clip_n > 0 else {}
        ),
    }


def _summarize_scalar_ffn_submodules(
    sffn_names: Sequence[str],
    batch: _FlushedGradBatch,
) -> dict[str, object] | None:
    """Summarize per-submodule squared gradient shares inside `_ScalarFFNBranch` (all & L0)."""
    n_sub = len(sffn_names)
    if n_sub == 0:
        return None
    n = len(batch.total_sq)
    all_sum = [0.0] * n_sub
    clip_sum = [0.0] * n_sub
    clip_n = 0
    for row, tot_sq, is_clip in zip(batch.sffn_sq, batch.total_sq, batch.clipped_mask, strict=True):
        denom = max(tot_sq, 1e-30) if math.isfinite(tot_sq) else 1e-30
        for si, ssq in enumerate(row):
            share = (ssq / denom) if math.isfinite(ssq) else 0.0
            all_sum[si] += share
            if is_clip:
                clip_sum[si] += share
        if is_clip:
            clip_n += 1
    return {
        "all_sq_share": {sffn_names[i]: all_sum[i] / float(n) for i in range(n_sub)},
        "clipped_sq_share": (
            {sffn_names[i]: clip_sum[i] / float(clip_n) for i in range(n_sub)}
            if clip_n > 0
            else None
        ),
    }


def _collect_clipped_events(
    group_names: Sequence[str],
    batch: _FlushedGradBatch,
    max_norm: float,
) -> tuple[list[dict[str, object]], list[float]]:
    """Build per-clipped-step event records and clip scaling coefficients."""
    events: list[dict[str, object]] = []
    coefs: list[float] = []
    for i in range(len(batch.steps)):
        if not batch.clipped_mask[i]:
            continue
        nv = batch.norms[i]
        tot_sq = batch.total_sq[i]
        g_row = batch.group_sq[i]
        coef = min(1.0, max_norm / (nv + 1e-6))
        coefs.append(coef)
        denom = max(tot_sq, 1e-30) if math.isfinite(tot_sq) else 1e-30
        top_gi = max(
            range(len(group_names)),
            key=lambda gi: (g_row[gi] / denom) if math.isfinite(g_row[gi]) else -1.0,
        )
        top_share = (g_row[top_gi] / denom) if math.isfinite(g_row[top_gi]) else 0.0
        events.append(
            {
                "step": batch.steps[i],
                "phase": batch.phases[i],
                "global_norm": nv,
                "clip_coef": coef,
                "top_group": group_names[top_gi],
                "top_group_sq_share": top_share,
            }
        )
    return events, coefs


def _count_phase_stats(
    phases: Sequence[str],
    clipped_mask: Sequence[bool],
) -> tuple[dict[str, int], dict[str, int]]:
    phase_steps: dict[str, int] = {}
    phase_clips: dict[str, int] = {}
    for ph, is_c in zip(phases, clipped_mask, strict=True):
        phase_steps[ph] = phase_steps.get(ph, 0) + 1
        if is_c:
            phase_clips[ph] = phase_clips.get(ph, 0) + 1
    return phase_steps, phase_clips


def _summarize_named_sq_rows(
    names: Sequence[str],
    rows: Sequence[Sequence[float]],
    total_sq_vals: Sequence[float],
    clipped_mask: Sequence[bool],
) -> dict[str, object] | None:
    """Summarize per-slot squared-gradient shares across all steps and clipped steps."""
    n = len(total_sq_vals)
    n_sub = len(names)
    if n_sub == 0 or n == 0:
        return None
    all_sum = [0.0] * n_sub
    clip_sum = [0.0] * n_sub
    clip_n = 0
    for row, tot_sq, is_clip in zip(rows, total_sq_vals, clipped_mask, strict=True):
        denom = max(tot_sq, 1e-30) if math.isfinite(tot_sq) else 1e-30
        for si, ssq in enumerate(row):
            share = (ssq / denom) if math.isfinite(ssq) else 0.0
            all_sum[si] += share
            if is_clip:
                clip_sum[si] += share
        if is_clip:
            clip_n += 1
    return {
        "all_sq_share": {names[i]: all_sum[i] / float(n) for i in range(n_sub)},
        "clipped_sq_share": (
            {names[i]: clip_sum[i] / float(clip_n) for i in range(n_sub)}
            if clip_n > 0
            else None
        ),
    }


def _build_res_gain_plan(
    param_names: Sequence[str],
    device: torch.device,
) -> tuple[tuple[str, ...], Tensor]:
    """Build indicator matrix for all four individual residual-gain parameter families."""
    slots: dict[str, list[int]] = {}
    for p_idx, p_name in enumerate(param_names):
        fam = classify_residual_gain_family(p_name)
        if fam is None:
            continue
        prefixes = ("all", "L0") if _layer_index_from_name(p_name) == 0 else ("all",)
        for pref in prefixes:
            slots.setdefault(f"{pref}.{fam}", []).append(p_idx)
    names = tuple(sorted(slots.keys()))
    mat = torch.zeros((max(1, len(names)), len(param_names)), dtype=torch.float64)
    for r_idx, r_name in enumerate(names):
        for col_idx in slots[r_name]:
            mat[(r_idx, col_idx)] = 1.0
    return names, mat.to(device=device)


def _build_sffn_sub_plan(
    param_names: Sequence[str],
    params: Sequence[Tensor],
    device: torch.device,
) -> tuple[tuple[str, ...], tuple[int, ...], Tensor]:
    """Build indicator matrix and `s_w12` split indices for `_ScalarFFNBranch` submodule attribution."""
    sffn_slots: dict[str, list[int]] = {}
    w12_indices: list[int] = []
    n_p = len(params)
    for p_idx, p_name in enumerate(param_names):
        sub = classify_scalar_ffn_submodule(p_name)
        if sub is None:
            continue
        prefixes = ("all", "L0") if _layer_index_from_name(p_name) == 0 else ("all",)
        if sub == "s_w12" and params[p_idx].ndim >= 1 and params[p_idx].shape[0] % 2 == 0:
            w12_slot = len(w12_indices)
            w12_indices.append(p_idx)
            for pref in prefixes:
                sffn_slots.setdefault(f"{pref}.s_w12_gate", []).append(n_p + 2 * w12_slot)
                sffn_slots.setdefault(f"{pref}.s_w12_val", []).append(n_p + 2 * w12_slot + 1)
        else:
            for pref in prefixes:
                sffn_slots.setdefault(f"{pref}.{sub}", []).append(p_idx)
    names = tuple(sorted(sffn_slots.keys()))
    mat = torch.zeros((max(1, len(names)), n_p + 2 * len(w12_indices)), dtype=torch.float64)
    for s_idx, s_name in enumerate(names):
        for col_idx in sffn_slots[s_name]:
            mat[(s_idx, col_idx)] = 1.0
    return names, tuple(w12_indices), mat.to(device=device)


def _compute_sffn_sub_sq_device(
    params: Sequence[Tensor],
    w12_indices: Sequence[int],
    sq_norms: Tensor,
    sffn_matrix: Tensor,
    zero_scalar: Tensor,
) -> Tensor:
    """Project `sq_norms` (plus view-split `s_w12` gate/val halves) onto `_ScalarFFNBranch` submodules."""
    if not w12_indices:
        return torch.mv(sffn_matrix, sq_norms)
    w12_views: list[Tensor] = []
    for p_i in w12_indices:
        g = params[p_i].grad
        if g is None:
            w12_views.extend((zero_scalar, zero_scalar))
        else:
            half = g.shape[0] // 2
            w12_views.extend((g.detach()[:half], g.detach()[half:]))
    foreach_norm = cast(
        "Callable[[Sequence[Tensor], float], Sequence[Tensor]] | None",
        getattr(torch, "_foreach_norm", None),
    )
    if foreach_norm is not None:
        w12_sq = torch.stack(list(foreach_norm(w12_views, 2.0))).to(torch.float64).square()
    else:
        w12_sq = torch.stack([v.to(torch.float64).square().sum() for v in w12_views])
    return torch.mv(sffn_matrix, torch.cat([sq_norms, w12_sq], dim=0))


class DeviceGradAttributionTracker:
    """Zero-sync device-side per-update gradient norm and clipping attribution tracker.

    Accumulates per-update global norm, fine-grained module squared norms, per-layer branch
    squared norms, non-finite flags, loss, and LR entirely on device, transferring once per
    `flush_every` updates so throughput and CUDA Graph replay stay undistorted.
    """

    def __init__(
        self,
        named_params: Sequence[tuple[str, Tensor]],
        *,
        max_norm: float = 1.0,
        flush_every: int = 50,
    ) -> None:
        """Pre-partition `named_params` and allocate fixed-size device ring buffers."""
        if not named_params:
            raise ValueError("named_params must be non-empty")
        if max_norm <= 0.0 or not math.isfinite(max_norm):
            raise ValueError(f"max_norm must be finite and positive, got {max_norm}")
        if flush_every <= 0:
            raise ValueError(f"flush_every must be positive, got {flush_every}")

        self.max_norm: float = float(max_norm)
        self.flush_every: int = int(flush_every)
        self._params: tuple[Tensor, ...] = tuple(p for _, p in named_params)
        self._param_names: tuple[str, ...] = tuple(n for n, _ in named_params)
        device = self._params[0].device
        self._device: torch.device = device
        self._zero_scalar: Tensor = torch.zeros((), device=device, dtype=torch.float32)

        fine_groups = [classify_param_fine_group(n) for n in self._param_names]
        self.group_names: tuple[str, ...] = tuple(sorted(set(fine_groups)))
        group_to_idx = {g: i for i, g in enumerate(self.group_names)}
        g_mat = torch.zeros((len(self.group_names), len(self._params)), dtype=torch.float64)
        for p_idx, g_name in enumerate(fine_groups):
            g_mat[(group_to_idx[g_name], p_idx)] = 1.0
        self._group_matrix: Tensor = g_mat.to(device=device)

        lb_raw = [classify_param_layer_branch(n) for n in self._param_names]
        self.layer_branch_names: tuple[str, ...] = tuple(
            sorted({lb for lb in lb_raw if lb is not None})
        )
        lb_to_idx = {lb: i for i, lb in enumerate(self.layer_branch_names)}
        lb_mat = torch.zeros(
            (max(1, len(self.layer_branch_names)), len(self._params)),
            dtype=torch.float64,
        )
        for p_idx, lb_name in enumerate(lb_raw):
            if lb_name is not None:
                lb_mat[(lb_to_idx[lb_name], p_idx)] = 1.0
        self._lb_matrix: Tensor = lb_mat.to(device=device)
        sffn_names, w12_indices, sffn_mat = _build_sffn_sub_plan(
            self._param_names, self._params, device
        )
        self.scalar_ffn_sub_names: tuple[str, ...] = sffn_names
        self._w12_param_indices: tuple[int, ...] = w12_indices
        self._sffn_matrix: Tensor = sffn_mat
        rg_names, rg_mat = _build_res_gain_plan(self._param_names, device)
        self.residual_gain_names: tuple[str, ...] = rg_names
        self._res_gain_matrix: Tensor = rg_mat

        self._buf_total_sq: Tensor = torch.zeros((self.flush_every,), device=device, dtype=torch.float64)
        self._buf_clip_norm: Tensor = torch.zeros((self.flush_every,), device=device, dtype=torch.float64)
        self._buf_group_sq: Tensor = torch.zeros(
            (self.flush_every, len(self.group_names)), device=device, dtype=torch.float64
        )
        self._buf_lb_sq: Tensor = torch.zeros(
            (self.flush_every, max(1, len(self.layer_branch_names))),
            device=device,
            dtype=torch.float64,
        )
        self._buf_sffn_sq: Tensor = torch.zeros(
            (self.flush_every, max(1, len(self.scalar_ffn_sub_names))),
            device=device,
            dtype=torch.float64,
        )
        self._buf_res_gain_sq: Tensor = torch.zeros(
            (self.flush_every, max(1, len(self.residual_gain_names))),
            device=device,
            dtype=torch.float64,
        )
        self._buf_nonfinite: Tensor = torch.zeros((self.flush_every,), device=device, dtype=torch.bool)
        self._buf_loss: Tensor = torch.zeros((self.flush_every,), device=device, dtype=torch.float64)
        self._buf_steps: list[int] = []
        self._buf_lrs: list[float] = []
        self._buf_phases: list[str] = []
        self._buf_capture_lb: list[bool] = []
        self._count: int = 0

    @property
    def buffered_steps(self) -> int:
        """Number of updates currently buffered on device awaiting flush."""
        return self._count

    @torch.no_grad()
    def record_pre_clip(  # noqa: PLR0913
        self,
        *,
        step: int,
        lr: float,
        phase: str,
        loss_tensor: Tensor,
        capture_layer_branch: bool = False,
        clip: bool = False,
    ) -> int:
        """Record pre-clip attribution, optionally applying L2 clipping from the same norms."""
        if self._count >= self.flush_every:
            raise RuntimeError(
                f"DeviceGradAttributionTracker buffer full ({self._count}/{self.flush_every}); flush before recording"
            )
        idx = self._count
        sq_norms, norms = _compute_param_grad_norms_device(self._params, self._zero_scalar)
        total_sq = sq_norms.sum()
        group_sq = torch.mv(self._group_matrix, sq_norms)
        nonfinite = (~torch.isfinite(sq_norms)).any() | (~torch.isfinite(total_sq)) | (
            ~torch.isfinite(loss_tensor.detach())
        )

        self._buf_total_sq[idx] = total_sq
        self._buf_group_sq[idx] = group_sq
        if self.layer_branch_names:
            self._buf_lb_sq[idx] = torch.mv(self._lb_matrix, sq_norms)
        if self.scalar_ffn_sub_names:
            self._buf_sffn_sq[idx] = _compute_sffn_sub_sq_device(
                self._params,
                self._w12_param_indices,
                sq_norms,
                self._sffn_matrix,
                self._zero_scalar,
            )
        if self.residual_gain_names:
            self._buf_res_gain_sq[idx] = torch.mv(self._res_gain_matrix, sq_norms)
        if not clip:
            self._buf_clip_norm[idx] = total_sq.clamp_min(0.0).sqrt()
        elif norms is not None and all(
            p.grad is not None and p.dtype == torch.float32 and p.device.type in {"cpu", "cuda"}
            for p in self._params
        ):
            # Match clip_grad_norm_ exactly, including its FP32 reduction order.
            norm = cast("Callable[[Tensor, float], Tensor]", torch.linalg.vector_norm)(norms, 2.0)
            torch.nn.utils.clip_grads_with_norm_(self._params, self.max_norm, norm)
            self.attach_clip_total_norm(idx, norm)
        else:
            # PyTorch omits missing gradients and groups mixed dtypes before reduction.
            self.attach_clip_total_norm(idx, torch.nn.utils.clip_grad_norm_(self._params, self.max_norm))
        self._buf_nonfinite[idx] = nonfinite
        self._buf_loss[idx] = loss_tensor.detach().to(torch.float64)
        self._buf_steps.append(int(step))
        self._buf_lrs.append(float(lr))
        self._buf_phases.append(str(phase))
        self._buf_capture_lb.append(bool(capture_layer_branch))
        self._count += 1
        return idx

    @torch.no_grad()
    def attach_clip_total_norm(self, slot_index: int, clip_total_norm_tensor: Tensor) -> None:
        """Store `clip_grad_norm_`'s returned device norm tensor into an already-recorded slot."""
        self._buf_clip_norm[slot_index] = clip_total_norm_tensor.detach().to(torch.float64)

    @staticmethod
    def _drain_2d(buf: Tensor, n: int, cols: int) -> list[list[float]]:
        cpu_t = buf[:n].detach().cpu()
        return [[float(cpu_t[(i, j)].item()) for j in range(cols)] for i in range(n)]

    def _drain_to_cpu(self, n: int) -> _FlushedGradBatch:
        t_tot = self._buf_total_sq[:n].detach().cpu()
        t_clip = self._buf_clip_norm[:n].detach().cpu()
        t_nf = self._buf_nonfinite[:n].detach().cpu()
        t_loss = self._buf_loss[:n].detach().cpu()
        total_sq = [float(t_tot[i].item()) for i in range(n)]
        norms = [
            float(t_clip[i].item())
            if math.isfinite(float(t_clip[i].item()))
            else math.sqrt(max(0.0, total_sq[i]))
            for i in range(n)
        ]
        batch = _FlushedGradBatch(
            steps=list(self._buf_steps),
            lrs=list(self._buf_lrs),
            phases=list(self._buf_phases),
            capture_lb=list(self._buf_capture_lb),
            total_sq=total_sq,
            norms=norms,
            clipped_mask=[bool(math.isfinite(nv) and nv > self.max_norm) for nv in norms],
            group_sq=self._drain_2d(self._buf_group_sq, n, len(self.group_names)),
            lb_sq=self._drain_2d(self._buf_lb_sq, n, len(self.layer_branch_names)),
            sffn_sq=self._drain_2d(self._buf_sffn_sq, n, len(self.scalar_ffn_sub_names)),
            res_gain_sq=self._drain_2d(self._buf_res_gain_sq, n, len(self.residual_gain_names)),
            nonfinite=[bool(t_nf[i].item()) for i in range(n)],
            losses=[float(t_loss[i].item()) for i in range(n)],
        )
        self._count = 0
        self._buf_steps.clear()
        self._buf_lrs.clear()
        self._buf_phases.clear()
        self._buf_capture_lb.clear()
        return batch

    @torch.no_grad()
    def flush(self) -> dict[str, object] | None:
        """Transfer the buffered updates to CPU in one batch and return a structured block summary."""
        n = self._count
        if n == 0:
            return None
        batch = self._drain_to_cpu(n)
        n_clip = sum(1 for c in batch.clipped_mask if c)
        phase_steps, phase_clips = _count_phase_stats(batch.phases, batch.clipped_mask)
        max_norm_sq = self.max_norm * self.max_norm
        events, coefs = _collect_clipped_events(self.group_names, batch, self.max_norm)
        group_summary = _summarize_group_attribution(self.group_names, batch, max_norm_sq)
        lb_summary = _summarize_layer_branch_attribution(self.layer_branch_names, batch, max_norm_sq)
        sffn_summary = _summarize_scalar_ffn_submodules(self.scalar_ffn_sub_names, batch)
        rg_summary = _summarize_named_sq_rows(
            self.residual_gain_names, batch.res_gain_sq, batch.total_sq, batch.clipped_mask
        )
        finite_losses = [v for v in batch.losses if math.isfinite(v)]
        out: dict[str, object] = {
            "steps": n,
            "step_start": batch.steps[0],
            "step_end": batch.steps[-1],
            "lr_first": batch.lrs[0],
            "lr_last": batch.lrs[-1],
            "loss_mean": float(sum(finite_losses) / float(len(finite_losses))) if finite_losses else None,
            "nonfinite_steps": sum(1 for nf in batch.nonfinite if nf),
            "clipped_steps": n_clip,
            "unclipped_steps": n - n_clip,
            "clip_frac": float(n_clip) / float(n),
            "phase_steps": phase_steps,
            "phase_clips": phase_clips,
            "global_norm_all": _summarize_scalar_dist([v for v in batch.norms if math.isfinite(v)]),
            "global_norm_clipped": _summarize_scalar_dist(
                [v for v, c in zip(batch.norms, batch.clipped_mask, strict=True) if c]
            ),
            "global_norm_unclipped": _summarize_scalar_dist(
                [v for v, c in zip(batch.norms, batch.clipped_mask, strict=True) if (not c and math.isfinite(v))]
            ),
            "clip_coef_clipped": _summarize_scalar_dist(coefs),
            **group_summary,
            "clipped_events": events,
        }
        if lb_summary is not None:
            out["layer_branch_attribution"] = lb_summary
        if sffn_summary is not None:
            out["scalar_ffn_sub_attribution"] = sffn_summary
        if rg_summary is not None:
            out["residual_gain_attribution"] = rg_summary
        return out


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


def _radial_tangential_stats(
    step_rel: Tensor,
    u_prev: Tensor,
    p_frob: float,
    ref_rms_r: float,
) -> tuple[float, float, float, float]:
    rad = (step_rel * u_prev).sum(dim=-1)
    sq = step_rel.square().sum(dim=-1)
    tot_sq = float(sq.sum().item())
    rad_sq = float(rad.square().sum().item())
    tan_sq = max(0.0, tot_sq - rad_sq)
    rel_step = math.sqrt(max(0.0, tot_sq)) / p_frob
    r_frac = (rad_sq / tot_sq) if tot_sq > 1e-30 else 0.0
    t_frac = (tan_sq / tot_sq) if tot_sq > 1e-30 else 0.0
    s_rad = float(rad.mean().item()) / ref_rms_r
    return rel_step, r_frac, t_frac, s_rad


def _sorted_float_vals(t: Tensor) -> list[float]:
    flat = t.reshape(-1)
    return sorted(float(flat[i].item()) for i in range(flat.numel()))


@torch.no_grad()
def _summarize_emb_stratum(
    p_rel: Tensor,
    c_rel: Tensor,
    ad_rel: Tensor,
    wd_rel: Tensor,
    mask: Tensor | None,
) -> dict[str, float]:
    """Summarize centered per-point radial/tangential adaptive vs decay updates on a vocab stratum."""
    if mask is not None:
        m = mask.detach().to(device=p_rel.device, dtype=torch.bool)
        p_rel, c_rel, ad_rel, wd_rel = p_rel[m], c_rel[m], ad_rel[m], wd_rel[m]
    p_norm_pt = p_rel.square().sum(dim=-1).clamp_min(1e-30).sqrt()
    c_norm_pt = c_rel.square().sum(dim=-1).clamp_min(1e-30).sqrt()
    u_prev = p_rel / p_norm_pt.unsqueeze(-1)
    p_frob = math.sqrt(max(1e-30, float(p_rel.square().sum().item())))
    ref_rms_r = math.sqrt(max(1e-30, float(p_rel.square().sum(dim=-1).mean().item())))
    ad_stats = _radial_tangential_stats(ad_rel, u_prev, p_frob, ref_rms_r)
    wd_stats = _radial_tangential_stats(wd_rel, u_prev, p_frob, ref_rms_r)
    ang = torch.acos((u_prev * (c_rel / c_norm_pt.unsqueeze(-1))).sum(dim=-1).clamp(-1.0, 1.0))
    rad_sorted = _sorted_float_vals(c_norm_pt)
    ang_sorted = _sorted_float_vals(ang)
    return {
        "adaptive_rel_step_norm": ad_stats[0],
        "wd_rel_step_norm": wd_stats[0],
        "adaptive_radial_frac": ad_stats[1],
        "adaptive_tangential_frac": ad_stats[2],
        "adaptive_signed_radial_frac": ad_stats[3],
        "wd_radial_frac": wd_stats[1],
        "wd_tangential_frac": wd_stats[2],
        "wd_signed_radial_frac": wd_stats[3],
        "angle_mean_rad": float(ang.mean().item()),
        "angle_p50_rad": _percentile_sorted(ang_sorted, 50.0),
        "angle_p90_rad": _percentile_sorted(ang_sorted, 90.0),
        "radius_mean": float(c_norm_pt.mean().item()),
        "radius_std": float(c_norm_pt.std(unbiased=False).item()),
        "radius_p10": _percentile_sorted(rad_sorted, 10.0),
        "radius_p50": _percentile_sorted(rad_sorted, 50.0),
        "radius_p90": _percentile_sorted(rad_sorted, 90.0),
    }


@torch.no_grad()
def decompose_embedding_step(
    prev_emb: Tensor,
    curr_emb: Tensor,
    *,
    lr: float,
    weight_decay: float,
    top256_mask: Tensor | None = None,
) -> dict[str, object]:
    """Decompose one `token_emb` update into centered per-point radial/tangential adaptive vs decay parts."""
    p64 = prev_emb.detach().to(device=torch.device("cpu"), dtype=torch.float64)
    c64 = curr_emb.detach().to(device=torch.device("cpu"), dtype=torch.float64)
    delta = c64 - p64
    wd_step = -(float(lr) * float(weight_decay)) * p64
    ad_step = delta - wd_step

    p_frob = math.sqrt(max(1e-30, float(p64.square().sum().item())))
    ad_frob = math.sqrt(max(0.0, float(ad_step.square().sum().item())))
    wd_frob = math.sqrt(max(0.0, float(wd_step.square().sum().item())))
    tot_frob = math.sqrt(max(0.0, float(delta.square().sum().item())))

    p_rel = p64 - p64.mean(dim=0, keepdim=True)
    c_rel = c64 - c64.mean(dim=0, keepdim=True)
    ad_rel = ad_step - ad_step.mean(dim=0, keepdim=True)
    wd_rel = wd_step - wd_step.mean(dim=0, keepdim=True)

    out: dict[str, object] = {
        "raw_param_norm": p_frob,
        "raw_total_rel_step_norm": tot_frob / p_frob,
        "raw_adaptive_rel_step_norm": ad_frob / p_frob,
        "raw_wd_rel_step_norm": wd_frob / p_frob,
        "all": _summarize_emb_stratum(p_rel, c_rel, ad_rel, wd_rel, None),
    }
    if top256_mask is not None:
        m = top256_mask.detach().to(device=torch.device("cpu"), dtype=torch.bool)
        if bool(m.any().item()):
            out["freq_top256"] = _summarize_emb_stratum(p_rel, c_rel, ad_rel, wd_rel, m)
        if bool((~m).any().item()):
            out["rare_tail"] = _summarize_emb_stratum(p_rel, c_rel, ad_rel, wd_rel, ~m)
    return out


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
