"""Reconcile V10 requests, optimizer logs and durable checkpoint receipts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from aro import _triton_ops
from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import sha256_file
from aro.train.posttrain_admission import runtime_identity
from aro.train.posttrain_calibration import TRIAL_STEPS, rank_summary
from aro.train.posttrain_observability import SFT_DOMAINS, validate_sft_receipts
from aro.train.posttrain_runner import make_posttrain_wsd
from aro.train.train_lm import wsd_lr
from tmp.sft10.train.contract import (
    BATCH_POSITIONS,
    BUCKET,
    CAMPAIGN,
    COMPLETION_SCHEMA,
    DEADLINE,
    LOCAL_ROWS,
    PEAK_LR,
    PILOT_REF,
    PILOT_SHA,
    PROBE_SHA,
    SCHEMA,
    SOURCE,
    WORLD_SIZE,
    Record,
    attempt_id,
    attempt_relpath,
    count,
    digest,
    fail,
    integer,
    number,
    read_json,
)

CHECKPOINT_HEADROOM = 90
DISPATCH_MARGIN = 30
MAX_REMOTE_SECONDS = 1800
HOPPER_NUMERICS = {
    "master_dtype": "torch.float32",
    "float32_matmul_precision": "highest",
    "matmul_tf32": False,
    "cudnn_tf32": False,
    "autocast_cuda": False,
    "deterministic_algorithms": True,
    "fast_hopper": True,
    "fp8": False,
    "flash_alg_attn": True,
    "geom_block_fusion": True,
    "compiled_backbone": True,
    "torchinductor_numerics": "default",
    "triton_default_fp_fusion": "1",
    "cublas_workspace_config": ":4096:8",
    "readout_gap_version": 2,
}


def verify_request(
    request: Record,
    plan: Record,
    plan_file_sha: str,
    *,
    current_time: float | None = None,
) -> None:
    attempt = attempt_id(request["attempt"])
    start = integer(request["start_step"], "start step")
    end = integer(request["end_step"], "end step")
    timeout = integer(request["timeout_seconds"], "timeout", minimum=1)
    integer(request["authorized_microusd"], "authorized microdollars", minimum=1)
    digest(request["authorization_sha256"])
    hard_stop = number(request["hard_stop_unix"], "hard stop", minimum=1.0)
    mode = request["mode"]
    if (
        request["schema"] != SCHEMA
        or request["lineage_sha256"] != plan["lineage_sha256"]
        or request["plan_file_sha256"] != digest(plan_file_sha)
        or request["attempt_relpath"] != attempt_relpath(attempt)
        or hard_stop > DEADLINE
        or timeout > MAX_REMOTE_SECONDS
        or mode not in {"publish", "calibrate", "train"}
    ):
        fail("Request does not match the frozen V10 plan")
    if current_time is not None and current_time + CHECKPOINT_HEADROOM >= hard_stop:
        fail("V10 request is past its latest safe start")
    resume, qualification = request["resume"], request["qualification"]
    if mode == "publish":
        if (
            start
            or end
            or resume is not None
            or qualification is not None
            or request["publication_sha256"] is not None
        ):
            fail("Publication request contains optimizer state")
        return
    digest(request["publication_sha256"])
    source = plan.get("continuation")
    origin = source["step"] if source else 0
    if start < origin or (start == origin and resume != source):
        fail("V10 must continue from the authorized optimizer state")
    if "pilot" in plan and (
        mode != "train"
        or qualification != PILOT_REF
        or (start == origin and end < start + 5)
    ):
        fail("The V10 transition requires the corrected pilot and distributed check")
    if mode == "calibrate":
        if (
            start != origin
            or end != origin + TRIAL_STEPS
            or resume != source
            or qualification is not None
        ):
            fail(
                "Calibration must run exactly four disposable updates from the authorized state"
            )
        return
    if not 0 <= start < end <= plan["exposure"]["total_steps"] or (start == 0) != (
        resume is None
    ):
        fail("Invalid production segment range or recovery request")
    if not isinstance(qualification, dict):
        fail("Production requires a qualified calibration")
    attempt_id(qualification["attempt"])
    digest(qualification["sha256"])
    if resume is not None:
        if not isinstance(resume, dict) or resume["attempt"] in {
            attempt,
            qualification["attempt"],
        }:
            fail("Invalid optimizer predecessor")
        attempt_id(resume["attempt"])
        digest(resume["sha256"])
        if resume["step"] != start:
            fail("Optimizer recovery step disagrees with dispatch")


def step_rows(path: Path, *, tolerate_torn_tail: bool = False) -> list[Record]:
    with path.open("rb") as stream:
        records = []
        for line in stream:
            if not line.endswith(b"\n") and tolerate_torn_tail:
                break
            record = json.loads(line)
            if not isinstance(record, dict):
                fail("SFT step telemetry line is not an object")
            records.append(record)
        return records


def step_sha256(row: Record) -> str:
    """Compare replayed optimization while omitting segment and instrument timings."""
    return stable_json_sha256(
        {
            **{
                key: value
                for key, value in row.items()
                if key not in {"segment_id", "metrics"}
            },
            "metrics": {
                key: value
                for key, value in row["metrics"].items()
                if not key.endswith("_seconds")
            },
        }
    )


def replay_rows(rows: list[Record], start: int, end: int) -> list[Record]:
    return [
        {"step": row["step"], "sha256": step_sha256(row)}
        for row in rows
        if start < row["step"] <= end
    ]


def assert_replay(rows: list[Record], expected: list[Record]) -> None:
    if expected:
        steps = [integer(e["step"], "replay step", minimum=1) for e in expected]
        if steps != list(range(steps[0], steps[-1] + 1)):
            fail("The frozen replay trace has gaps or duplicates")
        if replay_rows(rows, steps[0] - 1, steps[-1]) != expected:
            fail(
                f"Bitwise V10 step telemetry replay diverged on updates {steps[0]}–{steps[-1]}"
            )


def replay_reference(
    qualified: list[Record], discarded: list[Record], start: int
) -> list[Record]:
    """Keep qualification checks if a planned segment ends within the first four updates."""
    expected: dict[int, Record] = {}
    for row in (*qualified, *discarded):
        step = integer(row["step"], "verified replay step", minimum=1)
        digest(row["sha256"])
        if step <= start:
            continue
        if step in expected and expected[step] != row:
            fail(f"Discarded optimizer step {step} already differs from qualification")
        expected[step] = row
    return [expected[step] for step in sorted(expected)]


def _expected_domain(plan: Record, first: int, last: int) -> dict[str, int]:
    values = plan["exposure"]["update_domain_tokens"][first:last]
    return {
        domain: sum(row[i] for row in values) for i, domain in enumerate(SFT_DOMAINS)
    }


def _audit_intervals(rows: list[Record], log: Record) -> None:
    by_step = {row["step"]: row for row in rows}
    for interval in log["intervals"]:
        first = count(interval["first"], "interval first update")
        last = count(interval["last"], "interval last update")
        records = [by_step[step] for step in range(first, last + 1)]
        if (
            len(records) != interval["steps"]
            or sum(r["global_count"] for r in records) != interval["tokens"]
            or sum(r["metrics"]["consumed_tokens"] for r in records)
            != interval["positions"]
            or sum(r["metrics"]["clip_coefficient"] < 1.0 for r in records)
            != interval["clips"]
        ):
            fail("SFT interval counters do not match their individual updates")
        for domain in SFT_DOMAINS:
            for suffix in ("tokens", "nll_sum"):
                key = f"{domain}_{suffix}"
                actual = sum(r["metrics"][key] for r in records)
                if not math.isclose(
                    interval[key], actual, rel_tol=1e-11, abs_tol=1e-10
                ):
                    fail(f"SFT interval {key} disagrees with the step journal")
    expected_samples = [
        row["step"] for row in rows if "update_diagnostic_seconds" in row["metrics"]
    ]
    if log["sampled_updates"] != expected_samples:
        fail("SFT sampled update receipts are incomplete")


def audit_steps(
    rows: list[Record], plan: Record, log: Record, start: int, end: int
) -> None:
    """Reconcile each committed denominator, cursor, schedule and loss reduction."""
    prefixes = plan["exposure"]["update_domain_tokens"]
    schedule = make_posttrain_wsd(PEAK_LR, len(prefixes))
    committed = rows[: end - start]
    cumulative = sum(_expected_domain(plan, 0, start).values())
    if [row["step"] for row in committed] != list(range(start + 1, end + 1)):
        fail(
            "SFT updates are missing, duplicated or out of order at the committed boundary"
        )
    for step, row in enumerate(committed, start=start + 1):
        expected = prefixes[step - 1]
        metrics = row["metrics"]
        n = sum(expected)
        cumulative += n
        if (
            row["stage"] != "sft"
            or row["segment_id"] != log["segment_id"]
            or row["stepped"] is not True
            or row["skipped_reason"] is not None
            or row["lr"] != wsd_lr(step - 1, schedule)
            or row["global_count"] != n
            or metrics["scored_tokens"] != n
            or row["scored_tokens"] != cumulative
            or row["consumed_tokens"] != step * BATCH_POSITIONS
            or metrics["consumed_tokens"] != BATCH_POSITIONS
            or not 0.0 < number(metrics["clip_coefficient"], "clip coefficient") <= 1.0
        ):
            fail(f"V10 optimizer update {step} disagrees with the frozen mask or WSD")
        nll = number(row["loss"], "NLL")
        number(row["grad_norm"], "grad norm")
        for domain, domain_n in zip(SFT_DOMAINS, expected, strict=True):
            if metrics[f"{domain}_tokens"] != domain_n:
                fail(
                    f"V10 optimizer update {step} disagrees with the {domain} mask count"
                )
        domain_sum = sum(
            number(metrics[f"{domain}_nll_sum"], "domain NLL") for domain in SFT_DOMAINS
        )
        if not math.isclose(domain_sum, nll * n, rel_tol=2e-6, abs_tol=1e-8):
            fail(f"V10 optimizer update {step} has an inconsistent loss numerator")
    _audit_intervals(committed, log)


def _probe_transforms(folder: Path, log: Record) -> None:
    probe_root = folder / "probes" / log["segment_id"]
    for entry in log["probe_reports"]:
        sim = read_json(probe_root / entry["path"])["sim"]
        transforms = sim["transform_sha256"]
        if set(transforms) != {"rotation", "reflection", "translation"}:
            fail("V10 Sim(N) transform byte hashes are incomplete")
        for identity in transforms.values():
            digest(identity)
        if sim["scale_multiplier"] != 50.0:
            fail("V10 Sim(N) scale differed from the qualifying evaluator")


@dataclass(frozen=True, slots=True)
class Boundary:
    """Verified custodian's receipt for one immutable optimizer/inference pair."""

    pointer: Record
    step: int
    milestone_sha256: str
    meta_sha256: str
    pointer_sha256: str
    audit_sha256: str


def validate_boundary(
    folder: Path,
    plan: Record,
    request: Record,
    step: int,
    *,
    resume_sha256: str,
    infer_sha256: str,
    final: bool,
    require_latest: bool = False,
) -> Boundary:
    attempt = attempt_id(request["attempt"])
    start = request["start_step"]
    if folder.name != attempt or not start < step <= request["end_step"]:
        fail("Checkpoint is outside the requested attempt range")
    resume_name = f"resume_step_{step:06d}.pt"
    infer_name = f"checkpoint_step_{step:06d}.pt"
    resume = folder / resume_name
    meta_path = resume.with_suffix(".meta.json")
    meta = read_json(meta_path)
    log = validate_sft_receipts(
        resume, digest(resume_sha256), digest(infer_sha256), final=final
    )
    snapshot = meta["snapshot"]
    prefix = attempt_relpath(attempt)
    pointer = {
        "resume_path": f"{prefix}/{resume_name}",
        "infer_path": f"{prefix}/{infer_name}",
        "path_base": "runs_root",
        "snapshot": snapshot,
        "resume_sha256": resume_sha256,
        "infer_sha256": infer_sha256,
    }
    lineage = {
        "parent": plan["parent_sha256"],
        "input": plan["exposure"]["manifest_sha256"],
        "tokenizer": plan["tokenizer_sha256"],
        "corpus": plan["corpus_sha256"],
        "lineage": plan["lineage_sha256"],
        "execution": plan["execution"],
        "probe": PROBE_SHA,
    }
    predecessor = (
        "" if request["resume"] is None else request["resume"]["resume_sha256"]
    )
    if (
        log["lineage"] != lineage
        or log["predecessor"] != predecessor
        or log["start_step"] != start
        or log["scheduled_steps"] != plan["exposure"]["total_steps"]
        or log["failure"]
    ):
        fail("Checkpoint telemetry does not belong to the authorized one-pass lineage")
    domain_totals = _expected_domain(plan, 0, step)
    cumulative = log["cumulative"]
    if (
        cumulative["positions"] != step * BATCH_POSITIONS
        or cumulative["tokens"] != sum(domain_totals.values())
        or any(
            cumulative[f"{domain}_tokens"] != n for domain, n in domain_totals.items()
        )
    ):
        fail("Checkpoint counters do not match the exact scheduled prefix")
    _probe_transforms(folder, log)
    rows = step_rows(folder / "telemetry.jsonl", tolerate_torn_tail=not final)
    audit_steps(rows, plan, log, start, step)
    actual_pointer = folder / "latest_boundary.json"
    if actual_pointer.is_file() and read_json(actual_pointer) == pointer:
        pointer_sha = sha256_file(actual_pointer)
    elif require_latest:
        fail("The latest pointer does not identify the verified terminal pair")
    else:
        pointer_sha = ""
    milestone = folder / "milestones" / f"{step:06d}_{log['segment_id']}.json"
    return Boundary(
        pointer=pointer,
        step=step,
        milestone_sha256=sha256_file(milestone),
        meta_sha256=sha256_file(meta_path),
        pointer_sha256=pointer_sha,
        audit_sha256=stable_json_sha256(replay_rows(rows, start, step)),
    )


def completion(plan: Record, request: Record, boundary: Boundary) -> Record:
    """Make a deterministic assessment handoff from the verified terminal pair."""
    step = boundary.step
    if (
        request["mode"] != "train"
        or step != plan["exposure"]["total_steps"]
        or not boundary.pointer_sha256
    ):
        fail("Only the new full one-pass production checkpoint can be assessed")
    pointer, data = boundary.pointer, plan["exposure"]
    snap = pointer["snapshot"]
    return {
        "schema": COMPLETION_SCHEMA,
        "status": "complete",
        "campaign": CAMPAIGN,
        "attempt": request["attempt"],
        "attempt_start_step": request["start_step"],
        "step": step,
        "total_steps": data["total_steps"],
        "checkpoint_relpath": pointer["infer_path"],
        "checkpoint_sha256": pointer["infer_sha256"],
        "resume_relpath": pointer["resume_path"],
        "resume_sha256": pointer["resume_sha256"],
        "telemetry_sha256": boundary.milestone_sha256,
        "boundary_sha256": boundary.pointer_sha256,
        "parent_sha256": plan["parent_sha256"],
        "manifest_sha256": data["manifest_sha256"],
        "tokenizer_sha256": plan["tokenizer_sha256"],
        "corpus_sha256": plan["corpus_sha256"],
        "sft_probe_sha256": PROBE_SHA,
        "lineage_sha256": plan["lineage_sha256"],
        "eval_exclusions_sha256": data["manifest_exclusion_sha256"],
        "consumed_positions": snap["consumed_tokens"],
        "scored_tokens": snap["scored_tokens"],
        "clipped_steps": count(snap["sft_counters"]["clips"], "clipped steps"),
        "skipped_steps": snap["scheduled_steps"] - snap["executed_steps"],
        "domain_scored_tokens": data["domain_scored_tokens"],
        "request_sha256": stable_json_sha256(request),
    }


# Logged after the last durable boundary, with the same masks and schedule.
# The first batch starts on identical weights. Subsequent weights may drift
# slightly as the new trajectory uses the fused selective BF16 kernels.
PREVIOUS_TRACE = [
    (3121, 24006, 0.37392779119827346, 0.11324458977150648),
    (3122, 23076, 0.4420007668599592, 0.1448952044647531),
    (3123, 24630, 0.4223372333571527, 0.11574324228655217),
    (3124, 23256, 0.31494750024569496, 0.11868671480096347),
]


def compare_previous(rows: list[Record]) -> dict[str, float]:
    """Catch large changes at the arithmetic boundary before allowing any production spend."""
    loss_delta = norm_delta = 0.0
    for row, (step, expected_count, loss, norm) in zip(
        rows, PREVIOUS_TRACE, strict=True
    ):
        if row["step"] != step or row["global_count"] != expected_count:
            fail("Transition pilot saw a different batch")
        loss_delta = max(loss_delta, abs(number(row["loss"], "loss") - loss))
        norm_delta = max(
            norm_delta, abs(number(row["grad_norm"], "gradient norm") / norm - 1)
        )
    if loss_delta > 0.01 or norm_delta > 0.15:
        fail(
            f"Transition pilot diverged from the saved FP32 trace ({loss_delta=}, {norm_delta=})"
        )
    return {
        "max_absolute_loss_change": loss_delta,
        "max_relative_norm_change": norm_delta,
    }


def qualification_result(
    plan: Record,
    request: Record,
    boundary: Boundary,
    result: Record,
    rows: list[Record],
) -> Record:
    start = request["start_step"]
    if (
        request["mode"] != "calibrate"
        or boundary.step != start + TRIAL_STEPS
        or result["request_sha256"] != stable_json_sha256(request)
        or result["attempt"] != request["attempt"]
        or result["lineage_sha256"] != plan["lineage_sha256"]
        or result["qualified"] is not True
        or result["skipped_steps"] != 0
        or result["stopped_early_reason"] is not None
    ):
        fail("Cannot qualify from an incomplete or mismatched disposable attempt")
    ranks = rank_summary(result["rank_measurements"])
    for key, value in ranks.items():
        if result[key] != value:
            fail(f"Qualification timing disagrees with rank receipts for {key}")
    numerics = result["numerics_by_rank"]
    if len(numerics) != result["rank_count"] or any(
        any(evidence.get(key) != expected for key, expected in HOPPER_NUMERICS.items())
        for evidence in numerics
    ):
        fail("Incomplete Hopper rank attestations")
    if ranks["short_sft_pos_per_s"] < 25_000:
        fail("Pilot below the V10 minimum of 25,000 packed positions/s per H100")
    if not 0.0 <= number(result["sim_max"], "qualification Sim(N)") <= 1e-4:
        fail("Disposable qualification did not pass five-transform Sim(N) checks")
    evidence = replay_rows(rows, start, start + TRIAL_STEPS)
    if [e["step"] for e in evidence] != list(range(start + 1, start + TRIAL_STEPS + 1)):
        fail("First four optimizer updates are unavailable for replay")
    return {
        "schema": SCHEMA,
        "qualified": True,
        "attempt": request["attempt"],
        "request_sha256": stable_json_sha256(request),
        "plan_file_sha256": request["plan_file_sha256"],
        "lineage_sha256": plan["lineage_sha256"],
        "checkpoint_evidence_sha256": boundary.audit_sha256,
        "start_step": start,
        "scored_tokens": boundary.pointer["snapshot"]["scored_tokens"]
        - sum(_expected_domain(plan, 0, start).values()),
        "packed_positions": TRIAL_STEPS * BATCH_POSITIONS,
        "first_four_updates": evidence,
        "transition_check": compare_previous(rows)
        if plan.get("continuation")
        else None,
        "numerics_by_rank": numerics,
        "probe_s": number(result["probe_s"], "probe elapsed", minimum=0.001),
        "readback_s": number(
            result["readback_s"], "checkpoint readback", minimum=0.001
        ),
        **ranks,
    }


def verified_pilot(plan: Record) -> Record:
    """Qualify a single H100 using local replays and four complete, serial global updates."""
    result = plan["pilot"]
    if stable_json_sha256(result) != PILOT_SHA or plan.get("continuation") != SOURCE:
        fail("Missing authenticated V10 transition replay")
    loaded, *measured, done = result["rows"]
    expected = {
        "tag": "loaded",
        "runtime": runtime_identity(),
        "kernel": sha256_file(Path(_triton_ops.__file__)),
        "step": SOURCE["step"],
        "tokens": SOURCE["scored_tokens"],
        "widths": [96, 128],
        "repeats": 12,
        "execution": plan["execution"],
        "manifest": plan["exposure"]["manifest_sha256"],
        "pointer": SOURCE["pointer_sha256"],
        "resume": SOURCE["resume_sha256"],
    }
    if (
        any(loaded.get(k) != v for k, v in expected.items())
        or done.get("tag") != "done"
        or done["verified"] is not True
    ):
        fail("Replay provenance or exact optimizer reload differs")
    repeats, full = measured[:5], measured[5:]
    for i, row in enumerate(repeats):
        if (
            row["tag"] != f"repeat{i}"
            or row["exact"] is not True
            or (i and (row["gap"] or row["grad_rel"] or row["changed"]))
        ):
            fail(
                "Repeated BF16 control produced different gradients, scores or optimizer state"
            )
    for row in measured:
        for op in ("flash_alg_attn", "geom_block"):
            for direction in ("fwd", "bwd"):
                if row["launches"][f"{op}_{direction}"] <= 0:
                    fail("Hopper fused kernels missing from pilot")
    trace = []
    for row, (step, _, _, _) in zip(full, PREVIOUS_TRACE, strict=True):
        if row["tag"] != f"full{step}":
            fail("Incorrect serial batch order")
        trace.append(
            dict(
                step=step,
                global_count=row["count"],
                grad_norm=row["norm"],
                loss=row["loss"],
            )
        )
    check = compare_previous(trace)
    local = LOCAL_ROWS * BUCKET
    # The instrumented sample is excluded from steady-state timing.
    times = [number(repeats[i]["sec"], "replay", minimum=0.001) for i in (1, 2, 4)]
    times.extend(
        number(row["sec"], "global replay", minimum=0.001) / WORLD_SIZE for row in full
    )
    speed = local / max(times)
    if speed < 25_000:
        fail("Pilot below 25,000 packed positions/s per H100")
    # Allow another 50 ms per update for NCCL and telemetry over the slower of
    # this measured rate and V5. Include prior four-rank setup and volume writes.
    return dict(
        attempt=PILOT_REF["attempt"],
        qualified=True,
        start_step=SOURCE["step"],
        first_four_updates=[],
        serial_trace=trace,
        transition_check=check,
        short_sft_pos_per_s=speed,
        warm_steps_s=[max(max(times), local / 32912.4) + 0.050],
        startup_s=max(145.0, repeats[0]["elapsed"]),
        probe_s=5.0,
        readback_s=10.0,
        boundary_s=max(36.0, done["save_s"]),
        resume_s=done["resume_s"],
        settlement_s=75.0,
    )


def throughput_record(
    pilot: Record, rows: list[Record], rank_seconds: list[float]
) -> Record:
    """Stop at four real distributed updates on speed or numerical regression."""
    if len(rank_seconds) != WORLD_SIZE:
        fail("Need a measurement from every production rank")
    rate = (
        3
        * LOCAL_ROWS
        * BUCKET
        / max(number(t, "warm time", minimum=0.001) for t in rank_seconds)
    )
    if rate < 25_000:
        fail(f"Distributed training too slow at {rate:.1f} packed positions/s per H100")
    transition = compare_previous(rows)
    for r, ref in zip(rows, pilot["serial_trace"], strict=True):
        if (
            not r["stepped"]
            or r["step"] != ref["step"]
            or r["global_count"] != ref["global_count"]
            or abs(r["loss"] - ref["loss"]) > 0.01
            or abs(r["grad_norm"] / ref["grad_norm"] - 1) > 0.15
        ):
            fail("Production updates diverged from the corrected pilot")
    return dict(
        rank_seconds=rank_seconds,
        warm_positions_s_per_gpu=rate,
        transition=transition,
        pilot=PILOT_REF,
        trace=replay_rows(rows, SOURCE["step"], SOURCE["step"] + 4),
    )
