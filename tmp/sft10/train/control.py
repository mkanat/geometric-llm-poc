"""Prepare, price, dispatch, settle and recover CD2 V10 training from one local state directory."""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from functools import cache
from pathlib import Path

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import sha256_file
from aro.train.posttrain_calibration import TRIAL_STEPS
from aro.train.posttrain_campaign import h100_cost, to_micros
from aro.train.posttrain_observability import quarter_steps
from aro.train.posttrain_runner import make_posttrain_wsd
from tmp.sft10.train.contract import (
    DEADLINE,
    PEAK_LR,
    PILOT_REF,
    ROOT,
    SAVE_SECONDS,
    SAVE_STEPS,
    SCHEMA,
    WORLD_SIZE,
    Record,
    app_name,
    attempt_id,
    attempt_relpath,
    digest,
    fail,
    integer,
    make_plan,
    number,
    read_json,
    verify_plan,
    write_once,
)
from tmp.sft10.train.receipts import (
    CHECKPOINT_HEADROOM,
    DISPATCH_MARGIN,
    MAX_REMOTE_SECONDS,
    assert_replay,
    completion,
    qualification_result,
    replay_reference,
    replay_rows,
    step_rows,
    throughput_record,
    validate_boundary,
    verified_pilot,
    verify_request,
)

DEFAULT_STATE = Path(__file__).resolve().parent / "run"
CPU_COST_PER_SECOND = 4 * 0.0000131 + 16 * 0.00000222
_FIXED_ALLOWANCE = 10_000
_PROVIDER_TIMESTAMP = re.compile(
    r"^\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)"
)


def _charge(seconds: float, mode: str) -> int:
    if mode == "publish":
        return to_micros(seconds * CPU_COST_PER_SECOND) + _FIXED_ALLOWANCE
    return h100_cost(seconds, WORLD_SIZE) + _FIXED_ALLOWANCE


def _state_attempt(state: Path, attempt: object) -> Path:
    return state / "attempts" / attempt_id(attempt)


@contextmanager
def locked(state: Path):
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (state / "controller.lock").open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(
    state: Path,
    build: Path,
    *,
    sft_cap: float,
    campaign_cap: float,
    external: float,
    minimum: int,
    maximum: int,
) -> Record:
    sft, campaign = (
        int(
            (Decimal(str(number(cap, "spending cap"))) * 1_000_000).to_integral_value(
                rounding=ROUND_FLOOR
            )
        )
        for cap in (sft_cap, campaign_cap)
    )
    reserved = to_micros(external)
    if (
        not 0 < sft <= campaign
        or not 0 <= reserved < campaign
        or not 0 < minimum <= maximum
    ):
        fail("Invalid one-pass exposure limits or V10 spending authorization")
    settings = {
        "schema": SCHEMA,
        "build": str(build.resolve()),
        "sft_cap_microusd": sft,
        "campaign_cap_microusd": campaign,
        "external_microusd": reserved,
        "minimum_scored": minimum,
        "maximum_scored": maximum,
    }
    if (state / "settings.json").is_file() and read_json(
        state / "settings.json"
    ) != settings:
        fail("Existing V10 state has different build or spending settings")
    plan = make_plan(build.resolve(), minimum_scored=minimum, maximum_scored=maximum)
    write_once(state / "plan.json", plan)
    write_once(state / "settings.json", settings)
    auth_file = state / "authorization.json"
    controller_id = (
        read_json(auth_file)["controller_id"]
        if auth_file.is_file()
        else uuid.uuid4().hex
    )
    write_once(
        auth_file,
        {
            "schema": SCHEMA,
            "controller_id": controller_id,
            "plan_file_sha256": sha256_file(state / "plan.json"),
            "sft_cap_microusd": sft,
            "campaign_cap_microusd": campaign,
            "external_microusd": reserved,
        },
    )
    exposure = plan["exposure"]
    return {
        "state": str(state),
        "plan_sha256": sha256_file(state / "plan.json"),
        "lineage_sha256": plan["lineage_sha256"],
        "manifest_sha256": exposure["manifest_sha256"],
        "scored_tokens": exposure["scored_tokens"],
        "total_steps": exposure["total_steps"],
        "packed_positions": exposure["packed_positions"],
        "scored_tokens_by_domain": exposure["domain_scored_tokens"],
        "windows": exposure["windows"],
        "records": exposure["records"],
        "authorized_sft_usd": sft / 1_000_000,
        "authorized_campaign_usd": campaign / 1_000_000,
        "reserved_external_usd": reserved / 1_000_000,
    }


def history(state: Path) -> list[tuple[Record, Record | None]]:
    ledger: list[tuple[Record, Record | None]] = []
    for path in sorted((state / "attempts").glob("*/request.json")):
        request = read_json(path)
        if path.parent.name != request["attempt"]:
            fail("V10 attempt directory disagrees with its immutable request")
        settlement = path.parent / "settlement.json"
        receipt = read_json(settlement) if settlement.is_file() else None
        if receipt is not None and (
            receipt["request_sha256"] != stable_json_sha256(request)
            or receipt["attempt"] != request["attempt"]
            or receipt["authorized_microusd"] != request["authorized_microusd"]
        ):
            fail("V10 attempt settlement does not match its request")
        ledger.append((request, receipt))
    return ledger


def totals(ledger: list[tuple[Record, Record | None]]) -> tuple[int, int]:
    spent = sum(r["charged_microusd"] for _, r in ledger if r is not None)
    pending = sum(q["authorized_microusd"] for q, r in ledger if r is None)
    return spent, pending


def _mode_quote(
    mode: str, plan: Record, start: int, end: int, calibration: Record | None
) -> tuple[float, int]:
    if mode == "publish":
        return 600.0, 900
    if mode == "calibrate":
        return 190.0, 335
    if calibration is None:
        fail("Fresh numerical qualification is required before pricing production")
    schedule = make_posttrain_wsd(PEAK_LR, plan["exposure"]["total_steps"])
    warm_step = max(
        number(t, "warm optimizer step", minimum=0.001)
        for t in calibration["warm_steps_s"]
    )
    save = number(calibration["boundary_s"], "checkpoint", minimum=0.001)
    probe = number(calibration["probe_s"], "probe", minimum=0.001)
    startup = number(calibration["startup_s"], "startup", minimum=0.001)
    readback = number(calibration["readback_s"], "checkpoint readback", minimum=0.001)
    restore = (
        number(calibration["resume_s"], "resume", minimum=0.001) + 45.0
        if start
        and "continuation" not in plan  # the pilot already prices a full restore
        else 0.0
    )
    quarters = {
        q for q in quarter_steps(plan["exposure"]["total_steps"]) if start < q <= end
    }
    probes = quarters | {
        s
        for s in (schedule.warmup_steps, schedule.cooldown_start_step)
        if s is not None and start < s <= end
    }
    stride_saves = set(
        range(((start // SAVE_STEPS) + 1) * SAVE_STEPS, end + 1, SAVE_STEPS)
    )
    planned_saves = sorted(stride_saves | quarters | {end})
    # Price possible timer checkpoints inside each explicit checkpoint gap.
    extra_saves = 0
    previous = start
    for stop in planned_saves:
        elapsed = (stop - previous) * warm_step + (
            save if previous > start else startup + restore
        )
        elapsed += sum(previous < p <= stop for p in probes) * probe
        if elapsed >= SAVE_SECONDS:
            extra_saves += 1 + int(
                (elapsed - SAVE_SECONDS) // max(SAVE_SECONDS - save, 1.0)
            )
        previous = stop
    forecast = (
        startup
        + restore
        + (end - start) * warm_step
        + (len(probes) + 1) * probe
        + (len(planned_saves) + extra_saves) * save
        + readback
    )
    return forecast, math.ceil(1.2 * forecast) + CHECKPOINT_HEADROOM


def _segment_quote(
    plan: Record,
    calibration: Record,
    start: int,
    limit: int,
    *,
    available: int,
    now: float,
) -> tuple[int, float, int, int, int, int, float]:
    """Select the largest safe next segment and price the entire remaining epoch."""
    total = plan["exposure"]["total_steps"]
    settle_s = number(calibration["settlement_s"], "host settlement", minimum=0.001)

    @cache
    def quote(first: int, stop: int) -> tuple[float, int]:
        return _mode_quote("train", plan, first, stop, calibration)

    @cache
    def max_stop(first: int, upper: int) -> int:
        step_s = max(calibration["warm_steps_s"])
        possible = int((MAX_REMOTE_SECONDS - CHECKPOINT_HEADROOM) / (1.2 * step_s))
        for stop in range(min(upper, first + possible), first, -1):
            if quote(first, stop)[1] <= MAX_REMOTE_SECONDS:
                return stop
        fail("Measured overhead leaves no optimizer update in a bounded segment")

    def tail(first: int) -> tuple[int, int, int, float]:
        cursor = first
        segments = spend = nominal = 0
        seconds = 0.0
        while cursor < total:
            stop = max_stop(cursor, total)
            forecast, timeout = quote(cursor, stop)
            nominal += _charge(forecast, "train")
            spend += _charge(1.2 * (forecast + DISPATCH_MARGIN), "train")
            seconds += timeout + DISPATCH_MARGIN + settle_s
            segments += 1
            cursor = stop
        return segments, spend, nominal, seconds

    maximum = max_stop(start, limit)
    min_cost = math.inf
    min_time = math.inf
    for stop in range(maximum, start, -1):
        forecast, timeout = quote(start, stop)
        if timeout > MAX_REMOTE_SECONDS:
            continue
        segments, remaining, nominal, seconds = tail(stop)
        reserve = _charge(timeout + DISPATCH_MARGIN, "train")
        projected = timeout + DISPATCH_MARGIN + settle_s + seconds
        min_cost = min(min_cost, reserve + remaining)
        min_time = min(min_time, projected)
        if reserve + remaining <= available and now + projected <= DEADLINE:
            return stop, forecast, timeout, remaining, nominal, segments, projected
    fail(
        f"V10 cannot admit the remaining segmented epoch within its caps and deadline. "
        f"Minimum projected reservation ${min_cost / 1_000_000:.6f} with "
        f"${available / 1_000_000:.6f} available. Shortest projected schedule {min_time:.0f}s."
    )


def _find_receipt(
    ledger: list[tuple[Record, Record | None]], mode: str, status: str
) -> Record | None:
    eligible = [
        r
        for q, r in ledger
        if q["mode"] == mode and r is not None and r["status"] == status
    ]
    return max(eligible, key=lambda r: r["settled_unix"], default=None)


def _find_recovery(ledger: list[tuple[Record, Record | None]]) -> Record | None:
    eligible = [
        r["recovery"]
        for _, r in ledger
        if r is not None and r.get("recovery") is not None
    ]
    return max(eligible, key=lambda r: r["step"], default=None)


def make_request(
    state: Path,
    mode: str,
    attempt: str,
    plan_sha: str,
    segment_steps: int | None,
    *,
    now: float,
) -> Record:
    plan_path = state / "plan.json"
    if sha256_file(plan_path) != digest(plan_sha):
        fail("Reviewed plan file SHA-256 does not match this workspace")
    plan = read_json(plan_path)
    verify_plan(plan)
    settings = read_json(state / "settings.json")
    authorization = read_json(state / "authorization.json")
    if authorization["plan_file_sha256"] != plan_sha or any(
        authorization[key] != settings[key]
        for key in ("sft_cap_microusd", "campaign_cap_microusd", "external_microusd")
    ):
        fail("V10 settings differ from the frozen campaign authorization")
    if mode != "train" and segment_steps is not None:
        fail("Segment step limits apply to production only")
    ledger = history(state)
    if any(q["attempt"] == attempt for q, _ in ledger):
        fail("Use a fresh V10 attempt ID")
    spent, pending = totals(ledger)
    if pending:
        fail("Settle the outstanding attempt before reserving another")
    if any(
        r["charged_microusd"] > q["authorized_microusd"]
        for q, r in ledger
        if r is not None
    ):
        fail("A provider charge exceeded the reserved attempt liability")
    if mode == "train" and any(
        q["mode"] == "train" and r is not None and r["status"] == "failed_validation"
        for q, r in ledger
    ):
        fail("A prior optimizer gate failed and requires investigation")
    start = end = 0
    published = _find_receipt(ledger, "publish", "published")
    qualified = _find_receipt(ledger, "calibrate", "qualified")
    pub_sha = None
    qualification = recovery = None
    calibration_data = None
    if mode == "publish":
        if published:
            fail("The same frozen V10 build is already verified")
    else:
        if published is None:
            fail("Publish and verify the frozen V10 build first")
        pub_sha = published["publication_sha256"]
        recovery = plan.get("continuation")
        if recovery is not None:
            start = recovery["step"]
        if mode == "calibrate":
            if qualified or "pilot" in plan:
                fail("The exact V10 recipe is already qualified")
            end = start + TRIAL_STEPS
        else:
            if qualified is None and "pilot" not in plan:
                fail("Four disposable V10 updates must qualify before production")
            if _find_receipt(ledger, "train", "complete"):
                fail("The frozen one-pass V10 schedule already completed")
            if "pilot" in plan:
                calibration_data = verified_pilot(plan)
                qualification = PILOT_REF
            else:
                trial_attempt = qualified["attempt"]
                evidence = _state_attempt(state, trial_attempt) / "qualification.json"
                if sha256_file(evidence) != qualified["qualification_sha256"]:
                    fail("Locally archived qualification evidence changed")
                calibration_data = read_json(
                    evidence, expected_sha256=qualified["qualification_sha256"]
                )
                calibration_data["settlement_s"] = qualified[
                    "settlement_elapsed_seconds"
                ]
                if (
                    calibration_data["qualified"] is not True
                    or calibration_data["attempt"] != trial_attempt
                    or calibration_data["plan_file_sha256"] != plan_sha
                    or calibration_data["lineage_sha256"] != plan["lineage_sha256"]
                ):
                    fail("The measured qualification belongs to a different V10 plan")
                qualification = {
                    "attempt": trial_attempt,
                    "sha256": sha256_file(evidence),
                }
            if "continuation" in plan and (
                calibration_data["start_step"] != start
                or calibration_data["short_sft_pos_per_s"] < 25_000
            ):
                fail(
                    "Production requires a representative, fast pilot from the source checkpoint"
                )
            settled = _find_recovery(ledger)
            if settled is not None:
                recovery = settled
                start = recovery["step"]
                local_recovery = (
                    _state_attempt(state, recovery["attempt"]) / "recovery.json"
                )
                if sha256_file(local_recovery) != recovery["sha256"]:
                    fail("Locally archived recovery evidence changed")
            end = plan["exposure"]["total_steps"]
            if segment_steps is not None:
                end = min(
                    end, start + integer(segment_steps, "segment steps", minimum=1)
                )
            if not start < end:
                fail("Recovery cursor exhausts the approved schedule")
    available = (
        min(
            settings["sft_cap_microusd"],
            settings["campaign_cap_microusd"] - settings["external_microusd"],
        )
        - spent
    )
    if "continuation" in plan:
        phase_cost = sum(
            r["charged_microusd"]
            for q, r in ledger
            if r is not None and (q["mode"] == "train") == (mode == "train")
        )
        phase_cap = 8_000_000 if mode == "train" else 2_000_000
        available = min(available, phase_cap - phase_cost)
    if mode == "train":
        (
            end,
            forecast,
            timeout,
            remaining,
            remaining_nominal,
            future_segments,
            remaining_wall,
        ) = _segment_quote(
            plan,
            calibration_data,
            start,
            end,
            available=available,
            now=now,
        )
    else:
        forecast, timeout = _mode_quote(mode, plan, start, end, calibration_data)
        remaining = remaining_nominal = future_segments = 0
        remaining_wall = timeout + DISPATCH_MARGIN
    reserve = _charge(timeout + DISPATCH_MARGIN, mode)
    if reserve + remaining > available:
        fail(
            f"V10 needs ${(reserve + remaining) / 1_000_000:.6f} including the pending dispatch "
            f"and remaining work, with ${available / 1_000_000:.6f} available"
        )
    if now + remaining_wall > DEADLINE:
        fail("The requested worker window cannot fit before the V10 campaign deadline")
    request = {
        "schema": SCHEMA,
        "attempt": attempt_id(attempt),
        "attempt_relpath": attempt_relpath(attempt),
        "mode": mode,
        "lineage_sha256": plan["lineage_sha256"],
        "plan_file_sha256": plan_sha,
        "authorization_sha256": sha256_file(state / "authorization.json"),
        "publication_sha256": pub_sha,
        "qualification": qualification,
        "resume": recovery,
        "start_step": start,
        "end_step": end,
        "created_unix": now,
        "hard_stop_unix": DEADLINE,
        "forecast_seconds": forecast,
        "timeout_seconds": timeout,
        "forecast_microusd": _charge(forecast, mode),
        "authorized_microusd": reserve,
        "remaining_forecast_microusd": remaining,
        "projected_total_forecast_microusd": spent
        + _charge(forecast, mode)
        + remaining_nominal,
        "projected_total_reserved_microusd": spent + reserve + remaining,
        "remaining_segments": future_segments,
        "projected_wall_seconds": remaining_wall,
    }
    verify_request(request, plan, plan_sha, current_time=now)
    return request


def _cli(*args: str) -> bytes:
    return subprocess.run(
        [sys.executable, "-m", "modal", *args],
        check=True,
        capture_output=True,
        timeout=120,
    ).stdout


def _utc_arg(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _bill(app: str, since: float, until: float) -> list[Record]:
    start_day = datetime.fromtimestamp(since, UTC).date()
    end_day = datetime.fromtimestamp(until, UTC).date() + timedelta(days=1)
    bill = json.loads(
        _cli(
            "billing",
            "report",
            "--start",
            start_day.isoformat(),
            "--end",
            end_day.isoformat(),
            "--resolution",
            "h",
            "--show-resources",
            "--json",
        )
    )
    return [r for r in bill if r["object_id"] == app]


def _provider_cost(
    request: Record,
    app: str,
    stats: Record,
    logs: str,
    billed: list[Record],
) -> Record:
    if stats["app_id"] != app or stats["deployment_count"] not in {None, 0}:
        fail("Provider accounting does not identify the ephemeral V10 app")
    life = stats["lifecycle"]
    if (
        life["state"] != "stopped"
        or life["deployed_at"] is not None
        or not life["stopped_at"]
    ):
        fail("V10 app teardown has not been confirmed")
    if stats["sandboxes"]["total"] or stats["servers"]["total"]["containers"]["total"]:
        fail("Unexpected unquoted Modal work in the V10 app")
    calls = stats["functions"]["total"]["calls"]
    n_containers = integer(
        stats["functions"]["total"]["containers"]["total"], "provider allocations"
    )
    if calls["total"] not in {0, 1}:
        fail("V10 expected a single charged function call")
    begun = datetime.fromisoformat(life["created_at"]).timestamp()
    ended = datetime.fromisoformat(life["stopped_at"]).timestamp()
    if not request["created_unix"] - 2 <= begun <= ended:
        fail("Provider timing does not agree with the authorized attempt")
    replacement_starts: list[float] = []
    for line in logs.splitlines():
        match = _PROVIDER_TIMESTAMP.match(line)
        if match is not None and "Container terminated due to preemption" in line:
            ts = datetime.fromisoformat(match.group()).timestamp()
            if begun - 1 <= ts <= ended + 1:
                replacement_starts.append(min(ended, max(begun, ts)))
    # Cover the entire lifecycle of the app and any replacement authorization.
    # Each additional allocation can run only after qualifying preemption; if provider
    # logs omit its time, include the full app lifetime for that allocation.
    extra_count = max(0, n_containers - 1, len(replacement_starts))
    extras = sorted(replacement_starts)[:extra_count]
    extra_seconds = sum(ended - ts for ts in extras) + (extra_count - len(extras)) * (
        ended - begun
    )
    elapsed = ended - begun
    cost_bound = _charge(
        elapsed + extra_seconds + 2 * (1 + extra_count) + DISPATCH_MARGIN,
        request["mode"],
    )
    provider = Decimal(0)
    for row in billed:
        amount = Decimal(str(row["cost"]))
        if row["object_id"] != app or not amount.is_finite() or amount < 0:
            fail("Invalid itemized billing evidence")
        provider += amount
    bill_micros = int((provider * 1_000_000).to_integral_value(rounding=ROUND_CEILING))
    return {
        "app_id": app,
        "app_elapsed_seconds": elapsed,
        "replacement_bound_seconds": extra_seconds,
        "allocations": n_containers,
        "function_calls": calls,
        "preemption_events": len(replacement_starts),
        "observed_provider_usd": str(provider),
        "observed_provider_microusd": bill_micros,
        "elapsed_bound_microusd": cost_bound,
        "charged_microusd": max(cost_bound, bill_micros),
    }


def provider_evidence(local: Path, request: Record) -> Record:
    launch_path = local / "launch.json"
    if not launch_path.exists():
        inventory = json.loads(_cli("app", "list", "--json"))
        matching = [
            row
            for row in inventory
            if row["Description"] == app_name(request["attempt"])
        ]
        if len(matching) != 1:
            fail(
                "No unique Modal app record is available. The V10 reservation remains outstanding."
            )
        row = matching[0]
        write_once(
            launch_path,
            {
                "schema": SCHEMA,
                "attempt": request["attempt"],
                "app_id": row["App ID"],
                "request_sha256": stable_json_sha256(request),
                "source": "provider app inventory",
            },
        )
    launch = read_json(launch_path)
    app = launch["app_id"]
    if not isinstance(app, str) or re.fullmatch(r"ap-[a-zA-Z0-9]{10,64}", app) is None:
        fail("Missing or invalid Modal app ID for post-exit accounting")
    if launch["request_sha256"] != stable_json_sha256(request):
        fail("Modal launch receipt belongs to a different request")
    for _ in range(6):
        teardown = json.loads(_cli("container", "list", "--json"))
        if teardown == []:
            break
        time.sleep(2)
    if teardown != []:
        fail(
            "Modal still lists live containers. Settlement requires an empty teardown readback."
        )
    since, until = request["created_unix"] - 120.0, time.time() + 2.0
    window = ("--since", _utc_arg(since), "--until", _utc_arg(until))
    stats = json.loads(_cli("app", "stats", app, *window, "--json"))
    logs = _cli(
        "app",
        "logs",
        app,
        *window,
        "--show-container-id",
        "--show-function-id",
        "--timestamps",
    ).decode()
    billed = _bill(app, since, until)
    evidence = {"stats": stats, "logs": logs, "billing": billed, "teardown": teardown}
    evidence_sha = stable_json_sha256(evidence)
    write_once(local / f"provider-{evidence_sha}.json", evidence)
    return {
        **_provider_cost(request, app, stats, logs, billed),
        "provider_evidence_sha256": evidence_sha,
    }


class VolumeEvidence:
    """Read attempt evidence without downloading any checkpoint to local disk."""

    def __init__(self) -> None:
        from tmp.sft10.train.modal_v10 import _RUNS, remote_hash, upload_once

        self.volume = _RUNS
        self.hash = remote_hash
        self.upload_once = upload_once
        self.sizes: dict[str, int] = {}

    def files(self, prefix: str) -> set[str]:
        import modal

        try:
            entries = self.volume.listdir("/" + prefix, recursive=True)
        except FileNotFoundError, modal.exception.NotFoundError:
            return set()
        prefix = prefix + "/"
        self.sizes = {
            e.path.lstrip("/")[len(prefix) :]: e.size
            for e in entries
            if e.path.lstrip("/").startswith(prefix)
            and e.type == modal.volume.FileEntryType.FILE
        }
        return {
            e.path.lstrip("/")[len(prefix) :]
            for e in entries
            if e.path.lstrip("/").startswith(prefix)
        }

    def archive(self, remote: str, path: Path) -> bool:
        contents = bytearray()
        try:
            for block in self.volume.read_file("/" + remote):
                contents.extend(block)
                if len(contents) > 64 * 1024 * 1024:
                    fail(
                        f"Attempt metadata exceeds its local archive limit for {remote}"
                    )
        except FileNotFoundError:
            return False
        if path.is_file():
            if path.read_bytes() != contents:
                fail(f"Archived volume evidence changed at {path.name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".archive")
            temporary.write_bytes(contents)
            temporary.replace(path)
        return True


def _archived_boundary(
    evidence: VolumeEvidence,
    local: Path,
    prefix: str,
    files: set[str],
    plan: Record,
    request: Record,
    returned: Record | None = None,
):
    milestones = []
    for filename in files:
        match = re.fullmatch(r"milestones/(\d{6,})_([a-f0-9]{32})\.json", filename)
        if (
            match is not None
            and request["start_step"] < int(match.group(1)) <= request["end_step"]
        ):
            milestones.append((int(match.group(1)), match.group(2), filename))
    for step, segment, milestone in sorted(milestones, reverse=True):
        resume = f"resume_step_{step:06d}.pt"
        infer = f"checkpoint_step_{step:06d}.pt"
        sidecar = f"resume_step_{step:06d}.meta.json"
        if not {resume, infer, sidecar, "telemetry.jsonl"} <= files:
            continue
        if not evidence.archive(f"{prefix}/{milestone}", local / milestone):
            continue
        if not evidence.archive(f"{prefix}/{sidecar}", local / sidecar):
            continue
        log = read_json(local / milestone)
        probe_dir = f"probes/{segment}"
        expected = {f"{probe_dir}/panel.json"}
        for entry in log["probe_reports"]:
            index = integer(entry["step"], "probe update")
            expected.add(f"{probe_dir}/probe_{index:06d}.json")
        if not expected <= files:
            continue
        for name in sorted(expected):
            if not evidence.archive(f"{prefix}/{name}", local / name):
                fail(f"Volume stopped exposing immutable probe evidence at {name}")
        # A successful worker hashed both files, recorded the result on the volume
        # and returned it separately. A restart will verify the actual bytes again
        # before loading. On lost returns independently stream both files here.
        if returned is not None:
            if (
                step != returned["steps_completed"]
                or returned["boundary"]["step"] != step
            ):
                fail("Worker return does not identify the last durable milestone")
            if any(
                evidence.sizes.get(name)
                != integer(
                    returned["checkpoint_sizes"][name], "checkpoint size", minimum=1
                )
                for name in (resume, infer)
            ):
                fail("Durable checkpoint size differs from the hashed worker file")
            receipt = returned["boundary"]["pointer"]
            resume_sha = receipt["resume_sha256"]
            infer_sha = receipt["infer_sha256"]
        else:
            resume_sha = evidence.hash(f"{prefix}/{resume}")
            infer_sha = evidence.hash(f"{prefix}/{infer}")
        if resume_sha is None or infer_sha is None:
            continue
        step_final = (
            request["mode"] == "train" and step == plan["exposure"]["total_steps"]
        )
        verified = validate_boundary(
            local,
            plan,
            request,
            step,
            resume_sha256=resume_sha,
            infer_sha256=infer_sha,
            final=step_final,
            require_latest=step_final or returned is not None,
        )
        if returned is not None and asdict(verified) != returned["boundary"]:
            fail("Worker checkpoint receipt differs from the archived milestone")
        return verified
    return None


def _publish_recovery(
    evidence: VolumeEvidence,
    local: Path,
    prefix: str,
    request: Record,
    plan: Record,
    boundary,
    rows: list[Record],
    inherited: list[Record],
) -> Record:
    well_formed = [
        r
        for r in rows
        if r.get("stepped") is True and boundary.step < r["step"] <= request["end_step"]
    ]
    discarded = replay_rows(well_formed, boundary.step, request["end_step"])
    if [r["step"] for r in discarded] != list(
        range(boundary.step + 1, boundary.step + 1 + len(discarded))
    ):
        fail("Observed discarded trajectory has missing or duplicate optimizer updates")
    discarded_count = sum(r["global_count"] for r in well_formed)
    pending = replay_reference(inherited, discarded, boundary.step)
    if [r["step"] for r in pending] != list(
        range(boundary.step + 1, boundary.step + 1 + len(pending))
    ):
        fail("Inherited replay references have a gap after the durable checkpoint")
    record = {
        "schema": SCHEMA,
        "attempt": request["attempt"],
        "request_sha256": stable_json_sha256(request),
        "lineage_sha256": plan["lineage_sha256"],
        **asdict(boundary),
        "discarded_updates": pending,
        "observed_discarded_updates": discarded,
        "discarded_scored_tokens": discarded_count,
        "discarded_packed_positions": sum(
            r["metrics"]["consumed_tokens"] for r in well_formed
        ),
    }
    path = local / "recovery.json"
    write_once(path, record)
    evidence.upload_once(path, f"{prefix}/recovery.json")
    return {
        "attempt": request["attempt"],
        "step": boundary.step,
        "sha256": sha256_file(path),
        "resume_sha256": boundary.pointer["resume_sha256"],
        "observed_discarded_steps": len(discarded),
        "pending_replay_steps": len(pending),
        "observed_discarded_scored_tokens": discarded_count,
    }


def _settle_artifacts(
    state: Path, local: Path, plan: Record, request: Record, evidence: VolumeEvidence
) -> Record:
    prefix = attempt_relpath(request["attempt"])
    files = evidence.files(prefix)
    if not files:
        return {"status": "failed_no_claim"}
    if not evidence.archive(f"{prefix}/request.json", local / "request.json"):
        fail("Missing committed request in the attempt directory")
    for name in (
        "claim.json",
        "latest_boundary.json",
        "telemetry.json",
        "telemetry.jsonl",
        "worker_result.json",
    ):
        if name in files:
            if not evidence.archive(f"{prefix}/{name}", local / name):
                fail(f"Missing listed attempt evidence at {name}")
    result_path = local / "worker_result.json"
    result = read_json(result_path) if result_path.is_file() else None
    if (local / "returned.json").is_file() and read_json(
        local / "returned.json"
    ) != result:
        fail("The returned Modal worker result disagrees with the durable copy")
    if result is not None and (
        result["attempt"] != request["attempt"]
        or result["request_sha256"] != stable_json_sha256(request)
        or result["lineage_sha256"] != plan["lineage_sha256"]
    ):
        fail("Archived worker result does not identify the authorized attempt")
    failures = sorted(
        name for name in files if re.fullmatch(r"failure_rank_\d+\.json", name)
    )
    if failures:
        # Recover only unambiguous, transient storage/network errors. An invalid
        # update or a missing/unrecognized marker must stop the production run.
        retryable = request["mode"] == "train" and result is None
        transient = {
            errno.EAGAIN,
            errno.EINTR,
            errno.ESTALE,
            errno.ETIMEDOUT,
            errno.ECONNRESET,
        }
        for name in failures:
            if not evidence.archive(f"{prefix}/{name}", local / name):
                fail("Missing rank failure marker")
            marker = read_json(local / name)
            rank = int(name.removesuffix(".json").split("_")[-1])
            if (
                marker.get("schema") != SCHEMA
                or marker.get("request_sha256") != stable_json_sha256(request)
                or marker.get("attempt") != request["attempt"]
                or marker.get("rank") != rank
                or not 0 <= rank < WORLD_SIZE
                or marker.get("type")
                not in {
                    "OSError",
                    "BlockingIOError",
                    "InterruptedError",
                    "TimeoutError",
                    "ConnectionResetError",
                }
                or type(marker.get("errno")) is not int
                or marker["errno"] not in transient
            ):
                retryable = False
        if not retryable:
            return {"status": "failed_validation", "worker_failures": failures}

    if request["mode"] == "publish":
        if not evidence.archive(f"{ROOT}/publication.json", local / "publication.json"):
            return {"status": "failed_publication"}
        publication = read_json(local / "publication.json")
        pub_sha = sha256_file(local / "publication.json")
        if (
            publication["verified"] is not True
            or publication["lineage_sha256"] != plan["lineage_sha256"]
            or publication["plan_file_sha256"] != request["plan_file_sha256"]
            or (result is not None and result["publication_sha256"] != pub_sha)
        ):
            fail("Mounted publication receipt does not match the approved plan")
        return {"status": "published", "publication_sha256": pub_sha}

    returned = (
        result
        if (local / "returned.json").is_file() and "worker_result.json" in files
        else None
    )
    boundary = _archived_boundary(
        evidence, local, prefix, files, plan, request, returned
    )
    if boundary is None:
        if result is not None and result["steps_completed"] > request["start_step"]:
            fail(
                "The worker reported optimizer progress without a durable checkpoint pair"
            )
        return {"status": "interrupted_without_boundary", "worker_failures": failures}
    if result is not None and (
        boundary.step != result["steps_completed"]
        or result["final_infer_sha256"] != boundary.pointer["infer_sha256"]
    ):
        fail("Worker result and committed position disagree")
    rows = step_rows(local / "telemetry.jsonl", tolerate_torn_tail=True)

    if request["mode"] == "calibrate":
        if result is None:
            return {
                "status": "interrupted_calibration",
                "disposable_step": boundary.step,
            }
        record = qualification_result(plan, request, boundary, result, rows)
        trial = local / "qualification.json"
        write_once(trial, record)
        evidence.upload_once(trial, f"{prefix}/qualification.json")
        return {"status": "qualified", "qualification_sha256": sha256_file(trial)}

    qualifier = request["qualification"]
    if "pilot" in plan:
        qualified = verified_pilot(plan)
        if request["resume"] == plan["continuation"]:
            path = local / "throughput.json"
            evidence.archive(f"{prefix}/throughput.json", path)
            actual = read_json(path)
            if actual != throughput_record(qualified, rows[:4], actual["rank_seconds"]):
                fail("Production timings or numerical transition evidence differs")
    else:
        calibration = _state_attempt(state, qualifier["attempt"]) / "qualification.json"
        qualified = read_json(calibration, expected_sha256=qualifier["sha256"])
    prior = request["resume"]
    discarded = []
    if prior is not None and prior != plan.get("continuation"):
        recovery = _state_attempt(state, prior["attempt"]) / "recovery.json"
        discarded = read_json(recovery, expected_sha256=prior["sha256"])[
            "discarded_updates"
        ]
    references = replay_reference(
        qualified["first_four_updates"], discarded, request["start_step"]
    )
    assert_replay(rows, [r for r in references if r["step"] <= boundary.step])
    if boundary.step == plan["exposure"]["total_steps"]:
        record = completion(plan, request, boundary)
        target = local / "completion.json"
        if "completion.json" in files:
            evidence.archive(f"{prefix}/completion.json", target)
        write_once(target, record)
        evidence.upload_once(target, f"{prefix}/completion.json")
        return {
            "status": "complete",
            "completion_sha256": sha256_file(target),
            "recovered_final": result is None,
            "checkpoint_relpath": record["checkpoint_relpath"],
            "checkpoint_sha256": record["checkpoint_sha256"],
            "total_steps": record["total_steps"],
            "scored_tokens": record["scored_tokens"],
        }
    recovery = _publish_recovery(
        evidence, local, prefix, request, plan, boundary, rows, discarded
    )
    return {
        "status": "interrupted" if result is None else "partial",
        "recovery": recovery,
        "worker_failures": failures,
    }


def settle(state: Path, attempt: str) -> Record:
    began = time.monotonic()
    local = _state_attempt(state, attempt)
    path = local / "settlement.json"
    if path.exists():
        receipt = read_json(path)
        VolumeEvidence().upload_once(path, f"{ROOT}/settlements/{attempt}.json")
        return receipt
    request = read_json(local / "request.json")
    plan_file = state / "plan.json"
    plan = read_json(plan_file)
    verify_plan(plan)
    verify_request(request, plan, sha256_file(plan_file))
    provider = provider_evidence(local, request)
    try:
        result = _settle_artifacts(state, local, plan, request, VolumeEvidence())
    except (ValueError, KeyError, TypeError, IndexError) as error:
        result = {"status": "failed_validation", "validation_error": str(error)}
    receipt = {
        "schema": SCHEMA,
        "attempt": attempt,
        "mode": request["mode"],
        "request_sha256": stable_json_sha256(request),
        "authorized_microusd": request["authorized_microusd"],
        "forecast_microusd": request["forecast_microusd"],
        "settled_unix": time.time(),
        "settlement_elapsed_seconds": time.monotonic() - began,
        **provider,
        **result,
    }
    write_once(path, receipt)
    VolumeEvidence().upload_once(path, f"{ROOT}/settlements/{attempt}.json")
    return receipt


def live_cursor(attempt: str) -> Record:
    """Read the latest committed volume pointers without disturbing a live worker."""
    prefix = attempt_relpath(attempt)
    reader = VolumeEvidence()

    def _optional(name: str) -> Record | None:
        try:
            return json.loads(b"".join(reader.volume.read_file(f"/{prefix}/{name}")))
        except FileNotFoundError:
            return None

    boundary = _optional("latest_boundary.json")
    telemetry = _optional("telemetry.json")
    return {
        "attempt": attempt,
        "boundary_step": None if boundary is None else boundary["snapshot"]["step"],
        "telemetry_status": None if telemetry is None else telemetry["status"],
        "telemetry_step": None
        if telemetry is None
        else telemetry["cumulative"].get("steps", 0),
        "telemetry_packed_positions": None
        if telemetry is None
        else telemetry["cumulative"].get("positions", 0),
        "telemetry_scored_tokens": None
        if telemetry is None
        else telemetry["cumulative"].get("tokens", 0),
        "worker_result_present": _optional("worker_result.json") is not None,
    }


def report(state: Path, attempt: str | None = None) -> Record:
    plan = read_json(state / "plan.json")
    verify_plan(plan)
    settings = read_json(state / "settings.json")
    ledger = history(state)
    spent, pending = totals(ledger)
    recovered = _find_recovery(ledger)
    finished = _find_receipt(ledger, "train", "complete")
    report = {
        "schema": SCHEMA,
        "plan_sha256": sha256_file(state / "plan.json"),
        "lineage_sha256": plan["lineage_sha256"],
        "total_steps": plan["exposure"]["total_steps"],
        "scored_tokens": plan["exposure"]["scored_tokens"],
        "spent_usd": spent / 1_000_000,
        "pending_usd": pending / 1_000_000,
        "external_usd": settings["external_microusd"] / 1_000_000,
        "sft_cap_usd": settings["sft_cap_microusd"] / 1_000_000,
        "campaign_cap_usd": settings["campaign_cap_microusd"] / 1_000_000,
        "latest_recovery": recovered,
        "completion": finished,
        "attempts": [
            {
                "attempt": q["attempt"],
                "mode": q["mode"],
                "status": "pending" if r is None else r["status"],
                "liability_usd": (
                    q["authorized_microusd"] if r is None else r["charged_microusd"]
                )
                / 1_000_000,
            }
            for q, r in ledger
        ],
    }
    if attempt is not None:
        report["remote"] = live_cursor(attempt)
    return report


def launch(state: Path, request: Record) -> Record:
    local = _state_attempt(state, request["attempt"])
    local.mkdir(parents=True, exist_ok=False)
    write_once(local / "request.json", request)
    print(json.dumps({"launching": request}, sort_keys=True), flush=True)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "run",
            "--quiet",
            "--timestamps",
            "--name",
            app_name(request["attempt"]),
            "-m",
            "tmp.sft10.train.modal_v10::dispatch",
            "--state",
            str(state),
            "--attempt",
            request["attempt"],
        ],
        check=False,
    )
    write_once(
        local / "controller_exit.json",
        {
            "schema": SCHEMA,
            "attempt": request["attempt"],
            "exited_unix": time.time(),
            "returncode": completed.returncode,
        },
    )
    return settle(state, request["attempt"])


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description="One-pass Hopper CD2 V10 continuation controller"
    )
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare_args = sub.add_parser(
        "prepare", help="Fully verify local packed data and freeze its training plan"
    )
    prepare_args.add_argument("--build", type=Path, required=True)
    prepare_args.add_argument("--sft-cap", type=float, default=10.0)
    prepare_args.add_argument("--campaign-cap", type=float, default=10.0)
    prepare_args.add_argument("--external-usd", type=float, default=0.0)
    prepare_args.add_argument("--min-scored", type=int, default=100_000_000)
    prepare_args.add_argument("--max-scored", type=int, default=120_000_000)
    for action in ("quote", "launch"):
        command = sub.add_parser(
            action,
            help=f"{action.capitalize()} one publication, calibration or training attempt",
        )
        command.add_argument("mode", choices=("publish", "calibrate", "train"))
        command.add_argument("--attempt", required=True)
        command.add_argument("--plan-sha256", required=True)
        command.add_argument("--segment-steps", type=int)
    settled = sub.add_parser(
        "settle",
        help="Reconcile costs and recover a durable boundary after app teardown",
    )
    settled.add_argument("--attempt", required=True)
    status = sub.add_parser("status", help="Read local training progress and spending")
    status.add_argument(
        "--live-attempt",
        help="Also read an attempt's small telemetry records from aro-runs",
    )
    args = parser.parse_args()
    state = args.state.resolve()
    if args.action == "status":
        result = report(state, args.live_attempt)
    else:
        with locked(state):
            result = _dispatch_control(state, args)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if result.get("status") in {
        "failed_validation",
        "failed_publication",
        "failed_no_claim",
    }:
        raise SystemExit(1)


def _dispatch_control(state: Path, args: argparse.Namespace) -> Record:
    if args.action == "prepare":
        return prepare(
            state,
            args.build,
            sft_cap=args.sft_cap,
            campaign_cap=args.campaign_cap,
            external=args.external_usd,
            minimum=args.min_scored,
            maximum=args.max_scored,
        )
    if args.action in {"launch", "quote"}:
        request = make_request(
            state,
            args.mode,
            args.attempt,
            args.plan_sha256,
            args.segment_steps,
            now=time.time(),
        )
        return launch(state, request) if args.action == "launch" else request
    if args.action == "settle":
        return settle(state, args.attempt)
    fail("Unknown V10 controller action")


if __name__ == "__main__":
    main()
