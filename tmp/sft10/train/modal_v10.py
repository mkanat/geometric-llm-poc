"""Ephemeral V10-only Modal entry point. Invoke through the local budget controller."""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
import torch

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train import modal_train as mt
from aro.train.posttrain_worker import _verified_probe_panel
from tmp.sft10.train.contract import (
    BASE_PATH,
    BASE_SHA,
    BUILD,
    CAMPAIGN,
    GPU,
    PROBE_SHA,
    ROOT,
    RUN_FILES,
    SCHEMA,
    TOK_SHA,
    WORLD_SIZE,
    Record,
    attempt_id,
    attempt_relpath,
    checked_plan,
    fail,
    pack_files,
    read_json,
    validate_build,
    verify_plan,
    write_once,
)
from tmp.sft10.train.receipts import (
    CHECKPOINT_HEADROOM,
    DISPATCH_MARGIN,
    MAX_REMOTE_SECONDS,
    verify_request,
)

# The image already has the exact source roster. The enclosing tmp namespace
# also contains review material and must stay outside the entry-point mount.
app = modal.App(CAMPAIGN, include_source=False)
_DATA = modal.Volume.from_name(mt.DATA_VOLUME_NAME, version=2)
_RUNS = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, version=2)
_RUNS_PATH = Path(mt.REMOTE_RUNS_MOUNT)


def _ignore_local_mount(path: Path) -> bool:
    return len(path.parts) != 1 or path.name not in RUN_FILES


_IMAGE = mt.build_modal_image().add_local_python_source(
    "tmp.sft10.train", ignore=_ignore_local_mount
)
_VOLUMES = {
    mt.REMOTE_DATA_MOUNT: _DATA.with_mount_options(read_only=True),
    mt.REMOTE_RUNS_MOUNT: _RUNS,
}


def _claim(request: Record) -> tuple[Path, Record]:
    os.umask(0o077)
    _RUNS.reload()
    plan = checked_plan(_RUNS_PATH, request["plan_file_sha256"])
    verify_request(request, plan, request["plan_file_sha256"], current_time=time.time())
    authorization = _RUNS_PATH / ROOT / "authorization.json"
    reservation = _RUNS_PATH / ROOT / "reservations" / f"{request['attempt']}.json"
    if (
        sha256_file(authorization) != request["authorization_sha256"]
        or read_json(authorization)["plan_file_sha256"] != request["plan_file_sha256"]
        or read_json(reservation) != request
    ):
        fail("V10 worker has no matching committed spending reservation")
    attempt = _RUNS_PATH / attempt_relpath(request["attempt"])
    attempt.mkdir(parents=True, exist_ok=False)
    write_once(attempt / "request.json", request)
    write_once(
        attempt / "claim.json",
        {
            "schema": SCHEMA,
            "attempt": request["attempt"],
            "request_sha256": stable_json_sha256(request),
            "timestamp_unix": time.time(),
            "function_call_id": modal.current_function_call_id(),
            "input_id": modal.current_input_id(),
        },
    )
    _RUNS.commit()
    print(
        f"V10 dispatch claimed {request['attempt']} {stable_json_sha256(request)}",
        flush=True,
    )
    return attempt, plan


@app.function(
    image=_IMAGE,
    cpu=4,
    memory=16_384,
    timeout=900,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    volumes=_VOLUMES,
)
def verify_publication(request: Record) -> Record:
    torch.set_num_threads(4)
    attempt, plan = _claim(request)
    try:
        if request["mode"] != "publish":
            fail("The CPU verifier accepts publication requests only")
        validate_build(_RUNS_PATH / BUILD, plan, full=True)
        if (
            sha256_file(_RUNS_PATH / BASE_PATH) != BASE_SHA
            or sha256_file(Path(plan["tokenizer_path"])) != TOK_SHA
        ):
            fail(
                "The mounted cooled parent or B01 tokenizer differs from the frozen identity"
            )
        _verified_probe_panel(Path(plan["tokenizer_path"]), TOK_SHA, PROBE_SHA)
        evidence = {
            "schema": SCHEMA,
            "verified": True,
            "plan_file_sha256": request["plan_file_sha256"],
            "lineage_sha256": plan["lineage_sha256"],
            "manifest_sha256": plan["exposure"]["manifest_sha256"],
            "parent_sha256": BASE_SHA,
            "tokenizer_sha256": TOK_SHA,
            "probe_sha256": PROBE_SHA,
            "file_count": len(plan["files"]),
            "exposure": {
                key: plan["exposure"][key]
                for key in ("windows", "total_steps", "scored_tokens")
            },
        }
        write_once(_RUNS_PATH / ROOT / "publication.json", evidence)
        result = {
            **evidence,
            "attempt": request["attempt"],
            "request_sha256": stable_json_sha256(request),
            "publication_sha256": sha256_file(_RUNS_PATH / ROOT / "publication.json"),
        }
        write_once(attempt / "worker_result.json", result)
        return result
    finally:
        _RUNS.commit()


def _checkpoint_ready(attempt: Path) -> tuple[bool, Record | None]:
    path = attempt / "latest_boundary.json"
    if not path.is_file():
        return True, None
    pointer = read_json(path)
    snapshot = pointer["snapshot"]
    milestone = (
        attempt
        / "milestones"
        / f"{snapshot['step']:06d}_{snapshot['sft_segment_id']}.json"
    )
    ready = (
        milestone.is_file()
        and read_json(milestone)["resume_sha256"] == pointer["resume_sha256"]
    )
    return ready, snapshot if ready else None


def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def _announce_progress(snapshot: Record | None, last_step: int) -> int:
    if snapshot is None:
        return last_step
    step = snapshot["step"]
    if step != last_step:
        print(
            f"V10 durable step {step}: {snapshot['consumed_tokens']} packed positions, "
            f"{snapshot['scored_tokens']} scored targets",
            flush=True,
        )
    return step


def _torchrun(request: Record, attempt: Path, started_unix: float) -> Record:
    effective_stop = (
        min(
            started_unix + request["timeout_seconds"],
            request["hard_stop_unix"],
        )
        - CHECKPOINT_HEADROOM
    )
    if time.time() >= effective_stop:
        fail("V10 worker reached its last safe start before torchrun")
    runtime_env = {
        **os.environ,
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TORCHINDUCTOR_COMPILE_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "ARO_V10_STOP_UNIX": str(effective_stop),
    }
    with tempfile.TemporaryDirectory(prefix="aro-v10-torchrun-") as scratch:
        spec = Path(scratch) / "spec.json"
        result = Path(scratch) / "result.json"
        atomic_write_json(spec, request)
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={WORLD_SIZE}",
            "--max-restarts=0",
            "--virtual-local-rank",
            "-m",
            "tmp.sft10.train.worker",
            "--spec",
            str(spec),
            "--result-out",
            str(result),
        ]
        with subprocess.Popen(cmd, env=runtime_env, start_new_session=True) as process:
            try:
                last_marker = 0
                last_step = request["start_step"]
                last_tail = 0
                last_commit = time.monotonic()
                while True:
                    try:
                        return_code = process.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        marker = max(
                            _mtime(attempt / "telemetry.json"),
                            _mtime(attempt / "latest_boundary.json"),
                        )
                        tail = _mtime(attempt / "telemetry.jsonl")
                        flush_tail = (
                            tail > last_tail and time.monotonic() - last_commit >= 60
                        )
                        if marker > last_marker or flush_tail:
                            ready, snapshot = _checkpoint_ready(attempt)
                            if ready:
                                _RUNS.commit()
                                last_step = _announce_progress(snapshot, last_step)
                                last_marker = marker
                                last_tail = tail
                                last_commit = time.monotonic()
                if return_code:
                    raise subprocess.CalledProcessError(return_code, cmd)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
        return read_json(result)


@app.function(
    image=_IMAGE,
    gpu=GPU,
    cpu=WORLD_SIZE * 4,
    memory=WORLD_SIZE * 16_384,
    timeout=MAX_REMOTE_SECONDS,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    volumes=_VOLUMES,
)
def train_segment(request: Record) -> Record:
    started_unix = time.time()
    attempt, _ = _claim(request)
    try:
        if request["mode"] not in {"train", "calibrate"}:
            fail("The GPU worker accepts optimizer requests only")
        return _torchrun(request, attempt, started_unix)
    finally:
        _RUNS.commit()


def remote_hash(relative: str) -> str | None:
    digest = hashlib.sha256()
    try:
        for chunk in _RUNS.read_file("/" + relative):
            digest.update(chunk)
    except FileNotFoundError:
        return None
    return digest.hexdigest()


def upload_once(local: Path, relative: str) -> None:
    expected = sha256_file(local)
    current = remote_hash(relative)
    if current is None:
        with _RUNS.batch_upload(force=False) as uploads:
            uploads.put_file(local, "/" + relative)
        current = remote_hash(relative)
    if current != expected:
        fail(f"Existing aro-runs file differs at {relative}")


def _upload_release(build: Path, plan_path: Path, plan: Record) -> None:
    files = pack_files(build)
    if files != plan["files"]:
        fail("The local packed release changed after plan review")
    missing: list[str] = []
    for name, expected in files.items():
        if name == "COMPLETE.json":
            continue
        current = remote_hash(f"{BUILD}/{name}")
        if current is None:
            missing.append(name)
        elif current != expected:
            fail(f"Existing immutable release file changed at {name}")
    if missing:
        with _RUNS.batch_upload(force=False) as uploads:
            for name in missing:
                uploads.put_file(build / name, f"/{BUILD}/{name}")
    upload_once(build / "COMPLETE.json", f"{BUILD}/COMPLETE.json")
    upload_once(plan_path, f"{ROOT}/plan.json")


def _sync_prior_attempts(state: Path, attempt: str) -> None:
    from tmp.sft10.train.control import _charge, history, totals

    ledger = history(state)
    current = [q for q, r in ledger if q["attempt"] == attempt and r is None]
    prior = [(q, r) for q, r in ledger if q["attempt"] != attempt]
    if len(current) != 1 or any(r is None for _, r in prior):
        fail("The local V10 controller has conflicting outstanding spending")
    spent, pending = totals(ledger)
    limits = read_json(state / "authorization.json")
    request = current[0]
    if request["authorized_microusd"] != _charge(
        request["timeout_seconds"] + DISPATCH_MARGIN, request["mode"]
    ):
        fail("The recorded V10 reservation does not cover its authorized Modal timeout")
    if (
        spent + pending + current[0]["remaining_forecast_microusd"]
        > limits["sft_cap_microusd"]
        or spent
        + pending
        + current[0]["remaining_forecast_microusd"]
        + limits["external_microusd"]
        > limits["campaign_cap_microusd"]
    ):
        fail("The exact reserved dispatch exceeds the campaign authorization")
    prefix = f"{ROOT}/reservations/"
    try:
        remote = _RUNS.listdir(prefix[:-1], recursive=False)
    except FileNotFoundError, modal.exception.NotFoundError:
        remote = []
    known = {f"{prefix}{q['attempt']}.json" for q, _ in ledger}
    if any(entry.path.lstrip("/") not in known for entry in remote):
        fail(
            "The remote campaign knows of a reservation missing from this local ledger"
        )
    for request, _ in prior:
        old = request["attempt"]
        local = state / "attempts" / old
        upload_once(local / "request.json", f"{prefix}{old}.json")
        upload_once(local / "settlement.json", f"{ROOT}/settlements/{old}.json")


@app.local_entrypoint()
def dispatch(state: str, attempt: str) -> None:
    """Load the host's existing reservation and issue one synchronous bounded function call."""
    os.umask(0o077)
    folder = Path(state)
    local = folder / "attempts" / attempt_id(attempt)
    request = read_json(local / "request.json")
    plan_path = folder / "plan.json"
    plan = read_json(plan_path)
    verify_plan(plan)
    verify_request(request, plan, sha256_file(plan_path), current_time=time.time())
    if request["attempt"] != attempt or (local / "launch.json").exists():
        fail("V10 attempt was already launched or does not match its reservation")
    if app.app_id is None:
        fail("V10 launch requires an ephemeral Modal app ID")
    started = time.time()
    write_once(
        local / "launch.json",
        {
            "schema": SCHEMA,
            "attempt": attempt,
            "app_id": app.app_id,
            "request_sha256": stable_json_sha256(request),
            "started_at_unix": started,
        },
    )
    try:
        authorization = folder / "authorization.json"
        if sha256_file(authorization) != request["authorization_sha256"]:
            fail("Local campaign spending authorization changed")
        upload_once(authorization, f"{ROOT}/authorization.json")
        _sync_prior_attempts(folder, attempt)
        upload_once(local / "request.json", f"{ROOT}/reservations/{attempt}.json")
        if request["mode"] == "publish":
            build = Path(read_json(folder / "settings.json")["build"])
            _upload_release(build, plan_path, plan)
            fn = verify_publication
        else:
            fn = train_segment
        result = fn.with_options(timeout=request["timeout_seconds"]).remote(request)
        write_once(local / "returned.json", result)
        print(
            f"V10 {attempt} returned after {time.time() - started:.1f} seconds",
            flush=True,
        )
    finally:
        write_once(
            local / "launch_finished.json",
            {
                "schema": SCHEMA,
                "attempt": attempt,
                "app_id": app.app_id,
                "request_sha256": stable_json_sha256(request),
                "ended_at_unix": time.time(),
            },
        )
