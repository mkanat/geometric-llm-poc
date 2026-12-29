"""Publish a reviewed CD2 release and dispatch one bounded ephemeral worker at a time.

Use the cd2 entry point through modal run. After the app has exited, confirm
teardown and settle the attempt locally before issuing the next request.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast
lazy from collections.abc import Generator

import modal

from aro.data.benchmark_registry import (
    DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH,
    load_verified_posttrain_suite,
    stable_json_sha256,
)
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train import modal_train as mt
from aro.train import posttrain_admission as admission
from aro.train.posttrain_campaign import (
    CAMPAIGN_DIR,
    CampaignLedger,
    Charge,
    h100_cost,
    sandbox_cost,
    to_micros,
)
from aro.train.posttrain_dispatch import History, Review
from aro.train.posttrain_public_eval import (
    PUBLIC_GATE_TASK_SHAS,
    evaluate_public_release_gate,
)
from aro.train.posttrain_retention import pinned_public_items, public_case_counts
from aro.train.public_eval import CACHE_DIR
from tools.modal_posttrain import app, run_modal_posttrain_worker

if TYPE_CHECKING:
    from typing import Protocol

    from aro.train.posttrain_campaign import Quote

    class _Uploads(Protocol):
        def put_file(self, local_file: Path, remote_path: str, /) -> None: ...


type Record = dict[str, object]
_RUNS = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, version=2)
_DATA = modal.Volume.from_name(mt.DATA_VOLUME_NAME, version=2)
_LEDGER = f"{CAMPAIGN_DIR}/ledger.json"
_PUBLISH_TIMEOUT = 600
_PUBLISH_RATE = 2 * 0.0000131 + 8 * 0.00000222


def _read(file: Path) -> Record:
    return cast("Record", json.loads(file.read_bytes()))


def controller_identity() -> str:
    """Bind the host entry point and the remote parent of torchrun to independent review."""
    folder = Path(__file__).parent
    return stable_json_sha256({
        name: sha256_file(folder / name)
        for name in ("modal_cd2_sft.py", "modal_posttrain.py")
    })


@contextmanager
def _exclusive(root: Path) -> Generator[None]:
    directory = root / CAMPAIGN_DIR
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "controller.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _remote(path: str) -> bytes | None:
    try:
        return b"".join(_RUNS.read_file(path))
    except FileNotFoundError:
        return None


def _publish_once(local: Path, relative: str) -> None:
    content = _remote(relative)
    if content is None:
        with _RUNS.batch_upload(force=False) as uploads:
            cast("_Uploads", uploads).put_file(local, "/" + relative)
        content = _remote(relative)
    if content != local.read_bytes():
        raise ValueError(f"Existing volume content differs for {relative}")


def _sync(root: Path, ledger: CampaignLedger) -> None:
    """Advance only an exact subset of the local ledger. Keep every immutable snapshot."""
    old = _remote(_LEDGER)
    if old is not None:
        saved = CampaignLedger.from_payload(cast("Record", json.loads(old)))
        if set(saved.merge(ledger).attempts) != set(ledger.attempts):
            raise ValueError("Remote ledger has additional history")
    _ = ledger.save(root / _LEDGER)
    current = root / _LEDGER
    key = sha256_file(current)
    _publish_once(current, f"{CAMPAIGN_DIR}/history/{key}.json")
    if _remote(_LEDGER) != old:
        raise ValueError("Ledger changed during upload")
    if current.read_bytes() != old:
        with _RUNS.batch_upload(force=old is not None) as uploads:
            cast("_Uploads", uploads).put_file(current, "/" + _LEDGER)
    if _remote(_LEDGER) != current.read_bytes():
        raise ValueError("Remote ledger failed readback")


@app.function(
    image=mt.build_modal_image(), cpu=2, memory=8192, timeout=_PUBLISH_TIMEOUT,
    retries=0, min_containers=0, max_containers=1, scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _DATA.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _RUNS.with_mount_options(read_only=True),
    },
)
def verify_publication(build_id: str, expected: Record, approval: str) -> Record:  # pragma: no cover
    """Hash the immutable volume and matched controls on CPU before spending on GPU workers."""
    _RUNS.reload()
    _DATA.reload()
    base = Path(mt.REMOTE_RUNS_MOUNT)
    folder = base / admission.publication_path(build_id, approval)
    review = Review.verified(folder)
    if review.identity != expected or review.approval_sha256 != approval:
        raise ValueError("Publication differs from approved local release")
    for path, digest in (
        (base / admission.BASE_PATH, admission.BASE_SHA), (base / admission.V4_PATH, admission.V4_SHA),
        (base / admission.V5_PATH, admission.V5_SHA), (Path(admission.TOKENIZER), admission.TOK_SHA),
    ):
        if sha256_file(path) != digest:
            raise ValueError(f"Incorrect CD2 volume artifact {path.name}")
    public = Path(mt.REMOTE_DATA_MOUNT) / DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH
    for task, digest in PUBLIC_GATE_TASK_SHAS.items():
        if load_verified_posttrain_suite(public, task)[1] != digest:
            raise ValueError(f"Public verification failed for {task}")
    for task in public_case_counts():
        _ = pinned_public_items(CACHE_DIR / f"{task}.json", task)
    return {"approval_sha256": approval, "release": review.identity, "controls": True}


def _prepare_publication(
    build: Path, review: Review, ledger: CampaignLedger, attempt: str,
) -> tuple[Record, CampaignLedger]:
    if build.name != review.identity["build_id"] or not build.name.startswith("pt_cd2_v9_"):
        raise ValueError("Incorrect release directory")
    files = {
        p.relative_to(build).as_posix(): sha256_file(p)
        for p in sorted(build.rglob("*")) if p.is_file() and not p.is_symlink()
    }
    if any(p.is_symlink() for p in build.rglob("*")) or "admission/approval.json" not in files:
        raise ValueError("Expected a self-contained approved publication")
    request: Record = {
        "campaign_job": "publish", "campaign_attempt": attempt, "approval_sha256": review.approval_sha256,
        "build_id": build.name, "files": files,
    }
    charge = Charge(attempt, "build", stable_json_sha256(request), to_micros((_PUBLISH_TIMEOUT + 30) * _PUBLISH_RATE))
    return request, ledger.reserve(charge, {})


def _upload_release(build: Path, request: Record) -> None:
    prefix = admission.publication_path(build.name, request["approval_sha256"])
    files = cast("dict[str, str]", request["files"])
    try:
        entries = _RUNS.listdir(prefix, recursive=True)
    except (modal.exception.NotFoundError, FileNotFoundError):
        entries = []
    existing = {e.path.lstrip("/") for e in entries}
    missing: list[str] = []
    for name, digest in files.items():
        if sha256_file(build / name) != digest:
            raise ValueError("Release changed during upload")
        if f"{prefix}/{name}" not in existing:
            missing.append(name)
    if missing:
        with _RUNS.batch_upload(force=False) as uploads:
            for name in missing:
                cast("_Uploads", uploads).put_file(build / name, f"/{prefix}/{name}")


def _worker(request: Record, quote: Quote) -> Record:
    fn = run_modal_posttrain_worker.with_options(
        gpu=str(request["gpu"]), cpu=4.0 * quote.ranks, memory=16_384 * quote.ranks, timeout=quote.timeout,
    )
    return fn.remote(request, world_size=quote.ranks)


def _publication_check(root: Path, ledger: CampaignLedger, review: Review) -> None:
    for charge in ledger.attempts:
        if charge.phase != "build" or charge.incurred is None:
            continue
        folder = root / admission.attempt_path(charge.attempt)
        path = folder / "settlement.json"
        if not path.is_file() or sha256_file(path) != charge.receipt_sha256:
            continue
        settlement = _read(path)
        if settlement.get("status") != "complete" or settlement.get("approval_sha256") != review.approval_sha256:
            continue
        result = folder / "publication.json"
        if (
            settlement.get("publication_sha256") == sha256_file(result)
            and _read(result) == {"controls": True, "approval_sha256": review.approval_sha256, "release": review.identity}
        ):
            return
    raise ValueError("Missing paid CPU publication readback for this approval")


def execute(root: Path, build: Path, job: str, attempt: str) -> None:
    """Stage one immutable request and retain the remote outcome under the controller lock."""
    directory = root / admission.attempt_path(attempt)
    if directory.exists():
        raise ValueError("Controller refuses to reuse an attempt ID")
    ledger = CampaignLedger.read(root / _LEDGER)
    review = Review.verified(build)
    reviewer = _read(build / "admission/reviewer.json")
    if reviewer.get("controller_sha256") != controller_identity():
        raise ValueError("Controller changed since independent review")
    quote = None
    if job == "publish":
        request, pending = _prepare_publication(build, review, ledger, attempt)
    else:
        _publication_check(root, ledger, review)
        dispatch = History.read(root, ledger, review).prepare(job, attempt, time.time())
        request, pending, quote = dispatch.request, dispatch.pending, dispatch.quote
        if job in {"locked", "public-v5", "public-candidate"}:
            path = f"{CAMPAIGN_DIR}/selected.json"
            admission.verify_selection(root, build, ledger, request)
            _publish_once(root / path, path)
    directory.mkdir(parents=True, exist_ok=False)
    _ = atomic_write_json(directory / "request.json", request)
    timing: Record = {
        "app": app.app_id, "request_sha256": stable_json_sha256(request), "staged": time.time(),
        "attempt": attempt, "job": job, "status": "staging",
    }
    _ = atomic_write_json(directory / "timing.json", timing)
    # A local reservation must survive errors even before the first volume write.
    _ = pending.save(root / _LEDGER)
    _sync(root, pending)
    if job == "publish":
        _upload_release(build, request)
        _publish_once(directory / "request.json", f"{admission.attempt_path(attempt)}/request.json")
    else:
        if quote is None:
            raise ValueError("Missing quote for worker")
        admission.validate_ticket(request, pending, quote.ranks, now=time.time())
    timeout = _PUBLISH_TIMEOUT if quote is None else quote.timeout
    timing.update({"started": time.time(), "status": "requested", "timeout": timeout})
    _ = atomic_write_json(directory / "timing.json", timing)
    start = time.monotonic()
    try:
        if quote is None:
            result = verify_publication.remote(build.name, review.identity, review.approval_sha256)
        else:
            result = _worker(request, quote)
    finally:
        timing.update({"ended": time.time(), "seconds": time.monotonic() - start, "status": "returned_or_failed"})
        _ = atomic_write_json(directory / "timing.json", timing)
    key = "publication.json" if quote is None else "response.json"
    _ = atomic_write_json(directory / key, result)
    timing.update({"status": "returned", "response_sha256": stable_json_sha256(result)})
    _ = atomic_write_json(directory / "timing.json", timing)


@app.local_entrypoint()
def cd2(root: str, build: str, job: str, attempt: str) -> None:  # pragma: no cover
    """Run one reviewed publication, calibration, SFT segment or assessment."""
    _ = os.umask(0o077)
    mirror = Path(root).resolve(strict=True)
    with _exclusive(mirror):
        execute(mirror, Path(build).resolve(strict=True), job, attempt)


def _copy_from_volume(directory: Path, prefix: str, name: str, digest: str | None = None) -> str | None:
    content = _remote(f"{prefix}/{name}")
    if content is None:
        if digest:
            raise ValueError(f"Missing committed artifact {name}")
        return None
    file = directory / name
    if file.exists() and file.read_bytes() != content:
        raise ValueError(f"Volume and local artifact differ for {name}")
    if not file.exists():
        tmp = file.with_suffix(file.suffix + ".partial")
        _ = tmp.write_bytes(content)
        _ = tmp.replace(file)
    actual = sha256_file(file)
    if digest and digest != actual:
        raise ValueError(f"Mismatched committed artifact {name}")
    return actual


def _check_teardown(directory: Path) -> str:
    check = subprocess.run(
        [sys.executable, "-m", "modal", "container", "list", "--json"], check=True, capture_output=True,
    )
    if json.loads(check.stdout) != []:
        raise ValueError("Wait for all containers to stop before settlement")
    return atomic_write_json(directory / "teardown.json", [])


def _measured_cost(charge: Charge, timing: Record, result: Record) -> int:
    if timing.get("status") != "returned" or not result:
        return charge.authorized
    elapsed = max(float(str(timing["seconds"])), float(str(result.get("elapsed_s", 0)))) + 4.0
    if charge.phase == "build":
        return to_micros(elapsed * _PUBLISH_RATE)
    ranks = 4 if timing["job"] in {"sft", "calibrate-sft"} else 1
    # Sum over workers. Independent, potentially overlapping sandbox wall times are already aggregated.
    if ranks == 1 and "sandbox_wall_s" not in result:
        raise ValueError("Missing sandbox cost evidence")
    return h100_cost(elapsed, ranks) + sandbox_cost(float(str(result.get("sandbox_wall_s", 0))))


def _remote_hash(name: str) -> str | None:
    """Stream large checkpoint bytes without loading or deserializing them."""
    digest = hashlib.sha256()
    try:
        for chunk in _RUNS.read_file(name):
            digest.update(chunk)
    except FileNotFoundError:
        return None
    return digest.hexdigest()


def _recovery_candidate(log: Record, request: Record, pointer: Record, prefix: str) -> bool:
    """Only a final save can support completion without the worker response."""
    snap = cast("Record", pointer["snapshot"])
    step, segment = int(str(snap["step"])), str(snap["sft_segment_id"])
    total = int(str(request["total_steps"]))
    statuses = {"complete"} if step == total else {"in_progress", "measured", "committed"}
    if log.get("failure") or log.get("status") not in statuses:
        return False
    if snap["stage"] != "sft" or request["stage"] != "sft" or pointer["path_base"] != "runs_root":
        return False
    if (
        not re.fullmatch(r"[a-f0-9]{32}", segment) or segment != log["segment_id"]
        or not int(str(request["start_step"])) < step <= total
        or snap["lineage_sha256"] != request["lineage_sha256"]
    ):
        return False
    return (
        pointer["resume_path"] == f"{prefix}/resume_step_{step:06d}.pt"
        and pointer["infer_path"] == f"{prefix}/checkpoint_step_{step:06d}.pt"
    )


def _copy_final_probes(directory: Path, prefix: str, log: Record) -> None:
    folder = f"probes/{log['segment_id']}"
    (directory / folder).mkdir(parents=True, exist_ok=True)
    if not _copy_from_volume(directory, prefix, f"{folder}/panel.json"):
        raise ValueError("Missing final SFT probe panel")
    for entry in cast("list[Record]", log["probe_reports"]):
        name = f"{folder}/probe_{int(str(entry['step'])):06d}.json"
        _ = _copy_from_volume(directory, prefix, name, str(entry["sha256"]))


def _recover_interrupted(directory: Path, prefix: str, settlement: Record) -> None:
    """Read back a committed save after teardown without re-running training."""
    if settlement.get("telemetry_sha256") and _read(directory / "telemetry.json").get("status") == "complete":
        settlement["status"] = "unreconciled_final"
    if not all(settlement.get(k) for k in ("teardown_verified", "latest_boundary_sha256", "telemetry_sha256")):
        return
    log = _read(directory / "telemetry.json")
    request = _read(directory / "request.json")
    pointer = _read(directory / "latest_boundary.json")
    if not _recovery_candidate(log, request, pointer, prefix):
        return
    snap = cast("Record", pointer["snapshot"])
    step, segment = int(str(snap["step"])), str(snap["sft_segment_id"])
    resume, infer = f"resume_step_{step:06d}.pt", f"checkpoint_step_{step:06d}.pt"
    meta = f"resume_step_{step:06d}.meta.json"
    milestone = f"milestones/{step:06d}_{segment}.json"
    (directory / "milestones").mkdir(exist_ok=True)
    sidecar = _copy_from_volume(directory, prefix, meta)
    receipt = _copy_from_volume(directory, prefix, milestone)
    if not sidecar or not receipt:
        return
    item, saved = _read(directory / meta), _read(directory / milestone)
    if item["snapshot"] != snap or item["infer_checkpoint"] != infer or item["resume_filename"] != resume:
        return
    final = step == request["total_steps"]
    if any(saved[k] != v for k, v in {
        "segment_id": segment, "attempt": directory.name, "status": "complete" if final else "committed",
        "cumulative": snap["sft_counters"], "scheduled_steps": request["total_steps"],
        "resume_sha256": item["resume_sha256"], "inference_sha256": item["infer_sha256"],
    }.items()):
        return
    for name, field in ((resume, "resume_sha256"), (infer, "infer_sha256")):
        if not item[field] or item[field] != pointer[field] or _remote_hash(f"{prefix}/{name}") != item[field]:
            return
    # Retain the full charge. Admission rechecks the exact schedule and lineage.
    settlement.update({"sidecar_sha256": sidecar, "milestone_sha256": receipt})
    if final:
        _copy_final_probes(directory, prefix, log)
        admission.verify_recovered_final(directory, request, pointer, settlement)
        settlement.update({"status": "complete", "recovered_final": True})
    else:
        settlement["status"] = "interrupted"


def _read_worker(  # noqa: PLR0912
    directory: Path, charge: Charge, timing: Record, settlement: Record,
) -> Record:
    prefix = admission.attempt_path(charge.attempt)
    names = ("request", "worker_result", "telemetry", "latest_boundary", "calibration_receipt", "assessment")
    for name in names:
        digest = _copy_from_volume(directory, prefix, name + ".json")
        if digest:
            settlement[name + "_file_sha256" if name == "request" else name + "_sha256"] = digest
    if not settlement.get("worker_result_sha256"):
        if timing.get("status") == "returned":
            raise ValueError("Worker response without durable result")
        if charge.phase == "sft":
            _recover_interrupted(directory, prefix, settlement)
        return {}
    result = _read(directory / "worker_result.json")
    if (
        result["request_sha256"] != charge.request_sha256 or result["attempt"] != charge.attempt
        or (timing.get("status") == "returned" and timing.get("response_sha256") != stable_json_sha256(result))
    ):
        raise ValueError("Committed result differs from dispatched request or response")
    if charge.phase == "sft":
        reason = result.get("stopped_early_reason")
        if reason == "wall_clock_deadline_reached" and settlement.get("latest_boundary_sha256"):
            settlement["status"] = "interrupted"
        elif not reason and result.get("final_infer_sha256") and result.get("telemetry_sha256") == settlement.get("telemetry_sha256"):
            settlement["status"] = "complete"
    elif charge.phase == "calibration":
        if result.get("qualified") and settlement.get("calibration_receipt_sha256"):
            settlement["status"] = "complete"
    elif charge.phase == "eval":
        if _read(directory / "telemetry.json")["status"] != "complete" or not settlement.get("assessment_sha256"):
            raise ValueError("Unconfirmed assessment")
        _archive_evaluation(directory, prefix, result)
        settlement["status"] = "complete"
    return result


def _archive_evaluation(directory: Path, prefix: str, result: Record) -> None:
    if result.get("panel") == "public":
        _ = _copy_from_volume(directory, prefix, "public_report.json", str(result["public_report_sha256"]))
        _ = _copy_from_volume(directory, prefix, "predictions.jsonl.gz", str(result["predictions_sha256"]))
    elif result.get("panel") in {"transfer", "readiness"}:
        _ = _copy_from_volume(directory, prefix, "generations.json", str(result["generations_sha256"]))
    else:
        for name in ("baseline_report.json", "reference_report.json", "eval_report.json"):
            if not _copy_from_volume(directory, prefix, name):
                raise ValueError(f"Incomplete comparison {name}")
        if _read(directory / "request.json").get("eval_panel") == "dev":
            _ = _copy_from_volume(directory, prefix, "incumbent_report.json", str(result["incumbent_report_sha256"]))
            admission.verify_dev_incumbent(directory, result)


def _receipt(root: Path, charge: Charge) -> Record:
    directory = root / admission.attempt_path(charge.attempt)
    request = _read(directory / "request.json")
    timing = _read(directory / "timing.json")
    if (
        stable_json_sha256(request) != charge.request_sha256 or timing["attempt"] != charge.attempt
        or timing["request_sha256"] != charge.request_sha256 or timing["job"] != request["campaign_job"]
    ):
        raise ValueError("Cannot settle unbound attempt")
    staged = timing["status"] == "staging" and "started" not in timing
    if not staged and "ended" not in timing and (
        timing["status"] != "requested"
        or time.time() < float(str(timing["started"])) + int(str(timing["timeout"])) + 60
    ):
        raise ValueError("Cannot settle active attempt")
    settlement: Record = {
        "attempt": charge.attempt, "request_sha256": charge.request_sha256, "phase": charge.phase,
        "approval_sha256": request["approval_sha256"], "job": request["campaign_job"], "status": "failed",
        "timing_sha256": sha256_file(directory / "timing.json"), "teardown_verified": True,
        "teardown_sha256": _check_teardown(directory),
    }
    if staged:
        # The controller never entered the remote call. Keep the failed, single-use ID.
        settlement.update({"status": "undispatched", "incurred": 0})
        return settlement
    result: Record = {}
    if charge.phase == "build":
        if timing["status"] == "returned":
            filename = directory / "publication.json"
            result = _read(filename)
            if stable_json_sha256(result) != timing["response_sha256"]:
                raise ValueError("Publication response changed")
            settlement.update({"publication_sha256": sha256_file(filename), "status": "complete"})
    else:
        result = _read_worker(directory, charge, timing, settlement)
    settlement["incurred"] = _measured_cost(charge, timing, result)
    return settlement


def settle(root: Path, attempt: str) -> Record:
    """Use a separate local process to confirm teardown and reconcile the immutable result."""
    with _exclusive(root):
        path = admission.attempt_path(attempt) + "/settlement.json"
        ledger = CampaignLedger.read(root / _LEDGER)
        charge = next(c for c in ledger.attempts if c.attempt == attempt)
        if charge.incurred is not None:
            if charge.receipt_sha256 != sha256_file(root / path):
                raise ValueError("Changed final receipt")
            _sync(root, ledger)
            return _read(root / path)
        receipt = _receipt(root, charge)
        if (root / path).is_file() and _read(root / path) != receipt:
            raise ValueError("Changed pending settlement")
        digest = atomic_write_json(root / path, receipt)
        _publish_once(root / path, path)
        updated = ledger.settle(attempt, int(str(receipt["incurred"])), digest)
        _sync(root, updated)
        updated.check({})
        return receipt


def public_gate(root: Path, build: Path) -> Record:
    """Recompute the matched public gate offline. This never publishes or dispatches."""
    review = Review.verified(build)
    ledger = CampaignLedger.read(root / _LEDGER)
    done = History.read(root, ledger, review).completed
    selected = _read(root / CAMPAIGN_DIR / "selected.json")
    candidate = str(selected["checkpoint_sha256"])
    reports: dict[str, Record] = {}
    for arm, sha in (("candidate", candidate), ("v5", admission.V5_SHA)):
        request, report = admission.paid_public_report(
            root, ledger, done[f"public-{arm}"], approval=review.approval_sha256, checkpoint=sha,
        )
        if request["dev_attempt"] != done["dev"] or request["candidate_attempt"] != done["sft"]:
            raise ValueError("Public confirmation used another production or development attempt")
        admission.verify_selection(root, build, ledger, request)
        _, actual = admission.check_production_boundary(
            root, ledger, request, review.identity, attempt=done["sft"], final=True,
        )
        if candidate != actual:
            raise ValueError("Selected checkpoint differs from the production save")
        reports[arm] = report
    return evaluate_public_release_gate(
        reports["candidate"], expected_checkpoint_sha256=candidate,
        baseline_report=reports["v5"], expected_baseline_sha256=admission.V5_SHA,
    )


if __name__ == "__main__":  # pragma: no cover
    _ = os.umask(0o077)
    if len(sys.argv) != 4 or sys.argv[1] not in {"settle", "public-gate"}:
        raise SystemExit("Use modal run for dispatch, settle ROOT ATTEMPT after exit, or public-gate ROOT BUILD")
    mirror_root = Path(sys.argv[2]).resolve(strict=True)
    if sys.argv[1] == "public-gate":
        print(json.dumps(public_gate(mirror_root, Path(sys.argv[3]).resolve(strict=True)), indent=2))  # noqa: T201
    else:
        record = settle(mirror_root, sys.argv[3])
        print(record["attempt"], record["status"], record["incurred"])  # noqa: T201
