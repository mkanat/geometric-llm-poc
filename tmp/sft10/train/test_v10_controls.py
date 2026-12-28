"""Offline V10 controls. No workers, checkpoints from real training, or Modal network calls."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.chat_format import EOD_ID, IM_END_ID, PAD_ID
from aro.data.posttrain_data import (
    BucketStats,
    PostTrainManifest,
    _structural_verification_digest,
)
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train.posttrain_observability import SFT_DOMAINS, SftJournal, quarter_steps
from aro.train.posttrain_runner import make_posttrain_wsd
from aro.train.train_lm import wsd_lr
from tmp.sft10.train import contract, control, modal_v10, receipts, worker

_SHA = "a" * 64
_TIME = 1_798_452_000


def _release(
    root: Path,
    *,
    duplicate: bool = False,
    wrong_row_mask: bool = False,
    windows: int = 160,
) -> Path:
    build = root / contract.BUILD_ID
    shard = build / f"sft_L{contract.BUCKET}"
    shard.mkdir(parents=True)
    row = [EOD_ID, 400, 401, IM_END_ID, EOD_ID, 400, 402, 403, IM_END_ID, EOD_ID]
    size = contract.BUCKET + 1
    ids = np.asarray([row + [PAD_ID] * (size - len(row))] * windows, dtype="<u2")
    mask = np.isin(np.arange(size), [2, 3, 6, 7, 8])
    (shard / "ids.bin").write_bytes(ids.tobytes())
    (shard / "mask.bin").write_bytes(
        np.packbits(np.tile(mask, windows), bitorder="little").tobytes()
    )
    with (shard / "meta.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(windows):
            item = {
                "record_ids": [
                    f"fixture-{0 if duplicate else i}-first",
                    f"fixture-{i}-second",
                ],
                "domains": ["chat", "code"],
                "sources": ["fixture_chat", "fixture_code"],
                "record_scored_tokens": [1, 4] if wrong_row_mask else [2, 3],
                "used_positions": len(row) - 1,
                "scored_tokens": 5,
            }
            stream.write(json.dumps(item) + "\n")
    bucket = BucketStats(
        bucket_len=contract.BUCKET,
        num_windows=windows,
        used_positions=(len(row) - 1) * windows,
        total_positions=contract.BUCKET * windows,
        utilization=(len(row) - 1) / contract.BUCKET,
        scored_tokens=5 * windows,
        ids_sha256=sha256_file(shard / "ids.bin"),
        mask_sha256=sha256_file(shard / "mask.bin"),
        meta_sha256=sha256_file(shard / "meta.jsonl"),
    )
    exclusion = "b" * 64
    atomic_write_json(
        build / "eval_exclusions.json",
        {
            "fingerprints": [exclusion],
            "seed": contract.SEED,
            "cases_per_domain": 128,
        },
    )
    chat, code = (1, 4) if wrong_row_mask else (2, 3)
    manifest = PostTrainManifest(
        build_id=contract.BUILD_ID,
        tokenizer_sha256=contract.TOK_SHA,
        buckets={contract.BUCKET: bucket},
        domain_scored_tokens={"chat": chat * windows, "code": code * windows},
        unique_groups=2 * windows,
        dropped_duplicates=0,
        dropped_firewall=0,
        dropped_overlength=0,
        pref_pairs=0,
        pref_slot_len=contract.BUCKET,
        pref_ids_sha256="",
        pref_chosen_mask_sha256="",
        pref_rejected_mask_sha256="",
        assistant_header_ids=(400,),
        seed=contract.SEED,
        exclusion_sha256=contract.hash_bytes(exclusion.encode()),
        exclusion_cases_per_domain=128,
        scored_tokens_by_source={
            "fixture_chat": chat * windows,
            "fixture_code": code * windows,
        },
        total_records=2 * windows,
    )
    raw = json.loads(json.dumps(asdict(manifest)))
    manifest_sha = atomic_write_json(build / "manifest.json", raw)
    receipt_sha = atomic_write_json(build / "build_receipt.json", {"fixture": True})
    atomic_write_json(
        build / "COMPLETE.json",
        {
            "manifest_sha256": manifest_sha,
            "build_receipt_sha256": receipt_sha,
            "structural_verification_sha256": _structural_verification_digest(
                manifest_sha, raw
            ),
        },
    )
    return build


def test_packed_contract_shifts_one_token_and_counts_every_window(
    tmp_path: Path,
) -> None:
    build = _release(tmp_path)
    readback = contract.exposure(build, full=True)
    assert readback == contract.exposure(build, full=False)
    assert readback["windows"] == 160
    assert readback["scored_tokens"] == 800
    assert readback["records"] == 320
    assert readback["update_domain_tokens"] == [[64, 96, 0, 0, 0, 0]] * 5


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"wrong_row_mask": True}, "metadata disagrees with exact shifted masks"),
        ({"duplicate": True}, "occurs more than once"),
        ({"windows": 161}, "32-window batches"),
    ],
)
def test_release_rejects_wrong_record_counts_repeats_and_tail(
    tmp_path: Path, options: dict, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        contract.exposure(_release(tmp_path, **options), full=True)


def _plan(steps: int = 12) -> dict:
    total = 8 * steps
    data = {
        "manifest_sha256": _SHA,
        "manifest_exclusion_sha256": "b" * 64,
        "total_steps": steps,
        "records": steps * 32,
        "windows": steps * 32,
        "packed_positions": steps * contract.BATCH_POSITIONS,
        "scored_tokens": total,
        "domain_scored_tokens": {"chat": total},
        "source_scored_tokens": {"scripted_chat": total},
        "domain_order": list(SFT_DOMAINS),
        "update_domain_tokens": [[8, 0, 0, 0, 0, 0]] * steps,
    }
    plan = {
        **contract.RECIPE,
        "files": dict.fromkeys(contract._REQUIRED_FILES, _SHA),
        "exposure": data,
        "runtime_sha256": contract.runtime_sha256(),
    }
    return {**plan, "lineage_sha256": stable_json_sha256(plan)}


def _request(
    plan: dict,
    attempt: str,
    *,
    start: int = 0,
    end: int | None = None,
    mode: str = "train",
) -> dict:
    qualification = (
        {"attempt": "v10-calibration", "sha256": _SHA} if mode == "train" else None
    )
    return {
        "schema": contract.SCHEMA,
        "attempt": attempt,
        "attempt_relpath": contract.attempt_relpath(attempt),
        "mode": mode,
        "lineage_sha256": plan["lineage_sha256"],
        "plan_file_sha256": _SHA,
        "authorization_sha256": _SHA,
        "publication_sha256": _SHA if mode != "publish" else None,
        "start_step": start,
        "end_step": plan["exposure"]["total_steps"] if end is None else end,
        "hard_stop_unix": contract.DEADLINE,
        "created_unix": _TIME,
        "timeout_seconds": 300,
        "forecast_microusd": 1_000,
        "authorized_microusd": 2_000_000,
        "remaining_forecast_microusd": 0,
        "resume": None,
        "qualification": qualification,
    }


def _telemetry(
    prefix: Path, plan: dict, request: dict, step: int, monkeypatch, *, tail: int = 0
):
    prefix.mkdir(parents=True)
    panel = {"tests": "inert panel"}
    panel_sha = stable_json_sha256(panel)
    monkeypatch.setattr(receipts, "PROBE_SHA", panel_sha)
    lineage = {
        "parent": plan["parent_sha256"],
        "input": plan["exposure"]["manifest_sha256"],
        "corpus": plan["corpus_sha256"],
        "tokenizer": plan["tokenizer_sha256"],
        "lineage": plan["lineage_sha256"],
        "execution": plan["execution"],
        "probe": panel_sha,
    }
    total_steps = plan["exposure"]["total_steps"]
    journal = SftJournal(prefix, lineage, total_steps, 0, {}, "")
    probe_home = prefix / "probes" / journal.segment_id
    atomic_write_json(probe_home / "panel.json", panel)

    def add_probe(index: int) -> None:
        name = f"probe_{index:06d}.json"
        probe_sha = atomic_write_json(
            probe_home / name,
            {
                "step": index,
                "panel_sha256": panel_sha,
                "qualified": True,
                "sim": {
                    "scale_multiplier": 50.0,
                    "transform_sha256": dict.fromkeys(
                        ("rotation", "reflection", "translation"),
                        _SHA,
                    ),
                },
            },
        )
        journal.add_probe(
            {
                "step": index,
                "sha256": probe_sha,
                "path": name,
                "panel_sha256": panel_sha,
                "elapsed_s": 0.25,
                "warnings": [],
            }
        )

    add_probe(0)
    schedule = make_posttrain_wsd(contract.PEAK_LR, total_steps)
    opt = SimpleNamespace(
        param_groups=[{"name": "base", "lr": 0.0, "weight_decay": 0.01}]
    )
    rows = []
    for index in range(1, step + tail + 1):
        lr = wsd_lr(index - 1, schedule)
        opt.param_groups[0]["lr"] = lr
        metrics = {
            "clip_coefficient": 1.0,
            "scored_tokens": 8.0,
            "consumed_tokens": float(contract.BATCH_POSITIONS),
            "chat_tokens": 8.0,
            "chat_nll_sum": 4.0,
            **{
                f"{d}_{suffix}": 0.0
                for d in SFT_DOMAINS[1:]
                for suffix in ("tokens", "nll_sum")
            },
        }
        if index == 1:
            metrics["update_diagnostic_seconds"] = 0.4
        if index <= step:
            phase = "warmup" if index <= schedule.warmup_steps else "stable"
            if index > schedule.cooldown_start_step:
                phase = "cooldown"
            journal.update(index, metrics, phase, opt)
            if index in quarter_steps(total_steps):
                add_probe(index)
        rows.append(
            {
                "step": index,
                "stage": "sft",
                "segment_id": journal.segment_id,
                "stepped": True,
                "skipped_reason": None,
                "consumed_tokens": index * contract.BATCH_POSITIONS,
                "scored_tokens": index * 8,
                "global_count": 8.0,
                "lr": lr,
                "metrics": metrics,
                "loss": 0.5,
                "grad_norm": 0.3,
            }
        )
    (prefix / "telemetry.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    return journal


def _checkpoint(
    folder: Path, plan: dict, request: dict, step: int, journal: SftJournal
) -> None:
    resume = folder / f"resume_step_{step:06d}.pt"
    infer = folder / f"checkpoint_step_{step:06d}.pt"
    resume.write_bytes(f"mock optimizer checkpoint {step}".encode())
    infer.write_bytes(f"mock inference checkpoint {step}".encode())
    snap = {
        "stage": "sft",
        "step": step,
        "executed_steps": step,
        "scheduled_steps": step,
        "data_cursor": step,
        "policy_version": step,
        "scored_tokens": step * 8,
        "consumed_tokens": step * contract.BATCH_POSITIONS,
        "sft_segment_id": journal.segment_id,
        "sft_execution": contract.EXECUTION,
        "sft_probe_sha256": journal.lineage["probe"],
        "sft_counters": journal.cumulative,
        **{
            f"{key}_sha256": journal.lineage[key]
            for key in ("parent", "input", "corpus", "tokenizer", "lineage")
        },
    }
    atomic_write_json(
        resume.with_suffix(".meta.json"),
        {
            "snapshot": snap,
            "resume_filename": resume.name,
            "infer_checkpoint": infer.name,
            "resume_sha256": sha256_file(resume),
            "infer_sha256": sha256_file(infer),
        },
    )
    prefix = contract.attempt_relpath(request["attempt"])
    atomic_write_json(
        folder / "latest_boundary.json",
        {
            "path_base": "runs_root",
            "snapshot": snap,
            "resume_path": f"{prefix}/{resume.name}",
            "infer_path": f"{prefix}/{infer.name}",
            "resume_sha256": sha256_file(resume),
            "infer_sha256": sha256_file(infer),
        },
    )
    journal.persist(
        "complete" if step == plan["exposure"]["total_steps"] else "committed",
        checkpoint=sha256_file(resume),
        inference=sha256_file(infer),
    )


class _FixtureVolume:
    def __init__(self, root: Path) -> None:
        self.root = root

    def files(self, prefix: str) -> set[str]:
        folder = self.root / prefix
        return {
            p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
        }

    def archive(self, remote: str, path: Path) -> bool:
        mounted = self.root / remote
        if not mounted.is_file():
            return False
        data = mounted.read_bytes()
        if path.is_file():
            assert path.read_bytes() == data
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return True

    def hash(self, name: str) -> str | None:
        path = self.root / name
        return sha256_file(path) if path.is_file() else None

    def upload_once(self, local: Path, relative: str) -> None:
        path = self.root / relative
        if path.exists():
            assert path.read_bytes() == local.read_bytes()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(local.read_bytes())


def _interrupted_fixture(tmp_path: Path, monkeypatch, *, terminal: bool):
    plan = _plan()
    request = _request(plan, "v10-interrupted")
    mount = tmp_path / "mounted"
    remote = mount / contract.attempt_relpath(request["attempt"])
    step = 12 if terminal else 6
    journal = _telemetry(
        remote, plan, request, step, monkeypatch, tail=0 if terminal else 2
    )
    _checkpoint(remote, plan, request, step, journal)
    state = tmp_path / "state"
    local = state / "attempts" / request["attempt"]
    calibration = state / "attempts" / "v10-calibration" / "qualification.json"
    reference = receipts.replay_rows(
        receipts.step_rows(remote / "telemetry.jsonl"), 0, 4
    )
    request["qualification"]["sha256"] = atomic_write_json(
        calibration, {"first_four_updates": reference}
    )
    atomic_write_json(remote / "request.json", request)
    atomic_write_json(local / "request.json", request)
    return mount, state, remote, local, plan, request


def test_preemption_projects_exact_discarded_tail_and_recovers_older_milestone(
    tmp_path: Path, monkeypatch
) -> None:
    mount, state, remote, local, plan, request = _interrupted_fixture(
        tmp_path, monkeypatch, terminal=False
    )
    # A later pointer can be visible without its matching milestone on interruption.
    pointer = contract.read_json(remote / "latest_boundary.json")
    pointer["snapshot"]["step"] = 7
    atomic_write_json(remote / "latest_boundary.json", pointer)
    evidence = _FixtureVolume(mount)
    result = control._settle_artifacts(state, local, plan, request, evidence)
    assert result["status"] == "interrupted"
    ref = result["recovery"]
    assert (
        ref["step"],
        ref["observed_discarded_steps"],
        ref["observed_discarded_scored_tokens"],
    ) == (6, 2, 16)
    restart = _request(plan, "v10-resumed", start=6)
    restart["resume"] = ref
    receipts.verify_request(restart, plan, _SHA, current_time=_TIME)
    with worker.recovery(mount, plan, restart, primary=True) as (link, digest, tail):
        assert link.name == "resume_step_000006.pt"
        assert sha256_file(link) == ref["resume_sha256"]
        assert sha256_file(link.with_name("latest_boundary.json")) == digest
        exact = receipts.step_rows(remote / "telemetry.jsonl")[6:]
        receipts.assert_replay(exact, tail)
        exact[0]["loss"] += 0.0001
        with pytest.raises(ValueError, match="replay diverged"):
            receipts.assert_replay(exact, tail)
    assert contract.read_json(remote / "latest_boundary.json")["snapshot"]["step"] == 7


def test_durable_final_survives_lost_worker_response(
    tmp_path: Path, monkeypatch
) -> None:
    mount, state, remote, local, plan, request = _interrupted_fixture(
        tmp_path, monkeypatch, terminal=True
    )
    evidence = _FixtureVolume(mount)
    result = control._settle_artifacts(state, local, plan, request, evidence)
    completion = contract.read_json(local / "completion.json")
    assert result["status"] == "complete"
    assert result["recovered_final"]
    assert completion["schema"] == contract.COMPLETION_SCHEMA
    assert completion["scored_tokens"] == 96
    assert completion["total_steps"] == 12
    assert completion["boundary_sha256"] == sha256_file(remote / "latest_boundary.json")
    assert completion["checkpoint_sha256"] == sha256_file(
        remote / "checkpoint_step_000012.pt"
    )
    assert contract.read_json(remote / "completion.json") == completion


def test_corrupted_inference_file_is_never_a_resume_candidate(
    tmp_path: Path, monkeypatch
) -> None:
    mount, state, remote, local, plan, request = _interrupted_fixture(
        tmp_path, monkeypatch, terminal=False
    )
    (remote / "checkpoint_step_000006.pt").write_bytes(b"tampered fixture")
    with pytest.raises(ValueError, match="checkpoint digest mismatch"):
        control._settle_artifacts(state, local, plan, request, _FixtureVolume(mount))


def test_provider_cost_prices_replacement_and_retains_higher_bill() -> None:
    plan = _plan()
    request = _request(plan, "v10-billing")
    app = "ap-ModernTest123"
    start = _TIME + 10
    stop = start + 2_000
    stats = {
        "app_id": app,
        "deployment_count": None,
        "sandboxes": {"total": 0},
        "servers": {"total": {"containers": {"total": 0}}},
        "functions": {"total": {"calls": {"total": 1}, "containers": {"total": 2}}},
        "lifecycle": {
            "state": "stopped",
            "deployed_at": None,
            "created_at": control._utc_arg(start),
            "stopped_at": control._utc_arg(stop),
        },
    }
    logs = f"{control._utc_arg(stop - 25)} Container terminated due to preemption."
    price = control._provider_cost(
        request, app, stats, logs, [{"object_id": app, "cost": "9.66255542"}]
    )
    assert price["replacement_bound_seconds"] == 25
    assert price["elapsed_bound_microusd"] == control._charge(
        2000 + 25 + 4 + 30, "train"
    )
    assert price["observed_provider_microusd"] == 9_662_556
    higher = control._provider_cost(
        request, app, stats, logs, [{"object_id": app, "cost": "50.00012301"}]
    )
    assert higher["charged_microusd"] == 50_000_124


def test_cost_guard_rejects_one_microusd_overrun_and_overlapping_dispatch(
    tmp_path: Path,
) -> None:
    plan = _plan()
    path = tmp_path / "plan.json"
    plan_sha = atomic_write_json(path, plan)
    exact = control._charge(900 + receipts.DISPATCH_MARGIN, "publish")
    settings = {
        "sft_cap_microusd": exact - 1,
        "campaign_cap_microusd": exact + 10_000_000,
        "external_microusd": 10_000_000,
    }
    atomic_write_json(tmp_path / "settings.json", settings)
    atomic_write_json(
        tmp_path / "authorization.json", {**settings, "plan_file_sha256": plan_sha}
    )
    with pytest.raises(ValueError, match="including the pending dispatch"):
        control.make_request(
            tmp_path, "publish", "v10-publish", plan_sha, None, now=_TIME
        )
    settings["sft_cap_microusd"] += 1
    atomic_write_json(tmp_path / "settings.json", settings)
    atomic_write_json(
        tmp_path / "authorization.json", {**settings, "plan_file_sha256": plan_sha}
    )
    request = control.make_request(
        tmp_path, "publish", "v10-publish", plan_sha, None, now=_TIME
    )
    assert request["authorized_microusd"] == exact
    atomic_write_json(tmp_path / "attempts/v10-publish/request.json", request)
    with pytest.raises(ValueError, match="Settle the outstanding attempt"):
        control.make_request(
            tmp_path, "publish", "v10-publish2", plan_sha, None, now=_TIME
        )


def test_transform_bytes_are_from_the_evaluator_without_rng_drift(monkeypatch) -> None:
    def fake_probe(model, panel, initial, previous):
        worker.train_lm.sim_invariance_transforms(model, seed=panel)
        worker.posttrain_probes.sim_invariance_transforms(model, seed=panel)
        return {"sim": {}}

    monkeypatch.setattr(worker.posttrain_probes, "measure_probe", fake_probe)
    values = torch.zeros((1, 1, 8), dtype=torch.float32)
    old_state = torch.get_rng_state()
    with worker.reported_probe_transforms():
        result = worker.posttrain_probes.measure_probe(values, 1234, None, None)
        actual = result["sim"]["transform_sha256"]
    assert torch.equal(old_state, torch.get_rng_state())
    assert worker.posttrain_probes.measure_probe is fake_probe
    expected = worker.train_lm.sim_invariance_transforms(values, seed=1234)
    assert list(actual.values()) == [
        contract.hash_bytes(t.numpy().astype("<f4").tobytes()) for t in expected
    ]


def test_modal_module_mount_resolves_worker_and_controller_without_network() -> None:
    from modal.mount import _MountedPythonModule

    mount = _MountedPythonModule(
        "tmp.sft10.train", ignore=modal_v10._ignore_local_mount
    )
    uploads = {remote.as_posix() for _, remote in mount.get_files_to_upload()}
    assert modal_v10.app.name == contract.CAMPAIGN
    assert uploads == {f"/root/tmp/sft10/train/{file}" for file in contract.RUN_FILES}


def test_upload_claim_requires_reserved_request_and_refuses_reentry(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _plan()
    monkeypatch.setattr(contract, "verify_continuation", lambda p: None)
    run = tmp_path / "mounted"
    root = run / contract.ROOT
    plan_sha = atomic_write_json(root / "plan.json", plan)
    authorization = {"plan_file_sha256": plan_sha}
    auth_sha = atomic_write_json(root / "authorization.json", authorization)
    request = _request(plan, "v10-claim", mode="publish", end=0)
    request["plan_file_sha256"] = plan_sha
    request["authorization_sha256"] = auth_sha
    observer = SimpleNamespace(reloads=0, commits=0)

    def reload() -> None:
        observer.reloads += 1

    def commit() -> None:
        observer.commits += 1

    monkeypatch.setattr(
        modal_v10, "_RUNS", SimpleNamespace(reload=reload, commit=commit)
    )
    monkeypatch.setattr(modal_v10, "_RUNS_PATH", run)
    monkeypatch.setattr(modal_v10.time, "time", lambda: _TIME)
    with pytest.raises(FileNotFoundError):
        modal_v10._claim(request)
    atomic_write_json(root / "reservations/v10-claim.json", request)
    attempt, mounted_plan = modal_v10._claim(request)
    assert plan == mounted_plan
    assert observer.commits == 1
    assert contract.read_json(attempt / "request.json") == request
    assert contract.read_json(attempt / "claim.json")[
        "request_sha256"
    ] == stable_json_sha256(request)
    with pytest.raises(FileExistsError):
        modal_v10._claim(request)
    assert observer.commits == 1


def test_production_quote_requires_qualification_and_can_bound_a_large_epoch(
    tmp_path: Path,
) -> None:
    plan = _plan(4_260)
    path = tmp_path / "plan.json"
    plan_sha = atomic_write_json(path, plan)
    settings = {
        "sft_cap_microusd": 150_000_000,
        "campaign_cap_microusd": 160_000_000,
        "external_microusd": 10_000_000,
    }
    atomic_write_json(tmp_path / "settings.json", settings)
    atomic_write_json(
        tmp_path / "authorization.json", {**settings, "plan_file_sha256": plan_sha}
    )

    def historical(
        mode: str, name: str, status: str, incurred: int, result: dict
    ) -> None:
        request = _request(plan, name, end=0 if mode == "publish" else 4, mode=mode)
        folder = tmp_path / "attempts" / name
        atomic_write_json(folder / "request.json", request)
        atomic_write_json(
            folder / "settlement.json",
            {
                "attempt": name,
                "request_sha256": stable_json_sha256(request),
                "status": status,
                "authorized_microusd": request["authorized_microusd"],
                "settled_unix": _TIME,
                "charged_microusd": incurred,
                **result,
            },
        )

    historical(
        "publish", "v10-publication", "published", 90_000, {"publication_sha256": _SHA}
    )
    with pytest.raises(ValueError, match="must qualify"):
        control.make_request(
            tmp_path, "train", "v10-production", plan_sha, None, now=_TIME
        )
    qualification = {
        "qualified": True,
        "attempt": "v10-calibration",
        "plan_file_sha256": plan_sha,
        "lineage_sha256": plan["lineage_sha256"],
        "startup_s": 102.21,
        "boundary_s": 27.22,
        "probe_s": 2.02,
        "resume_s": 4.53,
        "readback_s": 12.0,
        "warm_steps_s": [3.823, 3.818, 3.86],
    }
    trial_path = tmp_path / "attempts/v10-calibration/qualification.json"
    qualification_sha = atomic_write_json(trial_path, qualification)
    historical(
        "calibrate",
        "v10-calibration",
        "qualified",
        1_700_000,
        {"qualification_sha256": qualification_sha, "settlement_elapsed_seconds": 38.0},
    )
    first = control.make_request(
        tmp_path, "train", "v10-production", plan_sha, None, now=_TIME
    )
    assert 250 <= first["end_step"] < 400
    assert first["timeout_seconds"] <= receipts.MAX_REMOTE_SECONDS
    assert (
        first["projected_total_forecast_microusd"]
        < first["projected_total_reserved_microusd"]
        < 150_000_000
    )
    assert first["remaining_segments"] >= 12
    limited = control.make_request(
        tmp_path, "train", "v10-limited", plan_sha, 120, now=_TIME
    )
    assert limited["end_step"] == 120
    with pytest.raises(ValueError, match="cannot admit the remaining segmented epoch"):
        control.make_request(
            tmp_path, "train", "v10-late", plan_sha, None, now=contract.DEADLINE - 2_000
        )

    current = _TIME
    progress = 0
    attempts = 0
    while progress < 4_260:
        attempts += 1
        name = f"v10-production-{attempts:02}"
        request = control.make_request(
            tmp_path, "train", name, plan_sha, None, now=current
        )
        assert request["start_step"] == progress < request["end_step"] <= 4_260
        assert request["timeout_seconds"] <= receipts.MAX_REMOTE_SECONDS
        assert request["lineage_sha256"] == first["lineage_sha256"]
        assert request["projected_total_reserved_microusd"] <= 150_000_000
        folder = tmp_path / "attempts" / name
        atomic_write_json(folder / "request.json", request)
        progress = request["end_step"]
        current += request["forecast_seconds"] + 38.0
        recovery = {
            "attempt": name,
            "step": progress,
            "resume_sha256": _SHA,
            "sha256": atomic_write_json(folder / "recovery.json", {"step": progress}),
        }
        atomic_write_json(
            folder / "settlement.json",
            {
                "attempt": name,
                "request_sha256": stable_json_sha256(request),
                "status": "complete" if progress == 4_260 else "partial",
                "authorized_microusd": request["authorized_microusd"],
                "charged_microusd": request["forecast_microusd"],
                "settled_unix": current,
                "recovery": recovery if progress < 4_260 else None,
            },
        )
    assert attempts == 1 + first["remaining_segments"]


def test_request_rejects_remote_timeout_above_repo_limit() -> None:
    plan = _plan()
    request = _request(plan, "v10-oversize")
    request["timeout_seconds"] = 1801
    with pytest.raises(ValueError, match="does not match"):
        receipts.verify_request(request, plan, _SHA, current_time=_TIME)


def test_replay_reference_retains_remaining_calibration_checks_on_early_resume() -> (
    None
):
    calibration = [{"step": step, "sha256": _SHA} for step in range(1, 5)]
    discarded = [{"step": step, "sha256": _SHA} for step in range(3, 8)]
    assert receipts.replay_reference(calibration, discarded, 2) == discarded
    assert receipts.replay_reference(calibration, [], 3) == calibration[-1:]
    discarded[0]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="differs from qualification"):
        receipts.replay_reference(calibration, discarded, 2)


def test_transition_checks_and_rejects_fresh_attempts():
    plan = {**_plan(4260), "continuation": contract.SOURCE}
    req = _request(plan, "v10-restart", mode="calibrate", start=3120, end=3124)
    req["resume"] = contract.SOURCE
    receipts.verify_request(req, plan, _SHA)
    for bad in (
        dict(req, start_step=0, resume=None),
        dict(req, start_step=3119),
        dict(req, resume=None),
    ):
        with pytest.raises(ValueError, match="authorized optimizer"):
            receipts.verify_request(bad, plan, _SHA)
    production = _request(plan, "v10-restart")
    with pytest.raises(ValueError, match="authorized optimizer"):
        receipts.verify_request(production, plan, _SHA)
    trace = [
        dict(step=step, global_count=count, loss=loss, grad_norm=norm)
        for step, count, loss, norm in receipts.PREVIOUS_TRACE
    ]
    assert receipts.compare_previous(trace)["max_absolute_loss_change"] == 0
    trace[1]["grad_norm"] = 10
    with pytest.raises(ValueError, match="diverged"):
        receipts.compare_previous(trace)


def test_publication_and_pilot_exposure_is_below_two_dollars():
    total = 0
    for mode in ("publish", "calibrate"):
        _, timeout = control._mode_quote(mode, {}, 0, 0, None)
        total += control._charge(timeout + receipts.DISPATCH_MARGIN, mode)
    assert total <= 2_000_000


def test_fixed_pilot_and_distributed_guard():
    plan = {
        **_plan(4260),
        "continuation": contract.SOURCE,
        "pilot": contract.read_json(
            Path(__file__).resolve().parents[1] / "fastfix" / "replay04-result.json"
        ),
    }
    plan["exposure"]["manifest_sha256"] = contract.SOURCE_MANIFEST
    pilot = receipts.verified_pilot(plan)
    assert pilot["short_sft_pos_per_s"] > 25_000
    assert (
        control._segment_quote(plan, pilot, 3120, 4260, available=8_000_000, now=_TIME)[
            0
        ]
        == 4260
    )
    rows = [dict(r, stepped=True, metrics={}) for r in pilot["serial_trace"]]
    record = receipts.throughput_record(pilot, rows, [1.5] * 4)
    assert record["warm_positions_s_per_gpu"] == 32_768
    with pytest.raises(ValueError, match="too slow"):
        receipts.throughput_record(pilot, rows, [1.5] * 3 + [2.2])
    with pytest.raises(ValueError, match="different batch"):
        receipts.throughput_record(pilot, rows[::-1], [1.5] * 4)
    req = _request(plan, "v10-check", start=3120)
    req.update(resume=contract.SOURCE, qualification=contract.PILOT_REF)
    receipts.verify_request(req, plan, _SHA)
    with pytest.raises(ValueError, match="corrected pilot"):
        receipts.verify_request(
            dict(req, qualification={"attempt": "v10-stale", "sha256": _SHA}),
            plan,
            _SHA,
        )
    plan["pilot"]["rows"][-1]["verified"] = False
    with pytest.raises(ValueError, match="authenticated"):
        receipts.verified_pilot(plan)
