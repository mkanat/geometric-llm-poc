"""Exercise CPU publication, result readback, cleanup and funding without contacting Modal."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train import posttrain_admission as admission
from aro.train.posttrain_admission import attempt_path
from aro.train.posttrain_campaign import (
    CAMPAIGN_DIR,
    CampaignLedger,
    Charge,
    h100_cost,
    sandbox_cost,
)
from aro.train.posttrain_config import sft_execution_policy
from aro.train.posttrain_dispatch import History, Review
from aro.train.posttrain_observability import SFT_DOMAINS, SftJournal
from tools import modal_cd2_sft as control

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from pathlib import Path


class _Remote:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.replace: bool = False

    def read_file(self, path: str) -> Iterator[bytes]:
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path]

    @contextmanager
    def batch_upload(self, *, force: bool) -> Generator[_Remote]:
        self.replace = force
        yield self

    def put_file(self, local: Path, remote: str) -> None:
        name = remote.lstrip("/")
        if name in self.files:
            assert self.replace
            assert name == f"{CAMPAIGN_DIR}/ledger.json"
        self.files[name] = local.read_bytes()

    def listdir(self, prefix: str, *, recursive: bool) -> list[SimpleNamespace]:
        assert recursive
        return [SimpleNamespace(path=k) for k in self.files if k.startswith(prefix)]


def test_publish_settle_and_refuse_overwriting(tmp_path: Path) -> None:
    remote = _Remote()
    ledger = tmp_path / CAMPAIGN_DIR / "ledger.json"
    _ = CampaignLedger().save(ledger)
    build = tmp_path / "pt_cd2_v9_fixture"
    digest = atomic_write_json(build / "admission/approval.json", {})
    _ = atomic_write_json(build / "admission/reviewer.json", {"controller_sha256": control.controller_identity()})
    approved = Review({"build_id": build.name}, digest)
    publication = {"approval_sha256": digest, "release": approved.identity, "controls": True}
    with (
        patch.object(control, "_RUNS", remote),
        patch.object(control, "app", SimpleNamespace(app_id="fixture")),
        patch.object(Review, "verified", return_value=approved),
        patch.object(control, "verify_publication", SimpleNamespace(remote=Mock(return_value=publication))),
        patch("subprocess.run", return_value=SimpleNamespace(stdout=b"[]")) as teardown,
    ):
        with patch.object(control, "controller_identity", return_value="b" * 64), pytest.raises(ValueError, match="Controller changed"):
            control.execute(tmp_path, build, "publish", "changed")
        control.execute(tmp_path, build, "publish", "one")
        assert CampaignLedger.read(ledger).attempts[0].incurred is None
        with pytest.raises(ValueError, match="reuse"):
            control.execute(tmp_path, build, "publish", "one")
        receipt = control.settle(tmp_path, "one")
        teardown.assert_called_once()
        assert receipt["status"] == "complete"
        assert receipt["teardown_verified"]
        assert receipt["publication_sha256"] == sha256_file(tmp_path / attempt_path("one") / "publication.json")
        assert remote.files[f"{CAMPAIGN_DIR}/ledger.json"] == ledger.read_bytes()
        assert len([k for k in remote.files if "/history/" in k]) == 2
        assert control.settle(tmp_path, "one") == receipt
        assert len(CampaignLedger.read(ledger).attempts) == 1


def test_repeated_review_can_publish_without_mutating_old_artifacts(tmp_path: Path) -> None:
    remote = _Remote()
    build = tmp_path / admission.PRIVATE_TRIAL
    path = build / "admission/approval.json"
    with patch.object(control, "_RUNS", remote):
        for revision in (1, 2):
            digest = atomic_write_json(path, {"revision": revision})
            review = Review({"build_id": build.name}, digest)
            request, _ = control._prepare_publication(  # pyright: ignore[reportPrivateUsage]
                build, review, CampaignLedger(), f"publish-{revision}",
            )
            for _ in range(2):
                control._upload_release(build, request)  # pyright: ignore[reportPrivateUsage]
            key = f"{CAMPAIGN_DIR}/releases/{digest}/{build.name}/admission/approval.json"
            assert remote.files[key] == path.read_bytes()
    assert len(remote.files) == 2
    assert {json.loads(s)["revision"] for s in remote.files.values()} == {1, 2}


def test_upload_and_dispatch_failures_have_different_costs(tmp_path: Path) -> None:
    ledger = tmp_path / CAMPAIGN_DIR / "ledger.json"
    _ = CampaignLedger().save(ledger)
    fail = Mock(side_effect=TimeoutError)
    build = tmp_path / "pt_cd2_v9_upload"
    digest = atomic_write_json(build / "admission/approval.json", {})
    _ = atomic_write_json(build / "admission/reviewer.json", {"controller_sha256": control.controller_identity()})
    approved = Review({"build_id": build.name}, digest)
    with (
        patch.object(control, "_RUNS", _Remote()),
        patch.object(control, "app", SimpleNamespace(app_id="fixture")),
        patch.object(Review, "verified", return_value=approved),
        patch.object(control, "verify_publication", SimpleNamespace(remote=fail)),
        patch("subprocess.run", return_value=SimpleNamespace(stdout=b"[]")),
    ):
        with patch.object(control, "_upload_release", side_effect=ConnectionError), pytest.raises(ConnectionError):
            control.execute(tmp_path, build, "publish", "staging")
        fail.assert_not_called()
        first = control.settle(tmp_path, "staging")
        assert first["status"] == "undispatched"
        assert first["incurred"] == 0
        with pytest.raises(TimeoutError):
            control.execute(tmp_path, build, "publish", "running")
        second = control.settle(tmp_path, "running")
        records = CampaignLedger.read(ledger).attempts
        assert len(records) == 2
        assert second["status"] == "failed"
        assert second["incurred"] == records[1].authorized > 0


@pytest.mark.parametrize("fault", ["", "late_failure", "missing", "changed"])
def test_lost_response_recovers_only_an_intact_intermediate_pair(tmp_path: Path, fault: str) -> None:
    remote = _Remote()
    prefix = attempt_path("paused")
    directory = tmp_path / prefix
    segment = "b" * 32
    request = {
        "campaign_job": "sft", "approval_sha256": "a" * 64, "stage": "sft", "lineage_sha256": "c" * 64,
        "start_step": 0, "total_steps": 100,
    }
    charge = Charge("paused", "sft", stable_json_sha256(request), h100_cost(200, 4))
    _ = CampaignLedger((charge,)).save(tmp_path / CAMPAIGN_DIR / "ledger.json")
    _ = atomic_write_json(directory / "request.json", request)
    _ = atomic_write_json(directory / "timing.json", {
        "status": "returned_or_failed", "ended": 45, "seconds": 40, "job": "sft",
        "request_sha256": charge.request_sha256, "attempt": "paused",
    })
    snap = {
        "stage": "sft", "step": 50, "sft_segment_id": segment, "sft_counters": {"steps": 50},
        "lineage_sha256": request["lineage_sha256"],
    }
    resume, infer = "resume_step_000050.pt", "checkpoint_step_000050.pt"
    pair = {"resume_sha256": hashlib.sha256(b"full").hexdigest(), "infer_sha256": hashlib.sha256(b"model").hexdigest()}
    remote.files[f"{prefix}/request.json"] = (directory / "request.json").read_bytes()
    remote.files[f"{prefix}/{resume}"] = b"full"
    remote.files[f"{prefix}/{infer}"] = b"model" if fault != "changed" else b"damaged"
    remote.files[f"{prefix}/latest_boundary.json"] = json.dumps({
        "snapshot": snap, "path_base": "runs_root", "resume_path": f"{prefix}/{resume}",
        "infer_path": f"{prefix}/{infer}", **pair,
    }).encode()
    remote.files[f"{prefix}/resume_step_000050.meta.json"] = json.dumps({
        "snapshot": snap, "resume_filename": resume, "infer_checkpoint": infer, **pair,
    }).encode()
    log = {
        "segment_id": segment, "attempt": "paused", "status": "committed", "cumulative": snap["sft_counters"],
        "scheduled_steps": 100, "resume_sha256": pair["resume_sha256"], "inference_sha256": pair["infer_sha256"],
    }
    if fault != "missing":
        remote.files[f"{prefix}/milestones/000050_{segment}.json"] = json.dumps(log).encode()
    remote.files[f"{prefix}/telemetry.json"] = json.dumps({
        **log, "status": "failed" if fault == "late_failure" else "measured",
    }).encode()
    with patch.object(control, "_RUNS", remote), patch("subprocess.run", return_value=SimpleNamespace(stdout=b"[]")):
        settled = control.settle(tmp_path, "paused")
    assert settled["incurred"] == charge.authorized
    assert settled["status"] == ("failed" if fault else "interrupted")


def _final_save(folder: Path, panel: str) -> dict[str, object]:
    execution = sft_execution_policy("off", graph=True)
    identities = {
        "lineage": "f" * 64, "input": "b" * 64, "parent": admission.BASE_SHA,
        "tokenizer": admission.TOK_SHA, "corpus": admission.CORPUS_SHA,
    }
    counters = {"steps": 1, "tokens": 18, "positions": 65_536, "clips": 0, "stable_steps": 1}
    for name in SFT_DOMAINS:
        counters[f"{name}_tokens"] = 18 if name == "chat" else 0
        counters[f"{name}_nll_sum"] = 24 if name == "chat" else 0
    journal = SftJournal(folder, {**identities, "execution": execution, "probe": panel}, 1, 0, dict(counters), "")
    journal.segment = dict(counters)
    journal.intervals = [{"first": 1, "last": 1, **counters}]
    journal.graph_reports = [{
        "operand_elements": {"torch.float32": 10}, "gradient_buffers": 1, "microbatch_shape": [1, 2048],
        "chunk_size": 2048, "direct_vs_replay_exact": True, "consecutive_replays": 2,
        "zero_grad": "once_before_accumulation", "checkpoint_compiled_layers": True,
    } for _ in range(4)]
    probes = folder / "probes" / journal.segment_id
    _ = atomic_write_json(probes / "panel.json", {"tiny": True})
    for step in (0, 1):
        name = f"probe_{step:06d}.json"
        digest = atomic_write_json(probes / name, {"step": step, "qualified": True, "panel_sha256": panel})
        journal.probes.append({"step": step, "path": name, "sha256": digest})
    snap = {
        **{k + "_sha256": v for k, v in identities.items()}, "sft_probe_sha256": panel,
        "stage": "sft", "step": 1, "scheduled_steps": 1, "executed_steps": 1, "policy_version": 1,
        "data_cursor": 1, "sft_counters": counters, "scored_tokens": 18, "consumed_tokens": 65_536,
        "sft_segment_id": journal.segment_id, "sft_execution": execution,
    }
    resume, infer = "resume_step_000001.pt", "checkpoint_step_000001.pt"
    _ = (folder / resume).write_bytes(b"resume")
    _ = (folder / infer).write_bytes(b"infer")
    pair = {"resume_sha256": sha256_file(folder / resume), "infer_sha256": sha256_file(folder / infer)}
    prefix = attempt_path(folder.name)
    _ = atomic_write_json(folder / "latest_boundary.json", {
        "snapshot": snap, "path_base": "runs_root", "resume_path": f"{prefix}/{resume}",
        "infer_path": f"{prefix}/{infer}", **pair,
    })
    _ = atomic_write_json(folder / "resume_step_000001.meta.json", {
        "snapshot": snap, "resume_filename": resume, "infer_checkpoint": infer, **pair,
    })
    journal.persist("complete", checkpoint=pair["resume_sha256"], inference=pair["infer_sha256"])
    return {
        "stage": "sft", "campaign_attempt": folder.name, "campaign_job": "sft", "start_step": 0,
        "total_steps": 1, "calibration_sha256": "c" * 64, "approval_sha256": "a" * 64,
        "lineage_sha256": identities["lineage"], "parent_sha256": identities["parent"],
    }


@pytest.mark.parametrize("broken", [False, True])
def test_lost_response_after_final_checkpoint_never_restarts_training(tmp_path: Path, *, broken: bool) -> None:
    remote = _Remote()
    prefix = attempt_path("finished")
    folder = tmp_path / "staging" / prefix
    panel = stable_json_sha256({"tiny": True})
    request = _final_save(folder, panel)
    _ = atomic_write_json(folder / "request.json", request)
    remote.files = {f"{prefix}/{p.relative_to(folder)}": p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    if broken:
        remote.files[f"{prefix}/checkpoint_step_000001.pt"] = b"wrong"
    charge = Charge("finished", "sft", stable_json_sha256(request), h100_cost(300, 4))
    ledger = tmp_path / CAMPAIGN_DIR / "ledger.json"
    _ = CampaignLedger((charge,)).save(ledger)
    directory = tmp_path / prefix
    _ = atomic_write_json(directory / "request.json", request)
    _ = atomic_write_json(directory / "timing.json", {
        "status": "returned_or_failed", "ended": 99, "seconds": 88, "job": "sft",
        "request_sha256": charge.request_sha256, "attempt": "finished",
    })
    review = Review({"steps": 1, "manifest_sha256": "b" * 64, "scored": 18, "positions": 65_536}, "a" * 64)
    with (
        patch.object(control, "_RUNS", remote),
        patch.object(admission, "B01_SFT_PROBE_SHA256", panel),
        patch("subprocess.run", return_value=SimpleNamespace(stdout=b"[]")),
    ):
        receipt = control.settle(tmp_path, "finished")
        saved = CampaignLedger.read(ledger)
        assert receipt["incurred"] == charge.authorized
        assert not (directory / "worker_result.json").exists()
        if broken:
            assert receipt["status"] == "unreconciled_final"
            with pytest.raises(ValueError, match="final SFT save"):
                _ = History.read(tmp_path, saved, review)
            return
        assert receipt["recovered_final"] is True
        assert History.read(tmp_path, saved, review).completed == {"sft": "finished"}
        resolved = admission.check_production_boundary(
            tmp_path, saved, request, review.identity, attempt="finished", final=True,
        )
        assert resolved == (f"{prefix}/checkpoint_step_000001.pt", hashlib.sha256(b"infer").hexdigest())
        _ = next(directory.rglob("probe_000001.json")).write_text("{}")
        with pytest.raises(ValueError, match="probe report hash"):
            _ = admission.check_production_boundary(tmp_path, saved, request, review.identity, attempt="finished", final=True)


def test_public_gate_uses_only_settled_matching_reports(tmp_path: Path) -> None:
    candidate = "b" * 64
    review = Review({}, "a" * 64)
    selection = atomic_write_json(tmp_path / CAMPAIGN_DIR / "selected.json", {"checkpoint_sha256": candidate})
    paid: list[Charge] = []
    done = {"dev": "dev", "sft": "sft"}
    for job, sha in (("public-candidate", candidate), ("public-v5", admission.V5_SHA)):
        done[job] = job
        folder = tmp_path / attempt_path(job)
        request = {
            "campaign_job": job, "campaign_attempt": job, "stage": "eval", "approval_sha256": review.approval_sha256,
            "eval_panel": "public", "dev_attempt": "dev", "candidate_attempt": "sft", "selection_sha256": selection,
            "parent_sha256": sha, "parent_checkpoint": f"{job}.pt",
        }
        _ = atomic_write_json(folder / "request.json", request)
        digest = stable_json_sha256(request)
        predictions = folder / "predictions.jsonl.gz"
        _ = predictions.write_bytes(job.encode())
        report = atomic_write_json(folder / "public_report.json", {
            "run_id": job, "checkpoint": f"{job}.pt", "predictions_sha256": sha256_file(predictions),
        })
        result = atomic_write_json(folder / "worker_result.json", {
            "attempt": job, "request_sha256": digest, "approval_sha256": review.approval_sha256,
            "checkpoint_sha256": sha, "panel": "public", "public_report_sha256": report,
            "predictions_sha256": sha256_file(predictions),
        })
        receipt = atomic_write_json(folder / "settlement.json", {
            "status": "complete", "worker_result_sha256": result, "teardown_verified": True,
            "incurred": 1, "phase": "eval", "attempt": job, "request_sha256": digest,
        })
        paid.append(Charge(job, "eval", digest, 2, 1, receipt))
    _ = CampaignLedger(tuple(paid)).save(tmp_path / CAMPAIGN_DIR / "ledger.json")
    with (
        patch.object(Review, "verified", return_value=review),
        patch.object(History, "read", return_value=SimpleNamespace(completed=done)),
        patch.object(admission, "verify_selection") as verify,
        patch.object(admission, "check_production_boundary", return_value=("candidate.pt", candidate)),
        patch.object(control, "evaluate_public_release_gate", return_value={"release": False}) as gate,
    ):
        assert control.public_gate(tmp_path, tmp_path) == {"release": False}
        assert verify.call_count == 2
        assert gate.call_args.args[0]["run_id"] == "public-candidate"
        assert gate.call_args.kwargs["baseline_report"]["run_id"] == "public-v5"
        assert gate.call_args.kwargs["expected_baseline_sha256"] == admission.V5_SHA
        _ = (tmp_path / attempt_path("public-v5") / "predictions.jsonl.gz").write_bytes(b"swapped")
        with pytest.raises(ValueError, match="predictions_sha256"):
            _ = control.public_gate(tmp_path, tmp_path)
        gate.assert_called_once()


def test_independent_readback_before_settlement(tmp_path: Path) -> None:
    remote = _Remote()
    ledger = tmp_path / CAMPAIGN_DIR / "ledger.json"
    prefix = attempt_path("eval")
    directory = tmp_path / prefix
    request: control.Record = {"campaign_job": "transfer-v5", "approval_sha256": "a" * 64}
    key = stable_json_sha256(request)
    charge = Charge("eval", "eval", key, h100_cost(100, 1))
    _ = CampaignLedger((charge,)).save(ledger)
    _ = atomic_write_json(directory / "request.json", request)
    result = {
        "attempt": "eval", "request_sha256": key, "panel": "transfer", "elapsed_s": 15,
        "sandbox_wall_s": 40, "generations_sha256": atomic_write_json(tmp_path / "generations.json", {}),
    }
    _ = atomic_write_json(directory / "timing.json", {
        "status": "returned", "ended": 22, "seconds": 20, "job": "transfer-v5",
        "response_sha256": stable_json_sha256(result), "request_sha256": key, "attempt": "eval",
    })
    remote.files[f"{prefix}/request.json"] = (directory / "request.json").read_bytes()
    remote.files[f"{prefix}/worker_result.json"] = json.dumps(result).encode()
    remote.files[f"{prefix}/telemetry.json"] = b'{"status": "complete"}'
    remote.files[f"{prefix}/assessment.json"] = b"{}"
    with (
        patch.object(control, "_RUNS", remote),
        patch("subprocess.run", return_value=SimpleNamespace(stdout=b"[1]")) as cli,
    ):
        with pytest.raises(ValueError, match="containers"):
            _ = control.settle(tmp_path, "eval")
        cli.return_value = SimpleNamespace(stdout=b"[]")
        with pytest.raises(ValueError, match="Missing committed artifact"):
            _ = control.settle(tmp_path, "eval")
        assert CampaignLedger.read(ledger).attempts[0].incurred is None
        remote.files[f"{prefix}/generations.json"] = (tmp_path / "generations.json").read_bytes()
        settled = control.settle(tmp_path, "eval")
        assert settled["incurred"] == h100_cost(24, 1) + sandbox_cost(40)
        assert settled["status"] == "complete"
