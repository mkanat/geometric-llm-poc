"""Offline replay and failure-path tests for the standalone V10 evaluation."""

# ruff: noqa: INP001, S101

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import v10_dev as dev

from aro.train.posttrain_retention import persist_retention

type Frozen = tuple[dev.EvalPanel, dev.RetentionInputs, dict[str, dev.StageEvalReport]]

V9_ROOT = Path("tmp/sft9/remote")
V9_TRAINING = V9_ROOT / "posttrain/aro717-cd2-v9/attempts/trial-sft02"
V9_EVAL = V9_ROOT / dev.V9_DIR
TOKENIZER_PATH = Path("tmp/sft9/work/verified-corpus/tokenizer.json")
PUBLIC_CACHE = Path("tmp/sft9/reviews/r06/bundle/public_base_eval")
SYNTHETIC_SHA = "1" * 64


@pytest.fixture(scope="module")
def frozen() -> Frozen:
    """Use settled artifacts as recorded answers. No inference or verifier execution."""
    _, panel, inputs = dev.build_panel(TOKENIZER_PATH, PUBLIC_CACHE)
    return panel, inputs, dev.load_controls(V9_ROOT, panel, inputs)


def training_fixture(folder: Path) -> tuple[dev.Record, dev.Record, dev.Record, dev.Record]:
    """Map the archive's final V9 training counters into a synthetic V10 receipt."""
    boundary = dev.read_object(V9_TRAINING / "latest_boundary.json")
    snapshot = boundary["snapshot"]
    step = snapshot["step"]
    training_attempt = "synthetic-train"
    relpath = dev.TRAINING_DIR / training_attempt
    boundary.update(
        infer_sha256=SYNTHETIC_SHA,
        infer_path=str(relpath / f"checkpoint_step_{step:06d}.pt"),
        resume_path=str(relpath / f"resume_step_{step:06d}.pt"),
    )
    source = V9_TRAINING / "milestones" / f"{step:06d}_{snapshot['sft_segment_id']}.json"
    milestone = dev.read_object(source)
    milestone.update(attempt=training_attempt, inference_sha256=SYNTHETIC_SHA)
    receipt = {
        "schema": "aro-cd2-v10-sft-completion-1", "campaign": "aro717-cd2-v10-hopper2",
        "status": "complete", "attempt": training_attempt,
        "step": step, "total_steps": step, "attempt_start_step": milestone["start_step"],
        "checkpoint_relpath": boundary["infer_path"], "checkpoint_sha256": SYNTHETIC_SHA,
        "resume_relpath": boundary["resume_path"], "resume_sha256": boundary["resume_sha256"],
        "telemetry_sha256": dev.atomic_write_json(folder / "training_milestone.json", milestone),
        "boundary_sha256": dev.atomic_write_json(folder / "training_boundary.json", boundary),
        "parent_sha256": dev.BASE_SHA, "manifest_sha256": snapshot["input_sha256"],
        "tokenizer_sha256": dev.TOK_SHA, "corpus_sha256": dev.CORPUS_SHA,
        "sft_probe_sha256": dev.B01_SFT_PROBE_SHA256, "lineage_sha256": snapshot["lineage_sha256"],
        "eval_exclusions_sha256": "2" * 64, "request_sha256": "3" * 64,
        "consumed_positions": snapshot["consumed_tokens"], "scored_tokens": snapshot["scored_tokens"],
        "clipped_steps": 0, "skipped_steps": 0,
        "domain_scored_tokens": {
            domain: snapshot["sft_counters"][f"{domain}_tokens"]
            for domain in ("chat", "code", "grounded", "tools", "math")
        },
    }
    receipt_sha = dev.atomic_write_json(folder / "training_completion.json", receipt)
    req = dev.make_request("synthetic-dev", training_attempt, SYNTHETIC_SHA, receipt_sha, 1000, "ap-test", now=1)
    return req, receipt, boundary, milestone


def test_settled_controls(frozen: Frozen) -> None:
    """Reproduce the registered V9 vs V5 result from the immutable control data."""
    panel, _, controls = frozen
    assert len(panel.cases) == 1152
    comparison = dev.comparison(controls["v9"], {label: rep for label, rep in controls.items() if label != "v9"})
    primary = comparison["primary_paired"]["v5"]
    assert primary["parent_mean"] == pytest.approx(0.8932291666666666)
    assert primary["child_mean"] == pytest.approx(0.5815972222222222)
    assert primary["ci95_low"] == pytest.approx(-0.3653594641342892)
    assert primary["ci95_high"] == pytest.approx(-0.25984759849399797)
    assert (primary["n_cases"], primary["n_groups"], primary["n_resamples"]) == (352, 320, 10_000)


def test_lineage_rejects_changed_boundary_or_milestone(tmp_path: Path) -> None:
    """Reject partial, substituted or relabelled training evidence."""
    req, receipt, boundary, milestone = training_fixture(tmp_path)
    infer = dev.validate_training_boundary(req, receipt, boundary)
    assert str(infer) == receipt["checkpoint_relpath"]
    dev.validate_training_milestone(milestone, receipt, boundary)
    with pytest.raises(ValueError, match="receipt and boundary disagree"):
        dev.validate_training_boundary(req, {**receipt, "scored_tokens": 5}, boundary)
    early = deepcopy(boundary)
    early["snapshot"]["executed_steps"] -= 1
    with pytest.raises(ValueError, match="final training boundary"):
        dev.validate_training_boundary(req, receipt, early)
    with pytest.raises(ValueError, match="training milestone"):
        dev.validate_training_milestone({**milestone, "inference_sha256": "0" * 64}, receipt, boundary)


def test_replay_rejects_changed_evidence(tmp_path: Path, frozen: Frozen) -> None:  # noqa: PLR0914
    """Replay a complete recorded-response fixture, then fail closed on changed bytes."""
    panel, inputs, controls = frozen
    req, _, _, _ = training_fixture(tmp_path)
    request_sha = dev.atomic_write_json(tmp_path / "request.json", req)
    request_identity = dev.stable_json_sha256(req)
    payload = {
        "campaign_attempt": req["eval_attempt"], "eval_panel": "dev", "eval_stage": "sft",
        "parent_sha256": SYNTHETIC_SHA, "request_sha256": request_identity,
        "lineage_receipt_sha256": req["training_receipt_sha256"], "approval_sha256": dev.PROTOCOL_SHA,
    }
    payload_sha = dev.atomic_write_json(tmp_path / "assessment_request.json", payload)
    dev.atomic_write_json(tmp_path / "claim.json", {
        "request_file_sha256": request_sha, "request_sha256": request_identity, "started_unix": 10,
    })
    dev.atomic_write_json(tmp_path / "protocol.json", dev.PROTOCOL)
    old_report = controls["v9"]
    public = dev.read_object(V9_ROOT / dev.RETENTION_DIR / f"{old_report.retention_sha256}.json")["public"]
    report = persist_retention(
        tmp_path / "evidence" / dev.RETENTION_DIR, inputs,
        replace(old_report, checkpoint_sha256=SYNTHETIC_SHA), public,
    )
    report_sha = dev.atomic_write_json(tmp_path / "reports" / f"{SYNTHETIC_SHA}.json", asdict(report))
    probe = dev.read_object(V9_EVAL / "probes" / f"{dev.V9_SHA}.json")
    probe["checkpoint_sha256"] = SYNTHETIC_SHA
    probe_sha = dev.atomic_write_json(tmp_path / "probes" / f"{SYNTHETIC_SHA}.json", probe)
    (tmp_path / "probe_panel.json").write_bytes((V9_EVAL / "probe_panel.json").read_bytes())
    transcript = tmp_path / "dev_chat_transcripts.jsonl"
    transcript.write_bytes((V9_EVAL / transcript.name).read_bytes())
    chat = dev.chat_diagnostics(transcript, report)
    comparison_sha = dev.atomic_write_json(
        tmp_path / "comparison.json", {**dev.comparison(report, controls), "chat_diagnostics": chat},
    )
    assessment_sha = dev.atomic_write_json(tmp_path / "assessment.json", {
        "report": asdict(report), "comparison_sha256": comparison_sha,
        "sandbox_calls": 2, "sandbox_wall_s": 2.0, "sandbox_spend_usd": 0.000044,
    })
    telemetry_sha = dev.atomic_write_json(tmp_path / "telemetry.json", {
        "status": "complete", "panel": "dev", "attempt": req["eval_attempt"], "checkpoint_sha256": SYNTHETIC_SHA,
        "request_sha256": dev.stable_json_sha256(payload), "panel_sha256": dev.B01_SFT_PROBE_SHA256,
        "precision": "strict_fp32", "readout_gap_version": 2, "torch": dev.TORCH_VERSION,
        "device": "NVIDIA H100 80GB HBM3", "probes": {SYNTHETIC_SHA: probe_sha},
        "history": [
            {"status": "running", "time": 30, "details": {
                "checkpoint_sha256": SYNTHETIC_SHA, "cases": 1152, "panel_sha256": dev.PANEL_SHA,
                "report_sha256": report_sha, "retention_sha256": report.retention_sha256,
            }},
            {"status": "complete", "time": 40, "details": {"assessment_sha256": assessment_sha}},
        ],
    })
    dev.atomic_write_json(tmp_path / "completion.json", {
        "status": "complete", "schema": dev.PROTOCOL["schema"], "eval_attempt": req["eval_attempt"],
        "request_sha256": request_identity, "request_file_sha256": request_sha,
        "protocol_sha256": dev.PROTOCOL_SHA, "panel_sha256": dev.PANEL_SHA, "scored_cases": 1152,
        "checkpoint_sha256": SYNTHETIC_SHA, "completed_unix": 41, "assessment_request_sha256": payload_sha,
        "probe_sha256": probe_sha, "telemetry_sha256": telemetry_sha, "assessment_sha256": assessment_sha,
        "comparison_sha256": comparison_sha, "chat_transcripts_sha256": chat["sha256"],
        "retention_sha256": report.retention_sha256, "sandbox_calls": 2, "sandbox_wall_s": 2.0,
        "sandbox_estimated_usd": 0.000044,
    })
    assert dev.replay(tmp_path, req, V9_ROOT, panel, inputs)["chat_diagnostics"]["narrow_passes_with_identical_bullets"] == 102
    probe_file = tmp_path / "probes" / f"{SYNTHETIC_SHA}.json"
    probe_file.write_bytes(probe_file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="File digest mismatch"):
        dev.replay(tmp_path, req, V9_ROOT, panel, inputs)


def test_request_is_single_panel_bound() -> None:
    """Reject altered dispatches, unsafe identifiers and archived checkpoint digests."""
    req = dev.make_request("test-dev", "test-train", SYNTHETIC_SHA, "2" * 64, 1000, "ap-test", now=1)
    dev.validate_request(req)
    with pytest.raises(ValueError, match="request fields"):
        dev.validate_request({**req, "eval_panel": "locked"})
    with pytest.raises(ValueError, match="Attempt ID"):
        dev.make_request("../escape", "test-train", SYNTHETIC_SHA, "2" * 64, 1000, "ap-test", now=1)
    with pytest.raises(ValueError, match="final V10 checkpoint"):
        dev.make_request("test-dev", "test-train", dev.V5_SHA, "2" * 64, 1000, "ap-test", now=1)
