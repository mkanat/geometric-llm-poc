"""One matched CD2 SFT v10 development assessment with offline evidence replay."""

# ruff: noqa: INP001

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import modal
import torch

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.nn_utils import seed_all
from aro.train import modal_train
from aro.train.distributed import DistributedContext
from aro.train.posttrain_admission import (
    BASE_SHA,
    CORPUS_SHA,
    TOK_SHA,
    V4_SHA,
    V5_SHA,
    runtime_identity,
)
from aro.train.posttrain_assessment import Assessment
from aro.train.posttrain_config import B01_SFT_PROBE_SHA256
from aro.train.posttrain_eval import (
    is_tools_chain_ok,
    promotion_report,
    validate_eval_roster,
)
from aro.train.posttrain_retention import freeze_retention_inputs, validate_retention
from aro.train.posttrain_worker import (
    SANDBOX_USD_PER_HOUR,
    _campaign_eval_scope,  # noqa: PLC2701
    _run_eval_stage,  # noqa: PLC2701
    _stage_eval_report_from_dict,  # noqa: PLC2701
    _validate_checkpoint_lineage,  # noqa: PLC2701
    _verified_probe_panel,  # noqa: PLC2701
    build_eval_panel_and_tasks,
    load_verified_tokenizer,
)
from aro.train.public_eval import load_strict_fp32_master

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.train.posttrain_eval import EvalCaseResult, EvalPanel, StageEvalReport
    from aro.train.posttrain_retention import RetentionInputs

type Record = dict[str, Any]

RUNS = Path("/runs")
DATA = Path("/data")
TOKENIZER = DATA / "scaling_v5/sota_v5_21b/b01/tokenizer.json"
PUBLIC_CACHE = RUNS / "public_eval_cache/v3_099a0fa13a42"
TRAINING_DIR = Path("posttrain/aro717-cd2-v10-hopper2/attempts")
EVAL_DIR = Path("posttrain/aro717-cd2-v10-hopper2/evaluations")
V9_DIR = Path("posttrain/aro717-cd2-v9/attempts/trial-dev01")
V9_CALIBRATION = V9_DIR.with_name("trial-evalcal02") / "calibration_receipt.json"
RETENTION_DIR = Path("posttrain/eval_cache/retention")
V9_SHA = "2483b57da558a816e6e27fefb03db159d70379c3c51201ae23adb36fabf1bba8"
V9_SETTLEMENT_SHA = "57581da0bf571749e82c49fa55e96de780eef880c87ee5564a0b930d309bb62c"
V9_CALIBRATION_SHA = "5ec1cfc23eb9dcd31aa1555760e5835b1c0e4282ab980286cdbe567d6851f0e8"
BASE_PANEL_SHA = "15ded07969abf26160d5c390f13559f1a50fc1f30dda951a8695b192682ca98f"
PANEL_SHA = "5bd79cb2faf217884114c0a4ac8adc9a872afe9c80be285405d0c308cc2ddeac"
RETENTION_INPUTS_SHA = "bc2e218831d305bb6e5dc84cf712d87fad482243a8c74baed2e85aed31461bc2"
RUNTIME_SHA = "01a92b4fc867d0498eaa48a990cbafb05797cc64bacfd37219e56cac39f0866c"
TORCH_VERSION = "2.16.0+cu132"
RUNTIME = f"{TORCH_VERSION}-cuda-1"
CONTROLS = {"cooled_cd2": BASE_SHA, "v4": V4_SHA, "v5": V5_SHA, "v9": V9_SHA}
PROTOCOL = {
    "schema": "cd2-sft-v10-dev-1",
    "panel": "dev",
    "panel_sha256": PANEL_SHA,
    "bare_panel_sha256": BASE_PANEL_SHA,
    "retention_inputs_sha256": RETENTION_INPUTS_SHA,
    "probe_panel_sha256": B01_SFT_PROBE_SHA256,
    "tokenizer_sha256": TOK_SHA,
    "corpus_sha256": CORPUS_SHA,
    "seed": 42,
    "bootstrap_resamples": 10_000,
    "precision": "strict_fp32",
    "readout_gap_version": 2,
    "runtime": RUNTIME,
    "runtime_sha256": RUNTIME_SHA,
    "control_settlement_sha256": V9_SETTLEMENT_SHA,
    "controls": CONTROLS,
    "decoder_calibration_sha256": V9_CALIBRATION_SHA,
    "world_size": 1,
}
PROTOCOL_SHA = stable_json_sha256(PROTOCOL)
MAX_PROVIDER_SECONDS = 900
MAX_WORKER_SECONDS = 800
MIN_WORKER_SECONDS = 120


def require(condition: object, reason: str) -> None:
    """Reject invalid evidence even when Python assertions are disabled."""
    if not condition:
        raise ValueError(reason)


def digest_string(value: object) -> str:
    """Validate an artifact SHA-256 encoded as lowercase hex."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected lowercase SHA-256")
    return value


def attempt_name(value: str) -> str:
    """Validate a single attempt directory component."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value):
        raise ValueError("Attempt ID must use lowercase ASCII letters, digits, underscores and hyphens")
    return value


def read_object(path: Path, expected_digest: object | None = None) -> Record:
    """Check the file SHA-256 before parsing its JSON object."""
    raw = path.read_bytes()
    if expected_digest is not None:
        require(
            hashlib.sha256(raw).hexdigest() == digest_string(expected_digest),
            f"File digest mismatch for {path.name}",
        )
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected a JSON object in {path.name}")
    return obj


def build_panel(tokenizer_path: Path, public_cache: Path) -> tuple[Tokenizer, EvalPanel, RetentionInputs]:
    """Rebuild the exact V9 dev roster and replay the raw and public retention identity."""
    require(runtime_identity() == RUNTIME_SHA, "Use the frozen V9 evaluation runtime from the clean source export")
    require(sha256_file(tokenizer_path) == TOK_SHA, "Wrong B01 tokenizer digest")
    tok = load_verified_tokenizer(tokenizer_path)
    panel, _, _, _ = build_eval_panel_and_tasks(
        tok, panel_id="aro_eval_dev_42", panel_kind="dev", cases_per_domain=128, seed=42,
        max_new_tokens=1024, model_max_seq_len=2048, tokenizer_path=tokenizer_path, grounded_cases=128,
    )
    require(len(panel.cases) == 1152 and panel.sha256() == BASE_PANEL_SHA, "Wrong development roster")
    inputs = freeze_retention_inputs(
        panel, tok, tokenizer_path, public_cache, max_examples=128, sandbox="modal", runtime=RUNTIME,
    )
    panel = replace(panel, verifier_version=f"{panel.verifier_version}-{inputs.sha256}")
    require(
        inputs.sha256 == RETENTION_INPUTS_SHA and panel.sha256() == PANEL_SHA,
        "Frozen retention or development panel differs from the matched V9 comparison",
    )
    return tok, panel, inputs


def validate_probe(probe: Record, checkpoint: str) -> None:
    """Require the V9 numerical and graph replay gates for this checkpoint."""
    decode = probe["decode"]
    require(
        probe["checkpoint_sha256"] == checkpoint
        and probe["panel_sha256"] == B01_SFT_PROBE_SHA256
        and probe["qualified"] is True
        and 0 <= probe["sim"]["max_error"] <= 1e-4
        and decode["graph_exact"] is True
        and decode["graph_replays"] == 4
        and decode["top_choice_changes"] == 0
        and 0 <= decode["max_probability_error"] <= 1e-4
        and (decode["rows"], decode["width"], decode["steps"], decode["capacity"]) == (64, 95, 8, 1119)
        and decode["full_prefix_comparisons"] == 2,
        "Checkpoint failed the matched strict FP32 probe or decoder qualification",
    )


def validate_report(
    raw: Record, checkpoint: str, panel: EvalPanel, inputs: RetentionInputs, retention_root: Path,
) -> StageEvalReport:
    """Validate the full matched case roster and its reproducible retention evidence."""
    report = _stage_eval_report_from_dict(raw)
    require(
        report.checkpoint_sha256 == checkpoint
        and report.stage == "sft" and report.panel_kind == "dev"
        and report.panel_sha256 == PANEL_SHA
        and not report.truncated_by_deadline and report.contamination_hits == 0
        and len(report.cases) == 1152
        and (report.raw_scored_targets, len(report.raw_window_nll_sums), report.long_context_doc_count)
        == (262_144, 128, 32),
        "Development report is incomplete, contaminated or mismatched",
    )
    validate_eval_roster(panel, report)
    validate_retention(retention_root, inputs, report)
    return report


def load_controls(root: Path, panel: EvalPanel, inputs: RetentionInputs) -> dict[str, StageEvalReport]:
    """Verify the settled V9 evidence, including all four matched checkpoint reports."""
    calibration = read_object(root / V9_CALIBRATION, V9_CALIBRATION_SHA)
    require(
        calibration["attempt"] == "trial-evalcal02"
        and calibration["qualified"] is True and calibration["greedy_parity"] is True
        and calibration["sandbox_qualified"] is True and calibration["world_size"] == 1
        and calibration["dev_panel_sha256"] == BASE_PANEL_SHA
        and calibration["decoder_check"]["graph_exact"] is True
        and calibration["decoder_check"]["top_choice_changes"] == 0,
        "V9 decode calibration does not match the frozen development protocol",
    )
    folder = root / V9_DIR
    settlement = read_object(folder / "settlement.json", V9_SETTLEMENT_SHA)
    require(
        settlement["attempt"] == "trial-dev01" and settlement["status"] == "complete"
        and settlement["job"] == "dev" and settlement["teardown_verified"] is True,
        "Unsettled V9 development evidence",
    )
    telemetry = read_object(folder / "telemetry.json", settlement["telemetry_sha256"])
    assessment = read_object(folder / "assessment.json", settlement["assessment_sha256"])
    require(
        telemetry["request_sha256"] == settlement["request_sha256"]
        and telemetry["status"] == "complete" and telemetry["panel"] == "dev"
        and telemetry["torch"] == TORCH_VERSION and telemetry["device"] == "NVIDIA H100 80GB HBM3"
        and telemetry["precision"] == PROTOCOL["precision"]
        and telemetry["readout_gap_version"] == PROTOCOL["readout_gap_version"]
        and telemetry["history"][-1]["details"] == {"assessment_sha256": settlement["assessment_sha256"]},
        "V9 control telemetry does not match the settled development dispatch",
    )
    qualification_panel = read_object(folder / "probe_panel.json")
    require(stable_json_sha256(qualification_panel) == B01_SFT_PROBE_SHA256, "V9 probe panel mismatch")
    events = [event["details"] for event in telemetry["history"] if "report_sha256" in event["details"]]
    require(
        len(events) == len(CONTROLS)
        and {event["checkpoint_sha256"] for event in events} == set(CONTROLS.values()),
        "Missing matched V9 control report event",
    )
    by_digest = {event["checkpoint_sha256"]: event for event in events}
    reports = {}
    for label, checkpoint in CONTROLS.items():
        event = by_digest[checkpoint]
        probe = read_object(folder / "probes" / f"{checkpoint}.json", telemetry["probes"][checkpoint])
        validate_probe(probe, checkpoint)
        raw = read_object(folder / "reports" / f"{checkpoint}.json", event["report_sha256"])
        report = validate_report(raw, checkpoint, panel, inputs, root / RETENTION_DIR)
        require(
            event["cases"] == len(report.cases) and event["panel_sha256"] == report.panel_sha256
            and event["retention_sha256"] == report.retention_sha256
            and (label != "v9" or assessment["report"] == raw),
            "V9 control report does not match assessment or telemetry",
        )
        reports[label] = report
    return reports


def split_cells(report: StageEvalReport) -> dict[str, dict[str, EvalCaseResult]]:
    """Index every development domain and the preregistered math and grounding cells."""
    cells: dict[str, dict[str, EvalCaseResult]] = {}
    for row in report.cases:
        keys = [row.domain]
        if row.domain == "grounding":
            keys.append("grounding_missing" if row.case_id.endswith("_missing") else "grounding_answerable")
        if row.domain == "math":
            keys.append(row.case_id[:7])
        for cell in keys:
            cells.setdefault(cell, {})[row.case_id] = row
    return cells


def cell_summary(rows: dict[str, EvalCaseResult], incumbent: dict[str, EvalCaseResult]) -> Record:
    """Calculate exact pass and stop counts against paired incumbent cases."""
    require(rows.keys() == incumbent.keys(), "Unmatched case IDs in development comparison")
    return {
        "cases": len(rows),
        "passed": sum(row.passed for row in rows.values()),
        "valid_stops": sum(row.valid_stop for row in rows.values()),
        "gained_vs_v5": sum(row.passed and not incumbent[key].passed for key, row in rows.items()),
        "lost_vs_v5": sum(not row.passed and incumbent[key].passed for key, row in rows.items()),
        "mean_output_tokens": sum(row.output_tokens for row in rows.values()) / len(rows),
        "failure_reasons": dict(Counter(row.failure_reason for row in rows.values() if not row.passed and row.failure_reason)),
    }


def comparison(candidate: StageEvalReport, controls: dict[str, StageEvalReport]) -> Record:
    """Apply the same V9 metric and grouped resampling while retaining per-cell pass counts."""
    paired = {
        label: promotion_report(
            "sft", control, candidate, require_reference=False, n_resamples=10_000, seed=42,
        ).primary_delta
        for label, control in controls.items()
    }
    require(all((delta.n_cases, delta.n_groups) == (352, 320) for delta in paired.values()), "Primary panel count mismatch")
    v9_style = promotion_report(
        "sft", controls["cooled_cd2"], candidate, reference_report=controls["v4"],
        require_reference=True, n_resamples=10_000, seed=42,
    )
    require(not v9_style.confirmed_claim, "A development panel cannot confirm a release")
    reports = {**controls, "v10": candidate}
    by_model = {label: split_cells(report) for label, report in reports.items()}
    cells = {
        cell: {
            label: cell_summary(model[cell], by_model["v5"][cell])
            for label, model in by_model.items()
        }
        for cell in sorted(by_model["v10"])
    }
    for label, model in by_model.items():
        cells["tools"][label]["valid_tool_chains"] = sum(is_tools_chain_ok(row) for row in model["tools"].values())
    return {
        "schema": PROTOCOL["schema"],
        "scope": "development",
        "panel_sha256": PANEL_SHA,
        "checkpoints": {label: report.checkpoint_sha256 for label, report in reports.items()},
        "primary_paired": {label: asdict(delta) for label, delta in paired.items()},
        "v9_style_development_gates": {
            "passed": v9_style.promote,
            "reasons": v9_style.reasons,
            "raw_bpb_relative_change_vs_cooled": v9_style.raw_bpb_rel_change,
            "public_macro_delta_vs_cooled": v9_style.public_macro_delta,
        },
        "cells": cells,
        "retention": {
            label: {
                "receipt_sha256": report.retention_sha256,
                "raw_bpb": report.raw_bpb,
                "raw_scored_targets": report.raw_scored_targets,
                "raw_scored_utf8_bytes": report.raw_scored_utf8_bytes,
                "long_context_docs": report.long_context_doc_count,
                "public_multiple_choice_macro": report.public_macro,
            }
            for label, report in reports.items()
        },
    }


def make_request(  # noqa: PLR0913, PLR0917
    eval_attempt: str, training_attempt: str, checkpoint_sha256: str,
    training_receipt_sha256: str, timeout_seconds: int, app_id: str, *, now: float,
) -> Record:
    """Bind a dev-only dispatch to the selected training attempt and executable."""
    require(
        type(timeout_seconds) is int and MIN_WORKER_SECONDS <= timeout_seconds <= MAX_WORKER_SECONDS,
        "Evaluation timeout outside permitted range",
    )
    require(re.fullmatch(r"ap-[A-Za-z0-9]+", app_id), "Expected a Modal app ID")
    require(math.isfinite(now) and now > 0, "Invalid dispatch time")
    require(checkpoint_sha256 not in CONTROLS.values(), "Evaluation requires the final V10 checkpoint")
    return {
        "schema": PROTOCOL["schema"],
        "protocol_sha256": PROTOCOL_SHA,
        "evaluator_sha256": sha256_file(Path(__file__)),
        "eval_attempt": attempt_name(eval_attempt),
        "training_attempt": attempt_name(training_attempt),
        "checkpoint_sha256": digest_string(checkpoint_sha256),
        "training_receipt_sha256": digest_string(training_receipt_sha256),
        "timeout_seconds": timeout_seconds,
        "app_id": app_id,
        "dispatch_unix": now,
        "stop_deadline_unix": now + timeout_seconds,
    }


def validate_request(request: Record) -> None:
    """Reject any dispatch override that changes the fixed protocol."""
    require(
        request == make_request(
            request["eval_attempt"], request["training_attempt"], request["checkpoint_sha256"],
            request["training_receipt_sha256"], request["timeout_seconds"], request["app_id"],
            now=request["dispatch_unix"],
        ),
        "Evaluation request fields or evaluator identity changed",
    )


def validate_training_boundary(request: Record, receipt: Record, boundary: Record) -> Path:
    """Check the V10 training completion against its final committed V9-format pointer."""
    attempt = request["training_attempt"]
    snap = boundary["snapshot"]
    step = snap["step"]
    require(type(step) is int and step > 0, "Invalid final training step")
    folder = TRAINING_DIR / attempt
    inference = folder / f"checkpoint_step_{step:06d}.pt"
    resume = folder / f"resume_step_{step:06d}.pt"
    exact_identity = {
        "schema": "aro-cd2-v10-sft-completion-1", "campaign": "aro717-cd2-v10-hopper2",
        "status": "complete", "attempt": attempt,
        "step": step, "total_steps": step, "checkpoint_relpath": str(inference),
        "checkpoint_sha256": request["checkpoint_sha256"], "resume_relpath": str(resume),
        "resume_sha256": boundary["resume_sha256"], "parent_sha256": BASE_SHA,
        "manifest_sha256": snap["input_sha256"], "tokenizer_sha256": TOK_SHA, "corpus_sha256": CORPUS_SHA,
        "sft_probe_sha256": B01_SFT_PROBE_SHA256, "lineage_sha256": snap["lineage_sha256"],
        "consumed_positions": snap["consumed_tokens"], "scored_tokens": snap["scored_tokens"],
        "clipped_steps": snap["sft_counters"]["clips"], "skipped_steps": 0,
    }
    require(all(receipt[key] == value for key, value in exact_identity.items()), "V10 training receipt and boundary disagree")
    for key in ("resume_sha256", "manifest_sha256", "lineage_sha256", "eval_exclusions_sha256", "telemetry_sha256", "request_sha256"):
        _ = digest_string(receipt[key])
    counters = snap["sft_counters"]
    domains = ("chat", "code", "math", "tools", "grounded", "reasoning")
    domain_counts = {name: counters[f"{name}_tokens"] for name in domains if counters[f"{name}_tokens"] > 0}
    require(
        boundary["path_base"] == "runs_root"
        and boundary["infer_path"] == str(inference)
        and boundary["infer_sha256"] == request["checkpoint_sha256"]
        and boundary["resume_path"] == str(resume)
        and snap["stage"] == "sft"
        and snap["parent_sha256"] == BASE_SHA
        and snap["corpus_sha256"] == CORPUS_SHA and snap["tokenizer_sha256"] == TOK_SHA
        and snap["sft_probe_sha256"] == B01_SFT_PROBE_SHA256
        and snap["executed_steps"] == snap["scheduled_steps"] == snap["data_cursor"] == step
        and 0 < snap["scored_tokens"] <= snap["consumed_tokens"]
        and 0 <= receipt["attempt_start_step"] < step
        and receipt["domain_scored_tokens"] == domain_counts
        and sum(domain_counts.values()) == snap["scored_tokens"],
        "V10 checkpoint differs from the expected final training boundary or ancestry",
    )
    return inference


def validate_training_milestone(milestone: Record, receipt: Record, boundary: Record) -> None:
    """Require the final counters, checkpoint digests and lineage in durable training telemetry."""
    snap = boundary["snapshot"]
    lineage = {
        "parent": receipt["parent_sha256"], "input": receipt["manifest_sha256"],
        "tokenizer": receipt["tokenizer_sha256"], "corpus": receipt["corpus_sha256"],
        "lineage": receipt["lineage_sha256"], "probe": receipt["sft_probe_sha256"],
        "execution": snap["sft_execution"],
    }
    require(
        milestone["schema"] == "sft-3" and milestone["status"] == "complete"
        and milestone["attempt"] == receipt["attempt"]
        and milestone["segment_id"] == snap["sft_segment_id"]
        and milestone["scheduled_steps"] == receipt["total_steps"]
        and milestone["start_step"] == receipt["attempt_start_step"]
        and milestone["lineage"] == lineage
        and milestone["inference_sha256"] == receipt["checkpoint_sha256"]
        and milestone["resume_sha256"] == receipt["resume_sha256"]
        and milestone["cumulative"] == snap["sft_counters"],
        "V10 training milestone differs from the committed boundary",
    )


def copy_training_lineage(root: Path, request: Record, attempt: Path) -> tuple[Path, Record]:
    """Archive the exact pinned completion and boundary before loading model weights."""
    folder = root / TRAINING_DIR / request["training_attempt"]
    receipt_path = attempt / "training_completion.json"
    _ = receipt_path.write_bytes((folder / "completion.json").read_bytes())
    receipt = read_object(receipt_path, request["training_receipt_sha256"])
    boundary_path = attempt / "training_boundary.json"
    _ = boundary_path.write_bytes((folder / "latest_boundary.json").read_bytes())
    boundary = read_object(boundary_path, receipt["boundary_sha256"])
    candidate = root / validate_training_boundary(request, receipt, boundary)
    require(
        candidate.resolve().parent == folder.resolve(),
        "Checkpoint resolved outside the training attempt",
    )
    milestone_name = f"{receipt['step']:06d}_{attempt_name(boundary['snapshot']['sft_segment_id'])}.json"
    telemetry_path = attempt / "training_milestone.json"
    _ = telemetry_path.write_bytes((folder / "milestones" / milestone_name).read_bytes())
    validate_training_milestone(read_object(telemetry_path, receipt["telemetry_sha256"]), receipt, boundary)
    return candidate, receipt


def chat_diagnostics(path: Path, candidate: StageEvalReport) -> Record:
    """Count literal duplicate bullets in the frozen narrow-chat passes."""
    expected = {row.case_id: row for row in candidate.cases if row.domain in {"chat", "chat_broad"}}
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(
        len(rows) == len(expected) == 256 and {row["case_id"] for row in rows} == set(expected),
        "Incomplete or duplicated development chat transcripts",
    )
    formal_passes = same = 0
    for row in rows:
        case = expected[row["case_id"]]
        fields = ("domain", "group_id", "passed", "failure_reason", "output_tokens")
        require(
            all(row[field] == getattr(case, field) for field in fields)
            and (row["stop_reason"] == "im_end") == case.valid_stop,
            "Development chat transcript disagrees with its case verdict",
        )
        if case.domain == "chat" and case.passed:
            content = row["content"]
            clean = content.removesuffix("\r\n") if content.endswith("\r\n") else content.removesuffix("\n")
            bullets = [line for line in clean.split("\n") if line.startswith("- ")]
            require(len(bullets) == 2, "Passed narrow chat transcript lacks two bullet lines")
            formal_passes += 1
            same += bullets[0] == bullets[1]
    return {
        "transcripts": len(rows),
        "sha256": sha256_file(path),
        "narrow_formal_passes": formal_passes,
        "narrow_passes_with_identical_bullets": same,
        "narrow_passes_with_distinct_bullets": formal_passes - same,
    }


app = modal.App("aro-cd2-sft-v10-dev")
runs_volume = modal.Volume.from_name(modal_train.RUNS_VOLUME_NAME, create_if_missing=False, version=2)
data_volume = modal.Volume.from_name(modal_train.DATA_VOLUME_NAME, create_if_missing=False, version=2)
image = modal_train.build_modal_image()


class VolumeAssessment(Assessment):
    """Commit every V9 assessment milestone to aro-runs."""

    def publish(self, status: str, details: Record) -> None:
        """Persist the upstream journal entry and commit it at once."""
        super().publish(status, details)
        runs_volume.commit()


@app.function(
    image=image,
    env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "4", "TORCHINDUCTOR_COMPILE_THREADS": "4"},
    gpu="H100!",
    cpu=modal_train.DEFAULT_CPU_CORES,
    memory=int(modal_train.DEFAULT_MEMORY_GIB * 1024),
    timeout=MAX_PROVIDER_SECONDS,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    volumes={str(DATA): data_volume.with_mount_options(read_only=True), str(RUNS): runs_volume},
)
def run_evaluation(request: Record) -> Record:
    """Run the exact V9 development path for one verified final V10 model."""
    os.umask(0o077)
    validate_request(request)
    stop = request["stop_deadline_unix"]
    require(time.time() < stop, "Evaluation deadline elapsed before the dispatch started")
    runs_volume.reload()
    attempt = RUNS / EVAL_DIR / request["eval_attempt"]
    attempt.mkdir(parents=True, exist_ok=False)
    request_sha = atomic_write_json(attempt / "request.json", request)
    _ = atomic_write_json(attempt / "protocol.json", PROTOCOL)
    _ = atomic_write_json(attempt / "claim.json", {
        "request_file_sha256": request_sha, "request_sha256": stable_json_sha256(request),
        "started_unix": time.time(), "modal_call_id": modal.current_function_call_id(),
    })
    runs_volume.commit()
    try:
        summary = score_candidate(request, attempt)
        summary["request_file_sha256"] = request_sha
        summary["completed_unix"] = time.time()
        require(summary["completed_unix"] < stop, "Evaluation reached the deadline before completion")
        _ = atomic_write_json(attempt / "completion.json", summary)
    except BaseException as exc:
        _ = atomic_write_json(attempt / "failure.json", {
            "schema": PROTOCOL["schema"], "request_file_sha256": request_sha,
            "type": type(exc).__name__, "time_unix": time.time(),
        })
        runs_volume.commit()
        raise
    runs_volume.commit()
    return summary


def score_candidate(request: Record, attempt: Path) -> Record:  # noqa: PLR0914
    """Qualify and score the one final checkpoint with the frozen V9 protocol."""
    require(torch.__version__ == TORCH_VERSION, "Torch differs from the settled V9 runtime")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one CUDA device")
    require(torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3", "Expected matched V9 H100 hardware")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Missing strict FP32 workspace")
    torch.set_num_threads(4)
    tok, panel, retention = build_panel(TOKENIZER, PUBLIC_CACHE)
    controls = load_controls(RUNS, panel, retention)
    checkpoint, training = copy_training_lineage(RUNS, request, attempt)
    checkpoint_sha = request["checkpoint_sha256"]
    payload = {
        "campaign_attempt": request["eval_attempt"],
        # Assessment uses this field for its cache and protocol namespace.
        "approval_sha256": PROTOCOL_SHA,
        "calibration_sha256": V9_CALIBRATION_SHA,
        "parent_checkpoint": str(checkpoint.relative_to(RUNS)),
        "parent_sha256": checkpoint_sha,
        "stage": "eval",
        "eval_stage": "sft",
        "eval_panel": "dev",
        "eval_cases_per_domain": 128,
        "eval_grounded_cases": 128,
        "eval_max_new_tokens": 1024,
        "seed": 42,
        "enforce_c8_contract": True,
        "allow_fixture": False,
        "public_eval_cache_dir": str(PUBLIC_CACHE),
        "public_eval_max_examples": 128,
        "sandbox_backend": "modal",
        "lineage_receipt_sha256": request["training_receipt_sha256"],
        "request_sha256": stable_json_sha256(request),
    }
    payload_sha = atomic_write_json(attempt / "assessment_request.json", payload)
    stop = request["stop_deadline_unix"]
    verified_probe = _verified_probe_panel(TOKENIZER, TOK_SHA, B01_SFT_PROBE_SHA256)
    assessment = VolumeAssessment(attempt, payload, verified_probe, stop)
    with assessment.record_failures():
        assessment.progress({"stage": "dev", "matched_panel_sha256": PANEL_SHA})
        dev = torch.device("cuda", 0)
        model, meta = load_strict_fp32_master(checkpoint, checkpoint_sha, dev)
        _ = _validate_checkpoint_lineage(
            model, meta, enforce_c8=True, expected_max_seq_len=2048,
            expected_tok_sha=TOK_SHA, expected_corpus_sha=CORPUS_SHA, label="V10 evaluation checkpoint",
        )
        require(model.cfg.readout_gap_version == 2, "V10 checkpoint has the wrong readout gap")
        expected_summary = {
            "step": training["step"], "stage": "sft", "parent_sha256": BASE_SHA,
            "tokens_seen": training["consumed_positions"], "input_sha256": training["manifest_sha256"],
            "lineage_sha256": training["lineage_sha256"],
        }
        require(
            isinstance(meta.get("summary"), dict)
            and all(meta["summary"].get(key) == value for key, value in expected_summary.items()),
            "Inference checkpoint summary disagrees with V10 training lineage",
        )
        random.seed(42)
        seed_all(42)
        evidence = attempt / "evidence"
        with _campaign_eval_scope(model, dev, RUNS, payload):
            result = _run_eval_stage(
                model, payload, DistributedContext(),
                tok=tok, tok_path=TOKENIZER, tok_sha=TOK_SHA, corpus_sha=CORPUS_SHA,
                build_dir=None, manifest=None, checkpoint_sha256=checkpoint_sha, dev=dev,
                data_root=RUNS, output_root=evidence, attempt_dir=attempt, stop_deadline_unix=stop,
                assessment=assessment,
            )
        candidate = validate_report(result["report"], checkpoint_sha, panel, retention, evidence / RETENTION_DIR)
        require(
            2 <= result["sandbox_calls"] <= 642
            and math.isfinite(result["sandbox_wall_s"]) and result["sandbox_wall_s"] > 0
            and round(result["sandbox_wall_s"] * SANDBOX_USD_PER_HOUR / 3600.0, 6) == result["sandbox_spend_usd"],
            "Sandbox work differs from the expected development verifier accounting",
        )
        probe_path = attempt / "probes" / f"{checkpoint_sha}.json"
        probe_sha = assessment.probes[checkpoint_sha]
        validate_probe(read_object(probe_path, probe_sha), checkpoint_sha)
        transcript_summary = chat_diagnostics(attempt / "dev_chat_transcripts.jsonl", candidate)
        comparison_sha = atomic_write_json(
            attempt / "comparison.json", {**comparison(candidate, controls), "chat_diagnostics": transcript_summary},
        )
        assessment.finish({**result, "comparison_sha256": comparison_sha})
    return {
        "schema": PROTOCOL["schema"], "status": "complete", "eval_attempt": request["eval_attempt"],
        "request_sha256": stable_json_sha256(request), "checkpoint_sha256": checkpoint_sha,
        "protocol_sha256": PROTOCOL_SHA, "panel_sha256": PANEL_SHA, "scored_cases": len(candidate.cases),
        "retention_sha256": candidate.retention_sha256, "probe_sha256": probe_sha,
        "assessment_request_sha256": payload_sha,
        "telemetry_sha256": sha256_file(attempt / "telemetry.json"),
        "assessment_sha256": sha256_file(attempt / "assessment.json"),
        "comparison_sha256": comparison_sha,
        "chat_transcripts_sha256": transcript_summary["sha256"],
        "sandbox_calls": result["sandbox_calls"], "sandbox_wall_s": result["sandbox_wall_s"],
        "sandbox_estimated_usd": result["sandbox_spend_usd"],
    }


@app.local_entrypoint()
def evaluate(
    eval_attempt: str,
    training_attempt: str,
    checkpoint_sha256: str,
    training_receipt_sha256: str,
    timeout_seconds: int = MAX_WORKER_SECONDS,
) -> None:
    """Submit one direct ephemeral assessment and save its local dispatch evidence."""
    os.umask(0o077)
    request = make_request(
        eval_attempt, training_attempt, checkpoint_sha256, training_receipt_sha256,
        timeout_seconds, app.app_id or "", now=time.time(),
    )
    require(runtime_identity() == RUNTIME_SHA, "Use the frozen V9 evaluation runtime from the clean source export")
    dispatch = Path(__file__).resolve().parent / "dispatches" / request["eval_attempt"]
    dispatch.mkdir(parents=True, exist_ok=False)
    _ = atomic_write_json(dispatch / "request.json", request)
    print(f"Dispatch {eval_attempt} using app {app.app_id} to {EVAL_DIR / eval_attempt}", flush=True)  # noqa: T201
    result = run_evaluation.remote(request)
    require(
        result["request_sha256"] == stable_json_sha256(request)
        and result["status"] == "complete" and result["panel_sha256"] == PANEL_SHA,
        "Modal result does not match this dispatch",
    )
    _ = atomic_write_json(dispatch / "result.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)  # noqa: T201


def replay(  # noqa: PLR0914
    attempt: Path, expected_request: Record, controls_root: Path, panel: EvalPanel, inputs: RetentionInputs,
) -> Record:
    """Verify a copied attempt directory and independently reconstruct its comparison."""
    validate_request(expected_request)
    complete = read_object(attempt / "completion.json")
    require(
        complete["status"] == "complete"
        and complete["schema"] == PROTOCOL["schema"]
        and complete["eval_attempt"] == expected_request["eval_attempt"]
        and complete["request_sha256"] == stable_json_sha256(expected_request)
        and complete["protocol_sha256"] == PROTOCOL_SHA
        and complete["panel_sha256"] == PANEL_SHA
        and complete["scored_cases"] == 1152
        and complete["checkpoint_sha256"] == expected_request["checkpoint_sha256"]
        and not (attempt / "failure.json").exists(),
        "Missing or contradictory development evaluation completion",
    )
    require(read_object(attempt / "protocol.json") == PROTOCOL, "Changed development protocol")
    request = read_object(attempt / "request.json", complete["request_file_sha256"])
    require(request == expected_request, "Download does not correspond to the submitted request")
    claim = read_object(attempt / "claim.json")
    require(
        claim["request_file_sha256"] == complete["request_file_sha256"]
        and claim["request_sha256"] == complete["request_sha256"]
        and request["dispatch_unix"] <= claim["started_unix"] <= complete["completed_unix"] < request["stop_deadline_unix"],
        "Invalid dispatch claim or deadline",
    )
    payload = read_object(attempt / "assessment_request.json", complete["assessment_request_sha256"])
    checkpoint = complete["checkpoint_sha256"]
    require(
        payload["campaign_attempt"] == request["eval_attempt"]
        and payload["eval_panel"] == "dev" and payload["eval_stage"] == "sft"
        and payload["parent_sha256"] == checkpoint
        and payload["request_sha256"] == complete["request_sha256"]
        and payload["lineage_receipt_sha256"] == request["training_receipt_sha256"]
        and payload["approval_sha256"] == PROTOCOL_SHA,
        "Assessment payload points to another checkpoint or protocol",
    )
    saved_lineage = read_object(attempt / "training_completion.json", request["training_receipt_sha256"])
    boundary = read_object(attempt / "training_boundary.json", saved_lineage["boundary_sha256"])
    _ = validate_training_boundary(request, saved_lineage, boundary)
    validate_training_milestone(
        read_object(attempt / "training_milestone.json", saved_lineage["telemetry_sha256"]),
        saved_lineage, boundary,
    )
    telemetry = read_object(attempt / "telemetry.json", complete["telemetry_sha256"])
    history = telemetry["history"]
    times = [event["time"] for event in history]
    require(
        telemetry["status"] == "complete" and telemetry["panel"] == "dev"
        and telemetry["attempt"] == request["eval_attempt"]
        and telemetry["checkpoint_sha256"] == checkpoint
        and telemetry["request_sha256"] == stable_json_sha256(payload)
        and telemetry["panel_sha256"] == B01_SFT_PROBE_SHA256
        and telemetry["precision"] == PROTOCOL["precision"]
        and telemetry["readout_gap_version"] == PROTOCOL["readout_gap_version"]
        and telemetry["torch"] == TORCH_VERSION and telemetry["device"] == "NVIDIA H100 80GB HBM3"
        and telemetry["probes"] == {checkpoint: complete["probe_sha256"]}
        and history[-1]["status"] == "complete"
        and history[-1]["details"] == {"assessment_sha256": complete["assessment_sha256"]}
        and times == sorted(times)
        and claim["started_unix"] <= times[0] <= times[-1] <= complete["completed_unix"],
        "Assessment telemetry diverges from the claimed development protocol or request",
    )
    require(
        stable_json_sha256(read_object(attempt / "probe_panel.json")) == B01_SFT_PROBE_SHA256,
        "V10 qualification probe panel changed",
    )
    validate_probe(read_object(attempt / "probes" / f"{checkpoint}.json", complete["probe_sha256"]), checkpoint)
    events = [event["details"] for event in history if "report_sha256" in event["details"]]
    require(len(events) == 1, "Evaluation needs exactly one qualified development report")
    event = events[0]
    raw_report = read_object(attempt / "reports" / f"{checkpoint}.json", event["report_sha256"])
    recorded = read_object(attempt / "assessment.json", complete["assessment_sha256"])
    report = validate_report(raw_report, checkpoint, panel, inputs, attempt / "evidence" / RETENTION_DIR)
    require(
        event["checkpoint_sha256"] == checkpoint and event["panel_sha256"] == PANEL_SHA
        and event["cases"] == len(report.cases)
        and event["retention_sha256"] == complete["retention_sha256"] == report.retention_sha256
        and recorded["report"] == raw_report
        and recorded["comparison_sha256"] == complete["comparison_sha256"]
        and recorded["sandbox_calls"] == complete["sandbox_calls"]
        and recorded["sandbox_wall_s"] == complete["sandbox_wall_s"]
        and recorded["sandbox_spend_usd"] == complete["sandbox_estimated_usd"],
        "Saved assessment or report is inconsistent with its completion evidence",
    )
    chat = chat_diagnostics(attempt / "dev_chat_transcripts.jsonl", report)
    require(chat["sha256"] == complete["chat_transcripts_sha256"], "Transcript digest changed")
    controls = load_controls(controls_root, panel, inputs)
    expected = {**comparison(report, controls), "chat_diagnostics": chat}
    archived = read_object(attempt / "comparison.json", complete["comparison_sha256"])
    require(stable_json_sha256(archived) == stable_json_sha256(expected), "Comparison does not reproduce")
    return archived


def main() -> None:
    """Rebuild the development roster and verify archived evidence locally without model inference."""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--tokenizer-path", type=Path, default=Path("tmp/sft9/work/verified-corpus/tokenizer.json"))
    parser.add_argument("--public-cache", type=Path, default=Path("tmp/sft9/reviews/r06/bundle/public_base_eval"))
    parser.add_argument("--controls-root", type=Path, default=Path("tmp/sft9/remote"))
    commands = parser.add_subparsers(dest="action", required=True)
    _ = commands.add_parser("controls", help="Reproduce the settled V9 control comparison")
    check = commands.add_parser("verify", help="Verify a local copy of a completed V10 evaluation")
    check.add_argument("--attempt-dir", required=True, type=Path)
    check.add_argument("--dispatch-request", required=True, type=Path)
    ns = parser.parse_args()
    _, panel, inputs = build_panel(ns.tokenizer_path, ns.public_cache)
    if ns.action == "controls":
        controls = load_controls(ns.controls_root, panel, inputs)
        v9 = controls.pop("v9")
        delta = promotion_report("sft", controls["v5"], v9, require_reference=False).primary_delta
        report = {
            "panel_sha256": panel.sha256(),
            "retention_inputs_sha256": inputs.sha256,
            "per_model_cases": len(panel.cases),
            "v9_vs_v5_primary": asdict(delta),
            "validated_controls": [*controls, "v9"],
        }
    else:
        returned = ns.dispatch_request.with_name("result.json")
        if returned.is_file():
            require(
                read_object(returned) == read_object(ns.attempt_dir / "completion.json"),
                "Downloaded completion differs from the dispatch result returned by Modal",
            )
        report = replay(ns.attempt_dir, read_object(ns.dispatch_request), ns.controls_root, panel, inputs)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
