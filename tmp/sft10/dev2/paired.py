"""Matched development-only assessment of V5 and V10."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import replace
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
    CORPUS_SHA,
    TOK_SHA,
    V5_SHA,
    V5_PATH,
    runtime_identity,
)
from aro.train.posttrain_assessment import Assessment
from aro.train.posttrain_config import B01_SFT_PROBE_SHA256
from aro.train.posttrain_eval import (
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

    from aro.train.posttrain_eval import EvalPanel, StageEvalReport
    from aro.train.posttrain_retention import RetentionInputs

type Record = dict[str, Any]

RUNS = Path("/runs")
DATA = Path("/data")
TOKENIZER = DATA / "scaling_v5/sota_v5_21b/b01/tokenizer.json"
PUBLIC_CACHE = RUNS / "public_eval_cache/v3_099a0fa13a42"
TRAINING_DIR = Path("posttrain/aro717-cd2-v10-hopper2/attempts")
EVAL_DIR = Path("posttrain/aro717-cd2-v10-hopper2/evaluations")
RETENTION_DIR = Path("posttrain/eval_cache/retention")
BASE_PANEL_SHA = "cd4375992a62cd1060b0397e4f8f852d0bb9760d05cc421001415bad2c7fc3a9"
PANEL_SHA = "9b88ec0a49f5c37966bf6c925b264f59af01a56c9b26034fac5ffb957bc540c2"
RETENTION_INPUTS_SHA = (
    "92c68dbf1a1ec6067aee0ab48edde081ad37f01f8fcac50f578ed6f91dd30a0f"
)
RUNTIME_SHA = "efb36ae833ff081fb5b35fb1e22fd7f008e8c48de371495cf11f3d2af9a92393"
TORCH_VERSION = "2.16.0+cu132"
RUNTIME = f"{TORCH_VERSION}-cuda-1"
MODELS = {
    "v5": (V5_PATH, V5_SHA),
    "v10": (
        str(TRAINING_DIR / "v10-fasttrain01/checkpoint_step_004260.pt"),
        "cf949f0c3df795fd064477b299f016fc566b177463223434150b9b5626a854c0",
    ),
}
PROTOCOL = {
    "schema": "cd2-sft-capabilities-v2",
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
    "models": MODELS,
    "world_size": 1,
}
PROTOCOL_SHA = stable_json_sha256(PROTOCOL)
MAX_PROVIDER_SECONDS = 750
MAX_WORKER_SECONDS = 690
MIN_WORKER_SECONDS = 120


def require(condition: object, reason: str) -> None:
    """Reject invalid evidence even when Python assertions are disabled."""
    if not condition:
        raise ValueError(reason)


def read_object(path: Path, expected_digest: object | None = None) -> Record:
    """Check the file SHA-256 before parsing its JSON object."""
    raw = path.read_bytes()
    if expected_digest is not None:
        require(
            hashlib.sha256(raw).hexdigest() == str(expected_digest),
            f"File digest mismatch for {path.name}",
        )
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected a JSON object in {path.name}")
    return obj


def build_panel(
    tokenizer_path: Path, public_cache: Path
) -> tuple[Tokenizer, EvalPanel, RetentionInputs]:
    """Rebuild the exact matched dev roster and replay the raw and public retention identity."""
    require(
        runtime_identity() == RUNTIME_SHA,
        "Use the frozen matched evaluation runtime from the clean source export",
    )
    require(sha256_file(tokenizer_path) == TOK_SHA, "Wrong B01 tokenizer digest")
    tok = load_verified_tokenizer(tokenizer_path)
    panel, _, _, _ = build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=128,
        seed=42,
        max_new_tokens=1024,
        model_max_seq_len=2048,
        tokenizer_path=tokenizer_path,
        grounded_cases=128,
    )
    require(
        len(panel.cases) == 1152 and panel.sha256() == BASE_PANEL_SHA,
        "Wrong development roster",
    )
    inputs = freeze_retention_inputs(
        panel,
        tok,
        tokenizer_path,
        public_cache,
        max_examples=128,
        sandbox="modal",
        runtime=RUNTIME,
    )
    panel = replace(panel, verifier_version=f"{panel.verifier_version}-{inputs.sha256}")
    require(
        inputs.sha256 == RETENTION_INPUTS_SHA and panel.sha256() == PANEL_SHA,
        "Frozen retention or development panel differs from the matched matched comparison",
    )
    return tok, panel, inputs


def validate_probe(probe: Record, checkpoint: str) -> None:
    """Require the matched numerical and graph replay gates for this checkpoint."""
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
        and (decode["rows"], decode["width"], decode["steps"], decode["capacity"])
        == (64, 95, 8, 1119)
        and decode["full_prefix_comparisons"] == 2,
        "Checkpoint failed the matched strict FP32 probe or decoder qualification",
    )


def validate_report(
    raw: Record,
    checkpoint: str,
    panel: EvalPanel,
    inputs: RetentionInputs,
    retention_root: Path,
) -> StageEvalReport:
    """Validate the full matched case roster and its reproducible retention evidence."""
    report = _stage_eval_report_from_dict(raw)
    require(
        report.checkpoint_sha256 == checkpoint
        and report.stage == "sft"
        and report.panel_kind == "dev"
        and report.panel_sha256 == PANEL_SHA
        and not report.truncated_by_deadline
        and report.contamination_hits == 0
        and len(report.cases) == 1152
        and (
            report.raw_scored_targets,
            len(report.raw_window_nll_sums),
            report.long_context_doc_count,
        )
        == (262_144, 128, 32),
        "Development report is incomplete, contaminated or mismatched",
    )
    validate_eval_roster(panel, report)
    validate_retention(retention_root, inputs, report)
    return report


app = modal.App("aro-cd2-dev-capabilities-v2")
runs_volume = modal.Volume.from_name(
    modal_train.RUNS_VOLUME_NAME, create_if_missing=False, version=2
)
data_volume = modal.Volume.from_name(
    modal_train.DATA_VOLUME_NAME, create_if_missing=False, version=2
)
image = modal_train.build_modal_image()


class VolumeAssessment(Assessment):
    """Commit every matched assessment milestone to aro-runs."""

    def publish(self, status: str, details: Record) -> None:
        """Persist the upstream journal entry and commit it at once."""
        super().publish(status, details)
        runs_volume.commit()


@app.function(
    image=image,
    env={
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": "4",
        "TORCHINDUCTOR_COMPILE_THREADS": "4",
    },
    gpu="H100!",
    cpu=modal_train.DEFAULT_CPU_CORES,
    memory=int(modal_train.DEFAULT_MEMORY_GIB * 1024),
    timeout=MAX_PROVIDER_SECONDS,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    volumes={
        str(DATA): data_volume.with_mount_options(read_only=True),
        str(RUNS): runs_volume,
    },
)
def run_evaluation(request: Record) -> Record:
    """Run the exact matched development path for one verified checkpoint."""
    os.umask(0o077)
    label = request["label"]
    require(
        request["protocol_sha256"] == PROTOCOL_SHA
        and request["eval_attempt"] == f"cap2-{label}-" + request["tag"]
        and re.fullmatch(r"[a-z0-9]{2,10}", request["tag"])
        and request["checkpoint_sha256"] == MODELS[label][1]
        and request["stop_deadline_unix"] <= time.time() + MAX_WORKER_SECONDS + 2,
        "Invalid request",
    )
    stop = request["stop_deadline_unix"]
    require(
        time.time() < stop, "Evaluation deadline elapsed before the dispatch started"
    )
    runs_volume.reload()
    attempt = RUNS / EVAL_DIR / request["eval_attempt"]
    attempt.mkdir(parents=True, exist_ok=False)
    request_sha = atomic_write_json(attempt / "request.json", request)
    _ = atomic_write_json(attempt / "protocol.json", PROTOCOL)
    _ = atomic_write_json(
        attempt / "claim.json",
        {
            "request_file_sha256": request_sha,
            "request_sha256": stable_json_sha256(request),
            "started_unix": time.time(),
            "modal_call_id": modal.current_function_call_id(),
        },
    )
    runs_volume.commit()
    try:
        summary = score_candidate(request, attempt)
        summary["request_file_sha256"] = request_sha
        summary["completed_unix"] = time.time()
        require(
            summary["completed_unix"] < stop,
            "Evaluation reached the deadline before completion",
        )
        _ = atomic_write_json(attempt / "completion.json", summary)
    except BaseException as exc:
        _ = atomic_write_json(
            attempt / "failure.json",
            {
                "schema": PROTOCOL["schema"],
                "request_file_sha256": request_sha,
                "type": type(exc).__name__,
                "time_unix": time.time(),
            },
        )
        runs_volume.commit()
        raise
    runs_volume.commit()
    return {
        "summary": summary,
        "artifacts": {
            str(p.relative_to(attempt)): p.read_bytes()
            for p in attempt.rglob("*")
            if p.is_file()
        },
    }


def score_candidate(request: Record, attempt: Path) -> Record:  # noqa: PLR0914
    """Qualify and score one checkpoint with the frozen matched protocol."""
    require(
        torch.__version__ == TORCH_VERSION,
        "Torch differs from the settled matched runtime",
    )
    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Expected one CUDA device",
    )
    require(
        torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3",
        "Expected matched matched H100 hardware",
    )
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "Missing strict FP32 workspace",
    )
    torch.set_num_threads(4)
    tok, panel, retention = build_panel(TOKENIZER, PUBLIC_CACHE)
    checkpoint = RUNS / MODELS[request["label"]][0]
    checkpoint_sha = request["checkpoint_sha256"]
    payload = {
        "campaign_attempt": request["eval_attempt"],
        # Assessment uses this field for its cache and protocol namespace.
        "approval_sha256": PROTOCOL_SHA,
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
        "request_sha256": stable_json_sha256(request),
    }
    atomic_write_json(attempt / "assessment_request.json", payload)
    stop = request["stop_deadline_unix"]
    verified_probe = _verified_probe_panel(TOKENIZER, TOK_SHA, B01_SFT_PROBE_SHA256)
    assessment = VolumeAssessment(attempt, payload, verified_probe, stop)
    with assessment.record_failures():
        assessment.progress({"stage": "dev", "matched_panel_sha256": PANEL_SHA})
        dev = torch.device("cuda", 0)
        model, meta = load_strict_fp32_master(checkpoint, checkpoint_sha, dev)
        _ = _validate_checkpoint_lineage(
            model,
            meta,
            enforce_c8=True,
            expected_max_seq_len=2048,
            expected_tok_sha=TOK_SHA,
            expected_corpus_sha=CORPUS_SHA,
            label="evaluation checkpoint",
        )
        random.seed(42)
        seed_all(42)
        evidence = attempt / "evidence"
        with _campaign_eval_scope(model, dev, RUNS, payload):
            result = _run_eval_stage(
                model,
                payload,
                DistributedContext(),
                tok=tok,
                tok_path=TOKENIZER,
                tok_sha=TOK_SHA,
                corpus_sha=CORPUS_SHA,
                build_dir=None,
                manifest=None,
                checkpoint_sha256=checkpoint_sha,
                dev=dev,
                data_root=RUNS,
                output_root=evidence,
                attempt_dir=attempt,
                stop_deadline_unix=stop,
                assessment=assessment,
            )
        candidate = validate_report(
            result["report"], checkpoint_sha, panel, retention, evidence / RETENTION_DIR
        )
        require(
            2 <= result["sandbox_calls"] <= 642
            and math.isfinite(result["sandbox_wall_s"])
            and result["sandbox_wall_s"] > 0
            and round(result["sandbox_wall_s"] * SANDBOX_USD_PER_HOUR / 3600.0, 6)
            == result["sandbox_spend_usd"],
            "Sandbox work differs from the expected development verifier accounting",
        )
        probe_path = attempt / "probes" / f"{checkpoint_sha}.json"
        probe_sha = assessment.probes[checkpoint_sha]
        validate_probe(read_object(probe_path, probe_sha), checkpoint_sha)
        assessment.finish(result)
    return dict(
        label=request["label"],
        checkpoint=checkpoint_sha,
        report=sha256_file(attempt / "assessment.json"),
        panel=panel.sha256(),
        probe=probe_sha,
        sandbox_calls=result["sandbox_calls"],
        sandbox_usd=result["sandbox_spend_usd"],
        retention=candidate.retention_sha256,
    )


@app.local_entrypoint()
def evaluate(tag: str, only: str = "both"):
    os.umask(0o077)
    require(re.fullmatch(r"[a-z0-9]{2,10}", tag), "bad tag")
    require(only in ("both", "v5", "v10"), "bad label")
    for label, (path, sha) in MODELS.items():
        if only not in ("both", label):
            continue
        name = f"cap2-{label}-{tag}"
        here = Path("tmp/sft10/dev2") / name
        here.mkdir(exist_ok=False)
        start = time.time()
        request = dict(
            label=label,
            checkpoint_sha256=sha,
            tag=tag,
            eval_attempt=name,
            protocol_sha256=PROTOCOL_SHA,
            app_id=app.app_id,
            dispatch_unix=start,
            stop_deadline_unix=start + MAX_WORKER_SECONDS,
        )
        atomic_write_json(here / "dispatch.json", request)
        print("Dispatching", name, app.app_id, flush=True)
        out = run_evaluation.remote(request)
        for key, data in out["artifacts"].items():
            f = here / key
            require(f.resolve().is_relative_to(here.resolve()), "bad artifact path")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        require(
            sha256_file(here / "assessment.json") == out["summary"]["report"],
            "digest mismatch",
        )
        print(name, time.time() - start, out["summary"], flush=True)
