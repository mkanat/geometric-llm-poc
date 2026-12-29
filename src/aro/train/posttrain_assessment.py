"""Persist matched evaluation evidence and execute the fixed four-suite confirmation."""

from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from aro.data.benchmark_registry import (
    posttrain_benchmark_registry_sha256,
    stable_json_sha256,
)
from aro.data.scaling_corpus import atomic_write_json
from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.train.posttrain_eval import CD2_DECODE_ROWS
from aro.train.posttrain_eval_calibration import qualify_decoder
from aro.train.posttrain_probes import measure_probe
from aro.train.posttrain_public_eval import (
    PUBLIC_EVAL_SCORER_VERSION,
    PUBLIC_GATE_EXPECTED_COUNTS,
    PUBLIC_GATE_TASK_SHAS,
    evaluate_posttrain_public_suite,
    public_release_protocol,
)
from aro.train.posttrain_sandbox import qualify_sandbox_backend
from aro.train.public_eval import encode_predictions_jsonl_gz

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from tokenizers import Tokenizer

    from aro.models.aro_lm import AROLanguageModel
    from aro.train.posttrain_probes import ProbePanel
    from aro.train.posttrain_sandbox import SandboxBackend

type Record = dict[str, object]


@dataclass
class Assessment:
    """Keep immutable per-checkpoint probe reports and an atomic journal for each evaluation attempt."""

    output: Path
    payload: Record
    panel: ProbePanel
    stop: float
    probes: dict[str, str] = field(default_factory=dict)
    history: list[Record] = field(default_factory=list)

    def publish(self, status: str, details: Record) -> None:
        """Commit every milestone, including failures and timeouts, without overwriting prior probes."""
        entry: Record = {"status": status, "time": time.time(), "details": details}
        self.history.append(entry)
        stage = self.payload.get("eval_stage")
        standalone = stage in {"pref", "rl"}
        record: Record = {
            "schema": f"{stage}-eval-1" if standalone else "cd2-eval-1",
            "attempt": self.output.name if standalone else self.payload["campaign_attempt"], "status": status,
            "request_sha256": stable_json_sha256(self.payload), "checkpoint_sha256": self.payload["parent_sha256"],
            "approval_sha256": None if standalone else self.payload["approval_sha256"],
            "calibration": self.payload.get("calibration_sha256"),
            "panel": self.payload.get("eval_panel", "calibration"), "panel_sha256": self.panel.digest(),
            "phase": "eval", "precision": "strict_fp32", "readout_gap_version": 2,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "torch": str(torch.__version__), "history": self.history, "probes": self.probes,
            "applicability": {
                "optimization": "inapplicable", "witness": "inapplicable", "recursive": "inapplicable",
                "memory": "inapplicable", "embedding_updates": "inapplicable", "multi_loss": "inapplicable",
                "inference": "applicable", "probe": "applicable",
                "retention": "applicable" if self.payload.get("eval_panel") in {"dev", "locked"} else "inapplicable",
            },
        }
        _ = stable_json_sha256(record)
        _ = atomic_write_json(self.output / "telemetry.json", record)

    @contextmanager
    def record_failures(self) -> Generator[None]:
        """Retain structured failures without recording raw prompts or generated programs."""
        try:
            yield
        except BaseException as exc:
            self.publish("failed", {"type": type(exc).__name__})
            raise

    def progress(self, details: Record) -> None:
        """Report durable partial work without interpreting it as a score."""
        self.publish("running", details)
        if not time.time() < self.stop:
            raise TimeoutError("Assessment reached its deadline")

    def qualify(self, model: AROLanguageModel, checkpoint: str, *, check_decode: bool) -> None:
        """Check strict probability invariance and compiled decoding before using a checkpoint."""
        if model.cfg.readout_gap_version != 2 or model.training:
            raise ValueError("Unexpected assessment mode")
        self.progress({"checking": checkpoint})
        _ = atomic_write_json(self.output / "probe_panel.json", self.panel.identity())
        emb = model.token_emb.detach()
        report = measure_probe(model, self.panel, emb, emb)
        report["drift_reference"] = "current checkpoint, no optimizer"
        report["checkpoint_sha256"] = checkpoint
        file = self.output / "probes" / f"{checkpoint}.json"
        self.probes[checkpoint] = atomic_write_json(file, report)
        if not report["qualified"]:
            raise ValueError("Assessment probe failed")
        if check_decode:
            session = StaticInferenceSession(model, compiled_decode_layers=compile_decode_layers(model), graph_decode=True)
            prompts = [self.panel.ids[:32 + i] for i in range(CD2_DECODE_ROWS)]
            report["decode"] = qualify_decoder(model, session, prompts, budget=1024, steps=8)
            self.probes[checkpoint] = atomic_write_json(file, report)
        self.progress({"qualified": checkpoint, "probe_sha256": self.probes[checkpoint]})

    def finish(self, results: Record) -> None:
        """Persist full results before marking the attempt complete."""
        if not self.probes or not time.time() < self.stop or results.get("stopped_early_reason"):
            raise ValueError("Missing or interrupted assessment")
        _ = stable_json_sha256(results)
        digest = atomic_write_json(self.output / "assessment.json", results)
        self.publish("complete", {"assessment_sha256": digest})


def public_confirmation(  # noqa: PLR0913
    model: AROLanguageModel, tok: Tokenizer, *, assessment: Assessment, backend: SandboxBackend,
    meta: Record, cache: Path, tokenizer_sha: str,
) -> Record:
    """Run all public items and retain the exact prediction archive under the current attempt."""
    start = time.monotonic()
    qualify_sandbox_backend(backend)
    index = 0

    def _progress(_: str) -> None:
        nonlocal index
        index += 1
        assessment.progress({"completed_suites": index})

    scores, hashes, predictions = evaluate_posttrain_public_suite(
        model, tok, cache_dir=cache, sandbox_backend=backend, max_examples=0,
        max_new_tokens=512, batch_size=CD2_DECODE_ROWS,
        progress_fn=_progress,
    )
    if (
        hashes != PUBLIC_GATE_TASK_SHAS or index != len(PUBLIC_GATE_EXPECTED_COUNTS)
        or len(predictions) != sum(PUBLIC_GATE_EXPECTED_COUNTS.values())
    ):
        raise ValueError("Missing public predictions or mismatched public inputs")
    required = {(name, index) for name, count in PUBLIC_GATE_EXPECTED_COUNTS.items() for index in range(count)}
    if {(p.get("task"), p.get("index")) for p in predictions} != required:
        raise ValueError("Public prediction keys do not cover the four suites exactly")
    archive = encode_predictions_jsonl_gz(predictions)
    path = assessment.output / "predictions.jsonl.gz"
    tmp = path.with_suffix(".tmp")
    _ = tmp.write_bytes(archive)
    _ = tmp.replace(path)
    report: Record = {
        "ok": True, "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "run_id": assessment.payload["campaign_attempt"], "device": torch.cuda.get_device_name(model.token_emb.device),
        "checkpoint": assessment.payload["parent_checkpoint"], "model": meta,
        "tokenizer": assessment.payload["tokenizer_path"], "tokenizer_sha256": tokenizer_sha,
        "posttrain_registry_sha256": posttrain_benchmark_registry_sha256(),
        "cache_dir": str(cache), "task_shas": hashes, "protocol": public_release_protocol(),
        "sandbox_qualified": True, "batch_size": CD2_DECODE_ROWS, "max_examples": 0, "max_new_tokens": 512,
        "results": scores, "elapsed_s": time.monotonic() - start,
        "predictions_sha256": hashlib.sha256(archive).hexdigest(),
    }
    return {
        "panel": "public", "checkpoint_sha256": meta["checkpoint_sha256"],
        "public_report_sha256": atomic_write_json(assessment.output / "public_report.json", report),
        "predictions_sha256": report["predictions_sha256"],
    }
