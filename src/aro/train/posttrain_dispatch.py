"""Prepare a reviewed CD2 dispatch from a locally mirrored release and its paid history."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.posttrain_data import verify_build_with_sha
from aro.data.scaling_corpus import sha256_file
from aro.train import posttrain_admission as admission
from aro.train.posttrain_campaign import (
    ASSESSMENTS,
    CALIBRATIONS,
    CAMPAIGN_DIR,
    quote_calibration,
    quote_production,
)
from aro.train.posttrain_config import B01_SFT_PROBE_SHA256, sft_execution_policy
from aro.train.public_eval import CACHE_DIR

if TYPE_CHECKING:
    from pathlib import Path

    from aro.train.posttrain_campaign import (
        CampaignLedger,
        MeasuredRates,
        Quote,
    )

type Record = dict[str, object]


def _read(file: Path) -> Record:
    return cast("Record", json.loads(file.read_bytes()))


@dataclass(frozen=True, slots=True)
class Dispatch:
    """An immutable request digest and a single funded attempt."""

    request: Record
    quote: Quote
    pending: CampaignLedger


@dataclass(frozen=True, slots=True)
class Review:
    """One local readback of the approved schedule, including its exact data and implementation."""

    identity: Record
    approval_sha256: str

    @classmethod
    def verified(cls, directory: Path) -> Review:
        """Perform the full host-side readback before preparing a request."""
        manifest, sha = verify_build_with_sha(directory, require_complete=True, verify_masks=True)
        approval = directory / "admission"
        key = sha256_file(approval / "approval.json")
        receipt = _read(directory / "build_receipt.json")
        identity = admission.release_identity(directory, manifest, sha, int(str(receipt["sft_scored_tokens_target"])))
        _ = admission.verify_approval(approval, identity, key)
        if sha256_file(approval / "tokenizer.json") != admission.TOK_SHA:
            raise ValueError("Missing matched B01 tokenizer for offline replay")
        return cls(identity, key)

    def training(self, request: Record) -> None:
        """Use a fresh cooled parent and the same normalization, optimizer and full schedule in both modes."""
        request.update({
            "parent_checkpoint": admission.BASE_PATH, "parent_sha256": admission.BASE_SHA,
            "required_milestone": "21b", "batch_positions": 65_536, "peak_lr": 3e-5, "sft_fp8": "off",
            "sft_execution": sft_execution_policy("off", graph=True),
            "emb_lr_scale": 1.0, "radial_lr_scale": 1.0, "res_alpha_lr_scale": 1.0, "role_pairs_lr_scale": 1.0,
            "sft_scored_tokens": self.identity["target"], "total_steps": self.identity["steps"],
            "long_sft_fraction": 0.0, "segment_end_step": self.identity["steps"], "checkpoint_interval_s": 0.0,
        })


@dataclass(frozen=True, slots=True)
class History:
    """Only verified settlements for this approval can identify previous attempts."""

    root: Path
    ledger: CampaignLedger
    review: Review
    completed: dict[str, str]
    predecessor: str | None

    @classmethod
    def read(cls, root: Path, ledger: CampaignLedger, review: Review) -> History:
        """Read candidate and calibration identities from settled receipts. Never infer them from filenames."""
        completed: dict[str, str] = {}
        steps: dict[int, str] = {}
        for charge in ledger.attempts:
            if charge.incurred is None:
                raise ValueError("Resolve pending spending before dispatch")
            if charge.phase == "build":
                continue
            directory = root / admission.attempt_path(charge.attempt)
            receipt = directory / "settlement.json"
            if sha256_file(receipt) != charge.receipt_sha256:
                raise ValueError("Changed settlement during local readback")
            settlement = _read(receipt)
            request = _read(directory / "request.json")
            if stable_json_sha256(request) != charge.request_sha256 or settlement["attempt"] != charge.attempt:
                raise ValueError("Mismatched request during local readback")
            if request["approval_sha256"] != review.approval_sha256:
                continue
            job = admission.dispatch_job(request)
            if settlement["status"] == "unreconciled_final":
                raise ValueError("Reconcile the final SFT save before another dispatch")
            if settlement["status"] == "complete":
                if job in completed:
                    raise ValueError("Ambiguous completed campaign job")
                completed[job] = charge.attempt
            elif settlement["status"] == "interrupted" and job == "sft":
                snapshot = cast("Record", _read(directory / "latest_boundary.json")["snapshot"])
                step = int(str(snapshot["step"]))
                if step in steps:
                    raise ValueError("Ambiguous production predecessor")
                steps[step] = charge.attempt
        return cls(root, ledger, review, completed, steps[max(steps)] if steps else None)

    def rates(self) -> MeasuredRates:
        """Match both independent rate receipts against this review."""
        trials = [
            _read(self.root / admission.attempt_path(self.completed[f"calibrate-{mode}"]) / "calibration_receipt.json")
            for mode in ("sft", "eval")
        ]
        return admission.calibration_rates(trials[0], trials[1], self.review.approval_sha256)

    def _assessment(self, request: Record, job: str) -> None:
        candidate_attempt = self.completed["sft"]
        path, digest = admission.check_production_boundary(
            self.root, self.ledger, request, self.review.identity, attempt=candidate_attempt, final=True,
        )
        panel, _, model = job.partition("-")
        request.update({
            "stage": "eval", "eval_stage": "sft", "eval_panel": panel, "candidate_attempt": candidate_attempt,
            "parent_checkpoint": admission.V5_PATH if model == "v5" else path,
            "parent_sha256": admission.V5_SHA if model == "v5" else digest,
        })
        if panel in {"dev", "locked"}:
            request.update({
                "baseline_checkpoint": admission.BASE_PATH, "baseline_sha256": admission.BASE_SHA,
                "reference_checkpoint": admission.V4_PATH, "reference_sha256": admission.V4_SHA,
                "bootstrap_resamples": 10_000, "reference_report_path": None, "require_reference_report": True,
                "eval_cases_per_domain": 128, "eval_grounded_cases": 256 if panel == "locked" else 128,
                "eval_max_new_tokens": 1024, "public_eval_max_examples": 0 if panel == "locked" else 128,
            })
        if panel != "dev":
            request["dev_attempt"] = self.completed["dev"]
        if panel in {"public", "locked"}:
            if not {"transfer-v5", "transfer-candidate"} <= self.completed.keys():
                raise ValueError("Missing transfer comparison before confirmation")
            request["selection_sha256"] = sha256_file(self.root / CAMPAIGN_DIR / "selected.json")

    def _production(self, request: Record, job: str) -> Quote:
        rates = self.rates()
        identity = self.review.identity
        done = {k: v for k, v in self.completed.items() if k in ASSESSMENTS}
        request.update({
            "sft_calibration_attempt": self.completed["calibrate-sft"],
            "eval_calibration_attempt": self.completed["calibrate-eval"],
            "calibration_sha256": rates.calibration_sha256,
            "lineage_sha256": admission.lineage(
                self.review.approval_sha256, trial_attempt=None, calibration=rates.calibration_sha256,
            ),
            "completed_assessments": done, "start_step": 0,
        })
        if job == "sft":
            self.review.training(request)
            request["stage"] = job
            if self.predecessor:
                path, digest = admission.check_production_boundary(
                    self.root, self.ledger, request, identity, attempt=self.predecessor, final=False,
                )
                request.update({
                    "predecessor_attempt": self.predecessor, "resume_from": path, "resume_sha256": digest,
                    "resume_pointer_sha256": sha256_file((self.root / path).with_name("latest_boundary.json")),
                    "start_step": int(path.split("_")[-1].split(".")[0]),
                })
        elif job in ASSESSMENTS:
            self._assessment(request, job)
        else:
            raise ValueError("Unknown CD2 job")
        return quote_production(
            job, rates, int(str(identity["steps"])), start=int(str(request["start_step"])), completed=frozenset(done),
        )

    def prepare(self, job: str, attempt: str, now: float) -> Dispatch:
        """Quote the entire remaining experiment before reserving a specific attempt."""
        if job in self.completed:
            raise ValueError("Campaign job already complete")
        if job == "calibrate-sft" and "calibrate-eval" not in self.completed:
            raise ValueError("Measure development inference first")
        if job not in CALIBRATIONS and not set(CALIBRATIONS) <= self.completed.keys():
            raise ValueError("Production requires both matching calibration receipts")
        relative = admission.attempt_path(attempt)
        inputs = self.review.identity
        approval = self.review.approval_sha256
        request: Record = {
            "campaign_job": job, "campaign_attempt": attempt, "attempt_relpath": relative,
            "approval_sha256": approval, "campaign_target": inputs["target"],
            "build_relpath": admission.publication_path(str(inputs["build_id"]), approval),
            "tested_code_config_sha256": inputs["data_config_sha256"],
            "seed": 42, "expected_max_seq_len": 2048, "expected_corpus_manifest_hash": admission.CORPUS_SHA,
            "tokenizer_path": admission.TOKENIZER, "sft_probe_sha256": B01_SFT_PROBE_SHA256,
            "enforce_c8_contract": True, "allow_fixture": False, "resume_from": None,
            "sandbox_backend": "modal", "public_eval_cache_dir": str(CACHE_DIR),
        }
        if job in CALIBRATIONS:
            rates = None
            if job == "calibrate-sft":
                prior = self.completed["calibrate-eval"]
                request["eval_calibration_attempt"] = prior
                receipt = _read(self.root / admission.attempt_path(prior) / "calibration_receipt.json")
                rates = admission.inference_rates(receipt, approval)
            quote = quote_calibration(job, self.ledger, rates)
            self.review.training(request)
            request.update({
                "stage": "calibrate", "calibrate_for": job.removeprefix("calibrate-"),
                "calibration_receipt_relpath": f"{relative}/calibration_receipt.json",
                "lineage_sha256": admission.lineage(approval, trial_attempt=attempt, calibration=None),
            })
        else:
            quote = self._production(request, job)
        request.update({
            "campaign_timeout_s": quote.timeout, "stop_deadline_unix": quote.deadline(now),
            "gpu": "H100!:4" if quote.ranks == 4 else "H100!",
        })
        pending = quote.reserve(self.ledger, request)
        admission.validate_recipe(request, inputs, quote.ranks)
        admission.validate_ticket(request, pending, quote.ranks, now=now)
        admission.validate_history(self.root, request, pending, inputs)
        return Dispatch(request, quote, pending)
