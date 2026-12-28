"""Test paired calibration, measured admission and recovery by replaying an isolated fixture ledger."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import atomic_write_json
from aro.train import posttrain_admission as admission
from aro.train.posttrain_calibration import PARITY_LIMITS, rank_summary
from aro.train.posttrain_campaign import CampaignLedger
from aro.train.posttrain_config import sft_execution_policy
from aro.train.posttrain_dispatch import History, Review

if TYPE_CHECKING:
    from pathlib import Path

    from aro.train.posttrain_dispatch import Dispatch


def _draft() -> Review:
    return Review({
        "manifest_sha256": "e" * 64, "build_id": "pt_cd2_v9_fixture", "data_config_sha256": "b" * 64,
        "target": 16_777_216, "steps": 600, "positions": 65536 * 600, "scored": 16_791_117,
    }, "a" * 64)


def _settle(directory: Path, dispatch: Dispatch) -> CampaignLedger:
    request = dispatch.request
    attempt = str(request["campaign_attempt"])
    root = directory / str(request["attempt_relpath"])
    _ = atomic_write_json(root / "request.json", request)
    mode = str(request["calibrate_for"])
    trial: dict[str, object] = {
        "stage": "calibrate", "calibrate_for": mode, "probes_executed": [mode], "qualified": True,
        "gpu": request["gpu"], "world_size": dispatch.quote.ranks, "attempt": attempt,
        "request_sha256": stable_json_sha256(request), "approval_sha256": request["approval_sha256"],
        "lineage_sha256": request["lineage_sha256"], "parent_sha256": admission.BASE_SHA,
        "sft_fp8": "off", "batch_positions": 65_536, "max_seq_len": 2048, "startup_s": 5,
        "sft_execution": sft_execution_policy("off", graph=True), "use_compile": True,
        "truncated_by_deadline": False, "readout_gap_version": 2,
    }
    if mode == "eval":
        trial.update({
            "greedy_parity": True, "sandbox_qualified": True, "eval_tok_per_s": 5000, "short_tok_per_s": 5000,
            "sample_tok_per_s": 4000, "sandbox_call_s": 0.75, "raw_positions_per_s": 30000,
            "choice_examples_per_s": 300, "wiki_documents_per_s": 10, "long_documents_per_s": 10,
            "ranking_cases_per_s": 60,
            "decoder_check": {
                "rows": 64, "steps": 8, "graph_exact": True, "graph_replays": 4,
                "top_choice_changes": 0, "full_prefix_comparisons": 2,
            },
            "decode_measurements": {
                "chain": {"batch": 64, "cap": 1024, "positions_per_s": 5000},
                "single": {"batch": 64, "cap": 512, "positions_per_s": 5000},
                "sample": {"batch": 64, "cap": 1024, "positions_per_s": 4000},
            },
        })
    else:
        records = [{
            "rank": rank, "startup_s": 1.0, "boundary_s": 7.0, "reload_s": 6.0, "step_s": [4.0, *[16_384 / 3000] * 3],
            "peak_allocated_bytes": 55 << 30, "peak_reserved_bytes": 62 << 30, "device_bytes": 80 << 30,
            "errors": dict.fromkeys(PARITY_LIMITS, 0.0), "diagnostics_exact": True,
        } for rank in range(4)]
        trial.update({
            "strict_operands": True, "gradient_parity": True, "update_parity": True, "rank_count": 4,
            "reload_exact": True, "diagnostics_exact": True, "sim_max": 0.00001, "steps_completed": 4,
            "consumed_tokens": 4 * 65_536, "final_loss": 4.2, "probe_s": 1,
            "rank_measurements": records, **rank_summary(records),
        })
    cost = 12345
    digest = atomic_write_json(root / "settlement.json", {
        "attempt": attempt, "request_sha256": stable_json_sha256(request), "incurred": cost,
        "phase": "calibration", "teardown_verified": True, "status": "complete",
        "calibration_receipt_sha256": atomic_write_json(root / "calibration_receipt.json", trial),
    })
    return dispatch.pending.settle(attempt, cost, digest)


def test_private_build_path_binds_the_admission(tmp_path: Path) -> None:
    identity = {**_draft().identity, "build_id": admission.PRIVATE_TRIAL}
    approvals = ["a" * 64, "b" * 64]
    for key in approvals:
        hist = History.read(tmp_path, CampaignLedger(), Review(identity, key))
        dispatch = hist.prepare("calibrate-eval", "example", 50.0)
        assert dispatch.request["build_relpath"] == admission.publication_path(admission.PRIVATE_TRIAL, key)
        for wrong in ("posttrain/data/" + admission.PRIVATE_TRIAL, "elsewhere", str(dispatch.request["build_relpath"]).replace(key, "0" * 64)):
            with pytest.raises(ValueError, match="build_relpath"):
                admission.validate_recipe({**dispatch.request, "build_relpath": wrong}, identity, 1)
    with pytest.raises(ValueError, match="SHA-256"):
        _ = admission.publication_path(admission.PRIVATE_TRIAL, "missing")
    with pytest.raises(ValueError, match="publication ID"):
        _ = admission.publication_path("pt_cd2_v9_../../a", approvals[0])


def test_one_stage_never_qualifies_a_training_job(tmp_path: Path) -> None:
    history = History.read(tmp_path, CampaignLedger(), _draft())
    with pytest.raises(ValueError, match="inference first"):
        _ = history.prepare("calibrate-sft", "bad", 100)
    first = history.prepare("calibrate-eval", "first", 100)
    with pytest.raises(ValueError, match="pending"):
        _ = History.read(tmp_path, first.pending, _draft())
    newer = History.read(tmp_path, _settle(tmp_path, first), _draft())
    with pytest.raises(ValueError, match="both matching"):
        _ = newer.prepare("sft", "early", 150)
    with pytest.raises(ValueError, match="already complete"):
        _ = newer.prepare("calibrate-eval", "second", 160)
    second = newer.prepare("calibrate-sft", "second", 180)
    assert second.request["parent_sha256"] == admission.BASE_SHA
    assert second.request["eval_calibration_attempt"] == "first"
    approved = History.read(tmp_path, _settle(tmp_path, second), _draft())
    train = approved.prepare("sft", "train", 300)
    assert train.request["lineage_sha256"] != second.request["lineage_sha256"]
    assert train.request["resume_from"] is None
    assert train.request["sft_execution"] == second.request["sft_execution"]
    assert train.request["total_steps"] == 600
    assert train.request["calibration_sha256"] == approved.rates().calibration_sha256
    assert train.quote.remaining["eval"] > 0
    assert train.pending.balances()["sft"] == train.quote.authorized
    trial = tmp_path / str(first.request["attempt_relpath"]) / "calibration_receipt.json"
    _ = atomic_write_json(trial, {"stale": True})
    with pytest.raises(ValueError, match="calibration_receipt_sha256"):
        admission.validate_history(tmp_path, train.request, train.pending, approved.review.identity)


def test_fresh_charge_required_for_each_new_timing_probe(tmp_path: Path) -> None:
    history = History.read(tmp_path, CampaignLedger(), _draft())
    job = history.prepare("calibrate-eval", "a", 1.0)
    with pytest.raises(ValueError, match="quote"):
        admission.validate_history(
            tmp_path, {**job.request, "campaign_timeout_s": 2500}, job.pending, history.review.identity,
        )
    with pytest.raises(ValueError, match="liability"):
        admission.validate_history(
            tmp_path, {**job.request, "approval_sha256": "9" * 64}, job.pending, history.review.identity,
        )
    paid = _settle(tmp_path, job)
    path = tmp_path / str(job.request["attempt_relpath"]) / "settlement.json"
    _ = atomic_write_json(path, {"incurred": 1})
    with pytest.raises(ValueError, match="Changed settlement"):
        _ = History.read(tmp_path, paid, _draft())
