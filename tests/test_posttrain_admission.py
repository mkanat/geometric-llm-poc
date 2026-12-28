"""Fail-closed launch checks for curated SFT on a fixed CD2 parent."""

from __future__ import annotations

import hashlib
import json
import struct
import time
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import atomic_write_json
from aro.train import posttrain_admission as admission
from aro.train import posttrain_review
from aro.train.posttrain_calibration import PARITY_LIMITS, rank_summary
from aro.train.posttrain_campaign import (
    CAMPAIGN_DIR,
    CAMPAIGN_ID,
    CampaignLedger,
    Charge,
    h100_cost,
)
from aro.train.posttrain_config import B01_SFT_PROBE_SHA256, sft_execution_policy
from aro.train.posttrain_confirmation import confirmation_draws
from aro.train.posttrain_review import (
    verify_fresh_ballots,
    verify_membership,
    verify_reader_validation,
    verify_review,
    verify_review_history,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def test_dispatch_ticket_cannot_be_replayed_or_used_for_a_larger_request() -> None:
    attempt = "arm-a-01"
    request: dict[str, object] = {
        "campaign_attempt": attempt, "attempt_relpath": admission.attempt_path(attempt), "stage": "sft",
        "stop_deadline_unix": 1500, "campaign_timeout_s": 600,
    }
    reservation = Charge(attempt, "sft", stable_json_sha256(request), h100_cost(600, 4))
    ledger = CampaignLedger((reservation,))
    admission.validate_ticket(request, ledger, 4, now=1000.0)
    with pytest.raises(ValueError, match="Expired"):
        admission.validate_ticket(request, ledger, 4, now=1501.0)
    with pytest.raises(ValueError, match="Reserved request"):
        admission.validate_ticket({**request, "campaign_timeout_s": 900}, ledger, 4, now=1000.0)
    with pytest.raises(ValueError, match="liability"):
        admission.validate_ticket(request, ledger.settle(attempt, 50, "a" * 64), 4, now=1000.0)
    with pytest.raises(ValueError, match="exceeds authorized"):
        admission.validate_ticket(request, CampaignLedger((replace(reservation, authorized=100),)), 4, now=1000.0)
    with pytest.raises(ValueError, match="attempt ID"):
        _ = admission.attempt_path("../../unreviewed")


def test_exact_recipe_and_world_size() -> None:
    release: dict[str, object] = {"build_id": "pt_cd2_v9_r02", "data_config_sha256": "d" * 64, "target": 16_777_216, "steps": 680}
    payload: dict[str, object] = {
        "parent_checkpoint": admission.BASE_PATH, "tokenizer_path": admission.TOKENIZER,
        "stage": "sft", "gpu": "H100!:4", "seed": 42, "expected_max_seq_len": 2048,
        "expected_corpus_manifest_hash": admission.CORPUS_SHA, "parent_sha256": admission.BASE_SHA,
        "required_milestone": "21b", "batch_positions": 65536, "peak_lr": 3e-5, "sft_fp8": "off",
        "build_relpath": "posttrain/data/pt_cd2_v9_r02", "tested_code_config_sha256": "d" * 64,
        "sft_execution": sft_execution_policy("off", graph=True), "sft_probe_sha256": B01_SFT_PROBE_SHA256,
        "emb_lr_scale": 1.0, "radial_lr_scale": 1.0, "res_alpha_lr_scale": 1.0, "role_pairs_lr_scale": 1.0,
        "segment_end_step": 680, "checkpoint_interval_s": 0.0,
        "sft_scored_tokens": 16_777_216, "total_steps": 680, "long_sft_fraction": 0.0,
    }
    admission.validate_recipe(payload, release, 4)
    for key, wrong in (
        ("segment_end_step", 679), ("checkpoint_interval_s", 60),
        ("peak_lr", 3e-4), ("total_steps", 679), ("parent_sha256", admission.V5_SHA), ("sft_fp8", "safe"),
        ("sft_execution", "legacy"), ("sft_probe_sha256", ""), ("tested_code_config_sha256", None),
    ):
        with pytest.raises(ValueError, match=key):
            admission.validate_recipe({**payload, key: wrong}, release, 4)
    with pytest.raises(ValueError, match="rank count"):
        admission.validate_recipe(payload, release, 1)
    with pytest.raises(ValueError, match="production contract"):
        admission.validate_recipe({**payload, "allow_fixture": True}, release, 4)


_SOURCES = dict.fromkeys(("no_robots", "local_math", "opencodeinstruct", "openmathinstruct2", "smoltalk2_rewrite"), 1000)
_FRAME = [(stable_json_sha256([s, i]), s, 10) for s, n in _SOURCES.items() for i in range(n)]
_POPULATION: dict[str, object] = {
    "sources": _SOURCES, "scores": {s: 10 * n for s, n in _SOURCES.items()}, "frame_sha256": stable_json_sha256(_FRAME),
}


def test_dev_incumbent_requires_an_uncut_matching_report(tmp_path: Path) -> None:
    report: dict[str, object] = {
        "checkpoint_sha256": admission.V5_SHA, "panel_sha256": "a" * 64, "truncated_by_deadline": False,
    }
    file = tmp_path / "incumbent_report.json"
    result: dict[str, object] = {
        "report": {"panel_sha256": "a" * 64}, "incumbent_sha256": admission.V5_SHA,
        "incumbent_report_sha256": atomic_write_json(file, report),
    }
    admission.verify_dev_incumbent(tmp_path, result)
    for key, bad in (("checkpoint_sha256", admission.V4_SHA), ("panel_sha256", "b" * 64), ("truncated_by_deadline", True)):
        result["incumbent_report_sha256"] = atomic_write_json(file, {**report, key: bad})
        with pytest.raises(ValueError, match=key):
            admission.verify_dev_incumbent(tmp_path, result)


def test_private_trial_replays_complete_batches_without_unscheduled_tail() -> None:
    counts = [87, 51, 67, 45, 36]
    n = len(counts)
    order = admission.trial_update_order(n)
    assert order[:n] == list(range(n))
    assert sorted(order[n:]) == order[:n] != order[n:]
    assert order[n] != n - 1
    for step in range(n * 2):
        assert admission.trial_update_order(n)[step:] == order[step:]
    summary: dict[str, object] = {
        "total_steps": n, "total_packed_positions": 65_536 * n, "total_scored_tokens": sum(counts),
        "update_scored_tokens": counts, "domain_scored_tokens": {"chat": sum(counts)},
        "source_scored_tokens": {"no_robots": 100, "local_chat": sum(counts) - 100},
    }
    repeated = admission.trial_exposure(summary)
    assert repeated["total_steps"] == n * 2
    assert repeated["total_packed_positions"] == n * 2 * 65_536
    assert repeated["update_scored_tokens"] == [counts[i] for i in order]
    assert repeated["total_scored_tokens"] == sum(counts) * 2
    assert repeated["source_scored_tokens"] == {"no_robots": 200, "local_chat": 2 * (sum(counts) - 100)}
    assert repeated["domain_scored_tokens"] == {"chat": sum(counts) * 2}
    assert summary["total_steps"] == n
    with pytest.raises(ValueError, match="single-pass"):
        _ = admission.trial_exposure({**summary, "total_steps": n + 1})


def _sample() -> list[list[object]]:
    return [
        [stable_json_sha256([src, i]), "sample", src, 10, "pp--"]
        for src in _SOURCES
        for i in range(300 if src == "local_math" else 100)
    ]


def _results(rows: list[list[object]]) -> dict[str, object]:
    exposure: dict[str, object] = {}
    results: dict[str, object] = {"selected": len(rows), "pending": 0, "exposure_by_verdict": exposure}
    for verdict in ("pass", "fail", "uncertain"):
        scores = [int(str(r[3])) for r in rows if str(r[-1]).rstrip("-")[-1] == verdict[0]]
        results[verdict] = len(scores)
        if scores:
            exposure[verdict] = {"scored_tokens": {"known_rows": len(scores), "known_sum": sum(scores)}}
    return results


def _summary(phase: str, rows: list[list[object]]) -> dict[str, object]:
    sample = [r for r in rows if r[1] == "sample"]
    return {
        "audit_id": stable_json_sha256(phase),
        "review_sha256": ["1" * 64, "2" * 64],
        "excluded_invalid_train_lines": 0,
        "sample": _results(sample),
        "targeted_only": _results([r for r in rows if r[1] == "targeted"]),
        "strata": [
            {
                "source": src,
                "rows": n,
                "scored_tokens": {"known_rows": n, "known_sum": n * 10},
                **_results([r for r in sample if r[2] == src]),
            }
            for src, n in _SOURCES.items()
        ],
    }


def _confirmation(phase: str, frame: list[tuple[str, str, int]]) -> dict[str, object]:
    draws = confirmation_draws(frame, phase)
    selected = sorted({n for entries in draws.values() for n in entries})
    return {
        "phase": phase,
        "order_sha256": stable_json_sha256([phase, "order"]),
        "frame": frame, "frame_sha256": stable_json_sha256(frame),
        "draws_sha256": stable_json_sha256(draws),
        "review_sha256": [stable_json_sha256([phase, "confirmation", i]) for i in range(2)],
        "ballots": [[frame[i - 1][0], "pp--"] for i in selected],
    }


def _templates(order: str, frame: list[tuple[str, str, int]]) -> dict[str, object]:
    local = "".join(w for w, s, _ in frame if s == "local_math")
    return {
        "tokenizer_sha256": admission.TOK_SHA,
        "wire_sha256": hashlib.sha256(b"".join(bytes.fromhex(w) for w, _, _ in frame)).hexdigest(),
        "ordered_generated_wires_sha256": hashlib.sha256(local.encode()).hexdigest(),
        "scores": {"local_math": 10000}, "sources": {"local_math": 1000},
        "families": {"local_math": {"linear": 1000}},
        "imports_skipped": 4000, "python_probes": 0, "executed": False,
        "input_sha256": "5" * 64, "order_sha256": order,
    }


def _review(phase: str, digest: str) -> dict[str, object]:
    return {
        "audit_id": stable_json_sha256(phase),
        "phase": phase,
        "population_sha256": digest,
        "paired_screen": {"no_robots": 1000, "smoltalk2_rewrite": 1000},
        "screen_sha256": "3" * 64,
        "generator_review_sha256": "9" * 64,
        "open_families": [],
        "ballots": _sample(),
        "summary": _summary(phase, _sample()),
        "review_sha256": [stable_json_sha256([phase, "audit", i]) for i in range(2)],
        "order_sha256": stable_json_sha256([phase, "order"]),
        "confirmation": _confirmation(phase, _FRAME),
        "template_census": _templates(stable_json_sha256([phase, "order"]), _FRAME),
        "final_frame_sha256": _POPULATION["frame_sha256"],
        "held_wires": ["9" * 64],
        "changes": [],
    }


def _check_review(changes: dict[str, object]) -> str:
    entries = cast("list[list[object]]", changes.get("changes", []))
    removed = {row[0] for row in entries if row[1] == "removed"}
    added = [(str(row[0]), str(row[2]), int(str(row[3]))) for row in entries if row[1] == "added"]
    remaining = [r for r in _FRAME if r[0] not in removed]
    insertions = [[len(remaining) + i, row[0]] for i, row in enumerate(added, 1)]
    identity = stable_json_sha256(remaining + added)
    order = stable_json_sha256(["preview", "order"]) if not entries else stable_json_sha256(entries)
    report = {
        **_review("preview", "b" * 64), "insertions": insertions, "final_frame_sha256": identity,
        "final_order_sha256": order, "template_census": _templates(order, remaining + added), **changes,
    }
    return verify_review(report, "preview", "b" * 64, {**_POPULATION, "frame_sha256": identity})


def test_private_trial_binds_pool_exclusions_draws_and_both_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    holds = ["9" * 64]
    eligibility = {"screened_pool": _FRAME, "historical_holds": holds}
    key = stable_json_sha256(_FRAME)
    monkeypatch.setattr(posttrain_review, "_TRIAL_POOL", key)
    monkeypatch.setattr(posttrain_review, "_TRIAL_HOLDS", stable_json_sha256(holds))
    monkeypatch.setattr(posttrain_review, "_TRIAL_DRAW", key)
    # The fixture pools all 300 generated examples under one source.
    monkeypatch.setattr(posttrain_review, "_TRIAL_EXTRA", {**dict.fromkeys(_SOURCES, 80), "local_math": 280})

    def report(phase: str) -> dict[str, object]:
        item = _review(phase, key)
        del item["confirmation"], item["paired_screen"]
        draw = posttrain_review.trial_draw(_FRAME, phase)
        rows: list[list[object]] = [[h, "sample", s, n, "pp--"] for h, s, n in _FRAME if h in draw]
        item["ballots"] = rows
        summary = _summary(phase, rows)
        summary["review_sha256"] = [stable_json_sha256([phase, i]) for i in range(2)]
        item.update(original_frame=_FRAME, final_frame=_FRAME, original_frame_sha256=key, summary=summary)
        return item

    preview, scheduled = report("preview"), report("scheduled")

    def check(*, reverse: bool = False) -> None:
        posttrain_review.verify_trial_reviews(
            eligibility, preview, scheduled, populations=(_POPULATION, _POPULATION), digests=(key, key),
            records=reversed(_FRAME) if reverse else _FRAME,
        )

    check()
    actual = scheduled["ballots"]
    scheduled["ballots"] = preview["ballots"]
    with pytest.raises(ValueError, match="seeded draw"):
        check()
    scheduled["ballots"] = actual
    with pytest.raises(ValueError, match=r"independent screening|source coverage"):
        _ = verify_review(preview, "preview", key, _POPULATION)
    with pytest.raises(ValueError, match="order"):
        check(reverse=True)
    for field, value in (
        ("review_sha256", preview["review_sha256"]),
        ("final_frame", _FRAME[1:]),
        ("original_frame", list(reversed(_FRAME))),
        ("ballots", _sample()[1:]),
        ("held_wires", [_FRAME[0][0]]),
    ):
        previous = scheduled[field]
        scheduled[field] = value
        with pytest.raises(ValueError, match=r"trial|CD2|coverage|review"):
            check()
        scheduled[field] = previous
    holds.clear()
    with pytest.raises(ValueError, match="historical holds"):
        check()


def test_incomplete_or_single_review_cannot_pass_even_if_verdict_is_positive() -> None:
    for key, wrong in (
        ("population_sha256", "f" * 64),
        ("paired_screen", {"no_robots": 999}),
        ("open_families", ["interface"]),
        ("screen_sha256", None),
        ("ballots", _sample()[1:]),
        ("ballots", _sample() + _sample()[:1]),
    ):
        with pytest.raises(ValueError, match=r"CD2|independent screening|review coverage"):
            _ = _check_review({key: wrong})
    for votes in ("p---", "pu--", "pffp", "ff--", "uu--"):
        rows = _sample()
        rows[0][-1] = votes
        with pytest.raises(ValueError, match=r"blind judgments|dispute review|adverse vote"):
            _ = _check_review({"ballots": rows})


def test_recheck_holds_survive_favorable_rulings_and_cannot_reenter() -> None:
    rows = _sample()
    rows[0][-1] = "pfpp"
    dropped = [rows[0][0], "removed", "no_robots", 10, "-"]
    added = ["0" * 64, "added", "no_robots", 10, "pp"]
    assert _check_review({"ballots": rows, "changes": [dropped, added]})
    for wrong in ([*added[:-1], "pu"], [dropped[0], *added[1:]], dropped):
        with pytest.raises(ValueError, match=r"unreviewed replacement|invalid CD2 change"):
            _ = _check_review({"ballots": rows, "changes": [dropped, wrong]})


def test_approval_cannot_omit_targeted_cases_or_reassign_audited_exposure() -> None:
    rows = _sample()
    rows.append([_FRAME[500][0], "targeted", "no_robots", 10, "pp--"])
    summary = _summary("preview", rows)
    assert _check_review({"summary": summary, "ballots": rows})
    with pytest.raises(ValueError, match="audit queue"):
        _ = _check_review({"summary": summary})
    rows[-1][3] = 14
    with pytest.raises(ValueError, match="exposure differs"):
        _ = _check_review({"summary": summary, "ballots": rows})
    rows[-1][3] = 10
    rows[1][3], rows[200][3] = 9, 11
    with pytest.raises(ValueError, match="exposure differs"):
        _ = _check_review({"summary": summary, "ballots": rows})
    with pytest.raises(ValueError, match="original population"):
        _ = _check_review({"changes": [["a" * 64, "removed", "no_robots", 10, "-"]]})
    rows[200][-1] = "ff--"
    with pytest.raises(ValueError, match="dispute review"):
        _ = _check_review({"ballots": rows})


def test_sensitivity_includes_uncertainty_and_all_added_rows() -> None:
    rows = _sample()
    changes: list[list[object]] = []
    for pos in range(100, 103):
        rows[pos][-1] = "uuuu"
        changes.append([rows[pos][0], "removed", "local_math", 10, "-"])
    # Three of 300 is exactly 1%. Preserve it and withhold if replacements could change the decision.
    for pos in range(3):
        changes.append([stable_json_sha256(pos), "added", "local_math", 10, "pp"])
    with pytest.raises(ValueError, match="local limit"):
        _ = _check_review({"ballots": rows, "changes": changes})
    rows[100][-1] = "pp--"
    assert _check_review({"ballots": rows, "changes": changes, "summary": _summary("preview", rows)})


def test_private_trial_preserves_sample_ceiling_on_deletions() -> None:
    def check(n: int, *, add: bool = False, private: bool = True) -> None:
        rows = _sample()
        removals: list[list[object]] = []
        for i in range(400, 400 + n):
            assert rows[i][2] == "opencodeinstruct"
            rows[i][-1] = "uu--" if i == 400 else "ff--"
            removals.append([rows[i][0], "removed", "opencodeinstruct", 10, "-"])
        if add:
            removals.append(["a" * 64, "added", "opencodeinstruct", 10, "pp"])
        counts = {**_SOURCES, "opencodeinstruct": 1000 - n + int(add)}
        population = {"sources": counts, "scores": {s: v * 10 for s, v in counts.items()}}
        report = _review("preview", "b" * 64)
        report.update(ballots=rows, changes=removals, summary=_summary("preview", rows))
        _ = posttrain_review._verify_sample(  # pyright: ignore[reportPrivateUsage]
            report, "preview", "b" * 64, population, private_trial=private,
        )

    check(10)
    with pytest.raises(ValueError, match="opencodeinstruct limit"):
        check(11)
    with pytest.raises(ValueError, match="opencodeinstruct limit"):
        check(10, add=True)
    with pytest.raises(ValueError, match="opencodeinstruct limit"):
        check(10, private=False)


def test_length_weighting_and_targeted_findings() -> None:
    rows = _sample()
    rows[0][-2:] = [1500, "ff--"]
    removal = [rows[0][0], "removed", "no_robots", 1500, "-"]
    with pytest.raises(ValueError, match="tokens limit"):
        _ = _check_review({"ballots": rows, "changes": [removal]})
    rows[0][1] = "targeted"
    rows.append([_FRAME[500][0], "sample", "no_robots", 10, "pp--"])
    added = ["1" * 64, "added", "no_robots", 1500, "pp"]
    frame = _FRAME.copy()
    frame[0] = (*frame[0][:2], 1500)
    for i in range(700, 865):
        frame[i] = (*frame[i][:2], 1)
    frame[865] = (*frame[865][:2], 5)
    final = [*frame[1:], (str(added[0]), "no_robots", 1500)]
    identity = stable_json_sha256(final)
    report = {
        **_review("preview", "b" * 64), "ballots": rows, "changes": [removal, added],
        "summary": _summary("preview", rows), "confirmation": _confirmation("preview", frame),
        "insertions": [[len(frame), added[0]]], "final_frame_sha256": identity,
        "final_order_sha256": "d" * 64, "template_census": _templates("d" * 64, final),
    }
    with pytest.raises(ValueError, match="confirmation exceeds all/tokens"):
        _ = verify_review(report, "preview", "b" * 64, {**_POPULATION, "frame_sha256": identity})
    with pytest.raises(ValueError, match="adverse vote"):
        _ = _check_review({"ballots": rows})


def _validation(
    losses: tuple[tuple[str, str, str], ...] = (), /, **overrides: object,
) -> dict[str, object]:
    readers: dict[str, dict[str, object]] = {
        name: {
            "audit_id": stable_json_sha256(["calibration-v1", "a" * 64, 456, name]),
            "votes_sha256": stable_json_sha256([name]), "differences": [],
        }
        for name in ("match", "challenge")
    }
    counts = {"pass": 24, "fail": 48, "uncertain": 4}
    matrix = {name: {label: Counter({label: n}) for label, n in counts.items()} for name in readers}
    panel = {
        f"{label}{i}": {
            "reference": label, "row_sha256": stable_json_sha256([label, i]), "votes": dict.fromkeys(readers, label),
        }
        for label, n in counts.items() for i in range(n)
    }
    for name, case, vote in losses:
        label = str(panel[case]["reference"])
        cast("dict[str, str]", panel[case]["votes"])[name] = vote
        matrix[name][label][label] -= 1
        matrix[name][label][vote] += 1
        order = sorted(panel, key=lambda k: stable_json_sha256([readers[name]["audit_id"], k]))
        receipts = cast("list[dict[str, str]]", readers[name]["differences"])
        receipts.append({"case": case, "ref": f"1:{order.index(case) + 1}", "expected": label, "actual": vote})
        receipts.sort(key=lambda item: int(item["ref"].split(":")[1]))
    return {
        "readers": readers, "key_sha256": "a" * 64, "rubric_sha256": "b" * 64, "seed": 456,
        "case_votes": panel,
        "delivery_sha256": "c" * 64, "disposition_sha256": "d" * 64,
        "overall": {
            "reference_counts": counts, "reference_by_vote": matrix,
            "defects_accepted": [], "ambiguous_accepted": [], "clean_withheld": [],
            "clean_unanimously_failed": [], **overrides,
        },
    }


def test_reject_unqualified_readers_even_with_complete_corpus_reviews() -> None:
    verify_reader_validation(_validation())
    for key in ("defects_accepted", "ambiguous_accepted", "clean_unanimously_failed"):
        with pytest.raises(ValueError, match="shared control error"):
            verify_reader_validation(_validation(**{key: ["case01"]}))
    repeated = {"audit_id": "b" * 64, "votes_sha256": "c" * 64}
    with pytest.raises(ValueError, match="Repeated"):
        verify_reader_validation({**_validation(), "readers": dict.fromkeys(("match", "challenge"), repeated)})
    with pytest.raises(ValueError, match="control decisions"):
        verify_reader_validation(_validation(reference_counts={"pass": 18, "fail": 13, "uncertain": 2}))


def test_control_panel_detects_joint_errors_hidden_by_the_same_margins() -> None:
    separate = (("match", "pass1", "fail"), ("challenge", "pass2", "fail"))
    verify_reader_validation(_validation(separate, clean_withheld=["pass1", "pass2"]))
    together = (("match", "pass1", "fail"), ("challenge", "pass1", "fail"))
    with pytest.raises(ValueError, match="shared control error"):
        verify_reader_validation(_validation(together, clean_withheld=["pass1"]))
    for case in ("fail1", "uncertain1"):
        with pytest.raises(ValueError, match="shared control error"):
            verify_reader_validation(_validation((("match", case, "pass"), ("challenge", case, "pass"))))
    three = (*separate, ("match", "pass3", "uncertain"))
    with pytest.raises(ValueError, match="clean control losses"):
        verify_reader_validation(_validation(three, clean_withheld=["pass1", "pass2", "pass3"]))
    with pytest.raises(ValueError, match="reader matrix"):
        verify_reader_validation({**_validation(), "case_votes": _validation(separate)["case_votes"]})
    with pytest.raises(ValueError, match="form or seed"):
        verify_reader_validation({**_validation(), "seed": 457})


def _history(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    record = {
        "known_wires": ["9" * 64],
        "prior_controls": ["2" * 64],
        "unused_defects": [stable_json_sha256(["fail", i]) for i in range(48)],
    }
    monkeypatch.setattr(posttrain_review, "REVIEW_HISTORY_SHA256", stable_json_sha256(record))
    return {"review_history": record}


def test_actual_misses_required_and_reused_controls_block_qualification(monkeypatch: pytest.MonkeyPatch) -> None:
    history, validation = _history(monkeypatch), _validation()
    population: dict[str, object] = {"held_wires": ["9" * 64]}
    verify_review_history(history, validation, population, population)
    with pytest.raises(ValueError, match="historical hold"):
        verify_review_history(history, validation, population, {"held_wires": ["8" * 64]})
    with pytest.raises(ValueError, match="review history"):
        verify_review_history({"review_history": {}}, validation, population, population)
    panel = cast("dict[str, dict[str, str]]", validation["case_votes"])
    panel["fail8"]["row_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="actual prior"):
        verify_review_history(history, validation, population, population)
    panel["fail8"]["row_sha256"] = "2" * 64
    with pytest.raises(ValueError, match="Reused CD2 calibration"):
        verify_review_history(history, validation, population, population)


def test_confirmation_freezes_the_frame_and_both_sampling_units() -> None:
    preview = confirmation_draws(_FRAME, "preview")
    assert stable_json_sha256(preview) == "9602ade98bcf1142448b26eba9e83f20fef4edad4dc937a478a7c007a2a9654d"
    assert stable_json_sha256(confirmation_draws(_FRAME, "scheduled")) == (
        "d4ef00f6be602a18cb57234877faf0938f75134b427276f40925df6423956229"
    )
    assert len(preview) == 10
    assert sum(map(len, preview.values())) == 5600
    assert len({n for draw in preview.values() for n in draw}) == 3161
    with pytest.raises(ValueError, match="confirmation group"):
        _ = confirmation_draws(_FRAME[:-1000], "preview")
    with pytest.raises(ValueError, match="invalid CD2 confirmation"):
        _ = confirmation_draws([*_FRAME, _FRAME[0]], "preview")
    with pytest.raises(ValueError, match="phase"):
        _ = confirmation_draws(_FRAME, "retry")


def test_generated_census_must_match_the_final_order_and_each_family() -> None:
    base = _templates(stable_json_sha256(["preview", "order"]), _FRAME)
    for k, wrong in (
        ("wire_sha256", "7" * 64),
        ("ordered_generated_wires_sha256", "b" * 64),
        ("scores", {"local_math": 9999}),
        ("order_sha256", "3" * 64),
        ("families", {"local_math": {"linear": 999}}),
        ("executed", True),
    ):
        with pytest.raises(ValueError, match=r"template|static Python"):
            _ = _check_review({"template_census": {**base, k: wrong}})


def test_lost_stale_reused_and_unexpected_confirmations_are_rejected() -> None:
    report = _review("preview", "b" * 64)
    confirmation = cast("dict[str, object]", report["confirmation"])
    votes = cast("list[list[str]]", confirmation["ballots"])
    for key, wrong in (
        ("ballots", votes[1:]), ("ballots", votes + votes[:1]),
        ("ballots", [[votes[0][0], "pfpp"], *votes[1:]]),
        ("draws_sha256", "3" * 64), ("order_sha256", "1" * 64), ("phase", "scheduled"),
        ("frame", list(reversed(_FRAME))), ("review_sha256", report["review_sha256"]),
    ):
        with pytest.raises(ValueError, match="confirmation"):
            _ = verify_review(
                {**report, "confirmation": {**confirmation, key: wrong}}, "preview", "b" * 64, _POPULATION,
            )
    with pytest.raises(ValueError, match="Missing independent"):
        _ = _check_review({"confirmation": None})
    with pytest.raises(ValueError, match="final CD2 confirmation"):
        _ = _check_review({"final_frame_sha256": "3" * 64})
    with pytest.raises(ValueError, match="Reused CD2 ballot"):
        verify_fresh_ballots(_validation(), report, {**report, "phase": "scheduled"})


@pytest.mark.parametrize("unit", ["rows", "tokens"])
def test_confirmation_counts_each_draw_and_charges_every_replacement(unit: str) -> None:
    draws = confirmation_draws(_FRAME, "preview")
    counts = Counter(draws[f"dialogue/{unit}"])
    for hits in (2, 3):
        pos = next(k for k, n in counts.items() if n == hits and all(v.count(k) <= hits for v in draws.values()))
        wire, src, n = _FRAME[pos - 1]
        confirmation = _confirmation("preview", _FRAME)
        votes = cast("list[list[str]]", confirmation["ballots"])
        next(v for v in votes if v[0] == wire)[1] = "uu--"
        changes = [[wire, "removed", src, n, "-"], ["f" * 64, "added", src, n, "pp"]]
        report: dict[str, object] = {"confirmation": confirmation, "changes": changes}
        if hits == 2:
            assert _check_review(report)
            for i in range(2):
                changes += [
                    [_FRAME[995 + i][0], "removed", src, n, "-"],
                    [stable_json_sha256(["sub", i]), "added", src, n, "pp"],
                ]
        with pytest.raises(ValueError, match="confirmation exceeds dialogue"):
            _ = _check_review(report)


def test_match_scheduled_wires_across_bit_boundaries_and_check_held_rows(tmp_path: Path) -> None:
    ids = bytearray()
    bits = bytearray(32 * 2049 // 8)
    expected: list[tuple[str, str, int]] = []
    for i in range(32):
        body = struct.pack("<2H", 50 + i, 2)
        ids.extend(b"\0\0" + body + b"\0\0" + b"\3\0" * 2045)
        index = i * 2049 + 2
        bits[index // 8] |= 1 << (index % 8)
        expected.append((hashlib.sha256(body + b"\0\1").hexdigest(), "no_robots", 1))
    meta = {"sources": ["no_robots"], "record_scored_tokens": [1]}
    _ = (tmp_path / "meta.jsonl").write_text((json.dumps(meta) + "\n") * 32)
    _ = (tmp_path / "ids.bin").write_bytes(ids + b"unscheduled")
    _ = (tmp_path / "mask.bin").write_bytes(bits)
    assert list(admission.scheduled_wires(tmp_path, 1)) == expected
    preview: dict[str, object] = {"held_wires": ["9" * 64], "changes": []}
    scheduled = {
        **preview, "ballots": [[expected[0][0], "sample", "no_robots", 1, "pp--"]],
        "final_frame_sha256": stable_json_sha256(expected),
    }
    eligibility = {"paired_wires": {k: [src, n, "pp"] for k, src, n in expected}}
    verify_membership(expected, preview, scheduled, eligibility)
    with pytest.raises(ValueError, match="actual scheduled order"):
        verify_membership(reversed(expected), preview, scheduled, eligibility)
    with pytest.raises(ValueError, match="Held"):
        verify_membership(expected, {**preview, "held_wires": [expected[-1][0]]}, scheduled, eligibility)
    with pytest.raises(ValueError, match="Missing scheduled"):
        verify_membership(expected[1:], preview, scheduled, eligibility)
    with pytest.raises(ValueError, match="repeated"):
        verify_membership([*expected, *expected], preview, scheduled, eligibility)
    # Changing one token or moving a mask bit preserves source and loss counts.
    ids[2] += 50
    _ = (tmp_path / "ids.bin").write_bytes(ids)
    with pytest.raises(ValueError, match="paired approval"):
        verify_membership(admission.scheduled_wires(tmp_path, 1), preview, scheduled, eligibility)
    ids[2] -= 50
    _ = (tmp_path / "ids.bin").write_bytes(ids)
    bits[0] = 2
    _ = (tmp_path / "mask.bin").write_bytes(bits)
    with pytest.raises(ValueError, match="paired approval"):
        verify_membership(admission.scheduled_wires(tmp_path, 1), preview, scheduled, eligibility)
    _ = (tmp_path / "mask.bin").write_bytes(bits[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        _ = list(admission.scheduled_wires(tmp_path, 1))


def test_approval_authenticates_the_ordered_schedule_and_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admission, "runtime_identity", lambda: "d" * 64)

    def _digest(_: Path) -> str:
        return "5" * 64

    monkeypatch.setattr(admission, "protocol_digest", _digest)

    def _records(_: Path, steps: int) -> Iterator[tuple[str, str, int]]:
        assert steps == 1
        for source, count in _SOURCES.items():
            for i in range(count):
                yield stable_json_sha256([source, i]), source, 10

    monkeypatch.setattr(admission, "scheduled_wires", _records)
    release: dict[str, object] = {**_POPULATION, "steps": 1, "schedule_sha256": "a" * 64, "masks_sha256": "b" * 64}
    evidence = {
        name: atomic_write_json(tmp_path / f"{name}.json", {"fixture": name})
        for name in (
            "plan",
            "ordered_replay",
            "replacements",
            "transfer",
            "qualification",
        )
    }
    evidence["controls"] = atomic_write_json(tmp_path / "controls.json", _history(monkeypatch))
    evidence["reader_validation"] = atomic_write_json(tmp_path / "reader_validation.json", _validation())
    evidence["preview"] = atomic_write_json(tmp_path / "preview.json", _POPULATION)
    evidence["preview_review"] = atomic_write_json(
        tmp_path / "preview_review.json", _review("preview", evidence["preview"])
    )
    evidence["scheduled_review"] = atomic_write_json(
        tmp_path / "scheduled_review.json", _review("scheduled", stable_json_sha256(release))
    )
    evidence["eligibility"] = atomic_write_json(tmp_path / "eligibility.json", {
        "eligible": True, "schedule_sha256": "a" * 64, "known_bad_scheduled": 0,
        "paired_wires": {k: [src, n, "pp"] for k, src, n in _records(tmp_path, 1) if src in {"no_robots", "smoltalk2_rewrite"}},
        "unresolved_decisions": 0, "prior_negatives_replayed": True, "review_complete": True,
    })
    evidence["reviewer"] = atomic_write_json(tmp_path / "reviewer.json", {
        "skill": "sft-review", "fresh_context": True, "approved": True,
        "release_sha256": stable_json_sha256(release), "runtime_sha256": "d" * 64,
    })
    doc: dict[str, object] = {
        "campaign": CAMPAIGN_ID, "release": release, "independent_replay": release,
        "runtime_sha256": "d" * 64, "execution": sft_execution_policy("off", graph=True),
        "probe_sha256": B01_SFT_PROBE_SHA256, "parent_sha256": admission.BASE_SHA,
        "incumbent_sha256": admission.V5_SHA, "evidence_sha256": evidence,
        "decision": "approved", "unresolved_blockers": [], "known_bad_scheduled": 0,
    }
    path = tmp_path / "approval.json"
    digest = atomic_write_json(path, doc)
    assert admission.verify_approval(tmp_path, release, digest) == doc
    with pytest.raises(ValueError, match="release"):
        _ = admission.verify_approval(tmp_path, {**release, "masks_sha256": "f" * 64}, digest)
    changed = atomic_write_json(path, {**doc, "independent_replay": {**release, "masks_sha256": "f" * 64}})
    with pytest.raises(ValueError, match="approval digest"):
        _ = admission.verify_approval(tmp_path, release, digest)
    with pytest.raises(ValueError, match="independent_replay"):
        _ = admission.verify_approval(tmp_path, release, changed)
    _ = atomic_write_json(path, doc)
    _ = atomic_write_json(tmp_path / "scheduled_review.json", {"changed": True})
    with pytest.raises(ValueError, match="review evidence scheduled_review"):
        _ = admission.verify_approval(tmp_path, release, digest)


def test_calibration_requires_both_workloads_and_every_measured_rate() -> None:
    common: dict[str, object] = {
        "stage": "calibrate", "approval_sha256": "a" * 64, "parent_sha256": admission.BASE_SHA,
        "batch_positions": 65536, "max_seq_len": 2048, "sft_execution": sft_execution_policy("off", graph=True),
        "sft_fp8": "off", "use_compile": True, "truncated_by_deadline": False, "qualified": True, "startup_s": 40,
    }
    records = [{
        "rank": rank, "startup_s": 33.0, "boundary_s": 5.0, "reload_s": 7.0, "step_s": [7.0, *[16_384 / 3000] * 3],
        "peak_allocated_bytes": 55 << 30, "peak_reserved_bytes": 62 << 30, "device_bytes": 80 << 30,
        "errors": dict.fromkeys(PARITY_LIMITS, 0.0), "diagnostics_exact": True,
    } for rank in range(4)]
    sft = {
        **common, "calibrate_for": "sft", "probes_executed": ["sft"], "gpu": "H100!:4", "world_size": 4,
        "steps_completed": 4, "consumed_tokens": 262144, "final_loss": 4.2, "rank_count": 4,
        "strict_operands": True, "gradient_parity": True, "update_parity": True,
        "readout_gap_version": 2, "reload_exact": True, "diagnostics_exact": True,
        "sim_max": 1e-4, "probe_s": 10, "rank_measurements": records, **rank_summary(records),
    }
    evaluation = {
        **common, "calibrate_for": "eval", "probes_executed": ["eval"], "gpu": "H100!", "world_size": 1,
        "eval_tok_per_s": 600, "choice_examples_per_s": 25, "ranking_cases_per_s": 5,
        "long_documents_per_s": 4, "raw_positions_per_s": 5000, "sandbox_call_s": 1.2,
        "short_tok_per_s": 1500, "sample_tok_per_s": 750, "wiki_documents_per_s": 8,
        "sandbox_qualified": True, "greedy_parity": True, "readout_gap_version": 2,
        "decoder_check": {
            "rows": 64, "steps": 8, "graph_exact": True, "graph_replays": 4,
            "top_choice_changes": 0, "full_prefix_comparisons": 2,
        },
        "decode_measurements": {
            "chain": {"batch": 64, "cap": 1024, "positions_per_s": 600},
            "single": {"batch": 64, "cap": 512, "positions_per_s": 1500},
            "sample": {"batch": 64, "cap": 1024, "positions_per_s": 750},
        },
    }
    rates = admission.calibration_rates(sft, evaluation, "a" * 64)
    assert rates.decode_tokens_per_s == 600
    assert rates.positions_per_gpu_s == 3000
    for field, bad_timing in (
        ("decoder_check", None), ("decoder_check", {"rows": 32}),
        ("decode_measurements", {"chain": {"batch": 32}}), ("sample_tok_per_s", 8100),
    ):
        with pytest.raises(ValueError, match=r"decoder qualification|mismatch|timing disagrees"):
            _ = admission.inference_rates({**evaluation, field: bad_timing}, "a" * 64)
    with pytest.raises(ValueError, match="unqualified"):
        _ = admission.calibration_rates({**sft, "steps_completed": 2, "consumed_tokens": 131072}, evaluation, "a" * 64)
    with pytest.raises(ValueError, match="short_sft_pos_per_s"):
        _ = admission.calibration_rates({**sft, "short_sft_pos_per_s": 3200.0}, evaluation, "a" * 64)
    for key in ("eval_tok_per_s", "long_documents_per_s", "choice_examples_per_s", "sandbox_call_s", "sample_tok_per_s", "short_tok_per_s"):
        with pytest.raises(ValueError, match=key):
            _ = admission.calibration_rates(sft, {k: v for k, v in evaluation.items() if k != key}, "a" * 64)
    for key, bad in (
        ("sft_execution", "legacy"), ("world_size", 2), ("truncated_by_deadline", True),
        ("short_sft_pos_per_s", float("nan")), ("update_parity", False), ("probes_executed", ["pref"]),
    ):
        with pytest.raises(ValueError, match=key):
            _ = admission.calibration_rates({**sft, key: bad}, evaluation, "a" * 64)
    _ = admission.calibration_rates({**sft, "sim_max": 0.0}, evaluation, "a" * 64)
    for key, bad in (("consumed_tokens", 65536), ("sim_max", 0.0001001), ("sim_max", -0.01), ("sim_max", float("nan"))):
        with pytest.raises(ValueError, match="unqualified"):
            _ = admission.calibration_rates({**sft, key: bad}, evaluation, "a" * 64)
    with pytest.raises(ValueError, match="approval_sha256"):
        _ = admission.calibration_rates(sft, evaluation, "b" * 64)


def test_claim_rejects_second_dispatch(tmp_path: Path) -> None:
    request: dict[str, object] = {
        "campaign_attempt": "test", "attempt_relpath": admission.attempt_path("test"), "stage": "eval",
        "stop_deadline_unix": time.time() + 100, "campaign_timeout_s": 150,
    }
    charge = Charge("test", "eval", stable_json_sha256(request), h100_cost(150, 1))
    _ = CampaignLedger((charge,)).save(tmp_path / CAMPAIGN_DIR / "ledger.json")
    claim = admission.claim_dispatch(tmp_path, request, 1)
    assert (claim / "request.json").exists()
    with pytest.raises(FileExistsError):
        _ = admission.claim_dispatch(tmp_path, request, 1)


def test_disposable_trials_cannot_become_predecessors() -> None:
    trial = admission.lineage("a" * 64, trial_attempt="abc", calibration=None)
    assert trial != admission.lineage("a" * 64, trial_attempt="def", calibration=None)
    production = admission.lineage("a" * 64, trial_attempt=None, calibration="b" * 64)
    assert trial != production
    assert production != admission.lineage("a" * 64, trial_attempt=None, calibration="c" * 64)
    assert production != admission.lineage("d" * 64, trial_attempt=None, calibration="b" * 64)
    with pytest.raises(ValueError, match="Conflicting"):
        _ = admission.lineage("a" * 64, trial_attempt="abc", calibration="b" * 64)


@pytest.mark.parametrize("final", [False, True])
def test_only_settled_production_boundaries(tmp_path: Path, *, final: bool) -> None:
    step = 3 if final else 2
    prefix = admission.attempt_path("training")
    folder = tmp_path / prefix
    release: dict[str, object] = {"steps": 3, "manifest_sha256": "b" * 64, "scored": 18, "positions": 3 * 65_536}
    request: dict[str, object] = {
        "stage": "sft", "campaign_attempt": "training", "approval_sha256": "a" * 64,
        "lineage_sha256": "f" * 64, "calibration_sha256": "1" * 64, "total_steps": 3,
        "parent_sha256": admission.BASE_SHA,
    }
    _ = atomic_write_json(folder / "request.json", request)
    pointer: dict[str, object] = {
        "resume_path": f"{prefix}/resume_step_{step:06d}.pt", "infer_path": f"{prefix}/checkpoint_step_{step:06d}.pt",
        "resume_sha256": "4" * 64, "infer_sha256": "5" * 64, "path_base": "runs_root",
        "snapshot": {
            "stage": "sft", "step": step, "consumed_tokens": step * 65536, "scored_tokens": step * 6,
            "policy_version": step, "data_cursor": step, "executed_steps": step, "scheduled_steps": step,
            "input_sha256": "b" * 64, "parent_sha256": admission.BASE_SHA,
            "lineage_sha256": "f" * 64, "tokenizer_sha256": admission.TOK_SHA, "corpus_sha256": admission.CORPUS_SHA,
            "sft_probe_sha256": B01_SFT_PROBE_SHA256, "sft_execution": sft_execution_policy("off", graph=True),
            "sft_segment_id": "123",
        },
    }
    receipt: dict[str, object] = {
        "attempt": "training", "phase": "sft", "request_sha256": stable_json_sha256(request),
        "incurred": 5, "teardown_verified": True, "status": "complete" if final else "interrupted",
        "latest_boundary_sha256": atomic_write_json(folder / "latest_boundary.json", pointer),
    }
    if final:
        receipt["worker_result_sha256"] = atomic_write_json(folder / "worker_result.json", {
            "stage": "sft", "steps_completed": step, "skipped_steps": 0, "stopped_early_reason": None,
            "final_infer_sha256": "5" * 64, "scored_tokens": 18, "consumed_tokens": step * 65536,
            "telemetry_segment_id": "123", "telemetry_sha256": atomic_write_json(folder / "telemetry.json", {}),
        })
    settlement = atomic_write_json(folder / "settlement.json", receipt)
    charge = Charge("training", "sft", stable_json_sha256(request), 10, 5, settlement)
    ledger = CampaignLedger((charge,))

    def _verify(payment: CampaignLedger, payload: dict[str, object]) -> tuple[str, str]:
        return admission.check_production_boundary(tmp_path, payment, payload, release, attempt="training", final=final)

    assert _verify(ledger, request) == (
        (pointer["infer_path"], pointer["infer_sha256"]) if final else (pointer["resume_path"], pointer["resume_sha256"])
    )
    with pytest.raises(ValueError, match="unaccounted"):
        _ = _verify(CampaignLedger((replace(charge, phase="calibration"),)), request)
    with pytest.raises(ValueError, match="lineage_sha256"):
        _ = _verify(ledger, {**request, "lineage_sha256": "e" * 64})
    with pytest.raises(ValueError, match="status"):
        _ = admission.check_production_boundary(tmp_path, ledger, request, release, attempt="training", final=not final)
    _ = atomic_write_json(folder / "latest_boundary.json", {**pointer, "infer_sha256": "7" * 64})
    with pytest.raises(ValueError, match="latest_boundary_sha256"):
        _ = _verify(ledger, request)
    _ = atomic_write_json(folder / "settlement.json", {**receipt, "teardown_verified": False})
    with pytest.raises(ValueError, match="settlement"):
        _ = _verify(ledger, request)
