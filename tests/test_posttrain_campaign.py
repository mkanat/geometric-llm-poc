"""Budget controls for the complete CD2 SFT campaign, including failed attempts."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from aro.train.posttrain_campaign import (
    MICROS,
    CampaignLedger,
    Charge,
    MeasuredRates,
    assessment_costs,
    confirmation_cost,
    confirmation_work,
    h100_cost,
    quote_calibration,
    quote_production,
    reserve_cost,
    to_micros,
)

if TYPE_CHECKING:
    from pathlib import Path

    from aro.train.posttrain_campaign import (
        EvalWork,
    )


def _rates() -> MeasuredRates:
    # Synthetic accounting inputs, never defaults for an admitted run.
    return MeasuredRates(
        calibration_sha256="a" * 64, positions_per_gpu_s=5_000, decode_tokens_per_s=2_000,
        choice_examples_per_s=60, raw_positions_per_s=12_000, long_documents_per_s=20,
        ranking_cases_per_s=35, train_start_s=60, eval_start_s=30, probe_s=1.5, boundary_s=8,
        sandbox_call_s=2, short_tokens_per_s=3000, sample_tokens_per_s=1600, wiki_documents_per_s=15, resume_s=8,
    )


def test_combine_distinct_builds_and_settle_failed_work_once(tmp_path: Path) -> None:
    prior = Charge("pilot", "build", "0" * 64, MICROS, MICROS, "1" * 64)
    other = Charge("repeat", "build", "0" * 64, 2 * MICROS, 2 * MICROS, "2" * 64)
    book = CampaignLedger((prior,)).merge(CampaignLedger((other,)))
    assert book.balances()["build"] == 3 * MICROS
    pending = Charge("arm-a", "sft", "a" * 64, 25 * MICROS)
    open_book = book.reserve(pending, {"eval": 10 * MICROS})
    path = tmp_path / "campaign.json"
    _ = open_book.save(path)
    reopened = CampaignLedger.read(path)
    assert reopened == open_book
    with pytest.raises(ValueError, match="outstanding"):
        _ = reopened.reserve(replace(pending, attempt="arm-b"), {})
    closed = reopened.settle("arm-a", 3 * MICROS, "3" * 64)
    assert closed.merge(open_book) == open_book.merge(closed)
    assert closed.merge(open_book).balances()["sft"] == 3 * MICROS
    _ = closed.save(path)
    with pytest.raises(ValueError, match="discard campaign history"):
        _ = open_book.save(path)
    with pytest.raises(ValueError, match="Conflicting"):
        _ = closed.merge(open_book.settle("arm-a", 0, "4" * 64))
    with pytest.raises(ValueError, match="Duplicated final"):
        _ = closed.merge(CampaignLedger((replace(prior, attempt="renamed"),)))
    with pytest.raises(ValueError, match="Repeated campaign"):
        _ = closed.reserve(pending, {})
    with pytest.raises(ValueError, match="digest mismatch"):
        _ = CampaignLedger.from_payload({**closed.payload(), "campaign": "alternate"})


def test_phase_and_total_boundaries_include_remaining_and_prior_attempts() -> None:
    assert reserve_cost(1) == 2
    assert reserve_cost(5) == 6
    assert h100_cost(3600, 1) == 4_607_712
    assert h100_cost(3600, 4) == 18_430_848
    for val in (-1.0, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="Invalid dollar"):
            _ = to_micros(val)
        with pytest.raises(ValueError, match="calibration for"):
            _ = replace(_rates(), decode_tokens_per_s=val)
    with pytest.raises(ValueError, match="calibration for"):
        _ = replace(_rates(), boundary_s=0.0)
    prior = Charge("build", "build", "1" * 64, MICROS, MICROS, "2" * 64)
    book = CampaignLedger((prior,))
    book.check({"eval": 12_500_000})
    with pytest.raises(ValueError, match="eval budget"):
        book.check({"eval": 12_500_001})
    with pytest.raises(ValueError, match="calibration budget"):
        book.check({"calibration": 4_166_667})
    with pytest.raises(ValueError, match="sft budget"):
        book.check({"sft": 33_333_334})
    with pytest.raises(ValueError, match="total CD2 budget"):
        book.check({"calibration": 4_166_666, "sft": 33_333_333, "eval": 12_500_000})
    full = book.reserve(Charge("a", "sft", "a" * 64, 24 * MICROS), {"eval": 10 * MICROS})
    paid = full.settle("a", 22 * MICROS, "b" * 64)
    with pytest.raises(ValueError, match="sft budget"):
        _ = paid.reserve(Charge("b", "sft", "a" * 64, 19 * MICROS), {})
    over = full.settle("a", 25 * MICROS, "b" * 64)
    assert over.balances()["sft"] == 25 * MICROS
    with pytest.raises(ValueError, match="overrun"):
        _ = over.reserve(Charge("b", "sft", "a" * 64, MICROS), {})
    with pytest.raises(ValueError, match="Unknown campaign phase"):
        book.check({"rl": 1})


def test_price_each_uncached_control_and_require_complete_workload() -> None:
    rates = _rates()
    assert rates.training(1000, probes=7, boundaries=4) == h100_cost(3276.8 + 60 + 10.5 + 32, 4)
    work = confirmation_work(incumbent="v5", candidate="a")
    assert sum(w.generated_tokens for w in work if w.panel in {"dev", "locked"}) == (1024 * 4 + 1152 * 3) * 1024
    assert {w.model for w in work if w.panel == "dev"} == {"a", "v5", "cd2", "v4"}
    assert sum(w.generated_tokens for w in work if w.panel == "transfer") == 2112 * 512 * 2
    assert sum(w.sampled_tokens for w in work) == 2 * 4 * 112 * 512
    assert sum(w.ranking_cases for w in work) == 7 * 128 + 2 * 96
    assert sum(w.sandbox_calls for w in work) == 7 * 642 + 2 * (514 + 162 + 1330)
    with pytest.raises(ValueError, match="Overlapping"):
        _ = replace(work[0], short_tokens=1, generated_tokens=1, sampled_tokens=1).cost(rates)

    def price(jobs: tuple[EvalWork, ...]) -> int:
        return confirmation_cost(rates, jobs, incumbent="v5", candidate="a")

    assert price(work) == sum(w.cost(rates) for w in work)
    for index in range(len(work)):
        with pytest.raises(ValueError, match="Missing or repeated"):
            _ = price((*work[:index], *work[index + 1:]))
    with pytest.raises(ValueError, match="Incomplete retention"):
        _ = price((replace(work[0], public_examples=1023), *work[1:]))
    with pytest.raises(ValueError, match="duplicate public"):
        _ = price(tuple(replace(w, sandbox_calls=664) if w.panel == "public" else w for w in work))
    with pytest.raises(ValueError, match="readiness ranking"):
        _ = price(tuple(replace(w, ranking_cases=0) for w in work))
    with pytest.raises(ValueError, match="mismatched confirmation"):
        _ = price((replace(work[0], generated_tokens=1), *work[1:]))


def test_quote_reserves_the_matched_control_work_in_addition_to_the_job() -> None:
    rates = _rates()
    plan = quote_production("sft", rates, 680)
    prices = assessment_costs(rates)
    assert plan.ranks == 4
    assert plan.authorized >= reserve_cost(plan.forecast)
    assert plan.remaining["eval"] > sum(prices.values())
    # Even if each evaluation consumes its full timeout plus sandbox
    # liability, the SFT reservation must cover every later dispatch.
    assert reserve_cost(plan.remaining["eval"]) >= sum(
        quote_production(job, rates, 680).authorized for job in prices
    )
    assert 0 < plan.deadline(0) < plan.timeout
    partial = quote_production("sft", rates, 680, start=340)
    assert plan.forecast > partial.forecast > plan.forecast // 2
    pending = quote_production("transfer-v5", rates, 680)
    credited = quote_production("transfer-v5", rates, 680, completed=frozenset({"dev"}))
    assert pending.remaining["eval"] - credited.remaining["eval"] >= prices["dev"]
    assert pending.forecast == credited.forecast == prices["transfer-v5"]
    assert pending.authorized > h100_cost(pending.timeout, 1)
    with pytest.raises(ValueError, match="repeated"):
        _ = quote_production("dev", rates, 680, completed=frozenset({"dev"}))
    with pytest.raises(ValueError, match="premature"):
        _ = quote_production("sft", rates, 680, completed=frozenset({"dev"}))
    with pytest.raises(ValueError, match="Unsupported"):
        _ = quote_production("pref", rates, 680)
    with pytest.raises(ValueError, match="quote"):
        _ = plan.reserve(CampaignLedger(), {"campaign_job": "eval"})


def test_trial_timeout_leaves_room_for_both_qualifications() -> None:
    ledger = CampaignLedger()
    a = quote_calibration("calibrate-eval", ledger)
    assert a.ranks == 1
    request: dict[str, object] = {"campaign_job": a.job, "campaign_timeout_s": a.timeout, "campaign_attempt": "a"}
    paid = a.reserve(ledger, request).settle("a", a.authorized, "2" * 64)
    with pytest.raises(ValueError, match="inference rates"):
        _ = quote_calibration("calibrate-sft", paid)
    with pytest.raises(ValueError, match="Insufficient eval"):
        _ = quote_calibration("calibrate-sft", paid, replace(_rates(), decode_tokens_per_s=1))
    with pytest.raises(ValueError, match="Insufficient eval"):
        _ = quote_calibration("calibrate-sft", paid, _rates())
    rates = replace(
        _rates(), decode_tokens_per_s=3000, short_tokens_per_s=4500, sample_tokens_per_s=2400,
        choice_examples_per_s=90,
    )
    b = quote_calibration("calibrate-sft", paid, rates)
    assert b.remaining["eval"] > sum(assessment_costs(rates).values())
    assert b.ranks == 4
    assert b.timeout > 500
    request = {"campaign_job": b.job, "campaign_timeout_s": b.timeout, "campaign_attempt": "b"}
    paid = b.reserve(paid, request).settle("b", b.authorized, "3" * 64)
    assert paid.balances()["calibration"] <= 5 * MICROS
    with pytest.raises(ValueError, match="Insufficient"):
        _ = quote_calibration("calibrate-sft", paid, rates)
    with pytest.raises(ValueError, match="Unknown"):
        _ = quote_calibration("sft", paid)
