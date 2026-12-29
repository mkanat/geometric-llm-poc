"""Tests for post-training evaluation, cluster-paired bootstrap, contamination, and promotion gates."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import pytest
import torch

from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.train.posttrain_eval import (
    DomainMetrics,
    EvalCase,
    EvalCaseResult,
    EvalPanel,
    StageEvalReport,
    VerificationVerdict,
    evaluate_stage,
    promotion_report,
    summarize_cases,
    summarize_domain,
    validate_eval_roster,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aro.train.posttrain_eval import EvalDomain, PromotionReport, StageName

_GROUNDING_VARS: tuple[str, ...] = ("normal", "swapped", "missing", "reordered")
_SFT_DOMAINS: tuple[str, ...] = (
    "chat",
    "chat_broad",
    "code",
    "code_broad",
    "preference",
    "python_tool",
    "math",
    "grounding",
    "tools",
)
_RL_VERIFIED_DOMAINS: tuple[str, ...] = (
    "math",
    "code",
    "tools",
    "python_tool",
    "grounding",
    "chat_broad",
    "code_broad",
)


def _tiny_model() -> AROLanguageModel:
    seed_all(7)
    cfg = AROLMConfig(
        vocab_size=64,
        max_seq_len=32,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_ffn_hidden_dims=(32, 32),
        scalar_metric_head_dims=(8, 8),
        eod_token_id=0,
    )
    return AROLanguageModel(cfg)


def _ok_verify(_case: EvalCase, _ids: tuple[int, ...]) -> VerificationVerdict:
    return VerificationVerdict(passed=True, score=1.0, valid_stop=True)


@torch.no_grad()
def _greedy(
    model: AROLanguageModel, prompt: tuple[int, ...], max_new_tokens: int, stop_token_ids: tuple[int, ...]
) -> tuple[int, ...]:
    """Decode one prompt alone, as an unbatched reference for the batched evaluation paths."""
    out = StaticInferenceSession(model).generate(
        torch.tensor([prompt]), max_new_tokens=max_new_tokens, temperature=0.0, top_k=0, stop_token_ids=stop_token_ids
    )
    return tuple(int(t) for t in out[0, len(prompt) :])


@torch.no_grad()
def _tail_nll(model: AROLanguageModel, window: Sequence[int], n_tail: int) -> float:
    """Sum the NLL of the last n_tail tokens of a window under a plain forward pass."""
    lp = model.forward(torch.tensor([list(window[:-1])]))[0].double()
    start = len(window) - n_tail
    return -sum(float(lp[(pos - 1, window[pos])].item()) for pos in range(start, len(window)))


def test_evaluate_stage_exact_denominators_and_long_context() -> None:
    """Counts scored cases, and matches plain-forward raw BPB and long-context NLL."""
    model = _tiny_model()
    _ = model.train()
    panel = EvalPanel(
        panel_id="dev_smoke",
        panel_kind="dev",
        cases=(
            EvalCase("m1", "g1", "math", (0, 5, 6, 7), max_new_tokens=4),
            EvalCase("m2", "g1", "math", (0, 8, 9, 10), max_new_tokens=4),
            EvalCase("c1", "g3", "chat", (0, 13, 14), max_new_tokens=3),
        ),
        raw_windows=((0, 5, 6, 7, 8, 9), (0, 10, 11, 12, 13, 14)),
        raw_window_utf8_bytes=(10, 12),
        long_docs=(tuple(range(1, 20)), tuple(range(20, 39))),
        long_context_lens=(8, 12),
        long_target_window=4,
    )
    generated: dict[str, tuple[int, ...]] = {}

    def _verifier(case: EvalCase, gen_ids: tuple[int, ...]) -> VerificationVerdict:
        generated[case.case_id] = gen_ids
        ok = case.case_id in {"m1", "c1"}
        return VerificationVerdict(passed=ok, score=1.0 if ok else 0.0, valid_stop=True)

    rep = evaluate_stage(
        model,
        panel,
        _verifier,
        stage="sft",
        checkpoint_sha256="a" * 64,
        public_macro=0.55,
    )
    assert model.training
    _ = model.eval()
    assert generated == {
        c.case_id: _greedy(model, c.prompt_ids, c.max_new_tokens, c.stop_token_ids) for c in panel.cases
    }
    assert [c.case_id for c in rep.cases] == ["m1", "m2", "c1"]
    assert rep.exploratory is True
    assert rep.public_macro == pytest.approx(0.55)
    assert set(rep.domains) == {"math", "chat"}
    assert rep.domains["math"].eligible == 2
    assert rep.domains["math"].passed == 1
    assert rep.domains["math"].pass_rate == pytest.approx(0.5)
    assert rep.domains["math"].mean_output_tokens == pytest.approx((len(generated["m1"]) + len(generated["m2"])) / 2)

    assert rep.raw_scored_targets == 10
    assert rep.raw_scored_utf8_bytes == 22
    raw_nll = sum(_tail_nll(model, w, len(w) - 1) for w in panel.raw_windows)
    assert rep.raw_nll_sum == pytest.approx(raw_nll, rel=1e-5)
    assert rep.raw_window_nll_sums == pytest.approx(
        [_tail_nll(model, w, len(w) - 1) for w in panel.raw_windows], rel=1e-5
    )
    assert rep.long_window_nll_sums is not None
    assert rep.raw_bpb == pytest.approx(raw_nll / (22 * math.log(2.0)), rel=1e-5)

    doc_a, doc_b = panel.long_docs
    intact: dict[int, float] = {}
    corrupted: dict[int, float] = {}
    for length in panel.long_context_lens:
        win_a, win_b = doc_a[-(length + 1) :], doc_b[-(length + 1) :]
        half = length // 2
        swapped = (win_b[:half] + win_a[half:], win_a[:half] + win_b[half:])
        intact[length] = (_tail_nll(model, win_a, 4) + _tail_nll(model, win_b, 4)) / 8
        corrupted[length] = sum(_tail_nll(model, w, 4) for w in swapped) / 8
        assert abs(intact[length] - corrupted[length]) > 1e-3
        assert rep.long_window_nll_sums[f"intact_{length}"] == pytest.approx(
            [_tail_nll(model, w, 4) for w in (win_a, win_b)], rel=1e-4
        )
        assert rep.long_window_nll_sums[f"corrupted_{length}"] == pytest.approx(
            [_tail_nll(model, w, 4) for w in swapped], rel=1e-4
        )
    assert rep.long_context_doc_count == 2
    assert rep.long_context_intact_nll == pytest.approx(intact, rel=1e-4)
    assert rep.long_context_corrupted_nll == pytest.approx(corrupted, rel=1e-4)


def test_evaluate_stage_rejects_malformed_raw_windows() -> None:
    model = _tiny_model()
    bad_panel = EvalPanel("bad", "dev", (), raw_windows=((1, 2),), raw_window_utf8_bytes=())
    with pytest.raises(ValueError, match="shorter"):
        _ = evaluate_stage(model, bad_panel, _ok_verify, stage="sft", checkpoint_sha256="a" * 64)
    short_panel = EvalPanel("short", "dev", (), raw_windows=((1,),), raw_window_utf8_bytes=(2,))
    with pytest.raises(ValueError, match="at least 2 tokens"):
        _ = evaluate_stage(model, short_panel, _ok_verify, stage="sft", checkpoint_sha256="a" * 64)


def _make_report(  # noqa: PLR0913
    stage: str,
    scores_by_domain: dict[str, list[float]],
    *,
    panel_kind: Literal["dev", "locked"] = "locked",
    panel_sha: str = "p" * 64,
    public_macro: float | None = 0.60,
    raw_bpb: float | None = 0.90,
    contamination_hits: int = 0,
    raw_scored_targets: int = 131_072,
    long_context_doc_count: int = 64,
    grounding_variants: tuple[str, ...] | None = None,
) -> StageEvalReport:
    cases: list[EvalCaseResult] = []
    domains: dict[str, DomainMetrics] = {}
    for dom, scores in scores_by_domain.items():
        dom_lit = cast("EvalDomain", dom)
        for i, sc in enumerate(scores):
            if dom == "grounding" and grounding_variants is not None:
                var = grounding_variants[i % len(grounding_variants)]
                cid = f"grounded_{panel_kind}_{i}_{var}"
                gid = f"grounded_{panel_kind}_{i // 2}"
            else:
                cid = f"{dom}_{i}"
                gid = f"{dom}_world_{i // 2}"
            cases.append(
                EvalCaseResult(
                    case_id=cid,
                    group_id=gid,
                    domain=dom_lit,
                    passed=sc >= 0.5,
                    score=sc,
                    valid_stop=True,
                    output_tokens=16,
                )
            )
        passed = sum(1 for s in scores if s >= 0.5)
        n = len(scores)
        domains[dom] = DomainMetrics(
            domain=dom,
            eligible=n,
            passed=passed,
            pass_rate=passed / n,
            mean_score=sum(scores) / n,
            valid_stop_rate=1.0,
            mean_output_tokens=16.0,
        )
    return StageEvalReport(
        stage=stage,
        checkpoint_sha256="b" * 64,
        panel_id=f"{panel_kind}_v1",
        panel_sha256=panel_sha,
        panel_kind=panel_kind,
        domains=domains,
        cases=tuple(cases),
        public_macro=public_macro,
        raw_bpb=raw_bpb,
        raw_scored_targets=raw_scored_targets,
        raw_scored_utf8_bytes=raw_scored_targets * 4,
        long_context_doc_count=long_context_doc_count,
        contamination_hits=contamination_hits,
    )


def _with_cases(report: StageEvalReport, cases: Sequence[EvalCaseResult]) -> StageEvalReport:
    domains = {dom: summarize_domain(dom, [c for c in cases if c.domain == dom]) for dom in report.domains}
    return replace(report, cases=tuple(cases), domains=domains)


def _full_sft_scores(n: int = 256, default: float = 1.0) -> dict[str, list[float]]:
    return {dom: [default] * n for dom in _SFT_DOMAINS}


def _full_rl_scores(n: int = 256, default: float = 1.0, *, chat: float = 1.0) -> dict[str, list[float]]:
    return {"chat": [chat] * n, **{dom: [default] * n for dom in _RL_VERIFIED_DOMAINS}}


def _passing_sft_pair(
    *,
    panel_kind: Literal["dev", "locked"] = "locked",
    n: int | None = None,
) -> tuple[StageEvalReport, StageEvalReport]:
    count = (256 if panel_kind == "locked" else 32) if n is None else n
    raw_targets = 131_072 if panel_kind == "locked" else 1000
    long_docs = 64 if panel_kind == "locked" else 0
    parent = _make_report(
        "base",
        _full_sft_scores(count, 0.0),
        panel_kind=panel_kind,
        raw_scored_targets=raw_targets,
        long_context_doc_count=long_docs,
        grounding_variants=_GROUNDING_VARS,
    )
    child = _make_report(
        "sft",
        _full_sft_scores(count, 1.0),
        panel_kind=panel_kind,
        raw_scored_targets=raw_targets,
        long_context_doc_count=long_docs,
        grounding_variants=_GROUNDING_VARS,
    )
    return parent, child


def _passing_rl_pair(
    *,
    panel_kind: Literal["dev", "locked"] = "locked",
    n: int | None = None,
) -> tuple[StageEvalReport, StageEvalReport]:
    count = (256 if panel_kind == "locked" else 32) if n is None else n
    raw_targets = 131_072 if panel_kind == "locked" else 1000
    long_docs = 64 if panel_kind == "locked" else 0
    parent = _make_report(
        "sft",
        _full_rl_scores(count, 0.0, chat=1.0),
        panel_kind=panel_kind,
        raw_scored_targets=raw_targets,
        long_context_doc_count=long_docs,
    )
    child = _make_report(
        "rl",
        _full_rl_scores(count, 1.0, chat=1.0),
        panel_kind=panel_kind,
        raw_scored_targets=raw_targets,
        long_context_doc_count=long_docs,
    )
    return parent, child


def _passing_long_ext_pair(  # noqa: PLR0913
    *,
    panel_kind: Literal["dev", "locked"] = "locked",
    n_short: int = 64,
    n_long: int = 192,
    short_parent: float = 1.0,
    short_child: float = 1.0,
    long_parent: float = 0.0,
    long_child: float = 1.0,
    short_budget: int = 256,
    long_budget: int = 4096,
) -> tuple[StageEvalReport, StageEvalReport]:
    p_cases: list[EvalCaseResult] = []
    c_cases: list[EvalCaseResult] = []
    for i in range(n_short):
        p_cases.append(
            EvalCaseResult(
                f"gs_{i}",
                f"g_s_{i // 2}",
                "grounding",
                short_parent >= 0.5,
                short_parent,
                valid_stop=True,
                output_tokens=8,
                context_budget=short_budget,
            )
        )
        c_cases.append(
            EvalCaseResult(
                f"gs_{i}",
                f"g_s_{i // 2}",
                "grounding",
                short_child >= 0.5,
                short_child,
                valid_stop=True,
                output_tokens=8,
                context_budget=short_budget,
            )
        )
    for i in range(n_long):
        p_cases.append(
            EvalCaseResult(
                f"gl_{i}",
                f"g_l_{i // 2}",
                "grounding",
                long_parent >= 0.5,
                long_parent,
                valid_stop=True,
                output_tokens=8,
                context_budget=long_budget,
            )
        )
        c_cases.append(
            EvalCaseResult(
                f"gl_{i}",
                f"g_l_{i // 2}",
                "grounding",
                long_child >= 0.5,
                long_child,
                valid_stop=True,
                output_tokens=8,
                context_budget=long_budget,
            )
        )
    total = n_short + n_long
    p_passed = sum(1 for c in p_cases if c.passed)
    c_passed = sum(1 for c in c_cases if c.passed)
    p_dom = DomainMetrics("grounding", total, p_passed, p_passed / total, p_passed / total, 1.0, 8.0)
    c_dom = DomainMetrics("grounding", total, c_passed, c_passed / total, c_passed / total, 1.0, 8.0)
    raw_targets = 131_072 if panel_kind == "locked" else 1000
    long_docs = 64 if panel_kind == "locked" else 0
    p_rep = StageEvalReport(
        stage="base",
        checkpoint_sha256="a" * 64,
        panel_id=f"long_ext_{panel_kind}",
        panel_sha256="x" * 64,
        panel_kind=panel_kind,
        domains={"grounding": p_dom},
        cases=tuple(p_cases),
        public_macro=0.60,
        raw_bpb=0.90,
        raw_scored_targets=raw_targets,
        raw_scored_utf8_bytes=raw_targets * 4,
        long_context_doc_count=long_docs,
    )
    c_rep = StageEvalReport(
        stage="long_extension",
        checkpoint_sha256="b" * 64,
        panel_id=f"long_ext_{panel_kind}",
        panel_sha256="x" * 64,
        panel_kind=panel_kind,
        domains={"grounding": c_dom},
        cases=tuple(c_cases),
        public_macro=0.60,
        raw_bpb=0.90,
        raw_scored_targets=raw_targets,
        raw_scored_utf8_bytes=raw_targets * 4,
        long_context_doc_count=long_docs,
    )
    return p_rep, c_rep


def _locked(
    stage: StageName, parent: StageEvalReport, child: StageEvalReport, reference: StageEvalReport | None = None
) -> PromotionReport:
    return promotion_report(
        stage, parent, child, reference_report=reference, require_reference=stage == "sft", n_resamples=10_000, seed=7
    )


def _dev(
    stage: StageName, parent: StageEvalReport, child: StageEvalReport, reference: StageEvalReport | None = None
) -> PromotionReport:
    return promotion_report(
        stage, parent, child, reference_report=reference, require_reference=stage == "sft", n_resamples=200
    )


def _assert_blocked(report: PromotionReport, *expected_reasons: str) -> None:
    """Require exactly the named gates to fire, so an unrelated rejection cannot satisfy the test."""
    assert report.promote is False
    assert report.confirmed_claim is False
    assert len(report.reasons) == len(expected_reasons), report.reasons
    for reason, expected in zip(report.reasons, expected_reasons, strict=True):
        assert expected in reason


def test_bootstrap_resamples_whole_groups() -> None:
    """Fifty perfectly correlated cases per group carry two independent observations, not one hundred."""

    def _two_groups(stage: str, first: float, second: float) -> StageEvalReport:
        report = _make_report(stage, {"grounding": [first] * 50 + [second] * 50}, panel_kind="dev")
        return replace(report, cases=tuple(replace(c, group_id=f"g{i // 50}") for i, c in enumerate(report.cases)))

    delta = _dev("long_extension", _two_groups("base", 0.0, 0.0), _two_groups("sft", 1.0, 0.0)).primary_delta
    assert (delta.n_cases, delta.n_groups) == (100, 2)
    assert delta.delta == pytest.approx(0.5)
    assert delta.ci95_low == pytest.approx(0.0)
    assert delta.ci95_high == pytest.approx(1.0)


def test_sft_bootstrap_keeps_ranking_reversals_and_grounding_twins_together() -> None:
    parent, child = _passing_sft_pair(panel_kind="dev", n=8)

    def paired(report: StageEvalReport, winner: int) -> StageEvalReport:
        cases: list[EvalCaseResult] = []
        for i, row in enumerate(report.cases):
            if row.domain in {"preference", "grounding"}:
                passed = i % 2 == winner
                cases.append(replace(row, passed=passed, score=float(passed)))
            else:
                cases.append(row)
        return _with_cases(report, cases)

    paired_parent = paired(parent, 0)
    paired_child = paired(child, 1)
    result = _dev("sft", paired_parent, paired_child)
    for domain in ("preference", "grounding"):
        delta = result.domain_deltas[domain]
        assert (delta.n_cases, delta.n_groups) == (8, 4)
        assert (delta.delta, delta.ci95_low, delta.ci95_high) == pytest.approx((0, 0, 0))
    assert (result.primary_delta.n_cases, result.primary_delta.n_groups) == (22, 12)
    shuffled = replace(paired_child, cases=paired_child.cases[::-1])
    assert _dev("sft", paired_parent, shuffled) == result


def test_locked_sft_promotion_requires_every_quota() -> None:
    parent, base_child = _passing_sft_pair(panel_kind="locked")
    child = replace(base_child, public_macro=0.595, raw_bpb=0.91)
    promo = _locked("sft", parent, child, parent)
    assert promo.promote is True
    assert promo.confirmed_claim is True
    assert promo.primary_metric == "sft_core"
    for cell in ("math", "grounding_answerable", "tools"):
        assert promo.domain_deltas[cell].n_groups == 128
    assert promo.primary_delta.delta == pytest.approx(1.0)

    _assert_blocked(_locked("sft", parent, child), "requires reference_report")
    _assert_blocked(
        promotion_report("sft", parent, child, reference_report=parent, require_reference=True, n_resamples=200, seed=7),
        "bootstrap resamples 200",
    )
    for bad_parent, bad_child, reason in (
        (replace(parent, public_macro=None), child, "requires public_macro"),
        (replace(parent, raw_bpb=None), child, "requires raw_bpb"),
        (parent, replace(child, raw_scored_targets=1000), "child raw_scored_targets 1000"),
        (parent, replace(child, truncated_by_deadline=True), "truncated by wall-clock deadline"),
        (
            replace(parent, long_context_doc_count=0),
            replace(child, long_context_doc_count=0),
            "matched long windows on parent (0) and child (0)",
        ),
    ):
        _assert_blocked(_locked("sft", bad_parent, bad_child, parent), reason)

    # 32 independent groups per core cell.
    small_parent, small_child = _passing_sft_pair(panel_kind="locked", n=64)
    _assert_blocked(
        _locked("sft", small_parent, small_child, small_parent),
        "'math' independent groups 32",
        "'grounding_answerable' independent groups 32",
        "'tools' independent groups 32",
    )

    # Only the core cells, all at full size.
    core_parent, core_child = (
        _make_report(
            stage,
            {"math": [score] * 256, "grounding": [score] * 256, "tools": [score] * 256},
            grounding_variants=_GROUNDING_VARS,
        )
        for stage, score in (("base", 0.0), ("sft", 1.0))
    )
    _assert_blocked(_locked("sft", core_parent, core_child, core_parent), "missing required domains")


def test_dev_sft_promotion_is_exploratory_and_requires_matched_retention_metrics() -> None:
    parent, child = _passing_sft_pair(panel_kind="dev", n=8)
    promo = _dev("sft", parent, child, parent)
    assert promo.promote is True
    assert promo.confirmed_claim is False
    for p, c in ((replace(parent, public_macro=None), child), (parent, replace(child, public_macro=None))):
        _assert_blocked(_dev("sft", p, c, parent), "dev promotion requires public_macro")
    for p, c in ((replace(parent, raw_bpb=None), child), (parent, replace(child, raw_bpb=None))):
        _assert_blocked(_dev("sft", p, c, parent), "dev promotion requires raw_bpb")


def test_locked_rl_promotion_requires_binary_gains_in_every_verified_domain() -> None:
    parent, child = _passing_rl_pair(panel_kind="locked")
    promo = _locked("rl", parent, child)
    assert promo.promote is True
    assert promo.confirmed_claim is True
    assert promo.primary_metric == "macro_verified"
    assert promo.primary_delta.delta == pytest.approx(1.0)

    small_parent, small_child = _passing_rl_pair(panel_kind="locked", n=64)
    _assert_blocked(
        _locked("rl", small_parent, small_child),
        *(f"{dom!r} independent groups 32" for dom in _RL_VERIFIED_DOMAINS),
    )

    partial_parent = _make_report("sft", {"chat": [1.0] * 256, "math": [0.0] * 256, "code": [0.0] * 256})
    partial_child = _make_report("rl", {"chat": [1.0] * 256, "math": [1.0] * 256, "code": [1.0] * 256})
    _assert_blocked(_locked("rl", partial_parent, partial_child), "missing verified domains")

    # A larger think bonus (0.95 to 1.0) leaves the pass rate unchanged.
    think_parent = _make_report("sft", _full_rl_scores(256, 0.95, chat=1.0))
    think_promo = _locked("rl", think_parent, child)
    _assert_blocked(think_promo, "did not improve", "CI lower bound")
    assert think_promo.primary_delta.delta == pytest.approx(0.0)


def test_locked_long_extension_promotion_requires_every_quota() -> None:
    parent, child = _passing_long_ext_pair(panel_kind="locked")
    promo = _locked("long_extension", parent, child)
    assert promo.promote is True
    assert promo.confirmed_claim is True

    extra_domain = {**child.domains, "chat": DomainMetrics("chat", 0, 0, 0.0, 0.0, 0.0, 0.0)}
    with pytest.raises(ValueError, match="domain summaries disagree"):
        _ = _locked("long_extension", parent, replace(child, domains=extra_domain))
    for bad_parent, bad_child, reason in (
        (replace(parent, raw_scored_targets=1000), child, "parent raw_scored_targets 1000"),
        (
            replace(parent, long_context_doc_count=16),
            replace(child, long_context_doc_count=16),
            "matched long windows on parent (16) and child (16)",
        ),
        (
            *_passing_long_ext_pair(panel_kind="locked", n_short=32, n_long=32),
            "'grounding' independent groups 32",
        ),
        (*_passing_long_ext_pair(panel_kind="locked", short_budget=4096), "short grounding control"),
    ):
        _assert_blocked(_locked("long_extension", bad_parent, bad_child), reason)


def test_short_grounding_gain_does_not_excuse_flat_long_grounding() -> None:
    both = _passing_long_ext_pair(panel_kind="locked", short_parent=0.0, long_parent=0.0)
    assert _locked("long_extension", *both).promote is True
    flat = _locked(
        "long_extension", *_passing_long_ext_pair(panel_kind="locked", short_parent=0.0, long_parent=0.0, long_child=0.0)
    )
    assert flat.primary_delta.delta == pytest.approx(0.25)
    assert flat.primary_delta.ci95_low > 0.0
    assert flat.domain_deltas["grounding_long"].delta == pytest.approx(0.0)
    _assert_blocked(flat, "grounding_long did not improve")


def test_long_grounding_gain_does_not_conceal_short_grounding_regression() -> None:
    parent, child = _passing_long_ext_pair(panel_kind="dev", n_short=64, n_long=64)
    assert _dev("long_extension", parent, child).promote is True
    regressed = _with_cases(
        child,
        tuple(
            replace(c, passed=False, score=0.0) if c.context_budget == 256 and idx < 16 else c
            for idx, c in enumerate(child.cases)
        ),
    )
    promo = _dev("long_extension", parent, regressed)
    assert promo.primary_delta.delta == pytest.approx(0.375)
    assert promo.domain_deltas["grounding_long"].delta == pytest.approx(1.0)
    assert promo.domain_deltas["grounding_short"].delta == pytest.approx(-0.25)
    _assert_blocked(promo, "'grounding_short' regressed")


def test_locked_sft_promotion_rejects_regressions_and_unproven_gains() -> None:
    parent = _make_report(
        "base",
        {**_full_sft_scores(256, 0.0), "code": [1.0] * 256},
        grounding_variants=_GROUNDING_VARS,
    )
    good_child = _make_report("sft", _full_sft_scores(256, 1.0), grounding_variants=_GROUNDING_VARS)
    assert _locked("sft", parent, good_child, parent).promote is True

    # The code regression exceeds 0.02 while the pass rate stays above the 0.95 floor.
    regressed_code_child = _make_report(
        "sft",
        {**_full_sft_scores(256, 1.0), "code": [1.0] * 244 + [0.0] * 12},
        grounding_variants=_GROUNDING_VARS,
    )
    for bad_child, reason in (
        (replace(good_child, contamination_hits=1), "contamination detected"),
        (replace(good_child, public_macro=0.58), "public macro regression"),
        (replace(good_child, raw_bpb=0.95), "raw BPB rose"),
        (regressed_code_child, "'code' regressed"),
    ):
        _assert_blocked(_locked("sft", parent, bad_child, parent), reason)

    # No gain over the parent, with a clean gain over the reference.
    tied = _locked("sft", good_child, good_child, parent)
    _assert_blocked(tied, "did not improve", "CI lower bound")
    assert tied.primary_delta.delta == pytest.approx(0.0)

    # A net gain of one case out of 256 is positive but not significant.
    mid_math = [1.0] * 128 + [0.0] * 128
    parent_mid = _make_report(
        "base",
        {**_full_sft_scores(256, 1.0), "math": mid_math},
        grounding_variants=_GROUNDING_VARS,
    )
    assert _locked("sft", parent_mid, good_child, parent).promote is True
    noisy_math = list(mid_math)
    noisy_math[0] = 0.0
    noisy_math[128] = 1.0
    noisy_math[130] = 1.0
    child_noisy = _make_report(
        "sft",
        {**_full_sft_scores(256, 1.0), "math": noisy_math},
        grounding_variants=_GROUNDING_VARS,
    )
    noisy = _locked("sft", parent_mid, child_noisy, parent)
    assert noisy.primary_delta.delta == pytest.approx(1.0 / 256 / 3)
    assert noisy.primary_delta.ci95_low <= 0.0
    _assert_blocked(noisy, "CI lower bound")


def test_promotion_rejects_incomparable_reports() -> None:
    parent, child = _passing_sft_pair(panel_kind="dev", n=8)
    with pytest.raises(ValueError, match="Parent and child reports must come from the exact same frozen panel"):
        _ = _dev("sft", parent, replace(child, panel_sha256="q" * 64), parent)
    with pytest.raises(ValueError, match="Reference and child reports must come from the exact same frozen panel"):
        _ = _dev("sft", parent, child, replace(parent, panel_sha256="z" * 64))
    with pytest.raises(ValueError, match="n_resamples"):
        _ = promotion_report("sft", parent, child, reference_report=parent, require_reference=True, n_resamples=10)
    with pytest.raises(ValueError, match="different case subsets"):
        _ = _dev("sft", parent, replace(child, cases=child.cases[1:]), parent)
    with pytest.raises(ValueError, match="panel kind or ID"):
        _ = _dev("sft", replace(parent, panel_kind="locked"), child, parent)
    with pytest.raises(ValueError, match="panel kind or ID"):
        _ = _dev("sft", parent, child, replace(parent, panel_id="other"))
    regrouped = tuple(replace(c, group_id=f"other_{c.group_id}") for c in child.cases)
    with pytest.raises(ValueError, match="Group ID"):
        _ = _dev("sft", parent, replace(child, cases=regrouped), parent)


@pytest.mark.parametrize(
    ("stage", "metric"),
    [("long_extension", "grounding"), ("pref", "preference_generation"), ("rl", "macro_verified"), ("sft", "sft_core")],
)
def test_promotion_requires_cases_for_the_primary_metric(stage: StageName, metric: str) -> None:
    chat_only = _make_report("base", {"chat": [0.0] * 8})
    with pytest.raises(ValueError, match=rf"(?i)primary metric '{metric}'"):
        _ = _dev(stage, chat_only, chat_only)


def test_panel_sha256_covers_every_frozen_field() -> None:
    case = EvalCase(
        "c0", "g0", "chat", (0, 4, 5), 2, chosen_ids=(0, 4, 5, 6), rejected_ids=(0, 4, 5, 7), private_digest="abc"
    )
    panel = EvalPanel(
        "id",
        "dev",
        (case,),
        raw_windows=((0, 4, 5),),
        raw_window_utf8_bytes=(4,),
        long_docs=((1, 2, 3, 4),),
        long_context_lens=(2,),
        long_target_window=1,
    )
    changed_cases = (
        replace(case, case_id="c1"),
        replace(case, group_id="g1"),
        replace(case, domain="math"),
        replace(case, prompt_ids=(0, 4, 6)),
        replace(case, max_new_tokens=3),
        replace(case, stop_token_ids=(2,)),
        replace(case, chosen_ids=(0, 4, 5, 8)),
        replace(case, rejected_ids=(0, 4, 5, 8)),
        replace(case, max_turns=2),
        replace(case, private_digest="abd"),
        replace(case, context_budget=256),
    )
    panels = (
        panel,
        replace(panel, panel_id="other"),
        replace(panel, panel_kind="locked"),
        replace(panel, verifier_version="v2"),
        replace(panel, raw_windows=((0, 4, 6),)),
        replace(panel, raw_window_utf8_bytes=(5,)),
        replace(panel, long_docs=((1, 2, 3, 5),)),
        replace(panel, long_context_lens=(3,)),
        replace(panel, long_target_window=2),
        *(replace(panel, cases=(c,)) for c in changed_cases),
    )
    assert replace(panel, cases=(replace(case),)).sha256() == panel.sha256()
    assert len({p.sha256() for p in panels}) == len(panels)


def test_preference_cases_rank_branches_by_mean_log_prob() -> None:
    model = _tiny_model().eval()
    prompt = (0, 4, 5)
    short, long = (*prompt, 6), (*prompt, 8, 9, 10)
    short_mean, long_mean = -_tail_nll(model, short, 1), -_tail_nll(model, long, 3) / 3
    cases = (
        EvalCase("p0", "g0", "preference", prompt, 0, chosen_ids=short, rejected_ids=long),
        EvalCase("p1", "g1", "preference", prompt, 0, chosen_ids=long, rejected_ids=short),
    )
    rep = evaluate_stage(
        model, EvalPanel("prefs", "dev", cases), _ok_verify, stage="pref", checkpoint_sha256="a" * 64
    )
    panel = EvalPanel("prefs", "dev", cases)
    validate_eval_roster(panel, rep)
    first, second = rep.cases
    for invalid in (
        replace(first, chosen_sum=None),
        replace(first, rejected_sum=float("-inf")),
        replace(first, chosen_sum=0.01),
        replace(first, output_tokens=2),
        replace(first, passed=not first.passed, score=float(not first.passed), failure_reason=None),
    ):
        with pytest.raises(ValueError, match="preference"):
            validate_eval_roster(panel, _with_cases(rep, [invalid, second]))
    assert [c.passed for c in rep.cases] == [short_mean > long_mean, long_mean > short_mean]
    assert rep.domains["preference"].passed == 1
    assert rep.cases[0].chosen_sum == pytest.approx(short_mean, rel=1e-5)
    assert rep.cases[0].rejected_sum == pytest.approx(long_mean * 3, rel=1e-5)
    # A panel without raw windows or long documents has no such metrics.
    assert rep.raw_bpb is None
    assert rep.long_context_intact_nll is None
    assert not model.training

    truncated = replace(cases[0], chosen_ids=prompt[:2])
    with pytest.raises(ValueError, match="extend non-empty"):
        _ = evaluate_stage(
            model, EvalPanel("bad_p", "dev", (truncated,)), _ok_verify, stage="pref", checkpoint_sha256="a" * 64
        )


def test_multiturn_tool_case_continues_from_tool_output_and_verifies_last_turn() -> None:
    model = _tiny_model().eval()
    prompt, tool_output = (0, 4, 5), (20, 21)
    # Stopping on the first greedy token ends the first turn there.
    (stop_id,) = _greedy(model, prompt, 1, (0,))
    case = EvalCase("t0", "g0", "tools", prompt, max_new_tokens=6, stop_token_ids=(stop_id, 0), max_turns=3)
    second_turn = _greedy(model, (*prompt, stop_id, *tool_output), 5, case.stop_token_ids)
    assert len(second_turn) > 1
    responses: list[tuple[int, tuple[int, ...]]] = []
    verified: list[tuple[int, ...]] = []

    def _respond(_case: EvalCase, ids: tuple[int, ...], turn_idx: int) -> tuple[int, ...] | None:
        responses.append((turn_idx, ids))
        return tool_output if turn_idx == 0 else None

    def _verify(_case: EvalCase, ids: tuple[int, ...]) -> VerificationVerdict:
        verified.append(ids)
        return VerificationVerdict(passed=True, score=1.0, valid_stop=True)

    rep = evaluate_stage(
        model,
        EvalPanel("tools", "dev", (case,)),
        _verify,
        stage="sft",
        checkpoint_sha256="a" * 64,
        tool_responder=_respond,
    )
    assert responses == [(0, (stop_id,)), (1, second_turn)]
    assert verified == [second_turn]
    assert rep.cases[0].output_tokens == 1 + len(second_turn)


def test_exhausted_tool_token_budget_ends_the_conversation() -> None:
    responder_calls: list[int] = []

    def _respond(_case: EvalCase, _ids: tuple[int, ...], turn_idx: int) -> tuple[int, ...] | None:
        responder_calls.append(turn_idx)
        return (10,)

    rep = evaluate_stage(
        _tiny_model().eval(),
        EvalPanel("short_t", "dev", (EvalCase("t1", "g1", "tools", (0, 4, 5), max_new_tokens=1, max_turns=3),)),
        _ok_verify,
        stage="sft",
        checkpoint_sha256="a" * 64,
        tool_responder=_respond,
    )
    assert rep.domains["tools"].eligible == 1
    assert responder_calls == [0]
    assert rep.cases[0].output_tokens == 1


@pytest.mark.parametrize(
    "panel",
    [
        EvalPanel("batched", "dev", (EvalCase("m1", "g1", "math", (0, 5, 6), max_new_tokens=2),)),
        EvalPanel("multiturn", "dev", (EvalCase("t1", "g1", "tools", (0, 5, 6), max_new_tokens=2, max_turns=2),)),
        EvalPanel(
            "serial",
            "dev",
            (EvalCase("p0", "g1", "preference", (0, 5, 6), 2, chosen_ids=(0, 5, 6, 7), rejected_ids=(0, 5, 6, 8)),),
        ),
        EvalPanel(
            "long_context", "dev", (), long_docs=((0, 1, 2, 3, 4, 5),), long_context_lens=(2,), long_target_window=2
        ),
    ],
    ids=["batched", "multiturn", "serial", "long_context"],
)
def test_expired_deadline_truncates_evaluation(panel: EvalPanel) -> None:
    model = _tiny_model().eval()

    def _evaluate(deadline: float | None) -> StageEvalReport:
        return evaluate_stage(
            model,
            panel,
            _ok_verify,
            stage="sft",
            checkpoint_sha256="a" * 64,
            tool_responder=lambda _c, _ids, _turn: None,
            stop_deadline_unix=deadline,
        )

    complete = _evaluate(None)
    assert complete.truncated_by_deadline is False
    assert len(complete.cases) == len(panel.cases)
    assert complete.long_context_doc_count == len(panel.long_docs)
    expired = _evaluate(0.0)
    assert expired.truncated_by_deadline is True
    assert expired.cases == ()
    assert expired.domains == {}
    assert expired.long_context_intact_nll is None
    assert expired.long_context_doc_count == 0


def test_kv_batched_eval_matches_serial() -> None:
    """KV-cached batched greedy eval matches serial greedy decoding."""
    model = _tiny_model().eval()
    kv_outs: dict[str, tuple[int, ...]] = {}
    serial_outs: dict[str, tuple[int, ...]] = {}

    kv_cases = (
        EvalCase("a", "g1", "math", (0, 5, 6), max_new_tokens=4, stop_token_ids=(3, 0)),
        EvalCase("b", "g2", "math", (0, 7, 8, 9, 10), max_new_tokens=4, stop_token_ids=(3, 0)),
    )
    serial_cases = (
        EvalCase("a", "g1", "math", (0, 5, 6), max_new_tokens=4, stop_token_ids=(3, 4, 0)),
        EvalCase("b", "g2", "math", (0, 7, 8, 9, 10), max_new_tokens=4, stop_token_ids=(3, 4, 0)),
    )
    ok = VerificationVerdict(passed=True, score=1.0, valid_stop=True)
    _ = evaluate_stage(
        model,
        EvalPanel("kv", "dev", kv_cases),
        lambda c, g: (kv_outs.__setitem__(c.case_id, g), ok)[1],
        stage="sft",
        checkpoint_sha256="a" * 64,
    )
    _ = evaluate_stage(
        model,
        EvalPanel("ser", "dev", serial_cases),
        lambda c, g: (serial_outs.__setitem__(c.case_id, g), ok)[1],
        stage="sft",
        checkpoint_sha256="a" * 64,
    )
    # Token 4 only stops the serial run, so outputs are comparable when neither run emits it.
    assert all(4 not in ids for ids in serial_outs.values())
    assert set(kv_outs) == {"a", "b"}
    assert all(kv_outs.values())
    assert kv_outs == serial_outs


def test_sft_promotion_engineering_floors_reject_weak_or_broken_stops() -> None:
    """SFT gate uses `sft_core`, enforces per-domain floors, and requires >=0.95 valid stops across generative domains."""
    base_zero, full_pass = _passing_sft_pair(panel_kind="dev", n=32)
    assert _dev("sft", base_zero, full_pass, base_zero).promote is True

    # Near-floor passing profile promotes cleanly.
    passing_grounding = [
        1.0 if (_GROUNDING_VARS[i % 4] == "missing" or i in {0, 1, 3, 4}) else 0.0
        for i in range(32)
    ]
    passing_child = _make_report(
        "sft",
        {
            "chat": [1.0] * 31 + [0.0],
            "chat_broad": [1.0] * 26 + [0.0] * 6,
            "code": [1.0] * 31 + [0.0],
            "code_broad": [1.0] * 28 + [0.0] * 4,
            "preference": [1.0] * 31 + [0.0],
            "python_tool": [1.0] * 31 + [0.0],
            "math": [1.0] * 4 + [0.0] * 28,
            "grounding": passing_grounding,
            "tools": [1.0] * 5 + [0.0] * 27,
        },
        panel_kind="dev",
        raw_scored_targets=1000,
        long_context_doc_count=0,
        grounding_variants=_GROUNDING_VARS,
    )
    r_ok = _dev("sft", base_zero, passing_child, base_zero)
    assert r_ok.promote is True
    assert r_ok.primary_metric == "sft_core"
    assert r_ok.primary_delta.child_mean == pytest.approx((4 / 32 + 4 / 24 + 5 / 32) / 3)

    # Single-fault pass-rate floor breaches each flip promote True -> False.
    floor_mutations: list[tuple[dict[str, list[float]], tuple[str, ...]]] = [
        ({"chat_broad": [1.0] * 25 + [0.0] * 7}, ("'chat_broad' pass_rate 0.7812",)),
        ({"math": [1.0] * 3 + [0.0] * 29}, ("'math' pass_rate 0.0938",)),
        ({"tools": [1.0] * 4 + [0.0] * 28}, ("'tools' pass_rate 0.1250",)),
        (  # One of the 8 "missing" cases fails.
            {"grounding": [0.0 if i == 2 else 1.0 for i in range(32)]},
            ("'grounding_missing' pass_rate 0.8750",),
        ),
        (  # 3 of the 24 answerable cases pass, which also puts overall grounding (11/32) below its 0.35 floor.
            {
                "grounding": [
                    1.0 if (_GROUNDING_VARS[i % 4] == "missing" or i in {0, 1, 3}) else 0.0
                    for i in range(32)
                ]
            },
            ("'grounding' pass_rate 0.3438", "'grounding_answerable' pass_rate 0.1250"),
        ),
    ]
    for override, reasons in floor_mutations:
        mutated = _make_report(
            "sft",
            {**_full_sft_scores(32, 1.0), **override},
            panel_kind="dev",
            raw_scored_targets=1000,
            long_context_doc_count=0,
            grounding_variants=_GROUNDING_VARS,
        )
        r_mut = _dev("sft", base_zero, mutated, base_zero)
        assert r_mut.primary_delta.delta > 0.0
        _assert_blocked(r_mut, *reasons)

    # Single-fault: grounding has only `_missing` (no `grounding_answerable` core cell) with full 9 domains -> reject.
    only_missing_p = _make_report(
        "base",
        _full_sft_scores(32, 0.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        long_context_doc_count=0,
        grounding_variants=("missing",),
    )
    only_missing_c = _make_report(
        "sft",
        _full_sft_scores(32, 1.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        long_context_doc_count=0,
        grounding_variants=("missing",),
    )
    r_no_ans = _dev("sft", only_missing_p, only_missing_c, only_missing_p)
    _assert_blocked(r_no_ans, "missing required core cells: ['grounding_answerable']")

    # Losing two stops is enough to fail independently of the broad domain pass floors.
    for dom_name in ("chat_broad", "code_broad"):
        cases = [
            replace(c, passed=False, score=0.0, valid_stop=False) if c.case_id in {f"{dom_name}_0", f"{dom_name}_1"}
            else c for c in full_pass.cases
        ]
        low_stop_child = _with_cases(full_pass, cases)
        _assert_blocked(_dev("sft", base_zero, low_stop_child, base_zero), f"{dom_name!r} valid_stop_rate 0.9375")
        forged = replace(low_stop_child.domains[dom_name], valid_stop_rate=1.0)
        with pytest.raises(ValueError, match="domain summaries disagree"):
            _ = _dev("sft", base_zero, replace(low_stop_child, domains={**low_stop_child.domains, dom_name: forged}), base_zero)


def test_compiled_and_batched_multiturn_eval_parity() -> None:
    """Verify compiled eval decode matches eager greedy outputs and batches multi-turn tool evals."""
    import threading  # noqa: PLC0415

    model = _tiny_model()
    _ = model.eval()
    panel = EvalPanel(
        "compiled_mt_parity",
        "dev",
        (
            EvalCase("m0", "gm0", "math", (0, 4, 5), max_new_tokens=3, stop_token_ids=(2, 0)),
            EvalCase("m1", "gm1", "math", (0, 6, 7, 8), max_new_tokens=3, stop_token_ids=(2, 0)),
            EvalCase("t0", "gt0", "tools", (0, 4, 5), max_new_tokens=6, stop_token_ids=(2, 0), max_turns=2),
            EvalCase("t1", "gt1", "tools", (0, 6, 7, 8), max_new_tokens=4, stop_token_ids=(2, 0), max_turns=2),
            EvalCase("p0", "gp0", "python_tool", (0, 5, 6), max_new_tokens=5, stop_token_ids=(2, 0), max_turns=2),
        ),
    )

    eager_out: dict[str, tuple[int, ...]] = {}
    comp_out: dict[str, tuple[int, ...]] = {}
    lock = threading.Lock()

    def _resp(case: EvalCase, _ids: tuple[int, ...], turn_idx: int) -> tuple[int, ...] | None:
        if turn_idx == 0 and case.case_id in {"t0", "t1", "p0"}:
            return (11, 12)
        return None

    def _ver_eager(case: EvalCase, gen_ids: tuple[int, ...]) -> VerificationVerdict:
        with lock:
            eager_out[case.case_id] = gen_ids
        return VerificationVerdict(passed=True, score=1.0, valid_stop=True)

    def _ver_comp(case: EvalCase, gen_ids: tuple[int, ...]) -> VerificationVerdict:
        with lock:
            comp_out[case.case_id] = gen_ids
        return VerificationVerdict(passed=True, score=1.0, valid_stop=True)

    rep_eager = evaluate_stage(
        model,
        panel,
        _ver_eager,
        stage="rl",
        checkpoint_sha256="a" * 64,
        tool_responder=_resp,
        use_compile=False,
    )
    rep_comp = evaluate_stage(
        model,
        panel,
        _ver_comp,
        stage="rl",
        checkpoint_sha256="a" * 64,
        tool_responder=_resp,
        use_compile=True,
    )
    assert set(eager_out) == {c.case_id for c in panel.cases}
    assert all(eager_out.values())
    assert comp_out == eager_out
    assert [c.output_tokens for c in rep_comp.cases] == [c.output_tokens for c in rep_eager.cases]


def test_dev_sft_promotion_requires_every_domain_and_grounding_missing_cases() -> None:
    partial_p = _make_report(
        "base",
        {k: v for k, v in _full_sft_scores(32, 0.0).items() if k != "code_broad"},
        panel_kind="dev",
        raw_scored_targets=1000,
        long_context_doc_count=0,
        grounding_variants=_GROUNDING_VARS,
    )
    partial_c = _make_report(
        "sft",
        {k: v for k, v in _full_sft_scores(32, 1.0).items() if k != "code_broad"},
        panel_kind="dev",
        raw_scored_targets=1000,
        long_context_doc_count=0,
        grounding_variants=_GROUNDING_VARS,
    )
    _assert_blocked(_dev("sft", partial_p, partial_c, partial_p), "missing required domains: ['code_broad']")

    # Grounding without any "missing" variant.
    no_miss_p = _make_report(
        "base",
        _full_sft_scores(32, 0.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        long_context_doc_count=0,
        grounding_variants=("normal", "swapped"),
    )
    no_miss_c = _make_report(
        "sft",
        _full_sft_scores(32, 1.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        long_context_doc_count=0,
        grounding_variants=("normal", "swapped"),
    )
    _assert_blocked(_dev("sft", no_miss_p, no_miss_c, no_miss_p), "grounding subcell: 'grounding_missing'")


def test_sft_promotion_requires_passes_at_every_math_level() -> None:
    base_dev, child_dev = _passing_sft_pair(panel_kind="dev", n=32)
    assert _dev("sft", base_dev, child_dev, base_dev).promote is True

    lvls = ("math_l1", "math_l2", "math_l3")

    def _with_math_levels(
        rep: StageEvalReport, *, zero_level: str | None = None, drop_level: str | None = None
    ) -> StageEvalReport:
        new_cases: list[EvalCaseResult] = []
        m_idx = 0
        for c in rep.cases:
            if c.domain != "math":
                new_cases.append(c)
                continue
            pool = [lv for lv in lvls if lv != drop_level]
            lv = pool[m_idx % len(pool)]
            m_idx += 1
            passed = False if lv == zero_level else c.passed
            new_cases.append(
                replace(
                    c,
                    case_id=f"{lv}_dev_{m_idx}",
                    passed=passed,
                    score=1.0 if passed else 0.0,
                    failure_reason=None if passed else "wrong_answer",
                )
            )
        return _with_cases(rep, new_cases)

    p_lvl = _with_math_levels(base_dev)
    c_all_lvls = _with_math_levels(child_dev)
    assert _dev("sft", p_lvl, c_all_lvls, p_lvl).promote is True

    c_zero_l1 = _with_math_levels(child_dev, zero_level="math_l1")
    _assert_blocked(_dev("sft", p_lvl, c_zero_l1, p_lvl), "'math_l1' pass_rate 0.0000")

    p_drop_l3 = _with_math_levels(base_dev, drop_level="math_l3")
    c_drop_l3 = _with_math_levels(child_dev, drop_level="math_l3")
    _assert_blocked(_dev("sft", p_drop_l3, c_drop_l3, p_drop_l3), "'math_l3' missing")


def test_sft_promotion_counts_only_chain_errors_against_tool_chain_rate() -> None:
    base_dev, child_dev = _passing_sft_pair(panel_kind="dev", n=32)
    assert _dev("sft", base_dev, child_dev, base_dev).promote is True

    def _with_tool_failure(rep: StageEvalReport, reason: str, fail_count: int) -> StageEvalReport:
        new_cases: list[EvalCaseResult] = []
        seen_t = 0
        for c in rep.cases:
            if c.domain == "tools" and seen_t < fail_count:
                seen_t += 1
                new_cases.append(replace(c, passed=False, score=0.0, valid_stop=True, failure_reason=reason))
            else:
                new_cases.append(c)
        return _with_cases(rep, new_cases)

    for reason in (
        "invalid_intermediate_tool_call",
        "invalid_intermediate_tool_call:invalid_args",
        "expected_final_answer",
        "transition_sequence_mismatch:[]",
        "bad_stop:max_tokens",
    ):
        _assert_blocked(
            _dev("sft", base_dev, _with_tool_failure(child_dev, reason, 1), base_dev), "chain_pass_rate 0.9688"
        )
    # Wrong final answers do not break the chain, and 12/32 passes clear the 0.15 pass-rate floor.
    assert _dev("sft", base_dev, _with_tool_failure(child_dev, "final_json_mismatch", 20), base_dev).promote is True


def test_sft_promotion_requires_a_clean_beaten_reference() -> None:
    base_dev, child_dev = _passing_sft_pair(panel_kind="dev", n=32)
    assert _dev("sft", base_dev, child_dev, base_dev).promote is True

    r_tie_ref = _dev("sft", base_dev, child_dev, child_dev)
    _assert_blocked(r_tie_ref, "did not improve vs reference")
    assert r_tie_ref.reference_primary_delta is not None
    assert r_tie_ref.reference_primary_delta.delta == pytest.approx(0.0)

    for bad_ref, reason in (
        (replace(base_dev, contamination_hits=1), "contamination detected on reference"),
        (replace(base_dev, truncated_by_deadline=True), "reference evaluation truncated"),
    ):
        _assert_blocked(_dev("sft", base_dev, child_dev, bad_ref), reason)


def test_locked_sft_promotion_requires_significant_gain_over_reference() -> None:
    # Locked comparison against both base parent (0.0) and v4 reference (0.25) promotes with confirmed_claim=True.
    locked_parent, locked_v5_child = _passing_sft_pair(panel_kind="locked")
    locked_v4_ref = _make_report(
        "sft",
        {
            **_full_sft_scores(256, 1.0),
            "math": [1.0] * 32 + [0.0] * 224,
            "grounding": [1.0 if _GROUNDING_VARS[i % 4] == "missing" else 0.0 for i in range(256)],
            "tools": [1.0] * 32 + [0.0] * 224,
        },
        grounding_variants=_GROUNDING_VARS,
    )
    r_locked_ref_ok = _locked("sft", locked_parent, locked_v5_child, locked_v4_ref)
    assert r_locked_ref_ok.promote is True
    assert r_locked_ref_ok.confirmed_claim is True
    assert r_locked_ref_ok.reference_primary_delta is not None
    assert r_locked_ref_ok.reference_primary_delta.ci95_low > 0.0

    # Single-fault: locked child with tiny noisy edge over reference (non-positive 95% CI vs reference) rejects.
    locked_near_ref = _make_report(
        "sft",
        {
            **_full_sft_scores(256, 1.0),
            "math": [0.0, *([1.0] * 255)],
            "tools": [1.0, 0.0, *([1.0] * 254)],
        },
        grounding_variants=_GROUNDING_VARS,
    )
    locked_noisy_child = _make_report(
        "sft",
        {
            **_full_sft_scores(256, 1.0),
            "math": [1.0, *([1.0] * 255)],
            "tools": [0.0, 1.0, *([1.0] * 254)],
        },
        grounding_variants=_GROUNDING_VARS,
    )
    r_locked_noisy_ref = _locked("sft", locked_parent, locked_noisy_child, locked_near_ref)
    _assert_blocked(r_locked_noisy_ref, "CI lower bound vs reference")
    assert r_locked_noisy_ref.reference_primary_delta is not None
    assert r_locked_noisy_ref.reference_primary_delta.ci95_low <= 0.0


def _preference_report(wins: int, passes: int, *, stopped: int = 128) -> StageEvalReport:
    report = _make_report("pref", {
        "preference": [1.0] * wins + [0.0] * (128 - wins),
        "preference_generation": [1.0] * passes + [0.0] * (128 - passes),
    }, panel_kind="dev")
    cases = tuple(
        replace(
            c, group_id=c.case_id.replace("preference_generation_", "preference_"),
            valid_stop=c.domain == "preference" or int(c.case_id.rsplit("_", 1)[1]) < stopped,
        )
        for c in report.cases
    )
    return replace(report, cases=cases, domains=summarize_cases(cases))


def _compare_preferences(parent: StageEvalReport, child: StageEvalReport, kinds: int = 4) -> PromotionReport:
    families = {c.case_id: str(int(c.case_id.rsplit("_", 1)[1]) % kinds) for c in parent.cases}
    return promotion_report(
        "pref", parent, child, preference_families=families, require_reference=False, n_resamples=200,
    )


def test_preference_promotion_requires_correct_generations_across_families() -> None:
    parent = _preference_report(93, 41, stopped=127)
    ok = _compare_preferences(parent, _preference_report(93, 49))
    assert ok.promote
    assert not ok.confirmed_claim
    assert ok.primary_metric == "preference_generation"
    assert ok.domain_deltas["preference"].delta == 0
    change = ok.preference_change
    assert change
    assert change.clustered_delta.n_groups == 4
    assert change.clustered_delta.n_cases == 128
    assert change.net_without_best_family == 6
    assert all(row["gains"] == 2 and row["losses"] == 0 for row in change.by_family.values())
    _assert_blocked(_compare_preferences(parent, _preference_report(94, 39)), "did not improve")
    _assert_blocked(_compare_preferences(parent, _preference_report(128, 41)), "did not improve")
    _assert_blocked(_compare_preferences(parent, _preference_report(100, 43)), "below two percentage points")
    _assert_blocked(_compare_preferences(parent, _preference_report(94, 49), 1), "strongest task family")
    _assert_blocked(_compare_preferences(parent, _preference_report(90, 49)), "'preference' regressed")
    _assert_blocked(_compare_preferences(parent, _preference_report(93, 49, stopped=124)), "valid stops regressed")
    _assert_blocked(_dev("pref", parent, _preference_report(95, 49)), "matched task families")
    with pytest.raises(ValueError, match="passed without a valid stop"):
        _ = _compare_preferences(parent, _preference_report(100, 46, stopped=45))


def test_preference_dev_requires_retention_for_both_checkpoints() -> None:
    parent = _preference_report(93, 41)
    child = _preference_report(93, 49)
    assert _compare_preferences(parent, child).promote
    for before, after in ((replace(parent, public_macro=None), child), (parent, replace(child, public_macro=None))):
        _assert_blocked(_compare_preferences(before, after), "dev promotion requires public_macro")
    for before, after in ((replace(parent, raw_bpb=None), child), (parent, replace(child, raw_bpb=None))):
        _assert_blocked(_compare_preferences(before, after), "dev promotion requires raw_bpb")


def test_preference_promotion_requires_matched_generations() -> None:
    with pytest.raises(ValueError, match="Primary metric 'preference_generation'"):
        _ = _dev(
            "pref", _make_report("pref", {"preference": [0.0, 0.0]}, panel_kind="dev"),
            _make_report("pref", {"preference": [1.0, 1.0]}, panel_kind="dev"),
        )

    def broken(report: StageEvalReport) -> StageEvalReport:
        last = replace(report.cases[-1], group_id="other")
        return replace(report, cases=(*report.cases[:-1], last))

    _assert_blocked(
        _dev("pref", broken(_preference_report(93, 41)), broken(_preference_report(97, 55))),
        *["generation for every ranked prompt"] * 2,
    )


def test_frozen_roster_rejects_shared_omissions() -> None:
    """A missing case on both sides must not turn a tie into a gain."""
    parent = _make_report("sft", {"chat": [0.0, 1.0]}, panel_kind="dev")
    panel = EvalPanel(parent.panel_id, "dev", tuple(
        EvalCase(c.case_id, c.group_id, c.domain, (0, 4), 16) for c in parent.cases
    ))
    parent = replace(parent, panel_sha256=panel.sha256())
    validate_eval_roster(panel, parent)
    a, b = parent.cases
    for cases, error in (
        ((a,), "1 missing, 0 unexpected"),
        ((a, a), "Duplicate case_id"),
        ((a, replace(b, case_id="unknown")), "1 missing, 1 unexpected"),
        ((a, replace(b, group_id="wrong")), "metadata mismatch"),
        ((a, replace(b, output_tokens=17)), "generation budget"),
        ((a, replace(b, output_tokens=0)), "output token count"),
        ((a, replace(b, valid_stop=False)), "without a valid stop"),
        ((a, replace(b, score=0.0)), "Invalid evaluation verdict"),
        ((a, replace(b, score=float("nan"))), "Invalid evaluation verdict"),
        ((a, replace(b, failure_reason="bad_stop")), "Invalid evaluation verdict"),
    ):
        with pytest.raises(ValueError, match=error):
            validate_eval_roster(panel, replace(parent, cases=cases))
    with pytest.raises(ValueError, match="panel digest"):
        validate_eval_roster(replace(panel, verifier_version="changed"), parent)
    with pytest.raises(ValueError, match="contamination count"):
        validate_eval_roster(replace(panel, contamination_hits=1), parent)
    short = replace(parent, cases=(a,))
    with pytest.raises(ValueError, match="domain summaries disagree"):
        _ = _dev("pref", short, short)


@pytest.mark.parametrize(("metric", "value"), [
    ("raw_bpb", float("nan")), ("raw_bpb", float("inf")), ("raw_bpb", -0.1),
    ("public_macro", float("nan")), ("public_macro", float("inf")), ("public_macro", 1.1),
])
def test_invalid_regression_metrics_block_promotion(metric: str, value: float) -> None:
    parent, child = _passing_rl_pair(panel_kind="dev")
    assert _dev("rl", parent, child).promote

    def invalid(report: StageEvalReport) -> StageEvalReport:
        return replace(report, raw_bpb=value) if metric == "raw_bpb" else replace(report, public_macro=value)

    for p, c in ((parent, invalid(child)), (invalid(parent), child)):
        _assert_blocked(_dev("rl", p, c), f"{metric} must be")


def test_nan_cannot_confirm_locked_rl_gain() -> None:
    parent, child = _passing_rl_pair()
    assert _locked("rl", parent, child).confirmed_claim
    for invalid, reason in (
        (replace(child, public_macro=float("nan")), "public_macro must be"),
        (replace(child, raw_bpb=float("nan")), "raw_bpb must be"),
    ):
        _assert_blocked(_locked("rl", parent, invalid), reason)
