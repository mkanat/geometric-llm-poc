"""Tests for post-training evaluation, cluster-paired bootstrap, contamination, and promotion gates."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import pytest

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
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aro.inference import ActionBatch
    from aro.train.posttrain_eval import EvalDomain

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


def test_evaluate_stage_exact_denominators_and_long_context() -> None:
    """`evaluate_stage` runs greedy FP32 eval, tracks exclusions, raw BPB, and long context."""
    model = _tiny_model()
    _ = model.train()
    panel = EvalPanel(
        panel_id="dev_smoke",
        panel_kind="dev",
        cases=(
            EvalCase("m1", "g1", "math", (0, 5, 6, 7), max_new_tokens=4),
            EvalCase("m2", "g1", "math", (0, 8, 9, 10), max_new_tokens=4),
            EvalCase("m_skip", "g2", "math", (0, 11, 12), max_new_tokens=4, eligible=False),
            EvalCase("c1", "g3", "chat", (0, 13, 14), max_new_tokens=3),
            EvalCase("c_empty_skip", "g4", "code", (0, 15, 16), max_new_tokens=3, eligible=False),
        ),
        raw_windows=((0, 5, 6, 7, 8, 9), (0, 10, 11, 12, 13, 14)),
        raw_window_utf8_bytes=(10, 12),
        long_docs=(tuple(range(1, 20)), tuple(range(20, 39))),
        long_context_lens=(8, 12),
        long_target_window=4,
    )

    def _verifier(case: EvalCase, gen_ids: tuple[int, ...]) -> VerificationVerdict:
        assert len(gen_ids) <= case.max_new_tokens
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
    assert rep.exploratory is True
    assert rep.domains["math"].eligible == 2
    assert rep.domains["math"].excluded == 1
    assert rep.domains["math"].passed == 1
    assert rep.domains["math"].pass_rate == pytest.approx(0.5)
    assert rep.domains["code"].eligible == 0
    assert rep.domains["code"].excluded == 1
    assert rep.raw_scored_targets == 10
    assert rep.raw_scored_utf8_bytes == 22
    assert rep.raw_bpb is not None
    assert rep.raw_bpb > 0.0
    assert rep.long_context_intact_nll is not None
    assert set(rep.long_context_intact_nll) == {8, 12}
    assert rep.long_context_corrupted_nll is not None
    assert set(rep.long_context_corrupted_nll) == {8, 12}

    bad_panel = EvalPanel("bad", "dev", (), raw_windows=((1, 2),), raw_window_utf8_bytes=())
    with pytest.raises(ValueError, match="shorter"):
        _ = evaluate_stage(model, bad_panel, _verifier, stage="sft", checkpoint_sha256="a" * 64)
    short_panel = EvalPanel("short", "dev", (), raw_windows=((1,),), raw_window_utf8_bytes=(2,))
    with pytest.raises(ValueError, match="at least 2 tokens"):
        _ = evaluate_stage(model, short_panel, _verifier, stage="sft", checkpoint_sha256="a" * 64)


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
            excluded=0,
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
    p_dom = DomainMetrics("grounding", total, 0, p_passed, p_passed / total, p_passed / total, 1.0, 8.0)
    c_dom = DomainMetrics("grounding", total, 0, c_passed, c_passed / total, c_passed / total, 1.0, 8.0)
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


def test_paired_delta_and_promotion_success() -> None:  # noqa: PLR0914, PLR0915
    """Cluster-paired bootstrap keeps twins together, enforces per-cell locked quotas, and separates exploratory dev."""
    # Full-quota locked SFT confirmation (all 9 required domains, 128 independent groups per SFT core cell).
    parent, base_good_sft = _passing_sft_pair(panel_kind="locked")
    good_sft = replace(base_good_sft, public_macro=0.595, raw_bpb=0.91)
    promo = promotion_report(
        "sft", parent, good_sft, reference_report=parent, n_resamples=10_000, seed=7
    )
    assert promo.promote is True
    assert promo.confirmed_claim is True
    assert promo.primary_metric == "sft_core"
    assert promo.domain_deltas["math"].n_groups == 128
    assert promo.domain_deltas["grounding_answerable"].n_groups == 128
    assert promo.domain_deltas["tools"].n_groups == 128
    assert promo.primary_delta.delta == pytest.approx(1.0)

    # Single-fault: omitting reference_report on SFT flips promote True -> False.
    no_ref_promo = promotion_report("sft", parent, good_sft, n_resamples=10_000, seed=7)
    assert no_ref_promo.promote is False
    assert no_ref_promo.confirmed_claim is False

    # Single-fault: underpowered locked SFT (32 groups per core cell < 128) flips promote True -> False.
    sft_under_p, sft_under_c = _passing_sft_pair(panel_kind="locked", n=64)
    sft_under_promo = promotion_report(
        "sft", sft_under_p, sft_under_c, reference_report=sft_under_p, n_resamples=10_000, seed=7
    )
    assert sft_under_promo.promote is False
    assert sft_under_promo.confirmed_claim is False

    # Single-fault: missing required SFT domains (only core cells present, all at full 128 groups) flips promote True -> False.
    sft_partial_p = _make_report(
        "base",
        {"math": [0.0] * 256, "grounding": [0.0] * 256, "tools": [0.0] * 256},
        grounding_variants=_GROUNDING_VARS,
    )
    sft_partial_c = _make_report(
        "sft",
        {"math": [1.0] * 256, "grounding": [1.0] * 256, "tools": [1.0] * 256},
        grounding_variants=_GROUNDING_VARS,
    )
    sft_partial_promo = promotion_report(
        "sft", sft_partial_p, sft_partial_c, reference_report=sft_partial_p, n_resamples=10_000, seed=7
    )
    assert sft_partial_promo.promote is False

    # Small dev panel with all 9 required SFT domains & grounding variants promotes as exploratory (`confirmed_claim=False`).
    dev_p, dev_c = _passing_sft_pair(panel_kind="dev", n=8)
    dev_promo = promotion_report("sft", dev_p, dev_c, reference_report=dev_p, n_resamples=200)
    assert dev_promo.promote is True
    assert dev_promo.confirmed_claim is False

    # Full-quota locked RL confirmation (128 independent groups PER verified RL domain = 256 cases each).
    rl_base, rl_good = _passing_rl_pair(panel_kind="locked")
    rl_promo = promotion_report("rl", rl_base, rl_good, n_resamples=10_000, seed=7)
    assert rl_promo.promote is True
    assert rl_promo.confirmed_claim is True
    assert rl_promo.primary_metric == "macro_verified"
    assert rl_promo.primary_delta.delta == pytest.approx(1.0)

    # Single-fault: underpowered locked RL (32 independent groups per domain < 128) flips promote True -> False.
    rl_under_base, rl_under_good = _passing_rl_pair(panel_kind="locked", n=64)
    rl_under_promo = promotion_report("rl", rl_under_base, rl_under_good, n_resamples=10_000, seed=7)
    assert rl_under_promo.promote is False
    assert rl_under_promo.confirmed_claim is False

    # Single-fault: missing verified RL domains (keeping 128 groups & 10,000 resamples) flips promote True -> False.
    rl_partial_base = _make_report("sft", {"chat": [1.0] * 256, "math": [0.0] * 256, "code": [0.0] * 256})
    rl_partial_good = _make_report("rl", {"chat": [1.0] * 256, "math": [1.0] * 256, "code": [1.0] * 256})
    rl_partial_promo = promotion_report("rl", rl_partial_base, rl_partial_good, n_resamples=10_000, seed=7)
    assert rl_partial_promo.promote is False

    # Single-fault: fractional think-bonus change (`0.95 -> 1.0`) with zero binary pass@1 change flips promote True -> False.
    think_parent = _make_report("sft", _full_rl_scores(256, 0.95, chat=1.0))
    think_promo = promotion_report("rl", think_parent, rl_good, n_resamples=10_000, seed=7)
    assert think_promo.promote is False
    assert think_promo.primary_delta.delta == pytest.approx(0.0)

    # Full-quota locked long_extension baseline passes, then single-fault quota mutations flip promote True -> False.
    ext_p, ext_c = _passing_long_ext_pair(panel_kind="locked")
    ext_ok = promotion_report("long_extension", ext_p, ext_c, n_resamples=10_000, seed=7)
    assert ext_ok.promote is True
    assert ext_ok.confirmed_claim is True

    ext_low_raw = promotion_report(
        "long_extension", replace(ext_p, raw_scored_targets=1000), ext_c, n_resamples=10_000, seed=7
    )
    assert ext_low_raw.promote is False

    ext_low_long = promotion_report(
        "long_extension",
        replace(ext_p, long_context_doc_count=16),
        replace(ext_c, long_context_doc_count=16),
        n_resamples=10_000,
        seed=7,
    )
    assert ext_low_long.promote is False

    ext_low_grp_p, ext_low_grp_c = _passing_long_ext_pair(panel_kind="locked", n_short=32, n_long=32)
    assert promotion_report("long_extension", ext_low_grp_p, ext_low_grp_c, n_resamples=10_000, seed=7).promote is False


def test_promotion_rejection_and_mismatch_guards() -> None:
    """Contamination, regressions, weak locked CIs, and mismatched panels all reject cleanly."""
    parent = _make_report(
        "base",
        {**_full_sft_scores(256, 0.0), "code": [1.0] * 256},
        grounding_variants=_GROUNDING_VARS,
    )
    good_child = _make_report(
        "sft",
        _full_sft_scores(256, 1.0),
        grounding_variants=_GROUNDING_VARS,
    )
    pass_rep = promotion_report(
        "sft", parent, good_child, reference_report=parent, n_resamples=10_000, seed=7
    )
    assert pass_rep.promote is True

    # Single-fault: contamination on child.
    assert not promotion_report(
        "sft",
        parent,
        replace(good_child, contamination_hits=1),
        reference_report=parent,
        n_resamples=10_000,
        seed=7,
    ).promote

    # Single-fault: public_macro regression (> 0.01 drop).
    assert not promotion_report(
        "sft",
        parent,
        replace(good_child, public_macro=0.58),
        reference_report=parent,
        n_resamples=10_000,
        seed=7,
    ).promote

    # Single-fault: raw BPB relative rise (> 2%).
    assert not promotion_report(
        "sft",
        parent,
        replace(good_child, raw_bpb=0.95),
        reference_report=parent,
        n_resamples=10_000,
        seed=7,
    ).promote

    # Single-fault: protected domain regression (> 0.02 drop while still above SFT 0.95 floor).
    regressed_code_child = _make_report(
        "sft",
        {**_full_sft_scores(256, 1.0), "code": [1.0] * 244 + [0.0] * 12},
        grounding_variants=_GROUNDING_VARS,
    )
    assert not promotion_report(
        "sft", parent, regressed_code_child, reference_report=parent, n_resamples=10_000, seed=7
    ).promote

    # Single-fault: zero improvement over parent (while still beating reference cleanly and meeting all floors).
    r_zero = promotion_report(
        "sft", good_child, good_child, reference_report=parent, n_resamples=10_000, seed=7
    )
    assert not r_zero.promote
    assert r_zero.primary_delta.delta == pytest.approx(0.0)

    # Single-fault: tiny noisy edge over parent (delta > 0, all SFT floors & ref CI pass, but parent CI lower bound <= 0).
    mid_math = [1.0] * 128 + [0.0] * 128
    parent_mid = _make_report(
        "base",
        {**_full_sft_scores(256, 1.0), "math": mid_math},
        grounding_variants=_GROUNDING_VARS,
    )
    assert promotion_report(
        "sft", parent_mid, good_child, reference_report=parent, n_resamples=10_000, seed=7
    ).promote is True
    noisy_math = list(mid_math)
    noisy_math[0] = 0.0
    noisy_math[128] = 1.0
    noisy_math[130] = 1.0
    child_noisy = _make_report(
        "sft",
        {**_full_sft_scores(256, 1.0), "math": noisy_math},
        grounding_variants=_GROUNDING_VARS,
    )
    r_noisy = promotion_report(
        "sft", parent_mid, child_noisy, reference_report=parent, n_resamples=10_000, seed=1
    )
    assert r_noisy.primary_delta.delta > 0.0
    assert r_noisy.primary_delta.ci95_low <= 0.0
    assert not r_noisy.promote

    diff_panel = replace(good_child, panel_sha256="q" * 64)
    with pytest.raises(ValueError, match="same frozen panel"):
        _ = promotion_report("sft", parent, diff_panel)
    with pytest.raises(ValueError, match="n_resamples"):
        _ = promotion_report("sft", parent, good_child, n_resamples=10)
    no_ground = _make_report("base", {"chat": [0.0] * 20, "math": [0.5] * 20, "code": [0.5] * 20})
    with pytest.raises(ValueError, match="Primary metric"):
        _ = promotion_report("long_extension", no_ground, no_ground, n_resamples=200)
    with pytest.raises(ValueError, match="Primary metric"):
        _ = promotion_report("pref", no_ground, no_ground, n_resamples=200)


def test_eval_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0914, PLR0915
    """Subset/group mismatches, missing RL domains, optional metrics, locked quotas, and minimal eval panels."""
    parent = _make_report(
        "base",
        {"chat": [0.0] * 20, "math": [0.5] * 20, "grounding": [0.5] * 20, "tools": [0.5] * 20},
    )
    subset_child = _make_report(
        "sft",
        {"chat": [1.0] * 10, "math": [0.5] * 20, "grounding": [0.5] * 20, "tools": [0.5] * 20},
    )
    with pytest.raises(ValueError, match="different eligible subsets"):
        _ = promotion_report("sft", parent, subset_child, n_resamples=200)
    bad_group_cases = tuple(
        EvalCaseResult(
            c.case_id, f"other_{c.group_id}", c.domain, c.passed, c.score, c.valid_stop, c.output_tokens
        )
        for c in parent.cases
    )
    bad_group = replace(parent, stage="sft", checkpoint_sha256="c" * 64, cases=bad_group_cases)
    with pytest.raises(ValueError, match="Group ID"):
        _ = promotion_report("sft", parent, bad_group, n_resamples=200)
    chat_only = _make_report("sft", {"chat": [0.0] * 8}, public_macro=0.6, raw_bpb=0.9)
    with pytest.raises(ValueError, match="No matched cases for primary metric 'macro_verified'"):
        _ = promotion_report("rl", chat_only, chat_only, n_resamples=200)
    with pytest.raises(ValueError, match="No matched cases for primary metric 'sft_core'"):
        _ = promotion_report("sft", chat_only, chat_only, n_resamples=200)

    # Locked promotion requires both `public_macro` and `raw_bpb`, plus full locked quotas; dev allows omitting optional metrics.
    p_locked, c_locked = _passing_sft_pair(panel_kind="locked")
    assert promotion_report("sft", p_locked, c_locked, reference_report=p_locked, n_resamples=10_000, seed=7).promote is True

    assert promotion_report(
        "sft", replace(p_locked, public_macro=None), c_locked, reference_report=p_locked, n_resamples=10_000, seed=7
    ).promote is False
    assert promotion_report(
        "sft", replace(p_locked, raw_bpb=None), c_locked, reference_report=p_locked, n_resamples=10_000, seed=7
    ).promote is False

    p_dev, c_dev = _passing_sft_pair(panel_kind="dev", n=16)
    assert promotion_report(
        "sft",
        replace(p_dev, public_macro=None, raw_bpb=None),
        replace(c_dev, public_macro=None, raw_bpb=None),
        reference_report=p_dev,
        n_resamples=200,
    ).promote is True

    # Single-fault locked quota checks: raw_scored_targets, independent groups, and bootstrap resamples.
    assert promotion_report(
        "sft", p_locked, replace(c_locked, raw_scored_targets=1000), reference_report=p_locked, n_resamples=10_000, seed=7
    ).promote is False
    p_low_grp, c_low_grp = _passing_sft_pair(panel_kind="locked", n=64)
    assert promotion_report(
        "sft", p_low_grp, c_low_grp, reference_report=p_low_grp, n_resamples=10_000, seed=7
    ).promote is False
    assert promotion_report(
        "sft", p_locked, c_locked, reference_report=p_locked, n_resamples=200, seed=7
    ).promote is False

    # EvalPanel.sha256() hashes raw_windows, bytes, long_docs, stop_token_ids, and preference branches (#22).
    p_a = EvalPanel(
        "id",
        "dev",
        (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2, 0)),),
        raw_windows=((0, 4, 5),),
        raw_window_utf8_bytes=(4,),
        long_docs=((1, 2, 3, 4),),
    )
    p_b = EvalPanel(
        "id",
        "dev",
        (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2,)),),
        raw_windows=((0, 4, 5),),
        raw_window_utf8_bytes=(4,),
        long_docs=((1, 2, 3, 4),),
    )
    p_c = EvalPanel(
        "id",
        "dev",
        (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2, 0)),),
        raw_windows=((0, 4, 6),),
        raw_window_utf8_bytes=(4,),
        long_docs=((1, 2, 3, 4),),
    )
    p_d = EvalPanel(
        "id",
        "dev",
        (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2, 0), private_digest="abc"),),
        raw_windows=((0, 4, 5),),
        raw_window_utf8_bytes=(4,),
        long_docs=((1, 2, 3, 4),),
    )
    assert len({p_a.sha256(), p_b.sha256(), p_c.sha256(), p_d.sha256()}) == 4

    # Preference-likelihood and interactive multi-turn tool cases execute cleanly in `evaluate_stage` (#5).
    model = _tiny_model()
    _ = model.eval()
    tool_turns_seen: list[int] = []
    verified_tool_ids: list[tuple[int, ...]] = []
    mixed_panel = EvalPanel(
        "mixed",
        "dev",
        (
            EvalCase("c0", "g0", "chat", (0, 4, 5), max_new_tokens=2),
            EvalCase(
                "p0",
                "g1",
                "preference",
                (0, 4, 5),
                max_new_tokens=2,
                chosen_ids=(0, 4, 5, 6, 7),
                rejected_ids=(0, 4, 5, 8, 9),
            ),
            EvalCase("t0", "g2", "tools", (0, 4, 5), max_new_tokens=6, max_turns=3),
        ),
    )

    def _tool_resp(_c: EvalCase, _ids: tuple[int, ...], turn_idx: int) -> tuple[int, ...] | None:
        tool_turns_seen.append(turn_idx)
        return (10, 11) if turn_idx < 1 else None

    def _mixed_verify(c: EvalCase, g: tuple[int, ...]) -> VerificationVerdict:
        if c.domain == "tools":
            verified_tool_ids.append(g)
        return VerificationVerdict(passed=True, score=1.0, valid_stop=True)

    # Decode one token per turn so the second tool turn is reached within the token budget.
    real_sample = StaticInferenceSession.sample_actions

    def _one_token_turns(
        session: StaticInferenceSession, prompt_ids: Sequence[Sequence[int]], **kwargs: object
    ) -> ActionBatch:
        _ = kwargs
        return real_sample(session, prompt_ids, max_new_tokens=1, temperature=0.0)

    monkeypatch.setattr(StaticInferenceSession, "sample_actions", _one_token_turns)
    min_rep = evaluate_stage(
        model,
        mixed_panel,
        _mixed_verify,
        stage="sft",
        checkpoint_sha256="a" * 64,
        tool_responder=_tool_resp,
    )
    assert min_rep.raw_bpb is None
    assert min_rep.long_context_intact_nll is None
    assert min_rep.domains["preference"].eligible == 1
    assert tool_turns_seen == [0, 1]
    assert len(verified_tool_ids) == 1
    assert len(verified_tool_ids[0]) == 1
    tool_case_res = next(c for c in min_rep.cases if c.case_id == "t0")
    assert tool_case_res.output_tokens == 2
    assert not model.training


def test_eval_short_preference_and_exhausted_tool_budget() -> None:  # noqa: PLR0914
    """Short preference branch fails closed; exhausted tool budget truncates; locked gates reject single-fault violations."""
    model = _tiny_model()
    _ = model.eval()

    def _ok_verify(_c: EvalCase, _g: tuple[int, ...]) -> VerificationVerdict:
        return VerificationVerdict(passed=True, score=1.0, valid_stop=True)

    with pytest.raises(ValueError, match="extend non-empty"):
        _ = evaluate_stage(
            model,
            EvalPanel(
                "bad_p",
                "dev",
                (
                    EvalCase(
                        "p1",
                        "g1",
                        "preference",
                        (0, 4, 5),
                        max_new_tokens=2,
                        chosen_ids=(0, 4),
                        rejected_ids=(0, 4, 5, 6),
                    ),
                ),
            ),
            _ok_verify,
            stage="pref",
            checkpoint_sha256="a" * 64,
        )

    responder_calls: list[int] = []

    def _record_resp(_c: EvalCase, _ids: tuple[int, ...], turn_idx: int) -> tuple[int, ...] | None:
        responder_calls.append(turn_idx)
        return (10,)

    short_tool = evaluate_stage(
        model,
        EvalPanel(
            "short_t",
            "dev",
            (EvalCase("t1", "g1", "tools", (0, 4, 5), max_new_tokens=1, max_turns=3),),
        ),
        _ok_verify,
        stage="sft",
        checkpoint_sha256="a" * 64,
        tool_responder=_record_resp,
    )
    assert short_tool.domains["tools"].eligible == 1
    assert responder_calls == [0]
    assert short_tool.cases[0].output_tokens <= 1

    # Single-fault: deadline truncation flips passing locked SFT promotion True -> False.
    p_sft, c_sft = _passing_sft_pair(panel_kind="locked")
    assert promotion_report("sft", p_sft, c_sft, reference_report=p_sft, n_resamples=10_000, seed=7).promote is True
    assert promotion_report(
        "sft", p_sft, replace(c_sft, truncated_by_deadline=True), reference_report=p_sft, n_resamples=10_000, seed=7
    ).promote is False

    # Passing locked long_extension baseline, then single-fault domain-key mismatch, missing short control, and flat long grounding.
    ext_p, ext_c = _passing_long_ext_pair(panel_kind="locked")
    assert promotion_report("long_extension", ext_p, ext_c, n_resamples=10_000, seed=7).promote is True

    ext_mism_c = replace(
        ext_c,
        domains={**ext_c.domains, "chat": DomainMetrics("chat", 0, 1, 0, 0.0, 0.0, 0.0, 0.0)},
    )
    assert promotion_report("long_extension", ext_p, ext_mism_c, n_resamples=10_000, seed=7).promote is False

    ext_noshort_p, ext_noshort_c = _passing_long_ext_pair(panel_kind="locked", short_budget=4096)
    assert promotion_report("long_extension", ext_noshort_p, ext_noshort_c, n_resamples=10_000, seed=7).promote is False

    # When grounding_short improves (+1.0) so overall grounding improves (+0.25, CI > 0), flat grounding_long still rejects.
    ext_both_gain_p, ext_both_gain_c = _passing_long_ext_pair(
        panel_kind="locked", short_parent=0.0, short_child=1.0, long_parent=0.0, long_child=1.0
    )
    assert promotion_report("long_extension", ext_both_gain_p, ext_both_gain_c, n_resamples=10_000, seed=7).promote is True
    ext_flat_long_p, ext_flat_long_c = _passing_long_ext_pair(
        panel_kind="locked", short_parent=0.0, short_child=1.0, long_parent=0.0, long_child=0.0
    )
    r_flat_long = promotion_report("long_extension", ext_flat_long_p, ext_flat_long_c, n_resamples=10_000, seed=7)
    assert r_flat_long.primary_delta.delta > 0.0
    assert r_flat_long.domain_deltas["grounding_long"].delta == pytest.approx(0.0)
    assert r_flat_long.promote is False


def test_round5_eval_short_vs_long_grounding_gate_locked_long_docs_and_deadline() -> None:
    """Locked SFT requires long docs, short grounding regression blocks long_extension, and deadline truncates cleanly."""
    # Single-fault: locked SFT with zero long-context docs flips promote True -> False.
    p_sft, c_sft = _passing_sft_pair(panel_kind="locked")
    assert promotion_report("sft", p_sft, c_sft, reference_report=p_sft, n_resamples=10_000, seed=7).promote is True
    r_nolong = promotion_report(
        "sft",
        replace(p_sft, long_context_doc_count=0),
        replace(c_sft, long_context_doc_count=0),
        reference_report=p_sft,
        n_resamples=10_000,
        seed=7,
    )
    assert r_nolong.promote is False

    # Huge long-context grounding gain MUST NOT conceal a >2% short-context grounding regression.
    p_ext, c_ext_ok = _passing_long_ext_pair(panel_kind="dev", n_short=64, n_long=64)
    assert promotion_report("long_extension", p_ext, c_ext_ok, n_resamples=200).promote is True
    regressed_cases = tuple(
        replace(c, passed=False, score=0.0) if (c.context_budget == 256 and idx < 16) else c
        for idx, c in enumerate(c_ext_ok.cases)
    )
    c_ext_reg = replace(c_ext_ok, cases=regressed_cases)
    promo_ext = promotion_report("long_extension", p_ext, c_ext_reg, n_resamples=200)
    assert promo_ext.primary_delta.delta > 0.0
    assert promo_ext.domain_deltas["grounding_long"].delta > 0.0
    assert promo_ext.domain_deltas["grounding_short"].delta < -0.1
    assert promo_ext.promote is False

    # Past `stop_deadline_unix` halts `evaluate_stage` cleanly with `truncated_by_deadline=True`.
    model = _tiny_model().eval()
    panel = EvalPanel("dl", "dev", (EvalCase("m1", "g1", "math", (0, 5, 6), max_new_tokens=2),))
    trunc_rep = evaluate_stage(
        model,
        panel,
        lambda _c, _g: VerificationVerdict(passed=True, score=1.0, valid_stop=True),
        stage="sft",
        checkpoint_sha256="a" * 64,
        stop_deadline_unix=0.0,
    )
    assert trunc_rep.truncated_by_deadline is True
    assert trunc_rep.cases == ()
    lc_deadline_panel = EvalPanel(
        "dl_lc", "dev", (), long_docs=((0, 1, 2, 3, 4, 5),), long_context_lens=(2,), long_target_window=2
    )
    lc_trunc = evaluate_stage(
        model,
        lc_deadline_panel,
        lambda _c, _g: VerificationVerdict(passed=True, score=1.0, valid_stop=True),
        stage="sft",
        checkpoint_sha256="a" * 64,
        stop_deadline_unix=0.0,
    )
    assert lc_trunc.truncated_by_deadline is True


def test_kv_batched_eval_matches_serial_and_handles_fallbacks() -> None:
    """KV-cached batched greedy eval matches serial greedy decoding and preserves serial deadline fallback."""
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
    compared = 0
    for cid in ("a", "b"):
        if 4 not in serial_outs[cid]:
            assert kv_outs[cid] == serial_outs[cid]
            compared += 1
    assert compared >= 1

    ser_dl = evaluate_stage(
        model,
        EvalPanel(
            "ser_dl",
            "dev",
            (
                EvalCase(
                    "p0",
                    "gp",
                    "preference",
                    (0, 5, 6),
                    max_new_tokens=2,
                    chosen_ids=(0, 5, 6, 7),
                    rejected_ids=(0, 5, 6, 8),
                ),
            ),
        ),
        lambda _c, _g: ok,
        stage="pref",
        checkpoint_sha256="a" * 64,
        stop_deadline_unix=0.0,
    )
    assert ser_dl.truncated_by_deadline is True
    assert ser_dl.cases == ()


def test_sft_promotion_engineering_floors_reject_weak_or_broken_stops() -> None:
    """SFT gate uses `sft_core`, enforces per-domain floors, and requires >=0.95 valid stops across generative domains."""
    base_zero, full_pass = _passing_sft_pair(panel_kind="dev", n=32)
    assert promotion_report("sft", base_zero, full_pass, reference_report=base_zero, n_resamples=200).promote is True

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
    r_ok = promotion_report("sft", base_zero, passing_child, reference_report=base_zero, n_resamples=200)
    assert r_ok.promote is True
    assert r_ok.primary_metric == "sft_core"
    assert r_ok.primary_delta.delta > 0.0

    # Single-fault pass-rate floor breaches each flip promote True -> False.
    floor_mutations: list[dict[str, list[float]]] = [
        {"chat_broad": [1.0] * 25 + [0.0] * 7},  # 0.78125 < 0.80
        {"math": [1.0] * 3 + [0.0] * 29},  # 0.09375 < 0.10
        {"tools": [1.0] * 4 + [0.0] * 28},  # 0.125 < 0.15
        {  # grounding_missing = 7/8 = 0.875 < 0.95 while overall & answerable are high
            "grounding": [0.0 if (_GROUNDING_VARS[i % 4] == "missing" and i == 2) else 1.0 for i in range(32)]
        },
        {  # grounding_answerable = 3/24 = 0.125 < 0.15 while missing == 1.0
            "grounding": [
                1.0 if (_GROUNDING_VARS[i % 4] == "missing" or i in {0, 1, 3}) else 0.0
                for i in range(32)
            ]
        },
    ]
    for override in floor_mutations:
        mutated = _make_report(
            "sft",
            {**_full_sft_scores(32, 1.0), **override},
            panel_kind="dev",
            raw_scored_targets=1000,
            long_context_doc_count=0,
            grounding_variants=_GROUNDING_VARS,
        )
        r_mut = promotion_report("sft", base_zero, mutated, reference_report=base_zero, n_resamples=200)
        assert r_mut.primary_delta.delta > 0.0
        assert r_mut.promote is False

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
    r_no_ans = promotion_report("sft", only_missing_p, only_missing_c, reference_report=only_missing_p, n_resamples=200)
    assert r_no_ans.promote is False

    # Single-fault: low valid_stop_rate (< 0.95) on generative domains (`chat` and `code`) flips promote True -> False.
    for dom_name, bad_stop in (("chat", 0.92), ("code", 0.0)):
        bad_domains = dict(full_pass.domains)
        bad_domains[dom_name] = DomainMetrics(dom_name, 32, 0, 32, 1.0, 1.0, bad_stop, 16.0)
        low_stop_child = replace(full_pass, domains=bad_domains)
        r_stop = promotion_report("sft", base_zero, low_stop_child, reference_report=base_zero, n_resamples=200)
        assert r_stop.promote is False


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
    assert comp_out == eager_out
    assert [c.output_tokens for c in rep_comp.cases] == [c.output_tokens for c in rep_eager.cases]
    # Deadline truncation inside batched multi-turn returns truncated_by_deadline=True cleanly.
    rep_trunc = evaluate_stage(
        model,
        EvalPanel("mt_dl", "dev", panel.cases[2:]),
        _ver_comp,
        stage="rl",
        checkpoint_sha256="a" * 64,
        tool_responder=_resp,
        stop_deadline_unix=0.0,
    )
    assert rep_trunc.truncated_by_deadline is True


def test_p1_9_sft_promotion_dev_completeness_math_levels_tools_chain_and_reference() -> None:  # noqa: PLR0914, PLR0915
    """Dev SFT requires all 9 domains + grounding subcells, nonzero math levels, >=0.98 tool chains, and beating reference."""
    base_dev, child_dev = _passing_sft_pair(panel_kind="dev", n=32)
    assert promotion_report("sft", base_dev, child_dev, reference_report=base_dev, n_resamples=200).promote is True

    # 1. Single-fault: missing non-core domain on dev (`code_broad` omitted) flips promote True -> False.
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
    assert promotion_report("sft", partial_p, partial_c, reference_report=partial_p, n_resamples=200).promote is False

    # 2. Single-fault: grounding present on dev without `_missing` subcell flips promote True -> False.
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
    assert promotion_report("sft", no_miss_p, no_miss_c, reference_report=no_miss_p, n_resamples=200).promote is False

    # 3. Level-prefixed math cases: all 3 nonzero passes; zero on math_l1 or missing math_l3 flips promote True -> False.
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
        return replace(rep, cases=tuple(new_cases))

    p_lvl = _with_math_levels(base_dev)
    c_all_lvls = _with_math_levels(child_dev)
    assert promotion_report("sft", p_lvl, c_all_lvls, reference_report=p_lvl, n_resamples=200).promote is True

    c_zero_l1 = _with_math_levels(child_dev, zero_level="math_l1")
    assert promotion_report("sft", p_lvl, c_zero_l1, reference_report=p_lvl, n_resamples=200).promote is False

    p_drop_l3 = _with_math_levels(base_dev, drop_level="math_l3")
    c_drop_l3 = _with_math_levels(child_dev, drop_level="math_l3")
    assert promotion_report("sft", p_drop_l3, c_drop_l3, reference_report=p_drop_l3, n_resamples=200).promote is False

    # 4. Warehouse tools chain pass rate < 0.98 flips promote True -> False; final_json_mismatch keeps chain_pass_rate == 1.0.
    def _with_tool_failure(rep: StageEvalReport, reason: str, fail_count: int) -> StageEvalReport:
        new_cases: list[EvalCaseResult] = []
        seen_t = 0
        for c in rep.cases:
            if c.domain == "tools" and seen_t < fail_count:
                seen_t += 1
                new_cases.append(replace(c, passed=False, score=0.0, valid_stop=True, failure_reason=reason))
            else:
                new_cases.append(c)
        return replace(rep, cases=tuple(new_cases))

    assert promotion_report(
        "sft",
        base_dev,
        _with_tool_failure(child_dev, "invalid_intermediate_tool_call", 1),
        reference_report=base_dev,
        n_resamples=200,
    ).promote is False
    assert promotion_report(
        "sft",
        base_dev,
        _with_tool_failure(child_dev, "transition_sequence_mismatch:[]", 1),
        reference_report=base_dev,
        n_resamples=200,
    ).promote is False
    # 20/32 final_json_mismatch -> tools pass_rate = 12/32 = 0.375 >= 0.15 AND chain_pass_rate = 1.0 >= 0.98 -> PASS!
    assert promotion_report(
        "sft",
        base_dev,
        _with_tool_failure(child_dev, "final_json_mismatch", 20),
        reference_report=base_dev,
        n_resamples=200,
    ).promote is True

    # 5. Reference report comparison: panel SHA mismatch raises ValueError; tie/noisy/contaminated/truncated reference rejects.
    diff_ref = replace(base_dev, panel_sha256="z" * 64)
    with pytest.raises(ValueError, match="same frozen panel"):
        _ = promotion_report("sft", base_dev, child_dev, reference_report=diff_ref, n_resamples=200)

    r_tie_ref = promotion_report("sft", base_dev, child_dev, reference_report=child_dev, n_resamples=200)
    assert r_tie_ref.promote is False
    assert r_tie_ref.reference_primary_delta is not None
    assert r_tie_ref.reference_primary_delta.delta == pytest.approx(0.0)

    assert promotion_report(
        "sft", base_dev, child_dev, reference_report=replace(base_dev, contamination_hits=1), n_resamples=200
    ).promote is False
    assert promotion_report(
        "sft", base_dev, child_dev, reference_report=replace(base_dev, truncated_by_deadline=True), n_resamples=200
    ).promote is False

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
    r_locked_ref_ok = promotion_report(
        "sft",
        locked_parent,
        locked_v5_child,
        reference_report=locked_v4_ref,
        n_resamples=10_000,
        seed=7,
    )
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
    r_locked_noisy_ref = promotion_report(
        "sft",
        locked_parent,
        locked_noisy_child,
        reference_report=locked_near_ref,
        n_resamples=10_000,
        seed=7,
    )
    assert r_locked_noisy_ref.promote is False
    assert r_locked_noisy_ref.confirmed_claim is False
    assert r_locked_noisy_ref.reference_primary_delta is not None
    assert r_locked_noisy_ref.reference_primary_delta.ci95_low <= 0.0


def test_preference_promotion_requires_matched_generations_and_protects_them() -> None:
    def _pref(rank: float, generated: float) -> StageEvalReport:
        report = _make_report("pref", {
            "preference": [rank] * 4,
            "preference_generation": [generated] * 4,
        }, panel_kind="dev")
        return replace(report, cases=tuple(
            replace(c, group_id=c.case_id.replace("preference_generation_", "preference_"))
            for c in report.cases
        ))

    parent = _pref(0.0, 1.0)
    candidate = _pref(1.0, 1.0)
    ok = promotion_report("pref", parent, candidate, n_resamples=200)
    assert ok.promote
    assert ok.primary_metric == "preference"
    assert ok.domain_deltas["preference_generation"].delta == 0
    dropped = promotion_report("pref", parent, _pref(1.0, 0.0), n_resamples=200)
    assert not dropped.promote
    assert any("preference_generation" in s for s in dropped.reasons)
    rank_only = promotion_report(
        "pref", _make_report("pref", {"preference": [0.0, 0.0]}, panel_kind="dev"),
        _make_report("pref", {"preference": [1.0, 1.0]}, panel_kind="dev"), n_resamples=200,
    )
    assert not rank_only.promote
    assert any("every ranked prompt" in s for s in rank_only.reasons)

    def _broken(report: StageEvalReport, change: str) -> StageEvalReport:
        last = report.cases[-1]
        bad = replace(last, group_id="other") if change == "mismatch" else replace(last, valid_stop=False)
        return replace(report, cases=(*report.cases[:-1], bad))

    for change in ("mismatch", "invalid"):
        assert not promotion_report(
            "pref", _broken(parent, change), _broken(candidate, change), n_resamples=200,
        ).promote


def test_frozen_roster_rejects_shared_omissions() -> None:
    """A missing case on both sides must not turn a tie into a gain."""
    from aro.train.posttrain_eval import validate_eval_roster  # noqa: PLC0415

    parent = _make_report("pref", {"preference": [0.0, 1.0]}, panel_kind="dev")
    panel = EvalPanel(parent.panel_id, "dev", tuple(
        EvalCase(c.case_id, c.group_id, c.domain, (0, 4), 0) for c in parent.cases
    ))
    validate_eval_roster(panel, parent)
    a, b = parent.cases
    for cases in ((a,), (a, a), (a, replace(b, case_id="unknown")), (a, replace(b, group_id="wrong"))):
        with pytest.raises(ValueError, match=r"roster|Duplicate"):
            validate_eval_roster(panel, replace(parent, cases=cases))
    short = replace(parent, cases=(a,))
    with pytest.raises(ValueError, match="roster"):
        _ = promotion_report("pref", short, short)


@pytest.mark.parametrize(("metric", "value"), [
    ("raw_bpb", float("nan")), ("raw_bpb", float("inf")), ("raw_bpb", -0.1),
    ("public_macro", float("nan")), ("public_macro", float("inf")), ("public_macro", 1.1),
])
def test_invalid_regression_metrics_block_promotion(metric: str, value: float) -> None:
    parent, child = _passing_rl_pair(panel_kind="dev")
    assert promotion_report("rl", parent, child, n_resamples=200).promote

    def invalid(report: StageEvalReport) -> StageEvalReport:
        return replace(report, raw_bpb=value) if metric == "raw_bpb" else replace(report, public_macro=value)

    for p, c in ((parent, invalid(child)), (invalid(parent), child)):
        verdict = promotion_report("rl", p, c, n_resamples=200)
        assert not verdict.promote
        assert not verdict.confirmed_claim


def test_nan_cannot_confirm_locked_rl_gain() -> None:
    parent, child = _passing_rl_pair()
    assert promotion_report("rl", parent, child).confirmed_claim
    for invalid in (replace(child, public_macro=float("nan")), replace(child, raw_bpb=float("nan"))):
        verdict = promotion_report("rl", parent, invalid)
        assert not verdict.promote
        assert not verdict.confirmed_claim
