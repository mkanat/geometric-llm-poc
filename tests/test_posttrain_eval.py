"""Tests for post-training evaluation, cluster-paired bootstrap, contamination, and promotion gates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import pytest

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
    from aro.train.posttrain_eval import EvalDomain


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
    with pytest.raises(ValueError, match="raw_window_utf8_bytes"):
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
    public_macro: float = 0.60,
    raw_bpb: float = 0.90,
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
        panel_id="locked_v1",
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
    return {
        dom: [default] * n
        for dom in ("chat", "chat_broad", "code", "code_broad", "preference", "python_tool", "math", "grounding", "tools")
    }


def test_paired_delta_and_promotion_success() -> None:  # noqa: PLR0914, PLR0915
    """Cluster-paired bootstrap keeps twins together, enforces per-cell locked quotas, and separates exploratory dev."""
    # Full-quota locked SFT confirmation (all 9 required domains, 128 independent groups per SFT core cell).
    g_vars = ("normal", "swapped", "missing", "reordered")
    parent = _make_report("base", _full_sft_scores(256, 0.0), grounding_variants=g_vars)
    good_sft = _make_report(
        "sft",
        _full_sft_scores(256, 1.0),
        public_macro=0.595,
        raw_bpb=0.91,
        grounding_variants=g_vars,
    )
    # Missing reference_report on SFT MUST reject promotion by default!
    no_ref_promo = promotion_report("sft", parent, good_sft, base=parent, n_resamples=200, seed=7)
    assert no_ref_promo.promote is False
    assert no_ref_promo.confirmed_claim is False
    assert any("requires reference_report" in r for r in no_ref_promo.reasons)

    promo = promotion_report(
        "sft", parent, good_sft, base=parent, reference_report=parent, n_resamples=10_000, seed=7
    )
    assert promo.promote is True
    assert promo.confirmed_claim is True
    assert promo.primary_metric == "sft_core"
    assert promo.domain_deltas["math"].n_groups == 128
    assert promo.domain_deltas["grounding_answerable"].n_groups == 128
    assert promo.domain_deltas["tools"].n_groups == 128
    assert promo.primary_delta.delta == pytest.approx(1.0)
    assert promo.cumulative_vs_base["chat"] == pytest.approx(1.0)
    assert promo.cumulative_vs_base["raw_bpb_rel"] == pytest.approx((0.91 - 0.90) / 0.90)

    # Underpowered locked SFT (32 groups per core cell < 128) or missing required domain MUST NOT confirm!
    sft_under_p = _make_report("base", _full_sft_scores(64, 0.0))
    sft_under_c = _make_report("sft", _full_sft_scores(64, 1.0))
    sft_under_promo = promotion_report("sft", sft_under_p, sft_under_c, n_resamples=10_000)
    assert sft_under_promo.promote is False
    assert any("locked cell 'math'" in r for r in sft_under_promo.reasons)

    sft_partial_p = _make_report("base", {"math": [0.0] * 256, "grounding": [0.0] * 256, "tools": [0.0] * 256})
    sft_partial_c = _make_report("sft", {"math": [1.0] * 256, "grounding": [1.0] * 256, "tools": [1.0] * 256})
    sft_partial_promo = promotion_report("sft", sft_partial_p, sft_partial_c, n_resamples=10_000)
    assert sft_partial_promo.promote is False
    assert any("locked SFT promotion missing required domains" in r for r in sft_partial_promo.reasons)

    # Small dev panel with all 9 required SFT domains & grounding variants promotes as exploratory (`confirmed_claim=False`).
    dev_p = _make_report(
        "base",
        _full_sft_scores(8, 0.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        grounding_variants=g_vars,
    )
    dev_c = _make_report(
        "sft",
        _full_sft_scores(8, 1.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        grounding_variants=g_vars,
    )
    dev_promo = promotion_report("sft", dev_p, dev_c, reference_report=dev_p, n_resamples=200)
    assert dev_promo.promote is True
    assert dev_promo.confirmed_claim is False

    # Round 4 P1-3: 32 independent worlds per domain x 4 domains = 128 total MUST NOT confirm locked RL!
    rl_under_base = _make_report(
        "sft",
        {"chat": [1.0] * 64, "math": [0.0] * 64, "code": [0.0] * 64, "tools": [0.0] * 64, "grounding": [0.0] * 64},
    )
    rl_under_good = _make_report(
        "rl",
        {"chat": [1.0] * 64, "math": [1.0] * 64, "code": [1.0] * 64, "tools": [1.0] * 64, "grounding": [1.0] * 64},
    )
    rl_under_promo = promotion_report("rl", rl_under_base, rl_under_good, n_resamples=10_000)
    assert rl_under_promo.promote is False
    assert rl_under_promo.confirmed_claim is False
    assert any("locked cell 'math'" in r for r in rl_under_promo.reasons)

    # Full-quota locked RL confirmation (128 independent groups PER verified RL domain = 256 cases each!).
    rl_base = _make_report(
        "sft",
        {
            "chat": [1.0] * 256,
            "math": [0.0] * 256,
            "code": [0.0] * 256,
            "tools": [0.0] * 256,
            "python_tool": [0.0] * 256,
            "grounding": [0.0] * 256,
            "chat_broad": [0.0] * 256,
            "code_broad": [0.0] * 256,
        },
    )
    rl_good = _make_report(
        "rl",
        {
            "chat": [1.0] * 256,
            "math": [1.0] * 256,
            "code": [1.0] * 256,
            "tools": [1.0] * 256,
            "python_tool": [1.0] * 256,
            "grounding": [1.0] * 256,
            "chat_broad": [1.0] * 256,
            "code_broad": [1.0] * 256,
        },
    )
    rl_promo = promotion_report("rl", rl_base, rl_good, n_resamples=10_000)
    assert rl_promo.promote is True
    assert rl_promo.confirmed_claim is True
    assert rl_promo.primary_metric == "macro_verified"
    assert rl_promo.primary_delta.delta == pytest.approx(1.0)

    # Missing ANY of the verified RL domains blocks locked RL promotion!
    rl_partial_base = _make_report("sft", {"chat": [1.0] * 20, "math": [0.0] * 20, "code": [0.0] * 20})
    rl_partial_good = _make_report("rl", {"chat": [1.0] * 20, "math": [1.0] * 20, "code": [1.0] * 20})
    rl_partial_promo = promotion_report("rl", rl_partial_base, rl_partial_good, n_resamples=300)
    assert rl_partial_promo.promote is False
    assert any("missing verified domains" in r for r in rl_partial_promo.reasons)

    # Fractional think-bonus change (`0.95 -> 1.0`) with ZERO change in binary pass@1 MUST NOT promote (#21)!
    think_parent = _make_report(
        "sft",
        {"chat": [1.0] * 20, "math": [0.95] * 20, "code": [0.95] * 20, "tools": [0.95] * 20, "grounding": [0.95] * 20},
    )
    think_child = _make_report(
        "rl",
        {"chat": [1.0] * 20, "math": [1.0] * 20, "code": [1.0] * 20, "tools": [1.0] * 20, "grounding": [1.0] * 20},
    )
    think_promo = promotion_report("rl", think_parent, think_child, n_resamples=300)
    assert think_promo.promote is False
    assert think_promo.primary_delta.delta == pytest.approx(0.0)

    # Locked long_extension rejects underpowered long_context_doc_count (< 64) and underpowered parent raw_scored_targets!
    ext_low_p = _make_report("base", {"grounding": [0.0] * 256}, raw_scored_targets=1000, long_context_doc_count=16)
    ext_low_c = _make_report("long_extension", {"grounding": [1.0] * 256}, raw_scored_targets=131_072, long_context_doc_count=16)
    ext_promo = promotion_report("long_extension", ext_low_p, ext_low_c, n_resamples=10_000)
    assert ext_promo.promote is False
    assert any("parent raw_scored_targets" in r for r in ext_promo.reasons)
    assert any("matched long windows" in r for r in ext_promo.reasons)


def test_promotion_rejection_and_mismatch_guards() -> None:
    """Contamination, regressions, weak locked CIs, and mismatched panels all reject cleanly."""
    parent = _make_report(
        "base",
        {"chat": [0.0] * 20, "math": [0.0] * 20, "grounding": [0.0] * 20, "tools": [0.0] * 20, "code": [1.0] * 20},
    )
    base_good = {
        "chat": [1.0] * 20,
        "math": [1.0] * 20,
        "grounding": [1.0] * 20,
        "tools": [1.0] * 20,
        "code": [1.0] * 20,
    }

    assert not promotion_report("sft", parent, _make_report("sft", base_good, contamination_hits=1), n_resamples=200).promote

    r_pub = promotion_report("sft", parent, _make_report("sft", base_good, public_macro=0.58), n_resamples=200)
    assert not r_pub.promote
    assert any("public macro" in m for m in r_pub.reasons)

    r_bpb = promotion_report("sft", parent, _make_report("sft", base_good, raw_bpb=0.95), n_resamples=200)
    assert not r_bpb.promote
    assert any("raw BPB" in m for m in r_bpb.reasons)

    r_dom = promotion_report(
        "sft",
        parent,
        _make_report("sft", {**base_good, "code": [0.0] * 20}),
        n_resamples=200,
    )
    assert not r_dom.promote
    assert any("protected domain" in m for m in r_dom.reasons)

    r_noisy = promotion_report(
        "sft",
        parent,
        _make_report(
            "sft",
            {
                "chat": [1.0] * 20,
                "math": [1.0, *([0.0] * 19)],
                "grounding": [0.0] * 20,
                "tools": [0.0] * 20,
                "code": [1.0] * 20,
            },
        ),
        n_resamples=500,
        seed=1,
    )
    assert not r_noisy.promote
    assert any("CI lower bound" in m for m in r_noisy.reasons)

    r_zero = promotion_report("sft", parent, parent, n_resamples=200)
    assert not r_zero.promote
    assert any("did not improve" in m for m in r_zero.reasons)

    diff_panel = _make_report("sft", base_good, panel_sha="q" * 64)
    with pytest.raises(ValueError, match="same frozen panel"):
        _ = promotion_report("sft", parent, diff_panel)
    with pytest.raises(ValueError, match="n_resamples"):
        _ = promotion_report("sft", parent, parent, n_resamples=10)
    no_ground = _make_report("base", {"chat": [0.0] * 20, "math": [0.5] * 20, "code": [0.5] * 20})
    with pytest.raises(ValueError, match="Primary metric"):
        _ = promotion_report("long_extension", no_ground, no_ground, n_resamples=200)
    with pytest.raises(ValueError, match="Primary metric"):
        _ = promotion_report("pref", parent, parent, n_resamples=200)


def test_eval_edge_cases() -> None:  # noqa: PLR0914, PLR0915
    """Subset/group mismatches, missing RL domains, optional metrics, and minimal eval panels."""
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
    bad_group = StageEvalReport(
        stage="sft",
        checkpoint_sha256="c" * 64,
        panel_id=parent.panel_id,
        panel_sha256=parent.panel_sha256,
        panel_kind="locked",
        domains=parent.domains,
        cases=bad_group_cases,
    )
    with pytest.raises(ValueError, match="Group ID"):
        _ = promotion_report("sft", parent, bad_group, n_resamples=200)
    chat_only = _make_report("sft", {"chat": [0.0] * 8}, public_macro=0.6, raw_bpb=0.9)
    with pytest.raises(ValueError, match="No matched cases for primary metric 'macro_verified'"):
        _ = promotion_report("rl", chat_only, chat_only, n_resamples=200)
    with pytest.raises(ValueError, match="No matched cases for primary metric 'sft_core'"):
        _ = promotion_report("sft", chat_only, chat_only, n_resamples=200)

    # Locked promotion REQUIRES both `public_macro` and `raw_bpb` (#21); dev panel allows omitting them.
    sft_core_base = _make_report(
        "base",
        {"math": [0.0] * 8, "grounding": [0.0] * 8, "tools": [0.0] * 8},
        public_macro=0.6,
        raw_bpb=0.9,
    )
    no_metrics_p = StageEvalReport(
        stage="base",
        checkpoint_sha256="a" * 64,
        panel_id="p",
        panel_sha256=sft_core_base.panel_sha256,
        panel_kind="locked",
        domains=sft_core_base.domains,
        cases=sft_core_base.cases,
    )
    no_metrics_c = _make_report(
        "sft",
        {"math": [1.0] * 8, "grounding": [1.0] * 8, "tools": [1.0] * 8},
        panel_sha=sft_core_base.panel_sha256,
    )
    p_no = promotion_report("sft", no_metrics_p, no_metrics_c, base=no_metrics_p, n_resamples=200)
    assert p_no.promote is False
    assert any("public_macro" in r for r in p_no.reasons)
    assert any("raw_bpb" in r for r in p_no.reasons)

    # EvalPanel.sha256() hashes raw_windows, bytes, long_docs, stop_token_ids, and preference branches (#22).
    p_a = EvalPanel(
        "id", "dev", (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2, 0)),),
        raw_windows=((0, 4, 5),), raw_window_utf8_bytes=(4,), long_docs=((1, 2, 3, 4),),
    )
    p_b = EvalPanel(
        "id", "dev", (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2,)),),
        raw_windows=((0, 4, 5),), raw_window_utf8_bytes=(4,), long_docs=((1, 2, 3, 4),),
    )
    p_c = EvalPanel(
        "id", "dev", (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2, 0)),),
        raw_windows=((0, 4, 6),), raw_window_utf8_bytes=(4,), long_docs=((1, 2, 3, 4),),
    )
    p_d = EvalPanel(
        "id", "dev", (EvalCase("c0", "g0", "chat", (0, 4, 5), 2, stop_token_ids=(2, 0), private_digest="abc"),),
        raw_windows=((0, 4, 5),), raw_window_utf8_bytes=(4,), long_docs=((1, 2, 3, 4),),
    )
    assert len({p_a.sha256(), p_b.sha256(), p_c.sha256(), p_d.sha256()}) == 4
    # Strict locked quotas reject small/incomplete locked reports (Round 3 #8, Round 4 P1-3).
    strict_p = promotion_report(
        "sft",
        _make_report("base", {"math": [0.0] * 20, "grounding": [0.0] * 20, "tools": [0.0] * 20}, raw_scored_targets=1000),
        _make_report("sft", {"math": [1.0] * 20, "grounding": [1.0] * 20, "tools": [1.0] * 20}, raw_scored_targets=1000),
        n_resamples=200,
    )
    assert strict_p.promote is False
    assert any("raw_scored_targets" in r for r in strict_p.reasons)
    assert any("independent groups" in r for r in strict_p.reasons)
    assert any("bootstrap resamples" in r for r in strict_p.reasons)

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
            EvalCase("p0", "g1", "preference", (0, 4, 5), max_new_tokens=2, chosen_ids=(0, 4, 5, 6, 7), rejected_ids=(0, 4, 5, 8, 9)),
            EvalCase("t0", "g2", "tools", (0, 4, 5), max_new_tokens=6, stop_token_ids=tuple(range(64)), max_turns=3),
        ),
    )

    def _tool_resp(_c: EvalCase, _ids: tuple[int, ...], turn_idx: int) -> tuple[tuple[int, ...] | None, bool]:
        tool_turns_seen.append(turn_idx)
        return ((10, 11), turn_idx >= 1)

    def _mixed_verify(c: EvalCase, g: tuple[int, ...]) -> VerificationVerdict:
        if c.domain == "tools":
            verified_tool_ids.append(g)
        return VerificationVerdict(passed=True, score=1.0, valid_stop=True)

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
    # Multi-turn tools eval passes ONLY the final assistant turn (1 token here, since stop_token_ids=all) to verifier,
    # while `output_tokens` counts all assistant turns (2 tokens total)!
    assert len(verified_tool_ids) == 1
    assert len(verified_tool_ids[0]) == 1
    tool_case_res = next(c for c in min_rep.cases if c.case_id == "t0")
    assert tool_case_res.output_tokens == 2
    assert not model.training


def test_eval_short_preference_and_exhausted_tool_budget() -> None:
    """Short preference branch fails closed; exhausted tool token budget exits cleanly."""
    model = _tiny_model()
    _ = model.eval()

    def _ok_verify(_c: EvalCase, _g: tuple[int, ...]) -> VerificationVerdict:
        return VerificationVerdict(passed=True, score=1.0, valid_stop=True)

    with pytest.raises(ValueError, match="extend non-empty"):
        _ = evaluate_stage(
            model,
            EvalPanel("bad_p", "dev", (EvalCase("p1", "g1", "preference", (0, 4, 5), max_new_tokens=2, chosen_ids=(0, 4), rejected_ids=(0, 4, 5, 6)),)),
            _ok_verify,
            stage="pref",
            checkpoint_sha256="a" * 64,
        )
    short_tool = evaluate_stage(
        model,
        EvalPanel("short_t", "dev", (EvalCase("t1", "g1", "tools", (0, 4, 5), max_new_tokens=1, stop_token_ids=tuple(range(64)), max_turns=3),)),
        _ok_verify,
        stage="sft",
        checkpoint_sha256="a" * 64,
        tool_responder=lambda _c, _ids, _t: ((10,), False),
    )
    assert short_tool.domains["tools"].eligible == 1
    # Promotion rejects truncated evals, low resample counts, mismatched locked domains, and missing short grounding control.
    p_base = _make_report(
        "base",
        {"chat": [0.0] * 10, "math": [0.0] * 10, "grounding": [0.0] * 10, "tools": [0.0] * 10},
        panel_kind="locked",
    )
    c_trunc = _make_report(
        "sft",
        {"chat": [1.0] * 10, "math": [1.0] * 10, "grounding": [1.0] * 10, "tools": [1.0] * 10},
        panel_kind="locked",
    )
    c_trunc = StageEvalReport(
        stage=c_trunc.stage,
        checkpoint_sha256=c_trunc.checkpoint_sha256,
        panel_id=c_trunc.panel_id,
        panel_sha256=c_trunc.panel_sha256,
        panel_kind=c_trunc.panel_kind,
        domains=c_trunc.domains,
        cases=c_trunc.cases,
        truncated_by_deadline=True,
    )
    assert any("truncated" in r for r in promotion_report("sft", p_base, c_trunc, n_resamples=200).reasons)
    with pytest.raises(ValueError, match="n_resamples"):
        _ = promotion_report("sft", p_base, p_base, n_resamples=50)
    c_mism = StageEvalReport(
        stage="sft",
        checkpoint_sha256=p_base.checkpoint_sha256,
        panel_id=p_base.panel_id,
        panel_sha256=p_base.panel_sha256,
        panel_kind="locked",
        domains={"chat": p_base.domains["chat"]},
        cases=p_base.cases,
    )
    assert any("mismatched evaluated domains" in r for r in promotion_report("sft", p_base, c_mism, n_resamples=200).reasons)
    # Locked `long_extension` with only long grounding (>=4096) and no short grounding control is rejected!
    g_long_p = StageEvalReport(
        stage="base",
        checkpoint_sha256="a" * 64,
        panel_id="gl",
        panel_sha256="b" * 64,
        panel_kind="locked",
        domains={"grounding": DomainMetrics("grounding", 10, 0, 5, 0.5, 0.5, 1.0, 4.0)},
        cases=tuple(
            EvalCaseResult(f"g{i}", f"grp{i}", "grounding", i < 5, 1.0 if i < 5 else 0.0, valid_stop=True, output_tokens=4, context_budget=4096)
            for i in range(10)
        ),
    )
    g_long_c = StageEvalReport(
        stage="long_extension",
        checkpoint_sha256="c" * 64,
        panel_id="gl",
        panel_sha256="b" * 64,
        panel_kind="locked",
        domains={"grounding": DomainMetrics("grounding", 10, 0, 8, 0.8, 0.8, 1.0, 4.0)},
        cases=tuple(
            EvalCaseResult(f"g{i}", f"grp{i}", "grounding", i < 8, 1.0 if i < 8 else 0.0, valid_stop=True, output_tokens=4, context_budget=4096)
            for i in range(10)
        ),
    )
    assert any("short grounding control" in r for r in promotion_report("long_extension", g_long_p, g_long_c, n_resamples=200).reasons)
    assert any("grounding_long did not improve" in r for r in promotion_report("long_extension", g_long_p, g_long_p, n_resamples=200).reasons)


def test_round5_eval_short_vs_long_grounding_gate_locked_long_docs_and_deadline() -> None:
    """Round 5 P1-2, P1-3, P1-11: locked SFT requires long docs, short grounding regression blocks long_extension, deadline truncates."""
    # P1-2: Locked SFT with zero long-context docs MUST be rejected!
    p_nolong = _make_report("base", _full_sft_scores(256, 0.0), long_context_doc_count=0)
    c_nolong = _make_report("sft", _full_sft_scores(256, 1.0), long_context_doc_count=0)
    r_nolong = promotion_report("sft", p_nolong, c_nolong, n_resamples=10_000)
    assert r_nolong.promote is False
    assert any("matched long windows" in r for r in r_nolong.reasons)

    # P1-3: Huge long-context grounding gain MUST NOT conceal a >2% short-context grounding regression!
    p_cases: list[EvalCaseResult] = []
    c_cases: list[EvalCaseResult] = []
    for i in range(64):
        p_cases.extend(
            [
                EvalCaseResult(f"gs_{i}", f"g_s_{i // 2}", "grounding", passed=True, score=1.0, valid_stop=True, output_tokens=8, context_budget=256),
                EvalCaseResult(f"gl_{i}", f"g_l_{i // 2}", "grounding", passed=False, score=0.0, valid_stop=True, output_tokens=8, context_budget=4096),
            ]
        )
        c_cases.extend(
            [
                EvalCaseResult(
                    f"gs_{i}",
                    f"g_s_{i // 2}",
                    "grounding",
                    passed=i >= 16,
                    score=1.0 if i >= 16 else 0.0,
                    valid_stop=True,
                    output_tokens=8,
                    context_budget=256,
                ),
                EvalCaseResult(f"gl_{i}", f"g_l_{i // 2}", "grounding", passed=True, score=1.0, valid_stop=True, output_tokens=8, context_budget=4096),
            ]
        )
    p_dom = DomainMetrics("grounding", 128, 0, 64, 0.5, 0.5, 1.0, 8.0)
    c_dom = DomainMetrics("grounding", 128, 0, 112, 112 / 128, 112 / 128, 1.0, 8.0)
    p_rep = StageEvalReport("base", "a" * 64, "p", "x" * 64, "dev", {"grounding": p_dom}, tuple(p_cases), 0.6, 0.9)
    c_rep = StageEvalReport("long_extension", "b" * 64, "p", "x" * 64, "dev", {"grounding": c_dom}, tuple(c_cases), 0.6, 0.9)
    promo_ext = promotion_report("long_extension", p_rep, c_rep, n_resamples=200)
    assert promo_ext.primary_delta.delta > 0.0
    assert promo_ext.domain_deltas["grounding_long"].delta > 0.0
    assert promo_ext.domain_deltas["grounding_short"].delta < -0.1
    assert promo_ext.promote is False
    assert any("grounding_short" in r for r in promo_ext.reasons)

    # P1-11: Past `stop_deadline_unix` halts `evaluate_stage` cleanly with `truncated_by_deadline=True`.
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
    lc_deadline_panel = EvalPanel("dl_lc", "dev", (), long_docs=((0, 1, 2, 3, 4, 5),), long_context_lens=(2,), long_target_window=2)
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
    """KV-cached batched greedy eval matches serial greedy decoding and preserves deadline/fallback semantics."""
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
    for cid in ("a", "b"):
        if 4 not in serial_outs[cid]:
            assert kv_outs[cid] == serial_outs[cid]

    # Multi-turn tools KV path and deadline truncation on a serial-only (preference) panel.
    tool_rep = evaluate_stage(
        model,
        EvalPanel("kv_tool", "dev", (EvalCase("t_kv", "gt", "tools", (0, 5, 6), max_new_tokens=3, stop_token_ids=(3, 0), max_turns=2),)),
        lambda _c, _g: ok,
        stage="sft",
        checkpoint_sha256="a" * 64,
        tool_responder=lambda _c, _ids, turn_idx: ((11, 12), turn_idx >= 1),
    )
    assert tool_rep.domains["tools"].eligible == 1

    ser_dl = evaluate_stage(
        model,
        EvalPanel(
            "ser_dl",
            "dev",
            (EvalCase("p0", "gp", "preference", (0, 5, 6), max_new_tokens=2, chosen_ids=(0, 5, 6, 7), rejected_ids=(0, 5, 6, 8)),),
        ),
        lambda _c, _g: ok,
        stage="pref",
        checkpoint_sha256="a" * 64,
        stop_deadline_unix=0.0,
    )
    assert ser_dl.truncated_by_deadline is True
    assert ser_dl.cases == ()


def test_sft_promotion_engineering_floors_reject_weak_or_broken_stops() -> None:  # noqa: PLR0914
    """SFT gate uses `sft_core`, rejects v4-like arithmetic/grounding/tool failures, and requires >=0.95 valid stops."""
    g_vars = ("normal", "swapped", "missing", "reordered")
    base_zero = _make_report(
        "base",
        _full_sft_scores(32, 0.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        grounding_variants=g_vars,
    )

    # 1. Exact v4-like failure profile: saturated chat/code/pref/pytool + 8/8 missing grounding,
    #    but math=1/32 (3.1%), grounding_answerable=1/24 (4.2%), tools=3/32 (9.4%), chat_broad=25/32 (78.1%) -> REJECT!
    v4_grounding = [
        1.0 if g_vars[i % 4] == "missing" or i == 3 else 0.0
        for i in range(32)
    ]
    v4_like = _make_report(
        "sft",
        {
            "chat": [1.0] * 32,
            "chat_broad": [1.0] * 25 + [0.0] * 7,
            "code": [1.0] * 32,
            "code_broad": [1.0] * 29 + [0.0] * 3,
            "preference": [1.0] * 32,
            "python_tool": [1.0] * 32,
            "math": [1.0] + [0.0] * 31,
            "grounding": v4_grounding,
            "tools": [1.0] * 3 + [0.0] * 29,
        },
        panel_kind="dev",
        raw_scored_targets=1000,
        grounding_variants=g_vars,
    )
    r_v4 = promotion_report("sft", base_zero, v4_like, n_resamples=200)
    assert r_v4.primary_metric == "sft_core"
    assert r_v4.primary_delta.delta > 0.0
    assert r_v4.promote is False
    assert any("sft 'chat_broad' pass_rate" in r for r in r_v4.reasons)
    assert any("sft 'math' pass_rate" in r for r in r_v4.reasons)
    assert any("sft 'grounding' pass_rate" in r for r in r_v4.reasons)
    assert any("sft 'grounding_answerable' pass_rate" in r for r in r_v4.reasons)
    assert any("sft 'tools' pass_rate" in r for r in r_v4.reasons)

    # 2. Weak `grounding_missing` (< 0.95) is rejected even when overall grounding >= 0.35 and answerable >= 0.15.
    weak_missing_g = [
        0.0 if (g_vars[i % 4] == "missing" and i == 2) else 1.0
        for i in range(32)
    ]
    r_miss = promotion_report(
        "sft",
        base_zero,
        _make_report(
            "sft",
            {**_full_sft_scores(n=32), "grounding": weak_missing_g},
            panel_kind="dev",
            raw_scored_targets=1000,
            grounding_variants=g_vars,
        ),
        n_resamples=200,
    )
    assert r_miss.promote is False
    assert any("sft 'grounding_missing' pass_rate" in r for r in r_miss.reasons)

    # 3. Missing ANY required SFT core cell (e.g., grounding has only `_missing` -> no `grounding_answerable`) rejects!
    only_missing_p = _make_report(
        "base",
        {"math": [0.0] * 8, "grounding": [0.0] * 8, "tools": [0.0] * 8},
        panel_kind="dev",
        raw_scored_targets=1000,
        grounding_variants=("missing",),
    )
    only_missing_c = _make_report(
        "sft",
        {"math": [1.0] * 8, "grounding": [1.0] * 8, "tools": [1.0] * 8},
        panel_kind="dev",
        raw_scored_targets=1000,
        grounding_variants=("missing",),
    )
    r_no_ans = promotion_report("sft", only_missing_p, only_missing_c, n_resamples=200)
    assert r_no_ans.promote is False
    assert any("missing required core cells" in r for r in r_no_ans.reasons)

    # 4. Low valid_stop_rate (< 0.95, e.g. 0.92) MUST be rejected even when every pass rate is 1.0.
    full_pass = _make_report(
        "sft",
        _full_sft_scores(n=32),
        panel_kind="dev",
        raw_scored_targets=1000,
        grounding_variants=g_vars,
    )
    bad_stop_domains = dict(full_pass.domains)
    bad_stop_domains["chat"] = DomainMetrics("chat", 32, 0, 32, 1.0, 1.0, 0.92, 16.0)
    low_stop_child = StageEvalReport(
        stage=full_pass.stage,
        checkpoint_sha256=full_pass.checkpoint_sha256,
        panel_id=full_pass.panel_id,
        panel_sha256=full_pass.panel_sha256,
        panel_kind=full_pass.panel_kind,
        domains=bad_stop_domains,
        cases=full_pass.cases,
        public_macro=full_pass.public_macro,
        raw_bpb=full_pass.raw_bpb,
        raw_scored_targets=full_pass.raw_scored_targets,
        raw_scored_utf8_bytes=full_pass.raw_scored_utf8_bytes,
        long_context_doc_count=full_pass.long_context_doc_count,
    )
    r_stop = promotion_report("sft", base_zero, low_stop_child, n_resamples=200)
    assert r_stop.promote is False
    assert any("sft 'chat' valid_stop_rate" in r for r in r_stop.reasons)

    # 5. Report meeting ALL floors + positive `sft_core` delta promotes cleanly!
    #    32 cases: chat=31/32 (0.96875), chat_broad=26/32 (0.8125), code=31/32, code_broad=28/32 (0.875),
    #    preference=31/32, python_tool=31/32, math=4/32 (0.125), tools=5/32 (0.15625),
    #    grounding: all 8 missing pass (1.0) + 4/24 answerable pass (0.1667) -> 12/32 overall (0.375).
    passing_grounding = [
        1.0 if (g_vars[i % 4] == "missing" or i in {0, 1, 3, 4}) else 0.0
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
        grounding_variants=g_vars,
    )
    r_ok = promotion_report("sft", base_zero, passing_child, reference_report=base_zero, n_resamples=200)
    assert r_ok.promote is True
    assert r_ok.primary_metric == "sft_core"
    assert r_ok.primary_delta.delta > 0.0


def test_round4_sft_promotion_enforces_valid_stop_rate_on_all_generative_domains() -> None:
    """SFT promotion rejects broken valid_stop_rate (0.0) on ordinary `code` even when all pass rates are 1.0."""
    base_with_code = _make_report(
        "base",
        _full_sft_scores(32, 0.0),
        panel_kind="dev",
        raw_scored_targets=1000,
    )
    child_with_code = _make_report(
        "sft",
        _full_sft_scores(32, 1.0),
        panel_kind="dev",
        raw_scored_targets=1000,
    )
    broken_code_domains = dict(child_with_code.domains)
    broken_code_domains["code"] = DomainMetrics("code", 32, 0, 32, 1.0, 1.0, 0.0, 16.0)
    broken_code_child = StageEvalReport(
        stage=child_with_code.stage,
        checkpoint_sha256=child_with_code.checkpoint_sha256,
        panel_id=child_with_code.panel_id,
        panel_sha256=child_with_code.panel_sha256,
        panel_kind=child_with_code.panel_kind,
        domains=broken_code_domains,
        cases=child_with_code.cases,
        public_macro=child_with_code.public_macro,
        raw_bpb=child_with_code.raw_bpb,
        raw_scored_targets=child_with_code.raw_scored_targets,
        raw_scored_utf8_bytes=child_with_code.raw_scored_utf8_bytes,
        long_context_doc_count=child_with_code.long_context_doc_count,
    )
    r_code_stop = promotion_report("sft", base_with_code, broken_code_child, n_resamples=200)
    assert r_code_stop.promote is False
    assert any("sft 'code' valid_stop_rate" in r for r in r_code_stop.reasons)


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

    def _resp(case: EvalCase, _ids: tuple[int, ...], turn_idx: int) -> tuple[tuple[int, ...] | None, bool]:
        if turn_idx == 0 and case.case_id in {"t0", "t1", "p0"}:
            return ((11, 12), False)
        return (None, True)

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


def _replace_cases(
    report: StageEvalReport,
    cases: tuple[EvalCaseResult, ...],
) -> StageEvalReport:
    return StageEvalReport(
        stage=report.stage,
        checkpoint_sha256=report.checkpoint_sha256,
        panel_id=report.panel_id,
        panel_sha256=report.panel_sha256,
        panel_kind=report.panel_kind,
        domains=report.domains,
        cases=cases,
        public_macro=report.public_macro,
        raw_bpb=report.raw_bpb,
        raw_scored_targets=report.raw_scored_targets,
        raw_scored_utf8_bytes=report.raw_scored_utf8_bytes,
        long_context_doc_count=report.long_context_doc_count,
        contamination_hits=report.contamination_hits,
        truncated_by_deadline=report.truncated_by_deadline,
    )


def test_p1_9_sft_promotion_dev_completeness_math_levels_tools_chain_and_reference() -> None:  # noqa: PLR0914, PLR0915
    """P1 #9: dev requires all 9 SFT domains + grounding subcells, nonzero math levels, >=0.98 tool chains, and beating reference."""
    g_vars = ("normal", "swapped", "missing", "reordered")

    # 1. Missing non-core domain on dev (e.g. `code_broad` omitted) MUST reject!
    partial_scores_p = {k: v for k, v in _full_sft_scores(32, 0.0).items() if k != "code_broad"}
    partial_scores_c = {k: v for k, v in _full_sft_scores(32, 1.0).items() if k != "code_broad"}
    r_dev_missing_dom = promotion_report(
        "sft",
        _make_report("base", partial_scores_p, panel_kind="dev", raw_scored_targets=1000, grounding_variants=g_vars),
        _make_report("sft", partial_scores_c, panel_kind="dev", raw_scored_targets=1000, grounding_variants=g_vars),
        n_resamples=200,
    )
    assert r_dev_missing_dom.promote is False
    assert any("dev SFT promotion missing required domains" in r and "code_broad" in r for r in r_dev_missing_dom.reasons)

    # 2. Grounding present on dev without `_missing` subcell MUST reject!
    r_dev_no_missing_g = promotion_report(
        "sft",
        _make_report("base", _full_sft_scores(32, 0.0), panel_kind="dev", raw_scored_targets=1000, grounding_variants=("normal", "swapped")),
        _make_report("sft", _full_sft_scores(32, 1.0), panel_kind="dev", raw_scored_targets=1000, grounding_variants=("normal", "swapped")),
        n_resamples=200,
    )
    assert r_dev_no_missing_g.promote is False
    assert any("grounding_missing" in r for r in r_dev_no_missing_g.reasons)

    # 3. Level-prefixed math cases: zero pass rate on math_l1 (while L2/L3 pass) MUST reject; all 3 nonzero passes!
    base_dev = _make_report("base", _full_sft_scores(32, 0.0), panel_kind="dev", raw_scored_targets=1000, grounding_variants=g_vars)
    child_dev = _make_report("sft", _full_sft_scores(32, 1.0), panel_kind="dev", raw_scored_targets=1000, grounding_variants=g_vars)
    lvls = ("math_l1", "math_l2", "math_l3")

    def _with_math_levels(rep: StageEvalReport, *, zero_level: str | None = None, drop_level: str | None = None) -> StageEvalReport:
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
                EvalCaseResult(
                    case_id=f"{lv}_dev_{m_idx}",
                    group_id=c.group_id,
                    domain=c.domain,
                    passed=passed,
                    score=1.0 if passed else 0.0,
                    valid_stop=c.valid_stop,
                    output_tokens=c.output_tokens,
                    failure_reason=None if passed else "wrong_answer",
                    context_budget=c.context_budget,
                )
            )
        return _replace_cases(rep, tuple(new_cases))

    p_lvl = _with_math_levels(base_dev)
    c_zero_l1 = _with_math_levels(child_dev, zero_level="math_l1")
    r_zero_l1 = promotion_report("sft", p_lvl, c_zero_l1, n_resamples=200)
    assert r_zero_l1.promote is False
    assert any("sft 'math_l1' pass_rate 0.0000" in r for r in r_zero_l1.reasons)

    p_drop_l3 = _with_math_levels(base_dev, drop_level="math_l3")
    c_drop_l3 = _with_math_levels(child_dev, drop_level="math_l3")
    r_drop_l3 = promotion_report("sft", p_drop_l3, c_drop_l3, n_resamples=200)
    assert r_drop_l3.promote is False
    assert any("sft 'math_l3' missing" in r for r in r_drop_l3.reasons)

    c_all_lvls = _with_math_levels(child_dev)
    assert promotion_report("sft", p_lvl, c_all_lvls, reference_report=p_lvl, n_resamples=200).promote is True

    # 4. Warehouse tools chain pass rate < 0.98 MUST reject; final_json_mismatch keeps chain_pass_rate == 1.0!
    def _with_tool_failure(rep: StageEvalReport, reason: str, fail_count: int) -> StageEvalReport:
        new_cases: list[EvalCaseResult] = []
        seen_t = 0
        for c in rep.cases:
            if c.domain == "tools" and seen_t < fail_count:
                seen_t += 1
                new_cases.append(
                    EvalCaseResult(
                        case_id=c.case_id,
                        group_id=c.group_id,
                        domain=c.domain,
                        passed=False,
                        score=0.0,
                        valid_stop=True,
                        output_tokens=c.output_tokens,
                        failure_reason=reason,
                        context_budget=c.context_budget,
                    )
                )
            else:
                new_cases.append(c)
        return _replace_cases(rep, tuple(new_cases))

    r_bad_chain = promotion_report(
        "sft",
        base_dev,
        _with_tool_failure(child_dev, "invalid_intermediate_tool_call", 1),
        n_resamples=200,
    )
    assert r_bad_chain.promote is False
    assert any("sft 'tools' chain_pass_rate" in r for r in r_bad_chain.reasons)

    r_bad_seq = promotion_report(
        "sft",
        base_dev,
        _with_tool_failure(child_dev, "transition_sequence_mismatch:[]", 1),
        n_resamples=200,
    )
    assert r_bad_seq.promote is False
    assert any("sft 'tools' chain_pass_rate" in r for r in r_bad_seq.reasons)

    # 20/32 final_json_mismatch -> tools pass_rate = 12/32 = 0.375 >= 0.15 AND chain_pass_rate = 1.0 >= 0.98 -> PASS!
    r_json_only = promotion_report(
        "sft",
        base_dev,
        _with_tool_failure(child_dev, "final_json_mismatch", 20),
        reference_report=base_dev,
        n_resamples=200,
    )
    assert r_json_only.promote is True

    # 5. Reference report comparison (e.g. frozen v4 baseline in addition to CD2 parent):
    #    Panel SHA mismatch raises ValueError; failure to beat reference rejects; locked requires positive CI vs reference!
    diff_ref = _make_report(
        "sft",
        _full_sft_scores(32, 0.5),
        panel_kind="dev",
        panel_sha="z" * 64,
        raw_scored_targets=1000,
        grounding_variants=g_vars,
    )
    with pytest.raises(ValueError, match="Reference and child reports must come from the exact same frozen panel"):
        _ = promotion_report("sft", base_dev, child_dev, reference_report=diff_ref, n_resamples=200)

    r_tie_ref = promotion_report("sft", base_dev, child_dev, reference_report=child_dev, n_resamples=200)
    assert r_tie_ref.promote is False
    assert r_tie_ref.reference_primary_delta is not None
    assert r_tie_ref.reference_primary_delta.delta == pytest.approx(0.0)
    assert any("did not improve vs reference" in r for r in r_tie_ref.reasons)

    # Locked comparison against both base parent (0.0) and v4 reference (0.25) promotes with confirmed_claim=True!
    locked_parent = _make_report("base", _full_sft_scores(256, 0.0), grounding_variants=g_vars)
    locked_v4_ref = _make_report(
        "sft",
        {
            **_full_sft_scores(256, 1.0),
            "math": [1.0] * 32 + [0.0] * 224,
            "grounding": [1.0 if g_vars[i % 4] == "missing" else 0.0 for i in range(256)],
            "tools": [1.0] * 32 + [0.0] * 224,
        },
        grounding_variants=g_vars,
    )
    locked_v5_child = _make_report("sft", _full_sft_scores(256, 1.0), grounding_variants=g_vars)
    r_locked_ref_ok = promotion_report(
        "sft",
        locked_parent,
        locked_v5_child,
        base=locked_parent,
        reference_report=locked_v4_ref,
        n_resamples=10_000,
        seed=7,
    )
    assert r_locked_ref_ok.promote is True
    assert r_locked_ref_ok.confirmed_claim is True
    assert r_locked_ref_ok.reference_primary_delta is not None
    assert r_locked_ref_ok.reference_primary_delta.ci95_low > 0.0

    # Locked child with tiny noisy edge over reference (non-positive 95% CI vs reference) MUST reject!
    locked_near_ref = _make_report(
        "sft",
        {
            **_full_sft_scores(256, 1.0),
            "math": [0.0, *([1.0] * 255)],
            "tools": [1.0, 0.0, *([1.0] * 254)],
        },
        grounding_variants=g_vars,
    )
    locked_noisy_child = _make_report(
        "sft",
        {
            **_full_sft_scores(256, 1.0),
            "math": [1.0, *([1.0] * 255)],
            "tools": [0.0, 1.0, *([1.0] * 254)],
        },
        grounding_variants=g_vars,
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
    assert any("CI lower bound vs reference" in r for r in r_locked_noisy_ref.reasons)

    # Contaminated or truncated reference report also rejects cleanly.
    bad_ref = _make_report(
        "sft",
        _full_sft_scores(32, 0.0),
        panel_kind="dev",
        raw_scored_targets=1000,
        contamination_hits=1,
        grounding_variants=g_vars,
    )
    r_contam_ref = promotion_report("sft", base_dev, child_dev, reference_report=bad_ref, n_resamples=200)
    assert r_contam_ref.promote is False
    assert any("contamination detected on reference" in r for r in r_contam_ref.reasons)
