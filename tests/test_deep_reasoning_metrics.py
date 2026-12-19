"""Tests for Codex Section 6 Deep Reasoning metrics, bootstrap CIs, and depth gates."""

from __future__ import annotations

import pytest

from aro.train.deep_reasoning_metrics import (
    ExampleScore,
    aggregate_suite_metrics,
    compute_depth_interaction,
    paired_bootstrap_diff,
)


def _sc(
    eid: str,
    gid: str,
    *,
    ok: bool,
    margin: float = 1.0,
    ep_ok: bool | None = None,
) -> ExampleScore:
    return ExampleScore(
        example_id=eid,
        group_id=gid,
        binary_correct=ok,
        candidate_correct=ok,
        margin=margin if ok else -abs(margin),
        vocab_rank=1 if ok else 3,
        endpoint_binary_correct=ep_ok,
        endpoint_margin=(margin if ep_ok else -abs(margin))
        if ep_ok is not None
        else None,
    )


def test_aggregate_suite_metrics_four_two_and_three_variations() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _ = aggregate_suite_metrics(())

    # 4-variation groups with constituents and endpoints
    four_scores = (
        _sc("g0_0", "g0", ok=True, margin=2.0, ep_ok=True),
        _sc("g0_1", "g0", ok=True, margin=2.0, ep_ok=True),
        _sc("g0_2", "g0", ok=True, margin=2.0, ep_ok=True),
        _sc("g0_3", "g0", ok=True, margin=2.0, ep_ok=False),
        _sc("g1_0", "g1", ok=True, margin=1.0, ep_ok=True),
        _sc("g1_1", "g1", ok=False, margin=1.0, ep_ok=False),
        _sc("g1_2", "g1", ok=True, margin=1.0, ep_ok=True),
        _sc("g1_3", "g1", ok=False, margin=1.0, ep_ok=False),
    )
    const_scores = (
        _sc("c0_0", "g0", ok=True),
        _sc("c0_1", "g0", ok=True),
        _sc("c1_0", "g1", ok=True),
        _sc("c1_1", "g1", ok=False),
    )
    m4 = aggregate_suite_metrics(four_scores, const_scores)
    assert m4.num_groups == 2
    assert m4.num_examples == 8
    assert m4.question_acc == pytest.approx(0.75)
    assert m4.counterfactual_pair_acc == pytest.approx(0.75)
    assert m4.all_four_acc == pytest.approx(0.5)
    assert m4.whole_world_acc == pytest.approx(0.5)
    assert m4.random_whole_world_baseline == pytest.approx(0.5**4)
    assert m4.constituent_acc == pytest.approx(0.75)
    assert m4.composed_given_constituents_acc == pytest.approx(1.0)
    assert m4.endpoint_acc == pytest.approx(0.625)
    assert m4.endpoint_vs_final_gap == pytest.approx(-0.125)

    # All constituents wrong -> composed_given_constituents_acc is None
    bad_const = (_sc("c0_0", "g0", ok=False), _sc("c1_0", "g1", ok=False))
    m_bad_c = aggregate_suite_metrics(four_scores, bad_const)
    assert m_bad_c.constituent_acc == pytest.approx(0.0)
    assert m_bad_c.composed_given_constituents_acc is None

    # 2-variation groups (no endpoints, no constituents)
    two_scores = (
        _sc("a0", "a", ok=True),
        _sc("a1", "a", ok=True),
        _sc("b0", "b", ok=True),
        _sc("b1", "b", ok=False),
    )
    m2 = aggregate_suite_metrics(two_scores)
    assert m2.all_four_acc is None
    assert m2.counterfactual_pair_acc == pytest.approx(0.5)
    assert m2.endpoint_acc is None
    assert m2.endpoint_vs_final_gap is None
    assert m2.constituent_acc is None

    # 3-variation group hits fallback branch in _pair_accuracy_for_group
    three_scores = (
        _sc("t0", "t", ok=True),
        _sc("t1", "t", ok=True),
        _sc("t2", "t", ok=False),
    )
    m3 = aggregate_suite_metrics(three_scores)
    assert m3.counterfactual_pair_acc == pytest.approx(0.0)
    assert m3.whole_world_acc == pytest.approx(0.0)


def test_paired_bootstrap_and_depth_interaction() -> None:
    with pytest.raises(ValueError, match="equal non-empty"):
        _ = paired_bootstrap_diff((), ())
    with pytest.raises(ValueError, match="equal non-empty"):
        _ = paired_bootstrap_diff((1.0,), (1.0, 0.0))

    ci = paired_bootstrap_diff(
        (1.0, 1.0, 1.0, 0.5), (0.0, 0.5, 0.0, 0.0), num_resamples=200, seed=7
    )
    assert ci.mean_diff == pytest.approx(0.75)
    # Every per-group difference is in [0.5, 1.0], so every resampled mean is too.
    assert 0.5 <= ci.ci_low_95 <= ci.mean_diff <= ci.ci_high_95 <= 1.0
    assert (
        paired_bootstrap_diff(
            (1.0, 1.0, 1.0, 0.5), (0.0, 0.5, 0.0, 0.0), num_resamples=200, seed=7
        )
        == ci
    )

    # Construct shallow vs deep SuiteMetrics with clear positive Delta_depth
    def _suite_from_accs(accs: tuple[float, ...]) -> tuple[ExampleScore, ...]:
        out: list[ExampleScore] = []
        for idx, a in enumerate(accs):
            out.extend(
                (
                    _sc(f"e{idx}_0", f"g{idx}", ok=a >= 0.5),
                    _sc(f"e{idx}_1", f"g{idx}", ok=a >= 1.0),
                )
            )
        return tuple(out)

    sh_t3_on = aggregate_suite_metrics(_suite_from_accs((1.0, 1.0, 1.0, 1.0, 1.0, 1.0)))
    sh_t3_off = aggregate_suite_metrics(
        _suite_from_accs((1.0, 1.0, 1.0, 1.0, 0.5, 1.0))
    )
    dp_t3_on = aggregate_suite_metrics(_suite_from_accs((1.0, 1.0, 1.0, 1.0, 1.0, 1.0)))
    dp_t3_off = aggregate_suite_metrics(
        _suite_from_accs((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    )
    dp_t1_on = aggregate_suite_metrics(_suite_from_accs((0.0, 0.5, 0.0, 0.0, 0.5, 0.0)))

    rep = compute_depth_interaction(
        ("shallow", sh_t3_on, sh_t3_off),
        ("deep", dp_t3_on, dp_t3_off, dp_t1_on),
        atomic_acc=0.92,
        num_resamples=200,
        seed=11,
    )
    assert rep.gate_atomic_competent is True
    assert rep.gate_construction_dependent is True
    assert rep.gate_positive_depth_interaction is True
    assert rep.delta_depth.mean_diff > 0.5

    rep_none = compute_depth_interaction(
        ("shallow", sh_t3_on, sh_t3_on),
        ("deep", dp_t3_on, dp_t3_on, dp_t3_on),
        atomic_acc=None,
        num_resamples=100,
        seed=12,
    )
    assert rep_none.gate_atomic_competent is None
    assert rep_none.gate_construction_dependent is False
    assert rep_none.gate_positive_depth_interaction is False
