"""Tests for paired whole-document bootstrap, log-time interpolation, and scaling statistics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from aro.train.eval_stats import (
    doc_ratio_bootstrap_summary,
    holm_bonferroni_adjust,
    independent_bootstrap_diff_ci,
    interp_log_time_doc_sums,
    nll_gain_per_token_doubling,
    paired_bootstrap_ci,
    paired_doc_bootstrap_indices,
)


def test_paired_bootstrap_ci_mean_difference() -> None:
    ci = paired_bootstrap_ci(
        (1.0, 1.0, 1.0, 0.5), (0.0, 0.5, 0.0, 0.0), num_resamples=200, seed=7
    )
    assert ci.mean_diff == pytest.approx(0.75)
    # Every per-unit difference is in [0.5, 1.0], so every resampled mean is too.
    assert 0.5 <= ci.ci_low_95 <= ci.mean_diff <= ci.ci_high_95 <= 1.0
    assert (ci.num_units, ci.num_resamples) == (4, 200)
    again = paired_bootstrap_ci(
        (1.0, 1.0, 1.0, 0.5), (0.0, 0.5, 0.0, 0.0), num_resamples=200, seed=7
    )
    assert again == ci
    for bad_a, bad_b in (((), ()), ((1.0,), (1.0, 0.0))):
        with pytest.raises(ValueError, match="values"):
            _ = paired_bootstrap_ci(bad_a, bad_b)


def test_paired_bootstrap_ci_is_weighted_ratio_of_sums() -> None:
    # Per-document NLL sums over 10 and 30 targets: (30 + 20 - 20 - 20) / 40.
    ci = paired_bootstrap_ci(
        (30.0, 20.0), (20.0, 20.0), weights=(10.0, 30.0), num_resamples=100
    )
    assert ci.mean_diff == pytest.approx(0.25)
    assert 0.0 <= ci.ci_low_95 <= ci.mean_diff <= ci.ci_high_95 <= 1.0
    same = paired_bootstrap_ci((3.0, 2.0), (3.0, 2.0), weights=(1.0, 2.0))
    assert (same.mean_diff, same.ci_low_95, same.ci_high_95) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="weights length"):
        _ = paired_bootstrap_ci((1.0, 2.0), (1.0, 2.0), weights=(1.0,))
    with pytest.raises(ValueError, match="positive sum"):
        _ = paired_bootstrap_ci((1.0,), (0.0,), weights=(0.0,))


def test_independent_bootstrap_diff_ci() -> None:
    ci = independent_bootstrap_diff_ci(
        (1.0, 1.0, 1.0), (0.25, 0.25), num_resamples=50, seed=3
    )
    # Constant samples: every resampled difference equals the point estimate.
    assert (ci.mean_diff, ci.ci_low_95, ci.ci_high_95) == (0.75, 0.75, 0.75)
    assert ci.num_units == 2
    spread = independent_bootstrap_diff_ci((1.0, 0.0, 1.0, 0.0), (0.0, 0.5), seed=1)
    assert spread.mean_diff == pytest.approx(0.25)
    assert -0.5 <= spread.ci_low_95 <= spread.mean_diff <= spread.ci_high_95 <= 1.0
    with pytest.raises(ValueError, match="values_lo"):
        _ = independent_bootstrap_diff_ci((1.0,), ())
    with pytest.raises(ValueError, match="num_resamples"):
        _ = independent_bootstrap_diff_ci((1.0,), (0.0,), num_resamples=0)


def test_paired_doc_bootstrap_and_ratio_summary() -> None:
    with pytest.raises(ValueError, match="positive"):
        _ = paired_doc_bootstrap_indices(0, num_resamples=10)

    idx = paired_doc_bootstrap_indices(8, num_resamples=200, seed=42)
    assert idx.shape == (200, 8)
    assert int(idx.min()) >= 0
    assert int(idx.max()) < 8
    assert np.array_equal(
        idx, paired_doc_bootstrap_indices(8, num_resamples=200, seed=42)
    )

    den = np.array([10.0, 20.0, 30.0, 40.0, 15.0, 25.0, 35.0, 45.0], dtype=np.float64)
    s1 = den * 2.0
    s2 = den * 3.0
    summ = doc_ratio_bootstrap_summary([s1, s2], den, idx)
    assert math.isclose(summ.mean, 2.5, abs_tol=1e-12)
    assert math.isclose(summ.seed_min, 2.0, abs_tol=1e-12)
    assert math.isclose(summ.seed_max, 3.0, abs_tol=1e-12)
    assert math.isclose(summ.ci95_lo, 2.5, abs_tol=1e-12)
    assert math.isclose(summ.ci95_hi, 2.5, abs_tol=1e-12)
    # Each seed's ratio is exactly constant across documents, so its CI collapses to a point.
    assert [tuple(ci) for ci in summ.per_seed_ci95] == [
        pytest.approx((2.0, 2.0)),
        pytest.approx((3.0, 3.0)),
    ]
    assert json.loads(json.dumps(summ.to_dict()))["mean"] == summ.mean

    with pytest.raises(ValueError, match="non-empty"):
        _ = doc_ratio_bootstrap_summary([], den, idx)
    with pytest.raises(ValueError, match="positive sum"):
        _ = doc_ratio_bootstrap_summary([s1], np.zeros(8, dtype=np.float64), idx)
    with pytest.raises(ValueError, match="Numerator length"):
        _ = doc_ratio_bootstrap_summary([np.ones(4, dtype=np.float64)], den, idx)
    zero_den = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="non-positive denominator"):
        _ = doc_ratio_bootstrap_summary([s1], zero_den, idx)


def test_interp_log_time_doubling_and_holm() -> None:
    lo = np.array([4.0, 8.0], dtype=np.float64)
    hi = np.array([2.0, 4.0], dtype=np.float64)
    mid_t = math.sqrt(10.0 * 40.0)
    vals, w = interp_log_time_doc_sums(lo, hi, 10.0, 40.0, mid_t)
    assert math.isclose(w, 0.5, abs_tol=1e-12)
    assert np.allclose(vals, np.array([3.0, 6.0]))

    with pytest.raises(ValueError, match="t_lo < t_hi"):
        _ = interp_log_time_doc_sums(lo, hi, 40.0, 10.0, 20.0)
    with pytest.raises(ValueError, match="outside interpolation range"):
        _ = interp_log_time_doc_sums(lo, hi, 10.0, 40.0, 50.0)

    gain = nll_gain_per_token_doubling(4.0, 3.8, 30.0, 60.0)
    assert math.isclose(gain, 0.2, abs_tol=1e-12)
    with pytest.raises(ValueError, match="tokens_start < tokens_end"):
        _ = nll_gain_per_token_doubling(4.0, 3.8, 60.0, 30.0)

    assert holm_bonferroni_adjust([]) == ()
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.5])
    assert all(
        math.isclose(a, b, abs_tol=1e-12)
        for a, b in zip(adj, (0.04, 0.09, 0.09, 0.5), strict=True)
    )
    with pytest.raises(ValueError, match="Invalid p-value"):
        _ = holm_bonferroni_adjust([0.1, 1.5])
