"""Tests for paired whole-document bootstrap statistics."""

from __future__ import annotations

import numpy as np
import pytest

from aro.train.eval_stats import (
    independent_bootstrap_diff_ci,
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
    # A resample of only zero-weight units has no ratio to report.
    with pytest.raises(ValueError, match="non-positive denominator"):
        _ = paired_bootstrap_ci((1.0, 2.0), (0.0, 0.0), weights=(0.0, 1.0), num_resamples=200)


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


def test_paired_doc_bootstrap_indices() -> None:
    with pytest.raises(ValueError, match="positive"):
        _ = paired_doc_bootstrap_indices(0, num_resamples=10)

    idx = paired_doc_bootstrap_indices(8, num_resamples=200, seed=42)
    assert idx.shape == (200, 8)
    assert int(idx.min()) >= 0
    assert int(idx.max()) < 8
    assert np.array_equal(
        idx, paired_doc_bootstrap_indices(8, num_resamples=200, seed=42)
    )
