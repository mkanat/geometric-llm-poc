"""Reusable paired whole-document bootstrap statistics.

Centralizes the exact statistical contract used across ARO scaling campaigns and locked
verifications (`SCALING.md` §4 & §6), and is the only bootstrap implementation in `aro`:
  - Deterministic paired whole-document resampling (`seed=42`, `10,000` draws) shared across
    checkpoints, interventions, and contrasts.
  - Paired (`paired_bootstrap_ci`) and independent-sample (`independent_bootstrap_diff_ci`)
    percentile CIs for weighted mean differences (ratio of sums) over documents or world groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 42
_CI_LO_PCT = 2.5
_CI_HI_PCT = 97.5
_TIME_TOL_EPS = 1e-9


def bootstrap_ratio_samples(
    num: NDArray[np.float64],
    den: NDArray[np.float64],
    boot_idx: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Return the ratio of sums `sum(num[idx]) / sum(den[idx])` for every resample row."""
    boot_dens: NDArray[np.float64] = den[boot_idx].sum(axis=1)
    if bool((boot_dens <= 0.0).any()):
        raise ValueError("Bootstrap resample produced non-positive denominator")
    return num[boot_idx].sum(axis=1) / boot_dens


def _ci95(samples: NDArray[np.float64]) -> tuple[float, float]:
    return float(np.percentile(samples, _CI_LO_PCT)), float(np.percentile(samples, _CI_HI_PCT))


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Bootstrap point estimate of a difference and its 95% percentile interval."""

    mean_diff: float
    ci_low_95: float
    ci_high_95: float
    num_units: int
    num_resamples: int


def _as_float_array(values: Sequence[float], name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    return arr


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    num_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapCI:
    """Estimate `sum(A - B) / sum(weights)` with a paired 95% bootstrap CI over units.

    Each unit (a document or world group) keeps its A and B values together under resampling.
    Without `weights` the estimate is the plain mean difference; with per-unit target counts
    as weights and per-unit NLL sums as values it is the token-weighted mean difference.
    """
    a = _as_float_array(values_a, "values_a")
    b = _as_float_array(values_b, "values_b")
    if a.shape != b.shape:
        raise ValueError(f"Expected equal-length paired values; got {a.size} vs {b.size}")
    w = np.ones_like(a) if weights is None else _as_float_array(weights, "weights")
    if w.shape != a.shape:
        raise ValueError(f"weights length {w.size} != values length {a.size}")
    if np.sum(w).item() <= 0.0:
        raise ValueError("weights must have positive sum")
    diffs = a - b
    idx = paired_doc_bootstrap_indices(a.size, num_resamples=num_resamples, seed=seed)
    lo, hi = _ci95(bootstrap_ratio_samples(diffs, w, idx))
    return BootstrapCI(
        mean_diff=np.sum(diffs).item() / np.sum(w).item(),
        ci_low_95=lo,
        ci_high_95=hi,
        num_units=a.size,
        num_resamples=num_resamples,
    )


def independent_bootstrap_diff_ci(
    values_hi: Sequence[float],
    values_lo: Sequence[float],
    *,
    num_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapCI:
    """Estimate `mean(hi) - mean(lo)` for two independent samples with a 95% bootstrap CI.

    Each sample is resampled on its own, so the samples may differ in size.
    """
    hi_arr = _as_float_array(values_hi, "values_hi")
    lo_arr = _as_float_array(values_lo, "values_lo")
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive")
    rng = np.random.default_rng(seed)
    idx_lo = rng.integers(0, lo_arr.size, size=(num_resamples, lo_arr.size), dtype=np.int32)
    idx_hi = rng.integers(0, hi_arr.size, size=(num_resamples, hi_arr.size), dtype=np.int32)
    ci_lo, ci_hi = _ci95(hi_arr[idx_hi].mean(axis=1) - lo_arr[idx_lo].mean(axis=1))
    return BootstrapCI(
        mean_diff=float(hi_arr.mean() - lo_arr.mean()),
        ci_low_95=ci_lo,
        ci_high_95=ci_hi,
        num_units=min(hi_arr.size, lo_arr.size),
        num_resamples=num_resamples,
    )


def paired_doc_bootstrap_indices(
    num_docs: int,
    *,
    num_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> NDArray[np.int32]:
    """Generate deterministic `(num_resamples, num_docs)` whole-document bootstrap indices."""
    if num_docs <= 0 or num_resamples <= 0:
        raise ValueError("num_docs and num_resamples must be positive")
    rng = np.random.default_rng(seed)
    return rng.integers(0, num_docs, size=(num_resamples, num_docs), dtype=np.int32)
