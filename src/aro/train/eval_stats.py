"""Reusable paired whole-document bootstrap, equal-compute interpolation, and scaling statistics.

Centralizes the exact statistical contract used across ARO scaling campaigns and locked
verifications (`SCALING.md` §4 & §6), and is the only bootstrap implementation in `aro`:
  - Deterministic paired whole-document resampling (`seed=42`, `10,000` draws) shared across
    checkpoints, seeds, interventions, and contrasts.
  - Paired (`paired_bootstrap_ci`) and independent-sample (`independent_bootstrap_diff_ci`)
    percentile CIs for weighted mean differences over documents or world groups.
  - Ratio-of-sums per resample with equal weighting across trained seeds.
  - Log-time equal-compute interpolation between cooled checkpoints plus direct-fork substitution.
  - Floor-independent NLL gain per token doubling and Holm-Bonferroni multiplicity adjustment.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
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


@dataclass(frozen=True, slots=True)
class SeedWeightedRatioSummary:
    """Equal-seed-weighted ratio-of-sums estimate, seed range, and paired 95% percentile CIs."""

    mean: float
    per_seed: tuple[float, ...]
    seed_min: float
    seed_max: float
    ci95_lo: float
    ci95_hi: float
    per_seed_ci95: tuple[tuple[float, float], ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize summary to a JSON-compatible dictionary."""
        return asdict(self)


def doc_ratio_bootstrap_summary(
    doc_num_per_seed: Sequence[NDArray[np.float64]],
    doc_den: NDArray[np.float64],
    boot_idx: NDArray[np.int32],
) -> SeedWeightedRatioSummary:
    """Compute equal-seed-weighted ratio-of-sums point estimate and 95% CIs on shared `boot_idx`."""
    if not doc_num_per_seed:
        raise ValueError("doc_num_per_seed must be non-empty")
    full_den = np.sum(doc_den).item()
    if full_den <= 0.0:
        raise ValueError("doc_den must have positive sum")
    n_docs = len(doc_den)
    for arr in doc_num_per_seed:
        if len(arr) != n_docs:
            raise ValueError(f"Numerator length {len(arr)} != denominator length {n_docs}")

    per_seed_vals = tuple(np.sum(num).item() / full_den for num in doc_num_per_seed)
    seed_rows = [bootstrap_ratio_samples(num, doc_den, boot_idx) for num in doc_num_per_seed]
    mean_boot: NDArray[np.float64] = np.stack(seed_rows, axis=0).mean(axis=0)
    ci_lo, ci_hi = _ci95(mean_boot)
    return SeedWeightedRatioSummary(
        mean=float(sum(per_seed_vals) / float(len(per_seed_vals))),
        per_seed=per_seed_vals,
        seed_min=min(per_seed_vals),
        seed_max=max(per_seed_vals),
        ci95_lo=ci_lo,
        ci95_hi=ci_hi,
        per_seed_ci95=tuple(_ci95(row) for row in seed_rows),
    )


def interp_log_time_doc_sums(
    sums_lo: NDArray[np.float64],
    sums_hi: NDArray[np.float64],
    t_lo: float,
    t_hi: float,
    shared_t: float,
) -> tuple[NDArray[np.float64], float]:
    """Interpolate per-document NLL sums linearly in `log(train_seconds)` between two endpoints."""
    if t_lo <= 0.0 or t_hi <= t_lo:
        raise ValueError(f"Require 0 < t_lo < t_hi, got t_lo={t_lo}, t_hi={t_hi}")
    if shared_t < t_lo - _TIME_TOL_EPS or shared_t > t_hi + _TIME_TOL_EPS:
        raise ValueError(f"shared_t={shared_t} outside interpolation range [{t_lo}, {t_hi}]")
    clamped = min(max(shared_t, t_lo), t_hi)
    weight = (math.log(clamped) - math.log(t_lo)) / (math.log(t_hi) - math.log(t_lo))
    return ((1.0 - weight) * sums_lo + weight * sums_hi).astype(np.float64), float(weight)


def nll_gain_per_token_doubling(
    nll_start: float,
    nll_end: float,
    tokens_start: float,
    tokens_end: float,
) -> float:
    """Compute floor-independent NLL improvement per token doubling between two milestones."""
    if tokens_start <= 0.0 or tokens_end <= tokens_start:
        raise ValueError("Require 0 < tokens_start < tokens_end")
    return float((nll_start - nll_end) / math.log2(tokens_end / tokens_start))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    """Apply Holm-Bonferroni step-down familywise error adjustment to `p_values`."""
    m = len(p_values)
    if m == 0:
        return ()
    for p in p_values:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value: {p}")
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        cand = min(1.0, p_values[orig_idx] * float(m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return tuple(adjusted)
