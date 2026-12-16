"""Reusable paired whole-document bootstrap, equal-compute interpolation, and scaling statistics.

Centralizes the exact statistical contract used across ARO scaling campaigns and locked
verifications (`SCALING.md` §4 & §6):
  - Deterministic paired whole-document resampling (`seed=42`, `10,000` draws) shared across
    checkpoints, seeds, interventions, and contrasts.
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
    boot_dens: NDArray[np.float64] = doc_den[boot_idx].sum(axis=1)
    if bool((boot_dens <= 0.0).any()):
        raise ValueError("Bootstrap resample produced non-positive denominator")
    seed_rows: list[NDArray[np.float64]] = [num[boot_idx].sum(axis=1) / boot_dens for num in doc_num_per_seed]
    mean_boot: NDArray[np.float64] = np.stack(seed_rows, axis=0).mean(axis=0)
    per_seed_ci = tuple(
        (float(np.percentile(row, _CI_LO_PCT)), float(np.percentile(row, _CI_HI_PCT)))
        for row in seed_rows
    )
    return SeedWeightedRatioSummary(
        mean=float(sum(per_seed_vals) / float(len(per_seed_vals))),
        per_seed=per_seed_vals,
        seed_min=min(per_seed_vals),
        seed_max=max(per_seed_vals),
        ci95_lo=float(np.percentile(mean_boot, _CI_LO_PCT)),
        ci95_hi=float(np.percentile(mean_boot, _CI_HI_PCT)),
        per_seed_ci95=per_seed_ci,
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
