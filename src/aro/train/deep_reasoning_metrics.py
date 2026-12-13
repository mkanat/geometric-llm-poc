"""Statistical metrics, paired world-group bootstrap CIs, and depth-interaction rules.

Implements Codex Section 6 evaluation metrics for ARO Deep Reasoning Evaluation v1:
  - Question accuracy, counterfactual pair accuracy, all-four consistency, whole-world consistency
    (with explicit random-choice baseline `0.5 ** group_size`), mean/median log-prob margins,
    candidate-set accuracy, unrestricted vocabulary rank, constituent-edge accuracy, composed
    accuracy given all constituents correct, and unblended endpoint vs. final LM accuracy.
  - 10,000-resample paired bootstrap over world groups (keeping all variations together).
  - Primary recursion statistics `R_d`, `Delta_depth = R_deep - R_shallow`, `C_d`, and
    predeclared engineering interpretation gates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

import torch


@dataclass(frozen=True, slots=True)
class ExampleScore:
    """Read-only scoring record for one rendered prompt."""

    example_id: str
    group_id: str
    binary_correct: bool
    candidate_correct: bool
    margin: float
    vocab_rank: int
    endpoint_binary_correct: bool | None = None
    endpoint_margin: float | None = None


@dataclass(frozen=True, slots=True)
class GroupScore:
    """Aggregated scoring record keeping all counterfactual variations of one world together."""

    group_id: str
    num_variations: int
    question_acc: float
    pair_acc: float
    all_four_correct: bool
    whole_world_correct: bool
    mean_margin: float
    candidate_set_acc: float
    mean_vocab_rank: float
    endpoint_acc: float | None
    constituent_acc: float | None
    all_constituents_correct: bool | None


@dataclass(frozen=True, slots=True)
class SuiteMetrics:
    """Aggregate suite metrics reported per model, task, seed, and difficulty cell."""

    num_groups: int
    num_examples: int
    question_acc: float
    counterfactual_pair_acc: float
    all_four_acc: float | None
    whole_world_acc: float
    random_whole_world_baseline: float
    mean_margin: float
    median_margin: float
    candidate_set_acc: float
    mean_vocab_rank: float
    constituent_acc: float | None
    composed_given_constituents_acc: float | None
    endpoint_acc: float | None
    endpoint_vs_final_gap: float | None
    group_scores: tuple[GroupScore, ...]


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Paired bootstrap estimate and 95% percentile interval over world groups."""

    mean_diff: float
    ci_low_95: float
    ci_high_95: float
    num_groups: int
    num_resamples: int


@dataclass(frozen=True, slots=True)
class RecursionDepthReport:
    """Primary recursion diagnostics `R_d`, `Delta_depth`, `C_d`, and preregistered gate flags."""

    shallow_label: str
    deep_label: str
    r_shallow: BootstrapCI
    r_deep: BootstrapCI
    delta_depth: BootstrapCI
    c_deep: BootstrapCI
    atomic_acc: float | None
    gate_atomic_competent: bool | None
    gate_construction_dependent: bool
    gate_positive_depth_interaction: bool


def _pair_accuracy_for_group(scores: list[ExampleScore]) -> float:
    n = len(scores)
    if n == 4:
        p0 = 1.0 if (scores[0].binary_correct and scores[2].binary_correct) else 0.0
        p1 = 1.0 if (scores[1].binary_correct and scores[3].binary_correct) else 0.0
        return 0.5 * (p0 + p1)
    if n == 2:
        return 1.0 if (scores[0].binary_correct and scores[1].binary_correct) else 0.0
    return float(all(s.binary_correct for s in scores))


def _aggregate_one_group(
    gid: str,
    scores: list[ExampleScore],
    const_scores: list[ExampleScore],
) -> GroupScore:
    n = float(len(scores))
    whole = all(s.binary_correct for s in scores)
    ep_vals = [s.endpoint_binary_correct for s in scores if s.endpoint_binary_correct is not None]
    ep_acc = (sum(1.0 for v in ep_vals if v) / float(len(ep_vals))) if ep_vals else None
    const_acc = (sum(1.0 for s in const_scores if s.binary_correct) / float(len(const_scores))) if const_scores else None
    all_const = all(s.binary_correct for s in const_scores) if const_scores else None
    return GroupScore(
        group_id=gid,
        num_variations=len(scores),
        question_acc=sum(1.0 for s in scores if s.binary_correct) / n,
        pair_acc=_pair_accuracy_for_group(scores),
        all_four_correct=whole and len(scores) == 4,
        whole_world_correct=whole,
        mean_margin=sum(s.margin for s in scores) / n,
        candidate_set_acc=sum(1.0 for s in scores if s.candidate_correct) / n,
        mean_vocab_rank=sum(float(s.vocab_rank) for s in scores) / n,
        endpoint_acc=ep_acc,
        constituent_acc=const_acc,
        all_constituents_correct=all_const,
    )


def _constituent_summary(groups: tuple[GroupScore, ...]) -> tuple[float | None, float | None]:
    const_groups = [g for g in groups if g.constituent_acc is not None]
    if not const_groups:
        return None, None
    c_acc = sum(float(g.constituent_acc or 0.0) for g in const_groups) / float(len(const_groups))
    ok_const = [g for g in const_groups if g.all_constituents_correct]
    comp = (sum(g.question_acc for g in ok_const) / float(len(ok_const))) if ok_const else None
    return c_acc, comp


def _endpoint_summary(groups: tuple[GroupScore, ...], q_acc: float) -> tuple[float | None, float | None]:
    ep_groups = [g for g in groups if g.endpoint_acc is not None]
    if not ep_groups:
        return None, None
    ep_acc = sum(float(g.endpoint_acc or 0.0) for g in ep_groups) / float(len(ep_groups))
    return ep_acc, ep_acc - q_acc


def aggregate_suite_metrics(
    example_scores: tuple[ExampleScore, ...],
    constituent_scores: tuple[ExampleScore, ...] = (),
) -> SuiteMetrics:
    """Aggregate per-example scores into full Codex Section 6 `SuiteMetrics`."""
    if not example_scores:
        raise ValueError("example_scores must be non-empty")
    by_group: dict[str, list[ExampleScore]] = {}
    for sc in example_scores:
        by_group.setdefault(sc.group_id, []).append(sc)
    const_by_group: dict[str, list[ExampleScore]] = {}
    for sc in constituent_scores:
        const_by_group.setdefault(sc.group_id, []).append(sc)

    groups = tuple(_aggregate_one_group(gid, scs, const_by_group.get(gid, [])) for gid, scs in by_group.items())
    ng = float(len(groups))
    margins = [s.margin for s in example_scores]
    q_acc = sum(g.question_acc for g in groups) / ng
    four_groups = [g for g in groups if g.num_variations == 4]
    all4_acc = (sum(1.0 for g in four_groups if g.all_four_correct) / float(len(four_groups))) if four_groups else None
    const_acc, comp_given = _constituent_summary(groups)
    ep_acc, ep_gap = _endpoint_summary(groups, q_acc)

    return SuiteMetrics(
        num_groups=len(groups),
        num_examples=len(example_scores),
        question_acc=q_acc,
        counterfactual_pair_acc=sum(g.pair_acc for g in groups) / ng,
        all_four_acc=all4_acc,
        whole_world_acc=sum(1.0 for g in groups if g.whole_world_correct) / ng,
        random_whole_world_baseline=math.pow(0.5, sum(g.num_variations for g in groups) / ng),
        mean_margin=sum(margins) / float(len(margins)),
        median_margin=float(median(margins)),
        candidate_set_acc=sum(g.candidate_set_acc for g in groups) / ng,
        mean_vocab_rank=sum(g.mean_vocab_rank for g in groups) / ng,
        constituent_acc=const_acc,
        composed_given_constituents_acc=comp_given,
        endpoint_acc=ep_acc,
        endpoint_vs_final_gap=ep_gap,
        group_scores=groups,
    )


def paired_bootstrap_diff(
    values_a: tuple[float, ...],
    values_b: tuple[float, ...],
    *,
    num_resamples: int = 10_000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute paired world-group bootstrap difference `mean(A - B)` and 95% CI."""
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError(f"Expected equal non-empty paired arrays; got {len(values_a)} vs {len(values_b)}")
    diffs = torch.tensor([a - b for a, b in zip(values_a, values_b, strict=True)], dtype=torch.float64)
    n = int(diffs.numel())
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (num_resamples, n), generator=gen)
    q = torch.quantile(diffs[idx].mean(dim=1), torch.tensor([0.025, 0.975], dtype=torch.float64))
    return BootstrapCI(
        mean_diff=float(diffs.mean().item()),
        ci_low_95=float(q[0].item()),
        ci_high_95=float(q[1].item()),
        num_groups=n,
        num_resamples=num_resamples,
    )


def _group_metric_vec(metrics: SuiteMetrics) -> tuple[float, ...]:
    return tuple(g.question_acc for g in metrics.group_scores)


def _bootstrap_delta_depth(
    diff_sh: torch.Tensor,
    diff_dp: torch.Tensor,
    num_resamples: int,
    seed: int,
) -> BootstrapCI:
    gen = torch.Generator().manual_seed(seed)
    n_sh, n_dp = int(diff_sh.numel()), int(diff_dp.numel())
    b_sh = diff_sh[torch.randint(0, n_sh, (num_resamples, n_sh), generator=gen)].mean(dim=1)
    b_dp = diff_dp[torch.randint(0, n_dp, (num_resamples, n_dp), generator=gen)].mean(dim=1)
    qd = torch.quantile(b_dp - b_sh, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return BootstrapCI(
        mean_diff=float((diff_dp.mean() - diff_sh.mean()).item()),
        ci_low_95=float(qd[0].item()),
        ci_high_95=float(qd[1].item()),
        num_groups=min(n_sh, n_dp),
        num_resamples=num_resamples,
    )


def compute_depth_interaction(
    shallow: tuple[str, SuiteMetrics, SuiteMetrics],
    deep: tuple[str, SuiteMetrics, SuiteMetrics, SuiteMetrics],
    *,
    atomic_acc: float | None = None,
    num_resamples: int = 10_000,
    seed: int = 42,
) -> RecursionDepthReport:
    """Compute `R_shallow`, `R_deep`, `Delta_depth = R_deep - R_shallow`, `C_deep`, and gate flags.

    Args:
        shallow: `(label, metrics_T3_access_true, metrics_T3_access_false)` for the shallow condition.
        deep: `(label, metrics_T3_access_true, metrics_T3_access_false, metrics_T1_access_true)` for the deep condition.
        atomic_acc: Optional constituent atomic binary accuracy for checking the 80% competence gate.
        num_resamples: Number of world-group bootstrap resamples.
        seed: Deterministic RNG seed for bootstrap resampling.
    """
    r_sh = paired_bootstrap_diff(_group_metric_vec(shallow[1]), _group_metric_vec(shallow[2]), num_resamples=num_resamples, seed=seed)
    r_dp = paired_bootstrap_diff(_group_metric_vec(deep[1]), _group_metric_vec(deep[2]), num_resamples=num_resamples, seed=seed + 1)
    c_dp = paired_bootstrap_diff(_group_metric_vec(deep[1]), _group_metric_vec(deep[3]), num_resamples=num_resamples, seed=seed + 2)
    diff_sh = torch.tensor(
        [a - b for a, b in zip(_group_metric_vec(shallow[1]), _group_metric_vec(shallow[2]), strict=True)],
        dtype=torch.float64,
    )
    diff_dp = torch.tensor(
        [a - b for a, b in zip(_group_metric_vec(deep[1]), _group_metric_vec(deep[2]), strict=True)],
        dtype=torch.float64,
    )
    delta_ci = _bootstrap_delta_depth(diff_sh, diff_dp, num_resamples, seed + 3)
    return RecursionDepthReport(
        shallow_label=shallow[0],
        deep_label=deep[0],
        r_shallow=r_sh,
        r_deep=r_dp,
        delta_depth=delta_ci,
        c_deep=c_dp,
        atomic_acc=atomic_acc,
        gate_atomic_competent=(atomic_acc >= 0.80) if atomic_acc is not None else None,
        gate_construction_dependent=(
            r_dp.mean_diff >= 0.10
            and c_dp.mean_diff >= 0.10
            and r_dp.ci_low_95 > 0.0
            and c_dp.ci_low_95 > 0.0
        ),
        gate_positive_depth_interaction=delta_ci.ci_low_95 > 0.0,
    )
