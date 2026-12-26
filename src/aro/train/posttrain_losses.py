"""Differentiable post-training losses for masked SFT, SimPO/DPO preferences, and Dr. GRPO/GRPO RL.

Every loss returns `(numerator, count, metrics)` so distributed ranks and gradient-accumulation
microbatches divide by the exact global denominator instead of averaging local masked means
(`POST_TRAINING.md` §2.6, §3, §4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch.nn import functional as fn

type PrefLossMode = Literal["simpo", "dpo", "dpo-mean"]
type RlLossMode = Literal["dr_grpo", "grpo"]


@dataclass(frozen=True, slots=True)
class LossTerms:
    """Global-normalization-safe loss components returned by every post-training objective."""

    numerator: torch.Tensor
    count: torch.Tensor
    has_signal: bool
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class PairLossConfig:
    """Configuration for SimPO / DPO / length-normalized DPO preference updates."""

    mode: PrefLossMode = "simpo"
    beta: float | None = None
    simpo_gamma: float = 0.5
    anchor_lambda: float = 0.1

    @property
    def resolved_beta(self) -> float:
        """Default beta per mode (`2.0` SimPO/dpo-mean, `0.1` standard DPO)."""
        if self.beta is not None:
            return self.beta
        return 0.1 if self.mode == "dpo" else 2.0


@dataclass(frozen=True, slots=True)
class PairScores:
    """Per-pair summed log-probs and action token counts, either live or from the frozen reference."""

    chosen_sum: torch.Tensor
    chosen_count: torch.Tensor
    rejected_sum: torch.Tensor
    rejected_count: torch.Tensor


@dataclass(frozen=True, slots=True)
class PolicyLossConfig:
    """Configuration for Dr. GRPO (default) or GRPO policy updates."""

    mode: RlLossMode = "dr_grpo"
    action_budget_h: int = 1_024
    clip_low: float = 0.8
    clip_high: float = 1.2
    kl_coeff: float = 0.0

    def __post_init__(self) -> None:
        """Validate positive action budget and valid clipping interval."""
        if self.action_budget_h <= 0:
            raise ValueError(f"action_budget_h must be positive, got {self.action_budget_h}")
        if not 0.0 < self.clip_low <= 1.0 <= self.clip_high:
            raise ValueError(
                f"Clipping range must satisfy 0 < clip_low <= 1 <= clip_high, got [{self.clip_low}, {self.clip_high}]"
            )
        if self.kl_coeff < 0.0:
            raise ValueError(f"kl_coeff must be non-negative, got {self.kl_coeff}")


def masked_nll(lp: torch.Tensor) -> LossTerms:
    """Return `(-sum(lp), len(lp))` for exact global masked SFT normalization over selected tokens."""
    n_val = float(lp.numel())
    count = torch.tensor(n_val, device=lp.device, dtype=lp.dtype)
    numerator = -lp.sum()
    num_val = float(numerator.detach().item())
    return LossTerms(
        numerator=numerator,
        count=count,
        has_signal=n_val > 0.0,
        metrics={"nll_sum": num_val, "scored_tokens": n_val},
    )


def pair_loss(  # noqa: PLR0914
    scores: PairScores,
    ref: PairScores | None,
    cfg: PairLossConfig,
) -> LossTerms:
    """Compute SimPO, standard DPO, or length-normalized DPO pair loss with optional chosen anchor."""
    n_pairs = int(scores.chosen_sum.shape[0])
    if n_pairs == 0:
        z = scores.chosen_sum.sum() * 0.0
        return LossTerms(numerator=z, count=z.detach(), has_signal=False, metrics={})
    if torch.any(scores.chosen_count <= 0) or torch.any(scores.rejected_count <= 0):
        raise ValueError("Preference responses must have strictly positive action token counts")

    dtype = scores.chosen_sum.dtype
    c_cnt = scores.chosen_count.to(dtype)
    r_cnt = scores.rejected_count.to(dtype)
    u_c = scores.chosen_sum / c_cnt
    u_r = scores.rejected_sum / r_cnt
    beta = cfg.resolved_beta

    if cfg.mode == "simpo":
        margin = beta * (u_c - u_r) - cfg.simpo_gamma
    else:
        if ref is None:
            raise ValueError(f"Preference mode {cfg.mode!r} requires cached reference scores")
        if cfg.mode == "dpo":
            margin = beta * (
                (scores.chosen_sum - scores.rejected_sum)
                - (ref.chosen_sum.to(dtype) - ref.rejected_sum.to(dtype))
            )
        else:
            ref_u_c = ref.chosen_sum.to(dtype) / ref.chosen_count.to(dtype)
            ref_u_r = ref.rejected_sum.to(dtype) / ref.rejected_count.to(dtype)
            margin = beta * ((u_c - u_r) - (ref_u_c - ref_u_r))

    per_pair = fn.softplus(-margin) - cfg.anchor_lambda * u_c
    numerator = per_pair.sum()
    count = torch.tensor(float(n_pairs), device=numerator.device, dtype=dtype)
    with torch.no_grad():
        wins = (u_c > u_r) if cfg.mode == "simpo" else (margin > 0.0)
        metrics = {
            "chosen_nll_sum": float((-u_c).sum().item()),
            "rejected_nll_sum": float((-u_r).sum().item()),
            "margin_sum": float(margin.sum().item()),
            "win_sum": float(wins.to(torch.float64).sum().item()),
            "length_bias_sum": float((c_cnt - r_cnt).sum().item()),
            "pair_count": float(n_pairs),
            "scored_tokens": float((c_cnt + r_cnt).sum().item()),
        }
    return LossTerms(numerator=numerator, count=count, has_signal=True, metrics=metrics)


def advantages(
    reward: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    mode: RlLossMode = "dr_grpo",
) -> torch.Tensor:
    """Compute group-relative advantages; constant-reward groups yield exact zero."""
    r = reward.to(torch.float64)
    adv = torch.zeros_like(r)
    uniq_gids = set(cast("list[int]", group_ids.tolist()))  # pyright: ignore[reportUnknownMemberType]
    for gid in uniq_gids:
        sel = group_ids == gid
        g_r = r[sel]
        centered = g_r - g_r.mean()
        if mode == "grpo":
            std = centered.square().mean().sqrt()
            if float(std.item()) > 0.0:
                adv[sel] = centered / (std + 1.0e-6)
        else:
            adv[sel] = centered
    return adv.to(reward.dtype)


def selected_policy_loss(  # noqa: PLR0913, PLR0914, PLR0917
    sel_lp: torch.Tensor,
    sel_old_lp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    sel_kl: torch.Tensor | None,
    cfg: PolicyLossConfig,
) -> LossTerms:
    """Compact selected-token policy loss operating only on active action tokens `(M,)` without dense `(B, T)` buffers."""
    batch_size = int(mask.shape[0])
    sel_adv = adv.to(sel_lp.dtype).unsqueeze(-1).expand_as(mask)[mask]
    log_ratio = sel_lp - sel_old_lp.detach().to(sel_lp.dtype)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, cfg.clip_low, cfg.clip_high)
    surr = torch.minimum(ratio * sel_adv, clipped * sel_adv)

    objective = surr if sel_kl is None else surr - cfg.kl_coeff * sel_kl.to(sel_lp.dtype)

    if cfg.mode == "dr_grpo":
        numerator = -objective.sum()
        denom = float(batch_size * cfg.action_budget_h)
    else:
        row_counts = mask.sum(dim=-1).to(sel_lp.dtype).clamp_min(1.0)
        row_idx = torch.arange(batch_size, device=mask.device).unsqueeze(-1).expand_as(mask)[mask]
        row_sums = torch.zeros(batch_size, device=sel_lp.device, dtype=sel_lp.dtype)
        row_sums = row_sums.index_add(0, row_idx, objective)
        numerator = -(row_sums / row_counts).sum()
        denom = float(batch_size)

    count = torch.tensor(denom, device=sel_lp.device, dtype=sel_lp.dtype)
    with torch.no_grad():
        total_actions = float(sel_lp.numel())
        has_signal = total_actions > 0.0 and (sel_kl is not None or bool(adv.ne(0.0).any().item()))
        is_clipped = (ratio < cfg.clip_low) | (ratio > cfg.clip_high)
    return LossTerms(
        numerator=numerator,
        count=count,
        has_signal=has_signal,
        metrics={
            "clipped_actions": float(is_clipped.sum().item()),
            "kl_sum": float((-log_ratio.detach()).sum().item()),
            "action_tokens": total_actions,
        },
    )
