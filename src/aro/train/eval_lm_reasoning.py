"""Track 2B: Observable Natural-Language Reasoning, Extrapolation & Reversal Eval.

Evaluates trained `AROLanguageModel` and `StandardGPTBaseline` checkpoints head-to-head
beyond in-distribution validation perplexity, emitting full per-item geometric
observation reports for BOTH right and wrong answers:
  1. Legacy Length Extrapolation (0.5x..4x train length, kept for continuity).
  2. Identical-Target Context Comparison: evaluates the exact same target tokens
     under varying preceding context lengths, reporting PPL, next-token accuracy,
     and fraction of windows improved over the shortest context.
  3. Legacy Zero-Shot Minimal-Pair Reasoning (Contradiction, Transitivity,
     Entity Binding, Role Comprehension — kept for continuity).
  4. Strengthened Counterbalanced 2x2 Reasoning & Distant-Information Retrieval:
     swaps participants/assignments and queries both directions so recency and
     frequency heuristics score 0% on all-variations consistency, plus explicit
     distant-fact retrieval both inside and beyond training context length.
  5. Controlled Natural-Language Reversal Curse Fine-Tuning Probe.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch
from tokenizers import Tokenizer
from torch.nn import functional as fn

from aro.geometry import safe_div, safe_sqrt
from aro.models.aro_lm import AROLanguageModel, compute_lm_loss, to_lm_log_probs
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import (
    backward_loss,
    cpu_threads_scope,
    module_device,
    seed_all,
    step_optimizer,
)
from aro.telemetry import uncapped_ppl
from aro.train.reasoning_suites import (
    CounterbalancedScenario,
    MinimalPair,
    build_contradiction_pairs,
    build_counterbalanced_binding_scenarios,
    build_counterbalanced_role_scenarios,
    build_counterbalanced_transitivity_scenarios,
    build_distant_retrieval_scenarios,
    build_entity_binding_pairs,
    build_role_comprehension_pairs,
    build_transitivity_pairs,
)
from aro.train.train_lm import is_log_prob_model, load_token_tensor, sample_lm_batch

if TYPE_CHECKING:
    from pathlib import Path

    from aro.models.aro_lm import LMWorkspaceOutput
    from aro.models.baselines import StandardGPTBaseline

__all__ = [
    "AttendedToken",
    "BalancedReversalResult",
    "BipolarPairFocus",
    "ContextControlReport",
    "CounterbalancedScenario",
    "CounterbalancedSuiteResult",
    "GeometricObservation",
    "IdenticalTargetPoint",
    "LengthExtrapPoint",
    "MinimalPair",
    "MinimalPairObservation",
    "MinimalPairResult",
    "ModelReasoningReport",
    "NLReversalResult",
    "ReasoningEvalConfig",
    "ReversalFactObservation",
    "ScenarioEvaluation",
    "TokenPrediction",
    "build_contradiction_pairs",
    "build_counterbalanced_binding_scenarios",
    "build_counterbalanced_role_scenarios",
    "build_counterbalanced_transitivity_scenarios",
    "build_distant_retrieval_scenarios",
    "build_entity_binding_pairs",
    "build_role_comprehension_pairs",
    "build_transitivity_pairs",
    "compare_checkpoints_reasoning",
    "evaluate_balanced_reversal",
    "evaluate_context_controls",
    "evaluate_counterbalanced_suite",
    "evaluate_identical_target_context",
    "evaluate_length_extrapolation",
    "evaluate_minimal_pairs",
    "evaluate_model_reasoning",
    "evaluate_nl_reversal_curse",
    "format_observation_report",
    "format_reasoning_comparison",
]


@dataclass(frozen=True, slots=True)
class TokenPrediction:
    """One top-k next-token candidate with probability and optional ARO Euclidean distance."""

    token: str
    token_id: int
    prob: float
    norm_dist: float | None


@dataclass(frozen=True, slots=True)
class AttendedToken:
    """Final-layer mean attention weight and metric gap onto one prompt position."""

    pos: int
    token: str
    weight: float
    d_hat: float


@dataclass(frozen=True, slots=True)
class BipolarPairFocus:
    """Prompt tokens most strongly attended by twin bipolar poles `(+r_k, -r_k)`."""

    pair_index: int
    pos_pole_token: str
    pos_pole_weight: float
    neg_pole_token: str
    neg_pole_weight: float


@dataclass(frozen=True, slots=True)
class GeometricObservation:
    """Full ARO Euclidean workspace telemetry for a single evaluated prompt."""

    dist_to_correct: float
    dist_to_wrong: float
    dist_correct_to_wrong: float
    distance_gap: float
    triangle_angle_deg: float
    non_coincidence_energy: float
    top_attended: list[AttendedToken]
    bipolar_pairs: list[BipolarPairFocus]
    midpoint_mean_shift: float | None = None
    midpoint_step1_peak: float | None = None
    midpoint_step2_peak: float | None = None


@dataclass(frozen=True, slots=True)
class MinimalPairObservation:
    """Complete per-item observation record for either a right or wrong minimal-pair answer."""

    prompt: str
    correct: str
    wrong: str
    is_correct: bool
    log_prob_correct: float
    log_prob_wrong: float
    margin: float
    top_predictions: list[TokenPrediction]
    geometry: GeometricObservation | None


@dataclass(frozen=True, slots=True)
class ReversalFactObservation:
    """Complete per-fact observation record for a forward or reverse Reversal Curse query."""

    direction: str
    prompt: str
    expected: str
    predicted: str
    is_correct: bool
    target_rank: int
    top_predictions: list[TokenPrediction]
    geometry: GeometricObservation | None


@dataclass(frozen=True, slots=True)
class LengthExtrapPoint:
    """Validation perplexity at a specific evaluation context length `seq_len`."""

    seq_len: int
    full_loss: float
    full_ppl: float
    tail_loss: float
    tail_ppl: float


@dataclass(frozen=True, slots=True)
class IdenticalTargetPoint:
    """Validation metrics on identical target tokens across varying preceding context lengths."""

    context_len: int
    target_len: int
    num_windows: int
    mean_loss: float
    ppl: float
    next_token_acc: float
    improved_over_shortest_frac: float


@dataclass(frozen=True, slots=True)
class MinimalPairResult:
    """Zero-shot minimal-pair accuracy, margin, and full per-item observations."""

    category: str
    num_pairs: int
    accuracy: float
    mean_margin: float
    observations: list[MinimalPairObservation]


@dataclass(frozen=True, slots=True)
class ScenarioEvaluation:
    """Result for one counterbalanced scenario across all matched variations."""

    scenario_id: str
    all_correct: bool
    accuracy: float
    mean_margin: float
    observations: list[MinimalPairObservation]


@dataclass(frozen=True, slots=True)
class CounterbalancedSuiteResult:
    """Aggregate accuracy and all-variations logical consistency for a counterbalanced suite."""

    category: str
    num_scenarios: int
    num_questions: int
    question_accuracy: float
    all_variations_accuracy: float
    mean_margin: float
    scenarios: list[ScenarioEvaluation]


@dataclass(frozen=True, slots=True)
class ContextControlReport:
    """Rolling-window and prefix-corruption controls separating cold-start from distant memory."""

    short_ctx: int
    long_ctx: int
    rolling_short_ppl: float
    rolling_short_acc: float
    corrupted_oldest_ppl: float
    corrupted_oldest_acc: float


@dataclass(frozen=True, slots=True)
class BalancedReversalResult:
    """Confound-free balanced-bijection reversal probe over shared space-prefixed entities."""

    num_facts: int
    steps: int
    anchor_both_acc: float
    forward_acc: float
    reverse_acc: float
    reverse_mean_rank: float


@dataclass(frozen=True, slots=True)
class NLReversalResult:
    """Controlled natural-language Reversal Curse probe metrics and per-fact observations."""

    num_facts: int
    steps: int
    forward_acc: float
    reverse_acc: float
    reverse_mean_rank: float
    observations: list[ReversalFactObservation]


@dataclass(frozen=True, slots=True)
class ModelReasoningReport:
    """Complete Track 2B reasoning, extrapolation, and observability report for one LM."""

    model_kind: str
    num_params: int
    top_k: int
    length_extrapolation: list[LengthExtrapPoint]
    identical_target_context: list[IdenticalTargetPoint]
    minimal_pairs: list[MinimalPairResult]
    counterbalanced_suites: list[CounterbalancedSuiteResult]
    nl_reversal: NLReversalResult


@dataclass(frozen=True, slots=True)
class ReasoningEvalConfig:
    """Configuration for Track 2B head-to-head natural-language evaluation."""

    seq_lengths: tuple[int, ...] = (64, 128, 256, 384, 512)
    extrap_batches: int = 8
    extrap_batch_size: int = 8
    identical_context_lengths: tuple[int, ...] = (128, 256, 384, 512)
    identical_target_len: int = 128
    identical_num_windows: int = 64
    distant_in_range_repeats: int = 1
    distant_beyond_repeats: int = 4
    reversal_steps: int = 60
    reversal_lr: float = 5e-4
    top_k: int = 5
    seed: int = 42
    num_threads: int = 16


def _triangle_angle_deg(d_a: float, d_b: float, d_opp: float) -> float:
    """Compute angle (degrees) opposite `d_opp` in Euclidean triangle `(d_a, d_b, d_opp)`."""
    denom = 2.0 * d_a * d_b
    if denom <= 1e-12:
        return 0.0
    cos_val = max(-1.0, min(1.0, (d_a * d_a + d_b * d_b - d_opp * d_opp) / denom))
    return math.degrees(math.acos(cos_val))


def _norm_point_dist(pt_a: torch.Tensor, pt_b: torch.Tensor, v_scale: torch.Tensor) -> float:
    """Return scale-normalized Euclidean distance `||pt_a - pt_b||_F / v_scale`."""
    diff = pt_a - pt_b
    return float(safe_div(safe_sqrt((diff * diff).sum()), v_scale).item())


def _extract_bipolar_focus(
    ws: LMWorkspaceOutput,
    prompt_ids: list[int],
    tokenizer: Tokenizer,
) -> list[BipolarPairFocus]:
    """Identify the prompt tokens targeted by each final-layer twin bipolar pair `(+r_k, -r_k)`."""
    last_alpha = ws.layer_diagnostics[-1].alpha[0, :, -1, :]
    n_pairs = last_alpha.shape[0] // 2
    focuses: list[BipolarPairFocus] = []
    for pair_idx in range(n_pairs):
        pos_row = last_alpha[2 * pair_idx]
        neg_row = last_alpha[2 * pair_idx + 1]
        pos_i = int(pos_row.argmax().item())
        neg_i = int(neg_row.argmax().item())
        focuses.append(
            BipolarPairFocus(
                pair_index=pair_idx,
                pos_pole_token=tokenizer.decode([prompt_ids[pos_i]]),
                pos_pole_weight=float(pos_row[pos_i].item()),
                neg_pole_token=tokenizer.decode([prompt_ids[neg_i]]),
                neg_pole_weight=float(neg_row[neg_i].item()),
            )
        )
    return focuses


def _top_k_predictions(
    probs: torch.Tensor,
    tokenizer: Tokenizer,
    top_k: int,
    *,
    aro_dist_ctx: tuple[AROLanguageModel, torch.Tensor, torch.Tensor] | None = None,
) -> list[TokenPrediction]:
    """Decode top-k next-token probabilities and optional ARO Euclidean distances."""
    k_pred = min(top_k, int(probs.shape[-1]))
    top_vals, top_ids = torch.topk(probs, k=k_pred)
    preds: list[TokenPrediction] = []
    for idx in range(k_pred):
        tok_id = int(top_ids[idx].item())
        norm_d = (
            _norm_point_dist(aro_dist_ctx[1], aro_dist_ctx[0].token_emb[tok_id], aro_dist_ctx[2])
            if aro_dist_ctx is not None
            else None
        )
        preds.append(
            TokenPrediction(
                token=tokenizer.decode([tok_id]),
                token_id=tok_id,
                prob=float(top_vals[idx].item()),
                norm_dist=norm_d,
            )
        )
    return preds


def _extract_top_attended(
    ws: LMWorkspaceOutput,
    prompt_ids: list[int],
    tokenizer: Tokenizer,
    top_k: int,
) -> list[AttendedToken]:
    """Extract top-k attended prompt tokens and their final-layer dimensionless gaps `d_hat`."""
    last_diag = ws.layer_diagnostics[-1]
    mean_alpha = last_diag.alpha[0, :, -1, :].mean(dim=0)
    mean_dhat = last_diag.d_hat[0, :, -1, :].mean(dim=0)
    k_attn = min(top_k, len(prompt_ids))
    attn_vals, attn_pos = torch.topk(mean_alpha, k=k_attn)
    return [
        AttendedToken(
            pos=int(attn_pos[i].item()),
            token=tokenizer.decode([prompt_ids[int(attn_pos[i].item())]]),
            weight=float(attn_vals[i].item()),
            d_hat=float(mean_dhat[int(attn_pos[i].item())].item()),
        )
        for i in range(k_attn)
    ]


def _extract_midpoint_summary(
    ws: LMWorkspaceOutput,
) -> tuple[float | None, float | None, float | None]:
    """Return final-layer `(mean_shift, step1_peak, step2_peak)` when midpoint refinement ran."""
    last_diag = ws.layer_diagnostics[-1]
    if (
        last_diag.midpoint_shift is None
        or last_diag.step1_max_weight is None
        or last_diag.step2_max_weight is None
    ):
        return None, None, None
    return (
        float(last_diag.midpoint_shift[0, :, -1].mean().item()),
        float(last_diag.step1_max_weight[0, :, -1].mean().item()),
        float(last_diag.step2_max_weight[0, :, -1].mean().item()),
    )


@torch.no_grad()
def _observe_prompt(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    target_pair_ids: tuple[int, int],
    top_k: int,
) -> tuple[list[TokenPrediction], GeometricObservation | None]:
    """Extract top-k predictions and (for ARO) full Euclidean workspace telemetry for `prompt_ids`."""
    inp = torch.tensor([prompt_ids], dtype=torch.long)
    correct_id, wrong_id = target_pair_ids
    if isinstance(model, AROLanguageModel):
        ws = model.forward_with_workspace(inp)
        last_pt = ws.predicted_points[(0, -1)]
        v_scale = ws.vocab_scale
        preds = _top_k_predictions(
            ws.probs[(0, -1)], tokenizer, top_k, aro_dist_ctx=(model, last_pt, v_scale)
        )
        d_right = _norm_point_dist(last_pt, model.token_emb[correct_id], v_scale)
        d_wrong = _norm_point_dist(last_pt, model.token_emb[wrong_id], v_scale)
        d_rw = _norm_point_dist(model.token_emb[correct_id], model.token_emb[wrong_id], v_scale)
        mid_shift, mid_p1, mid_p2 = _extract_midpoint_summary(ws)
        geom = GeometricObservation(
            dist_to_correct=d_right,
            dist_to_wrong=d_wrong,
            dist_correct_to_wrong=d_rw,
            distance_gap=d_wrong - d_right,
            triangle_angle_deg=_triangle_angle_deg(d_right, d_wrong, d_rw),
            non_coincidence_energy=float(ws.non_coincidence.mean().item()),
            top_attended=_extract_top_attended(ws, prompt_ids, tokenizer, top_k),
            bipolar_pairs=_extract_bipolar_focus(ws, prompt_ids, tokenizer),
            midpoint_mean_shift=mid_shift,
            midpoint_step1_peak=mid_p1,
            midpoint_step2_peak=mid_p2,
        )
        return preds, geom

    probs = fn.softmax(model.forward(inp)[(0, -1)], dim=-1)
    return _top_k_predictions(probs, tokenizer, top_k), None


@torch.no_grad()
def evaluate_length_extrapolation(
    model: AROLanguageModel | StandardGPTBaseline,
    val_data: torch.Tensor,
    cfg: ReasoningEvalConfig,
) -> list[LengthExtrapPoint]:
    """Measure full-window and last-quarter perplexity across increasing sequence lengths."""
    _ = model.eval()
    already_lp = is_log_prob_model(model)
    points: list[LengthExtrapPoint] = []
    for seq_len in cfg.seq_lengths:
        gen = torch.Generator().manual_seed(cfg.seed + seq_len)
        full_sum = 0.0
        tail_sum = 0.0
        tail_start = (3 * seq_len) // 4
        for _ in range(cfg.extrap_batches):
            xb, yb = sample_lm_batch(val_data, cfg.extrap_batch_size, seq_len, gen)
            logits = model.forward(xb)
            vocab = logits.shape[-1]
            full_loss = compute_lm_loss(
                logits.reshape(-1, vocab), yb.reshape(-1), already_log_probs=already_lp
            )
            tail_loss = compute_lm_loss(
                logits[:, tail_start:, :].reshape(-1, vocab),
                yb[:, tail_start:].reshape(-1),
                already_log_probs=already_lp,
            )
            full_sum += float(full_loss.item())
            tail_sum += float(tail_loss.item())
        f_mean = full_sum / float(cfg.extrap_batches)
        t_mean = tail_sum / float(cfg.extrap_batches)
        points.append(
            LengthExtrapPoint(
                seq_len=seq_len,
                full_loss=f_mean,
                full_ppl=uncapped_ppl(f_mean),
                tail_loss=t_mean,
                tail_ppl=uncapped_ppl(t_mean),
            )
        )
    return points


@torch.no_grad()
def _score_identical_windows(
    model: AROLanguageModel | StandardGPTBaseline,
    val_data: torch.Tensor,
    end_positions: torch.Tensor,
    ctx_len: int,
    cfg: ReasoningEvalConfig,
) -> tuple[list[float], float]:
    """Score per-window losses and next-token accuracy on fixed target slices."""
    per_window_losses: list[float] = []
    correct_tokens = 0
    total_tokens = 0
    target_len = cfg.identical_target_len
    inp_offsets = torch.arange(-ctx_len, 0, dtype=torch.long).unsqueeze(0)
    tgt_offsets = torch.arange(-target_len + 1, 1, dtype=torch.long).unsqueeze(0)
    for start in range(0, int(end_positions.shape[0]), cfg.extrap_batch_size):
        ends = end_positions[start : start + cfg.extrap_batch_size].unsqueeze(1)
        xb = val_data[ends + inp_offsets].to(torch.long)
        yb = val_data[ends + tgt_offsets].to(torch.long)
        tail_logits = model.forward(xb)[:, -target_len:, :]
        tok_losses = compute_lm_loss(
            tail_logits.reshape(-1, tail_logits.shape[-1]),
            yb.reshape(-1),
            already_log_probs=is_log_prob_model(model),
            reduction="none",
        ).view(xb.shape[0], target_len)
        per_window_losses.extend(float(v.item()) for v in tok_losses.mean(dim=-1))
        correct_tokens += int((tail_logits.argmax(dim=-1) == yb).sum().item())
        total_tokens += int(yb.numel())
    return per_window_losses, float(correct_tokens) / float(total_tokens)


@torch.no_grad()
def evaluate_identical_target_context(
    model: AROLanguageModel | StandardGPTBaseline,
    val_data: torch.Tensor,
    cfg: ReasoningEvalConfig,
) -> list[IdenticalTargetPoint]:
    """Compare context lengths on identical target slices, measuring PPL, acc, and win rate."""
    _ = model.eval()
    max_ctx = max(cfg.identical_context_lengths)
    target_len = cfg.identical_target_len
    gen = torch.Generator().manual_seed(cfg.seed + 7777)
    end_positions = torch.randint(
        max_ctx,
        int(val_data.shape[0]) - 1,
        (cfg.identical_num_windows,),
        generator=gen,
    )
    baseline_losses: list[float] | None = None
    points: list[IdenticalTargetPoint] = []
    for ctx_len in cfg.identical_context_lengths:
        win_losses, tok_acc = _score_identical_windows(model, val_data, end_positions, ctx_len, cfg)
        mean_loss = sum(win_losses) / float(len(win_losses))
        if baseline_losses is None:
            baseline_losses = win_losses
            improved_frac = 0.0
        else:
            wins = sum(1 for cur, base in zip(win_losses, baseline_losses, strict=True) if cur < base)
            improved_frac = float(wins) / float(len(win_losses))
        points.append(
            IdenticalTargetPoint(
                context_len=ctx_len,
                target_len=target_len,
                num_windows=cfg.identical_num_windows,
                mean_loss=mean_loss,
                ppl=uncapped_ppl(mean_loss),
                next_token_acc=tok_acc,
                improved_over_shortest_frac=improved_frac,
            )
        )
    return points


@torch.no_grad()
def _score_rolling_short(
    model: AROLanguageModel | StandardGPTBaseline,
    val_data: torch.Tensor,
    end_positions: torch.Tensor,
    short_ctx: int,
    cfg: ReasoningEvalConfig,
) -> tuple[float, float]:
    """Score identical targets in rolling `short_ctx` chunks to eliminate cold-start bias."""
    target_len = cfg.identical_target_len
    chunk = max(1, min(target_len, short_ctx // 4))
    loss_sum = 0.0
    correct = 0
    total = 0
    inp_off = torch.arange(-short_ctx, 0, dtype=torch.long).unsqueeze(0)
    for offset in range(0, target_len, chunk):
        step_len = min(chunk, target_len - offset)
        block_ends = end_positions - (target_len - offset - step_len)
        tgt_off = torch.arange(-step_len + 1, 1, dtype=torch.long).unsqueeze(0)
        for start in range(0, int(block_ends.shape[0]), cfg.extrap_batch_size):
            ends = block_ends[start : start + cfg.extrap_batch_size].unsqueeze(1)
            xb = val_data[ends + inp_off].to(torch.long)
            yb = val_data[ends + tgt_off].to(torch.long)
            logits = model.forward(xb)[:, -step_len:, :]
            tok_l = compute_lm_loss(
                logits.reshape(-1, logits.shape[-1]),
                yb.reshape(-1),
                already_log_probs=is_log_prob_model(model),
                reduction="none",
            )
            loss_sum += float(tok_l.sum().item())
            correct += int((logits.argmax(dim=-1) == yb).sum().item())
            total += int(yb.numel())
    return uncapped_ppl(loss_sum / float(total)), float(correct) / float(total)


@torch.no_grad()
def _score_corrupted_oldest(
    model: AROLanguageModel | StandardGPTBaseline,
    val_data: torch.Tensor,
    end_positions: torch.Tensor,
    long_ctx: int,
    cfg: ReasoningEvalConfig,
) -> tuple[float, float]:
    """Replace the oldest half of `long_ctx` with rotated windows to test distant-memory use."""
    target_len = cfg.identical_target_len
    all_x = val_data[
        end_positions.unsqueeze(1) + torch.arange(-long_ctx, 0, dtype=torch.long).unsqueeze(0)
    ].to(torch.long)
    all_y = val_data[
        end_positions.unsqueeze(1) + torch.arange(-target_len + 1, 1, dtype=torch.long).unsqueeze(0)
    ].to(torch.long)
    corrupt_len = long_ctx // 2
    all_x[:, :corrupt_len] = torch.roll(all_x[:, :corrupt_len], shifts=1, dims=0)
    loss_sum = 0.0
    correct = 0
    total = 0
    for start in range(0, int(end_positions.shape[0]), cfg.extrap_batch_size):
        xb = all_x[start : start + cfg.extrap_batch_size]
        yb = all_y[start : start + cfg.extrap_batch_size]
        logits = model.forward(xb)[:, -target_len:, :]
        tok_l = compute_lm_loss(
            logits.reshape(-1, logits.shape[-1]),
            yb.reshape(-1),
            already_log_probs=is_log_prob_model(model),
            reduction="none",
        )
        loss_sum += float(tok_l.sum().item())
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
        total += int(yb.numel())
    return uncapped_ppl(loss_sum / float(total)), float(correct) / float(total)


@torch.no_grad()
def evaluate_context_controls(
    model: AROLanguageModel | StandardGPTBaseline,
    val_data: torch.Tensor,
    cfg: ReasoningEvalConfig,
) -> ContextControlReport:
    """Run rolling short-window and corrupted-oldest-prefix controls on identical targets."""
    _ = model.eval()
    short_ctx = min(cfg.identical_context_lengths)
    long_ctx = max(cfg.identical_context_lengths)
    gen = torch.Generator().manual_seed(cfg.seed + 7777)
    end_positions = torch.randint(
        long_ctx, int(val_data.shape[0]) - 1, (cfg.identical_num_windows,), generator=gen
    )
    roll_ppl, roll_acc = _score_rolling_short(model, val_data, end_positions, short_ctx, cfg)
    corr_ppl, corr_acc = _score_corrupted_oldest(model, val_data, end_positions, long_ctx, cfg)
    return ContextControlReport(
        short_ctx=short_ctx,
        long_ctx=long_ctx,
        rolling_short_ppl=roll_ppl,
        rolling_short_acc=roll_acc,
        corrupted_oldest_ppl=corr_ppl,
        corrupted_oldest_acc=corr_acc,
    )


@torch.no_grad()
def _completion_log_prob(
    model: AROLanguageModel | StandardGPTBaseline,
    prompt_ids: list[int],
    comp_ids: list[int],
) -> float:
    """Compute exact conditional log-probability of `comp_ids` given `prompt_ids`."""
    seq = torch.tensor([prompt_ids + comp_ids], dtype=torch.long)
    log_probs = to_lm_log_probs(
        model.forward(seq)[0], already_log_probs=is_log_prob_model(model)
    )
    start = len(prompt_ids) - 1
    total = 0.0
    for offset, tok_id in enumerate(comp_ids):
        total += float(log_probs[(start + offset, tok_id)].item())
    return total


@torch.no_grad()
def _score_one_minimal_pair(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    pair: MinimalPair,
    top_k: int,
) -> MinimalPairObservation:
    """Evaluate and observe one minimal pair `(prompt, correct, wrong)`."""
    p_ids = tokenizer.encode(pair.prompt).ids
    good_ids = tokenizer.encode(pair.correct).ids
    bad_ids = tokenizer.encode(pair.wrong).ids
    lp_good = _completion_log_prob(model, p_ids, good_ids)
    lp_bad = _completion_log_prob(model, p_ids, bad_ids)
    margin = lp_good - lp_bad
    top_preds, geom = _observe_prompt(model, tokenizer, p_ids, (good_ids[0], bad_ids[0]), top_k)
    return MinimalPairObservation(
        prompt=pair.prompt,
        correct=pair.correct,
        wrong=pair.wrong,
        is_correct=margin > 0.0,
        log_prob_correct=lp_good,
        log_prob_wrong=lp_bad,
        margin=margin,
        top_predictions=top_preds,
        geometry=geom,
    )


@torch.no_grad()
def evaluate_minimal_pairs(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    category: str,
    pairs: list[MinimalPair],
    *,
    top_k: int = 5,
) -> MinimalPairResult:
    """Evaluate zero-shot minimal-pair accuracy, margin, and full per-item observations."""
    _ = model.eval()
    observations = [_score_one_minimal_pair(model, tokenizer, pair, top_k) for pair in pairs]
    n_pairs = len(observations)
    correct_hits = sum(1 for obs in observations if obs.is_correct)
    margin_sum = sum(obs.margin for obs in observations)
    return MinimalPairResult(
        category=category,
        num_pairs=n_pairs,
        accuracy=float(correct_hits) / float(n_pairs),
        mean_margin=margin_sum / float(n_pairs),
        observations=observations,
    )


@torch.no_grad()
def evaluate_counterbalanced_suite(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    category: str,
    scenarios: list[CounterbalancedScenario],
    *,
    top_k: int = 5,
) -> CounterbalancedSuiteResult:
    """Evaluate counterbalanced scenarios, reporting both per-question and all-consistent scores."""
    _ = model.eval()
    evals: list[ScenarioEvaluation] = []
    total_q = 0
    total_hits = 0
    total_margin = 0.0
    all_right_scenarios = 0
    for scenario in scenarios:
        obs_list = [
            _score_one_minimal_pair(model, tokenizer, pair, top_k)
            for pair in scenario.variations
        ]
        n_var = len(obs_list)
        hits = sum(1 for obs in obs_list if obs.is_correct)
        m_sum = sum(obs.margin for obs in obs_list)
        all_ok = hits == n_var
        if all_ok:
            all_right_scenarios += 1
        total_q += n_var
        total_hits += hits
        total_margin += m_sum
        evals.append(
            ScenarioEvaluation(
                scenario_id=scenario.scenario_id,
                all_correct=all_ok,
                accuracy=float(hits) / float(n_var),
                mean_margin=m_sum / float(n_var),
                observations=obs_list,
            )
        )
    return CounterbalancedSuiteResult(
        category=category,
        num_scenarios=len(scenarios),
        num_questions=total_q,
        question_accuracy=float(total_hits) / float(total_q),
        all_variations_accuracy=float(all_right_scenarios) / float(len(scenarios)),
        mean_margin=total_margin / float(total_q),
        scenarios=evals,
    )


@dataclass(frozen=True, slots=True)
class _FactQuerySpec:
    """Parameters for scoring one forward/reverse Reversal Curse query."""

    tokenizer: Tokenizer
    candidate_ids: list[int]
    reverse: bool
    top_k: int


@torch.no_grad()
def _observe_one_fact(
    model: AROLanguageModel | StandardGPTBaseline,
    fact: tuple[str, str],
    spec: _FactQuerySpec,
) -> ReversalFactObservation:
    """Evaluate and observe one forward or reverse Reversal Curse fact query."""
    query, target = (fact[1], fact[0]) if spec.reverse else fact
    prompt = f"{query} is the best friend of"
    prompt_ids = spec.tokenizer.encode(prompt).ids
    target_id = spec.tokenizer.encode(f" {target}").ids[0]
    logits = model.forward(torch.tensor([prompt_ids], dtype=torch.long))[(0, -1)]
    ranked = sorted(
        ((float(logits[cid].item()), cid) for cid in spec.candidate_ids),
        reverse=True,
    )
    ordered_ids = [cid for _, cid in ranked]
    rank = ordered_ids.index(target_id) + 1
    is_right = rank == 1
    contrast_id = ordered_ids[1] if is_right else ordered_ids[0]
    top_preds, geom = _observe_prompt(
        model, spec.tokenizer, prompt_ids, (target_id, contrast_id), spec.top_k
    )
    return ReversalFactObservation(
        direction="reverse" if spec.reverse else "forward",
        prompt=prompt,
        expected=f" {target}",
        predicted=spec.tokenizer.decode([ordered_ids[0]]),
        is_correct=is_right,
        target_rank=rank,
        top_predictions=top_preds,
        geometry=geom,
    )


def _score_fact_recall(
    model: AROLanguageModel | StandardGPTBaseline,
    facts: list[tuple[str, str]],
    spec: _FactQuerySpec,
) -> tuple[float, float, list[ReversalFactObservation]]:
    """Return `(top1_acc, mean_rank, observations)` over `spec.candidate_ids`."""
    _ = model.eval()
    observations = [_observe_one_fact(model, fact, spec) for fact in facts]
    n_facts = float(len(observations))
    hits = sum(1 for obs in observations if obs.is_correct)
    rank_sum = sum(float(obs.target_rank) for obs in observations)
    return float(hits) / n_facts, rank_sum / n_facts, observations


def evaluate_nl_reversal_curse(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    cfg: ReasoningEvalConfig,
) -> NLReversalResult:
    """Fine-tune a clone on forward-only text facts (`A is the best friend of B.`) and test reverse."""
    seed_all(cfg.seed)
    facts: list[tuple[str, str]] = [
        ("Lily", "Sam"),
        ("Tom", "Mia"),
        ("Ben", "Lucy"),
        ("Max", "Anna"),
        ("Tim", "Emma"),
        ("Jack", "Leo"),
    ]
    candidate_ids = [tokenizer.encode(f" {name}").ids[0] for pair in facts for name in pair]

    encoded = [tokenizer.encode(f"{a} is the best friend of {b}.").ids for a, b in facts]
    min_len = min(len(row) for row in encoded)
    batch = torch.tensor([row[:min_len] for row in encoded], dtype=torch.long)

    cloned = copy.deepcopy(model)
    opt = torch.optim.AdamW(cloned.parameters(), lr=cfg.reversal_lr, weight_decay=0.01)
    _ = cloned.train(mode=True)
    for _ in range(cfg.reversal_steps):
        opt.zero_grad()
        logits = cloned.forward(batch[:, :-1])
        loss = compute_lm_loss(
            logits.reshape(-1, logits.shape[-1]),
            batch[:, 1:].reshape(-1),
            already_log_probs=is_log_prob_model(cloned),
        )
        backward_loss(loss)
        _ = torch.nn.utils.clip_grad_norm_(cloned.parameters(), 1.0)
        step_optimizer(opt)

    fwd_acc, _, fwd_obs = _score_fact_recall(
        cloned, facts, _FactQuerySpec(tokenizer, candidate_ids, reverse=False, top_k=cfg.top_k)
    )
    rev_acc, rev_rank, rev_obs = _score_fact_recall(
        cloned, facts, _FactQuerySpec(tokenizer, candidate_ids, reverse=True, top_k=cfg.top_k)
    )
    return NLReversalResult(
        num_facts=len(facts),
        steps=cfg.reversal_steps,
        forward_acc=fwd_acc,
        reverse_acc=rev_acc,
        reverse_mean_rank=rev_rank,
        observations=fwd_obs + rev_obs,
    )


def _score_balanced_queries(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    pairs: list[tuple[str, str]],
    candidate_ids: list[int],
    *,
    reverse: bool,
) -> tuple[float, float]:
    """Score exact top-1 accuracy and mean rank on space-prefixed `"The partner of X is"` queries."""
    _ = model.eval()
    hits = 0
    rank_sum = 0.0
    with torch.no_grad():
        for a, b in pairs:
            query, target = (b, a) if reverse else (a, b)
            prompt_ids = tokenizer.encode(f"The partner of {query} is").ids
            target_id = tokenizer.encode(f" {target}").ids[0]
            logits = model.forward(torch.tensor([prompt_ids], dtype=torch.long))[(0, -1)]
            ranked = sorted(((float(logits[cid].item()), cid) for cid in candidate_ids), reverse=True)
            rank = [cid for _, cid in ranked].index(target_id) + 1
            hits += int(rank == 1)
            rank_sum += float(rank)
    n_p = float(len(pairs))
    return float(hits) / n_p, rank_sum / n_p


def _finetune_clone_on_texts(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    texts: list[str],
    cfg: ReasoningEvalConfig,
) -> AROLanguageModel | StandardGPTBaseline:
    """Fine-tune a deep copy of `model` on fixed short fact sentences."""
    encoded = [tokenizer.encode(txt).ids for txt in texts]
    min_len = min(len(row) for row in encoded)
    batch = torch.tensor([row[:min_len] for row in encoded], dtype=torch.long)
    cloned = copy.deepcopy(model)
    opt = torch.optim.AdamW(cloned.parameters(), lr=cfg.reversal_lr, weight_decay=0.01)
    _ = cloned.train(mode=True)
    for _ in range(cfg.reversal_steps):
        opt.zero_grad()
        logits = cloned.forward(batch[:, :-1])
        loss = compute_lm_loss(
            logits.reshape(-1, logits.shape[-1]),
            batch[:, 1:].reshape(-1),
            already_log_probs=is_log_prob_model(cloned),
        )
        backward_loss(loss)
        _ = torch.nn.utils.clip_grad_norm_(cloned.parameters(), 1.0)
        step_optimizer(opt)
    return cloned


def evaluate_balanced_reversal(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    cfg: ReasoningEvalConfig,
) -> BalancedReversalResult:
    """Confound-free balanced-bijection reversal probe over shared space-prefixed entities.

    Uses a cyclic derangement bijection where every test entity appears once as subject and once
    as object (eliminating disjoint answer-set priors), with identical space-prefixed tokenization
    in both positions plus disjoint bidirectional anchor pairs defining symmetry of `"partner of"`.
    """
    seed_all(cfg.seed)
    anchors = [("Tim", "Max"), ("Ben", "Tom")]
    entities = ["Lily", "Sam", "Mia", "Lucy", "Anna", "Jack"]
    test_facts = [(entities[i], entities[(i + 1) % len(entities)]) for i in range(len(entities))]
    candidate_ids = [tokenizer.encode(f" {name}").ids[0] for name in entities]
    anchor_cids = [tokenizer.encode(f" {name}").ids[0] for pair in anchors for name in pair]

    train_texts = (
        [f"The partner of {a} is {b}." for a, b in anchors]
        + [f"The partner of {b} is {a}." for a, b in anchors]
        + [f"The partner of {a} is {b}." for a, b in test_facts]
    )
    cloned = _finetune_clone_on_texts(model, tokenizer, train_texts, cfg)
    a_fwd, _ = _score_balanced_queries(cloned, tokenizer, anchors, anchor_cids, reverse=False)
    a_rev, _ = _score_balanced_queries(cloned, tokenizer, anchors, anchor_cids, reverse=True)
    fwd_acc, _ = _score_balanced_queries(cloned, tokenizer, test_facts, candidate_ids, reverse=False)
    rev_acc, rev_rank = _score_balanced_queries(
        cloned, tokenizer, test_facts, candidate_ids, reverse=True
    )
    return BalancedReversalResult(
        num_facts=len(test_facts),
        steps=cfg.reversal_steps,
        anchor_both_acc=0.5 * (a_fwd + a_rev),
        forward_acc=fwd_acc,
        reverse_acc=rev_acc,
        reverse_mean_rank=rev_rank,
    )


def evaluate_model_reasoning(
    model: AROLanguageModel | StandardGPTBaseline,
    model_kind: str,
    val_data: torch.Tensor,
    tokenizer: Tokenizer,
    cfg: ReasoningEvalConfig | None = None,
) -> ModelReasoningReport:
    """Run the full Track 2B natural-language reasoning and observability suite on one LM."""
    resolved = cfg if cfg is not None else ReasoningEvalConfig()
    with cpu_threads_scope(module_device(model), resolved.num_threads):
        return _evaluate_model_reasoning(model, model_kind, val_data, tokenizer, resolved)


def _evaluate_model_reasoning(
    model: AROLanguageModel | StandardGPTBaseline,
    model_kind: str,
    val_data: torch.Tensor,
    tokenizer: Tokenizer,
    resolved: ReasoningEvalConfig,
) -> ModelReasoningReport:
    extrap = evaluate_length_extrapolation(model, val_data, resolved)
    identical_ctx = evaluate_identical_target_context(model, val_data, resolved)
    mp_categories = [
        ("contradiction", build_contradiction_pairs()),
        ("transitivity", build_transitivity_pairs()),
        ("entity_binding", build_entity_binding_pairs()),
        ("role_comprehension", build_role_comprehension_pairs()),
    ]
    mp_results = [
        evaluate_minimal_pairs(model, tokenizer, name, pairs, top_k=resolved.top_k)
        for name, pairs in mp_categories
    ]
    cb_categories = [
        ("cb_roles", build_counterbalanced_role_scenarios()),
        ("cb_transitivity", build_counterbalanced_transitivity_scenarios()),
        ("cb_binding", build_counterbalanced_binding_scenarios()),
        (
            "distant_in_range",
            build_distant_retrieval_scenarios(filler_repeats=resolved.distant_in_range_repeats),
        ),
        (
            "distant_beyond",
            build_distant_retrieval_scenarios(filler_repeats=resolved.distant_beyond_repeats),
        ),
    ]
    cb_results = [
        evaluate_counterbalanced_suite(model, tokenizer, name, scenarios, top_k=resolved.top_k)
        for name, scenarios in cb_categories
    ]
    rev = evaluate_nl_reversal_curse(model, tokenizer, resolved)
    return ModelReasoningReport(
        model_kind=model_kind,
        num_params=sum(p.numel() for p in model.parameters()),
        top_k=resolved.top_k,
        length_extrapolation=extrap,
        identical_target_context=identical_ctx,
        minimal_pairs=mp_results,
        counterbalanced_suites=cb_results,
        nl_reversal=rev,
    )


def compare_checkpoints_reasoning(
    aro_ckpt: Path,
    gpt_ckpt: Path,
    data_dir: Path,
    *,
    cfg: ReasoningEvalConfig | None = None,
    output_path: Path | None = None,
) -> tuple[ModelReasoningReport, ModelReasoningReport]:
    """Compare trained ARO-LM and GPT checkpoints head-to-head on Track 2B."""
    val_data = load_token_tensor(data_dir / "val.bin")
    tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    aro_loaded, gpt_loaded = load_checkpoint(aro_ckpt), load_checkpoint(gpt_ckpt)
    aro_model, aro_kind = aro_loaded.model, aro_loaded.kind
    gpt_model, gpt_kind = gpt_loaded.model, gpt_loaded.kind
    aro_rep = evaluate_model_reasoning(aro_model, aro_kind, val_data, tokenizer, cfg)
    gpt_rep = evaluate_model_reasoning(gpt_model, gpt_kind, val_data, tokenizer, cfg)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"aro": asdict(aro_rep), "gpt": asdict(gpt_rep)}
        _ = output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return aro_rep, gpt_rep


def format_reasoning_comparison(aro: ModelReasoningReport, gpt: ModelReasoningReport) -> str:
    """Format a compact head-to-head summary table for Track 2B."""
    lines = [
        "=== Track 2B: Natural-Language Reasoning & Extrapolation "
        + f"(ARO {aro.num_params:,}p vs GPT {gpt.num_params:,}p, top_k={aro.top_k}) ===",
        "1. Legacy Length Extrapolation (trained at seq_len=128) — Full PPL / Tail PPL:",
    ]
    for a_pt, g_pt in zip(aro.length_extrapolation, gpt.length_extrapolation, strict=True):
        lines.append(
            f"   L={a_pt.seq_len:3d}: ARO {a_pt.full_ppl:6.2f} (tail {a_pt.tail_ppl:6.2f}) | "
            + f"GPT {g_pt.full_ppl:6.2f} (tail {g_pt.tail_ppl:6.2f})"
        )
    first_id = aro.identical_target_context[0]
    n_targets = first_id.num_windows * first_id.target_len
    lines.append(
        f"2. Identical-Target Context Sweep ({n_targets:,} identical targets, "
        + f"{first_id.num_windows}x{first_id.target_len}) — PPL / Top-1 Acc / Win% vs Shortest:"
    )
    for a_id, g_id in zip(
        aro.identical_target_context, gpt.identical_target_context, strict=True
    ):
        lines.append(
            f"   ctx={a_id.context_len:3d}: ARO {a_id.ppl:6.2f} ({a_id.next_token_acc * 100:5.2f}%, "
            + f"impr={a_id.improved_over_shortest_frac * 100:4.1f}%) | "
            + f"GPT {g_id.ppl:6.2f} ({g_id.next_token_acc * 100:5.2f}%, "
            + f"impr={g_id.improved_over_shortest_frac * 100:4.1f}%)"
        )
    lines.append("3. Legacy Zero-Shot Minimal Pairs (Accuracy / Mean Margin):")
    for a_mp, g_mp in zip(aro.minimal_pairs, gpt.minimal_pairs, strict=True):
        lines.append(
            f"   {a_mp.category:<18s} ({a_mp.num_pairs:2d}p): "
            + f"ARO {a_mp.accuracy * 100:5.1f}% ({a_mp.mean_margin:+.2f}) | "
            + f"GPT {g_mp.accuracy * 100:5.1f}% ({g_mp.mean_margin:+.2f})"
        )
    lines.append(
        "4. Counterbalanced 2x2 Reasoning & Distant Retrieval "
        + "(Question Acc / All-Variations Consistency / Margin):"
    )
    for a_cb, g_cb in zip(aro.counterbalanced_suites, gpt.counterbalanced_suites, strict=True):
        a_all = round(a_cb.all_variations_accuracy * a_cb.num_scenarios)
        g_all = round(g_cb.all_variations_accuracy * g_cb.num_scenarios)
        lines.append(
            f"   {a_cb.category:<18s} ({a_cb.num_scenarios:2d}s/{a_cb.num_questions:2d}q): "
            + f"ARO {a_cb.question_accuracy * 100:5.1f}% all={a_all:2d}/{a_cb.num_scenarios:<2d} "
            + f"({a_cb.mean_margin:+.2f}) | "
            + f"GPT {g_cb.question_accuracy * 100:5.1f}% all={g_all:2d}/{g_cb.num_scenarios:<2d} "
            + f"({g_cb.mean_margin:+.2f})"
        )
    a_r, g_r = aro.nl_reversal, gpt.nl_reversal
    lines.extend(
        [
            f"5. Natural-Language Reversal Curse ({a_r.num_facts} facts, {a_r.steps} fwd-only steps, "
            + "12-way candidate recall):",
            f"   ARO fwd={a_r.forward_acc * 100:5.1f}% rev={a_r.reverse_acc * 100:5.1f}% "
            + f"(rev rank={a_r.reverse_mean_rank:.2f}) | "
            + f"GPT fwd={g_r.forward_acc * 100:5.1f}% rev={g_r.reverse_acc * 100:5.1f}% "
            + f"(rev rank={g_r.reverse_mean_rank:.2f})",
        ]
    )
    return "\n".join(lines)


def _format_pred_list(preds: list[TokenPrediction]) -> str:
    parts: list[str] = []
    for pred in preds:
        if pred.norm_dist is not None:
            parts.append(f"{pred.token!r}({pred.prob:.2f}, d={pred.norm_dist:.2f})")
        else:
            parts.append(f"{pred.token!r}({pred.prob:.2f})")
    return ", ".join(parts)


def _format_geom_lines(geom: GeometricObservation | None) -> list[str]:
    if geom is None:
        return ["      geometry: unavailable (black-box dot-product baseline)"]
    attn_str = ", ".join(
        f"pos{a.pos}:{a.token!r}(w={a.weight:.2f}, d_hat={a.d_hat:.2f})" for a in geom.top_attended
    )
    pole_str = ", ".join(
        f"pair{b.pair_index}[+r->{b.pos_pole_token!r}({b.pos_pole_weight:.2f}) / "
        + f"-r->{b.neg_pole_token!r}({b.neg_pole_weight:.2f})]"
        for b in geom.bipolar_pairs
    )
    lines = [
        f"      triangle (d/D_vocab): d(P,right)={geom.dist_to_correct:.3f}, "
        + f"d(P,wrong)={geom.dist_to_wrong:.3f}, d(right,wrong)={geom.dist_correct_to_wrong:.3f}, "
        + f"gap={geom.distance_gap:+.3f}, angle={geom.triangle_angle_deg:.1f}deg, "
        + f"nc_E={geom.non_coincidence_energy:.5f}",
        f"      top attended: {attn_str}",
        f"      bipolar poles: {pole_str}",
    ]
    if (
        geom.midpoint_mean_shift is not None
        and geom.midpoint_step1_peak is not None
        and geom.midpoint_step2_peak is not None
    ):
        lines.append(
            f"      midpoint refine: shift/d_scale={geom.midpoint_mean_shift:.3f}, "
            + f"peak_w step1={geom.midpoint_step1_peak:.3f} -> step2={geom.midpoint_step2_peak:.3f}"
        )
    return lines


def _append_pair_observations(
    lines: list[str],
    observations: list[MinimalPairObservation],
    *,
    top_k: int,
    max_per_bucket: int,
) -> None:
    right_obs = [obs for obs in observations if obs.is_correct][:max_per_bucket]
    wrong_obs = [obs for obs in observations if not obs.is_correct][:max_per_bucket]
    for label, bucket in (("RIGHT", right_obs), ("WRONG", wrong_obs)):
        for obs in bucket:
            lines.extend(
                [
                    f"  [{label}] {obs.prompt!r} | right={obs.correct!r} ({obs.log_prob_correct:.2f}) "
                    + f"vs wrong={obs.wrong!r} ({obs.log_prob_wrong:.2f}) | margin={obs.margin:+.2f}",
                    f"      top-{top_k}: {_format_pred_list(obs.top_predictions)}",
                    *_format_geom_lines(obs.geometry),
                ]
            )


def format_observation_report(
    report: ModelReasoningReport,
    *,
    max_per_bucket: int = 2,
) -> str:
    """Format detailed geometric observation reports for BOTH right and wrong answers."""
    lines = [
        f"=== Full Observation Report: {report.model_kind.upper()} "
        + f"({report.num_params:,} params, top_k={report.top_k}) ==="
    ]
    for mp in report.minimal_pairs:
        lines.append(
            f"\n[{mp.category}] acc={mp.accuracy * 100:.1f}% margin={mp.mean_margin:+.2f} "
            + f"(showing up to {max_per_bucket} RIGHT and {max_per_bucket} WRONG)"
        )
        _append_pair_observations(
            lines, mp.observations, top_k=report.top_k, max_per_bucket=max_per_bucket
        )
    for cb in report.counterbalanced_suites:
        all_ok = round(cb.all_variations_accuracy * cb.num_scenarios)
        lines.append(
            f"\n[{cb.category}] q_acc={cb.question_accuracy * 100:.1f}% "
            + f"all_consistent={all_ok}/{cb.num_scenarios} margin={cb.mean_margin:+.2f} "
            + f"(showing up to {max_per_bucket} RIGHT and {max_per_bucket} WRONG)"
        )
        flat_obs = [obs for scen in cb.scenarios for obs in scen.observations]
        _append_pair_observations(
            lines, flat_obs, top_k=report.top_k, max_per_bucket=max_per_bucket
        )
    lines.append("\n[nl_reversal] Forward & Reverse Observations:")
    for direction in ("forward", "reverse"):
        subset = [obs for obs in report.nl_reversal.observations if obs.direction == direction][
            :max_per_bucket
        ]
        for obs in subset:
            tag = "RIGHT" if obs.is_correct else "WRONG"
            lines.extend(
                [
                    f"  [{direction.upper()}/{tag}] {obs.prompt!r} | expected={obs.expected!r} "
                    + f"predicted={obs.predicted!r} (rank={obs.target_rank}/12)",
                    f"      top-{report.top_k}: {_format_pred_list(obs.top_predictions)}",
                    *_format_geom_lines(obs.geometry),
                ]
            )
    return "\n".join(lines)
