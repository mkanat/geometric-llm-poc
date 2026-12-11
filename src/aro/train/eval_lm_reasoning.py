"""Track 2B: Observable Natural-Language Reasoning, Extrapolation & Reversal Eval.

Evaluates trained `AROLanguageModel` and `StandardGPTBaseline` checkpoints head-to-head
beyond in-distribution validation perplexity, emitting full per-item geometric
observation reports for BOTH right and wrong answers:
  1. Length Extrapolation (secs. 18-19 Straight Time Ruler vs. RoPE) at 0.5x..4x train length.
  2. Zero-Shot Natural-Language Minimal-Pair Reasoning (Contradiction, Multi-Hop Transitivity,
     Entity Binding under Distractors, and Asymmetric Role Comprehension) with full
     workspace telemetry: Euclidean distances, (P_pred, E_right, E_wrong) triangle & angle,
     nearest top-k concept points, attended prompt tokens with metric gaps d_hat, paired
     bipolar pole targets, and sec. 17 Non-Coincidence energy.
  3. Controlled Natural-Language Reversal Curse Fine-Tuning Probe (sec. 7, sec. 20.2)
     with forward and reverse per-fact observation traces.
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

from aro.cli import load_lm_checkpoint
from aro.geometry import safe_div, safe_sqrt
from aro.models.aro_lm import AROLanguageModel
from aro.nn_utils import backward_loss, seed_all, step_optimizer
from aro.train.train_lm import load_token_tensor, sample_lm_batch

if TYPE_CHECKING:
    from pathlib import Path

    from aro.models.aro_lm import LMWorkspaceOutput
    from aro.models.baselines import StandardGPTBaseline


@dataclass(frozen=True, slots=True)
class MinimalPair:
    """One natural-language minimal pair `(prompt, correct_cont, wrong_cont)`."""

    prompt: str
    correct: str
    wrong: str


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
class MinimalPairResult:
    """Zero-shot minimal-pair accuracy, margin, and full per-item observations."""

    category: str
    num_pairs: int
    accuracy: float
    mean_margin: float
    observations: list[MinimalPairObservation]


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
    minimal_pairs: list[MinimalPairResult]
    nl_reversal: NLReversalResult


@dataclass(frozen=True, slots=True)
class ReasoningEvalConfig:
    """Configuration for Track 2B head-to-head natural-language evaluation."""

    seq_lengths: tuple[int, ...] = (64, 128, 256, 384, 512)
    extrap_batches: int = 8
    extrap_batch_size: int = 8
    reversal_steps: int = 60
    reversal_lr: float = 5e-4
    top_k: int = 5
    seed: int = 42
    num_threads: int = 16


def build_contradiction_pairs() -> list[MinimalPair]:
    """Build 24 zero-shot consistency vs. direct contradiction minimal pairs."""
    names = ("Lily", "Tom", "Sam", "Mia", "Ben", "Lucy")
    templates = (
        ("{n} was very happy, so {n} was not", " sad", " happy"),
        ("{n} lost the red ball, so {n} felt very", " sad", " happy"),
        ("{n} was very hungry, so mom gave {n} some", " food", " sleep"),
        ("The sun was big and bright, and the sky was", " blue", " black"),
    )
    return [
        MinimalPair(prompt=tmpl.format(n=name), correct=good, wrong=bad)
        for name in names
        for tmpl, good, bad in templates
    ]


def build_transitivity_pairs() -> list[MinimalPair]:
    """Build 32 zero-shot 2-hop relational transitivity pairs (both forward and reverse)."""
    triples = (
        ("bear", "dog", "cat"),
        ("lion", "rabbit", "mouse"),
        ("dog", "duck", "frog"),
        ("bird", "fish", "mouse"),
    )
    relations = (
        ("bigger", "biggest", "smallest"),
        ("taller", "tallest", "shortest"),
        ("faster", "fastest", "slowest"),
        ("older", "oldest", "youngest"),
    )
    pairs: list[MinimalPair] = []
    for a, b, c in triples:
        for comp, sup_hi, sup_lo in relations:
            ctx = f"The {a} was {comp} than the {b}. The {b} was {comp} than the {c}."
            pairs.extend(
                [
                    MinimalPair(
                        prompt=f"{ctx} The {sup_hi} animal was the",
                        correct=f" {a}",
                        wrong=f" {c}",
                    ),
                    MinimalPair(
                        prompt=f"{ctx} The {sup_lo} animal was the",
                        correct=f" {c}",
                        wrong=f" {a}",
                    ),
                ]
            )
    return pairs


def build_entity_binding_pairs() -> list[MinimalPair]:
    """Build 32 multi-entity attribute-binding pairs under 3 distractors (sec. 17)."""
    stories = (
        (("Lily", "red", "ball"), ("Tom", "blue", "hat"), ("Ben", "green", "cup"), ("Max", "yellow", "toy")),
        (("Mia", "pink", "bag"), ("Sam", "white", "boat"), ("Anna", "black", "car"), ("Tim", "brown", "book")),
        (("Jack", "green", "kite"), ("Lucy", "red", "cake"), ("Emma", "blue", "drum"), ("Leo", "yellow", "box")),
        (("Tom", "white", "hat"), ("Lily", "brown", "bag"), ("Max", "pink", "cup"), ("Mia", "green", "ball")),
    )
    pairs: list[MinimalPair] = []
    for entities in stories:
        ctx = " ".join(f"{name} had a {color} {obj}." for name, color, obj in entities)
        for idx, (name, color, obj) in enumerate(entities):
            wrong_color = entities[(idx + 1) % len(entities)][1]
            wrong_obj = entities[(idx + 2) % len(entities)][2]
            pairs.extend(
                [
                    MinimalPair(
                        prompt=f"{ctx} {name} looked at the {obj}. The {obj} was",
                        correct=f" {color}",
                        wrong=f" {wrong_color}",
                    ),
                    MinimalPair(
                        prompt=f"{ctx} {name} wanted to play with the {color}",
                        correct=f" {obj}",
                        wrong=f" {wrong_obj}",
                    ),
                ]
            )
    return pairs


def build_role_comprehension_pairs() -> list[MinimalPair]:
    """Build 24 asymmetric subject/object role comprehension minimal pairs (sec. 7, sec. 20.2)."""
    animal_pairs = (
        ("dog", "cat"),
        ("bear", "rabbit"),
        ("lion", "mouse"),
        ("bird", "frog"),
    )
    name_pairs = (
        ("Lily", "Tom", "ball"),
        ("Sam", "Mia", "hat"),
        ("Ben", "Anna", "book"),
        ("Jack", "Lucy", "cake"),
    )
    pairs: list[MinimalPair] = []
    for a, b in animal_pairs:
        pairs.extend(
            [
                MinimalPair(
                    prompt=f"The big {a} chased the little {b}. The animal that ran away was the",
                    correct=f" {b}",
                    wrong=f" {a}",
                ),
                MinimalPair(
                    prompt=f"The big {a} helped the little {b}. The animal that said thank you was the",
                    correct=f" {b}",
                    wrong=f" {a}",
                ),
            ]
        )
    for giver, recv, obj in name_pairs:
        pairs.extend(
            [
                MinimalPair(
                    prompt=f"{giver} gave a red {obj} to {recv}. Now the {obj} belongs to",
                    correct=f" {recv}",
                    wrong=f" {giver}",
                ),
                MinimalPair(
                    prompt=f"{giver} made a warm cake for {recv}. The one who ate the cake was",
                    correct=f" {recv}",
                    wrong=f" {giver}",
                ),
                MinimalPair(
                    prompt=f"{giver} read a funny book to {recv}. The one who listened was",
                    correct=f" {recv}",
                    wrong=f" {giver}",
                ),
                MinimalPair(
                    prompt=f"{giver} found a blue {obj} and gave it to {recv}. Now {recv} has a",
                    correct=f" {obj}",
                    wrong=" tree",
                ),
            ]
        )
    return pairs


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
        probs = fn.softmax(ws.logits[(0, -1)], dim=-1)
        last_pt = ws.predicted_points[(0, -1)]
        v_scale = ws.vocab_scale
        preds = _top_k_predictions(probs, tokenizer, top_k, aro_dist_ctx=(model, last_pt, v_scale))
        d_right = _norm_point_dist(last_pt, model.token_emb[correct_id], v_scale)
        d_wrong = _norm_point_dist(last_pt, model.token_emb[wrong_id], v_scale)
        d_rw = _norm_point_dist(model.token_emb[correct_id], model.token_emb[wrong_id], v_scale)
        geom = GeometricObservation(
            dist_to_correct=d_right,
            dist_to_wrong=d_wrong,
            dist_correct_to_wrong=d_rw,
            distance_gap=d_wrong - d_right,
            triangle_angle_deg=_triangle_angle_deg(d_right, d_wrong, d_rw),
            non_coincidence_energy=float(ws.non_coincidence.mean().item()),
            top_attended=_extract_top_attended(ws, prompt_ids, tokenizer, top_k),
            bipolar_pairs=_extract_bipolar_focus(ws, prompt_ids, tokenizer),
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
            full_loss = fn.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1))
            tail_loss = fn.cross_entropy(
                logits[:, tail_start:, :].reshape(-1, vocab),
                yb[:, tail_start:].reshape(-1),
            )
            full_sum += float(full_loss.item())
            tail_sum += float(tail_loss.item())
        f_mean = full_sum / float(cfg.extrap_batches)
        t_mean = tail_sum / float(cfg.extrap_batches)
        points.append(
            LengthExtrapPoint(
                seq_len=seq_len,
                full_loss=f_mean,
                full_ppl=math.exp(min(20.0, f_mean)),
                tail_loss=t_mean,
                tail_ppl=math.exp(min(20.0, t_mean)),
            )
        )
    return points


@torch.no_grad()
def _completion_log_prob(
    model: AROLanguageModel | StandardGPTBaseline,
    prompt_ids: list[int],
    comp_ids: list[int],
) -> float:
    """Compute exact conditional log-probability of `comp_ids` given `prompt_ids`."""
    seq = torch.tensor([prompt_ids + comp_ids], dtype=torch.long)
    log_probs = fn.log_softmax(model.forward(seq)[0], dim=-1)
    start = len(prompt_ids) - 1
    total = 0.0
    for offset, tok_id in enumerate(comp_ids):
        total += float(log_probs[(start + offset, tok_id)].item())
    return total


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
    correct_hits = 0
    margin_sum = 0.0
    observations: list[MinimalPairObservation] = []
    for pair in pairs:
        p_ids = tokenizer.encode(pair.prompt).ids
        good_ids = tokenizer.encode(pair.correct).ids
        bad_ids = tokenizer.encode(pair.wrong).ids
        lp_good = _completion_log_prob(model, p_ids, good_ids)
        lp_bad = _completion_log_prob(model, p_ids, bad_ids)
        margin = lp_good - lp_bad
        is_right = margin > 0.0
        margin_sum += margin
        if is_right:
            correct_hits += 1
        top_preds, geom = _observe_prompt(model, tokenizer, p_ids, (good_ids[0], bad_ids[0]), top_k)
        observations.append(
            MinimalPairObservation(
                prompt=pair.prompt,
                correct=pair.correct,
                wrong=pair.wrong,
                is_correct=is_right,
                log_prob_correct=lp_good,
                log_prob_wrong=lp_bad,
                margin=margin,
                top_predictions=top_preds,
                geometry=geom,
            )
        )
    n_pairs = len(pairs)
    return MinimalPairResult(
        category=category,
        num_pairs=n_pairs,
        accuracy=float(correct_hits) / float(n_pairs),
        mean_margin=margin_sum / float(n_pairs),
        observations=observations,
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
        loss = fn.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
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


def evaluate_model_reasoning(
    model: AROLanguageModel | StandardGPTBaseline,
    model_kind: str,
    val_data: torch.Tensor,
    tokenizer: Tokenizer,
    cfg: ReasoningEvalConfig | None = None,
) -> ModelReasoningReport:
    """Run the full Track 2B natural-language reasoning and observability suite on one LM."""
    resolved = cfg if cfg is not None else ReasoningEvalConfig()
    torch.set_num_threads(resolved.num_threads)
    extrap = evaluate_length_extrapolation(model, val_data, resolved)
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
    rev = evaluate_nl_reversal_curse(model, tokenizer, resolved)
    return ModelReasoningReport(
        model_kind=model_kind,
        num_params=sum(p.numel() for p in model.parameters()),
        top_k=resolved.top_k,
        length_extrapolation=extrap,
        minimal_pairs=mp_results,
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
    aro_model, aro_kind = load_lm_checkpoint(aro_ckpt)
    gpt_model, gpt_kind = load_lm_checkpoint(gpt_ckpt)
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
        "1. Length Extrapolation (trained at seq_len=128) — Full PPL / Last-Quarter Tail PPL:",
    ]
    for a_pt, g_pt in zip(aro.length_extrapolation, gpt.length_extrapolation, strict=True):
        lines.append(
            f"   L={a_pt.seq_len:3d}: ARO {a_pt.full_ppl:6.2f} (tail {a_pt.tail_ppl:6.2f}) | "
            + f"GPT {g_pt.full_ppl:6.2f} (tail {g_pt.tail_ppl:6.2f})"
        )
    lines.append("2. Zero-Shot Minimal-Pair Reasoning (Accuracy / Mean Log-Prob Margin):")
    for a_mp, g_mp in zip(aro.minimal_pairs, gpt.minimal_pairs, strict=True):
        lines.append(
            f"   {a_mp.category:<18s} ({a_mp.num_pairs:2d}p): "
            + f"ARO {a_mp.accuracy * 100:5.1f}% ({a_mp.mean_margin:+.2f}) | "
            + f"GPT {g_mp.accuracy * 100:5.1f}% ({g_mp.mean_margin:+.2f})"
        )
    a_r, g_r = aro.nl_reversal, gpt.nl_reversal
    lines.extend(
        [
            f"3. Natural-Language Reversal Curse ({a_r.num_facts} facts, {a_r.steps} fwd-only steps, "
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
    return [
        f"      triangle (d/D_vocab): d(P,right)={geom.dist_to_correct:.3f}, "
        + f"d(P,wrong)={geom.dist_to_wrong:.3f}, d(right,wrong)={geom.dist_correct_to_wrong:.3f}, "
        + f"gap={geom.distance_gap:+.3f}, angle={geom.triangle_angle_deg:.1f}deg, "
        + f"nc_E={geom.non_coincidence_energy:.5f}",
        f"      top attended: {attn_str}",
        f"      bipolar poles: {pole_str}",
    ]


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
        right_obs = [obs for obs in mp.observations if obs.is_correct][:max_per_bucket]
        wrong_obs = [obs for obs in mp.observations if not obs.is_correct][:max_per_bucket]
        lines.append(
            f"\n[{mp.category}] acc={mp.accuracy * 100:.1f}% margin={mp.mean_margin:+.2f} "
            + f"(showing up to {max_per_bucket} RIGHT and {max_per_bucket} WRONG)"
        )
        for label, bucket in (("RIGHT", right_obs), ("WRONG", wrong_obs)):
            for obs in bucket:
                lines.extend(
                    [
                        f"  [{label}] {obs.prompt!r} | right={obs.correct!r} ({obs.log_prob_correct:.2f}) "
                        + f"vs wrong={obs.wrong!r} ({obs.log_prob_wrong:.2f}) | margin={obs.margin:+.2f}",
                        f"      top-{report.top_k}: {_format_pred_list(obs.top_predictions)}",
                        *_format_geom_lines(obs.geometry),
                    ]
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
