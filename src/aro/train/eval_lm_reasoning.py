"""Track 2B: Natural-Language Reasoning, Length Extrapolation & Reversal Curse Eval.

Evaluates trained `AROLanguageModel` and `StandardGPTBaseline` checkpoints head-to-head
beyond in-distribution validation perplexity:
  1. Length Extrapolation (secs. 18-19 Straight Time Ruler vs. RoPE) at 0.5x..4x train length.
  2. Zero-Shot Natural-Language Minimal-Pair Reasoning (Contradiction, Multi-Hop Transitivity,
     Entity Binding under Distractors, and Asymmetric Role Comprehension).
  3. Controlled Natural-Language Reversal Curse Fine-Tuning Probe (sec. 7, sec. 20.2).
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
from aro.nn_utils import backward_loss, seed_all, step_optimizer
from aro.train.train_lm import load_token_tensor, sample_lm_batch

if TYPE_CHECKING:
    from pathlib import Path

    from aro.models.aro_lm import AROLanguageModel
    from aro.models.baselines import StandardGPTBaseline


@dataclass(frozen=True, slots=True)
class MinimalPair:
    """One natural-language minimal pair `(prompt, correct_cont, wrong_cont)`."""

    prompt: str
    correct: str
    wrong: str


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
    """Zero-shot minimal-pair accuracy and log-probability margin for one reasoning category."""

    category: str
    num_pairs: int
    accuracy: float
    mean_margin: float


@dataclass(frozen=True, slots=True)
class NLReversalResult:
    """Controlled natural-language Reversal Curse fine-tuning probe results."""

    num_facts: int
    steps: int
    forward_acc: float
    reverse_acc: float
    reverse_mean_rank: float


@dataclass(frozen=True, slots=True)
class ModelReasoningReport:
    """Complete Track 2B reasoning and extrapolation report for one LM checkpoint."""

    model_kind: str
    num_params: int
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
            pairs.append(
                MinimalPair(
                    prompt=f"{ctx} {name} looked at the {obj}. The {obj} was",
                    correct=f" {color}",
                    wrong=f" {wrong_color}",
                )
            )
            wrong_obj = entities[(idx + 2) % len(entities)][2]
            pairs.append(
                MinimalPair(
                    prompt=f"{ctx} {name} wanted to play with the {color}",
                    correct=f" {obj}",
                    wrong=f" {wrong_obj}",
                )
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
) -> MinimalPairResult:
    """Evaluate zero-shot minimal-pair accuracy and mean log-probability margin."""
    _ = model.eval()
    correct_hits = 0
    margin_sum = 0.0
    for pair in pairs:
        p_ids = tokenizer.encode(pair.prompt).ids
        lp_good = _completion_log_prob(model, p_ids, tokenizer.encode(pair.correct).ids)
        lp_bad = _completion_log_prob(model, p_ids, tokenizer.encode(pair.wrong).ids)
        margin = lp_good - lp_bad
        margin_sum += margin
        if margin > 0.0:
            correct_hits += 1
    n_pairs = len(pairs)
    return MinimalPairResult(
        category=category,
        num_pairs=n_pairs,
        accuracy=float(correct_hits) / float(n_pairs),
        mean_margin=margin_sum / float(n_pairs),
    )


def _score_fact_recall(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    facts: list[tuple[str, str]],
    candidate_ids: list[int],
    *,
    reverse: bool,
) -> tuple[float, float]:
    """Return `(top1_acc, mean_rank)` over `candidate_ids` for forward or reverse fact prompts."""
    _ = model.eval()
    hits = 0
    rank_sum = 0.0
    with torch.no_grad():
        for src, dst in facts:
            query, target = (dst, src) if reverse else (src, dst)
            prompt_ids = tokenizer.encode(f"{query} is the best friend of").ids
            target_id = tokenizer.encode(f" {target}").ids[0]
            logits = model.forward(torch.tensor([prompt_ids], dtype=torch.long))[(0, -1)]
            cand_scores = [(float(logits[cid].item()), cid) for cid in candidate_ids]
            cand_scores.sort(reverse=True)
            ordered_ids = [cid for _, cid in cand_scores]
            rank = ordered_ids.index(target_id) + 1
            rank_sum += float(rank)
            if rank == 1:
                hits += 1
    n_facts = float(len(facts))
    return float(hits) / n_facts, rank_sum / n_facts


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

    fwd_acc, _ = _score_fact_recall(cloned, tokenizer, facts, candidate_ids, reverse=False)
    rev_acc, rev_rank = _score_fact_recall(cloned, tokenizer, facts, candidate_ids, reverse=True)
    return NLReversalResult(
        num_facts=len(facts),
        steps=cfg.reversal_steps,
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
    """Run the full Track 2B natural-language reasoning and extrapolation suite on one LM."""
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
        evaluate_minimal_pairs(model, tokenizer, name, pairs) for name, pairs in mp_categories
    ]
    rev = evaluate_nl_reversal_curse(model, tokenizer, resolved)
    return ModelReasoningReport(
        model_kind=model_kind,
        num_params=sum(p.numel() for p in model.parameters()),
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
        + f"(ARO {aro.num_params:,}p vs GPT {gpt.num_params:,}p) ===",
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
