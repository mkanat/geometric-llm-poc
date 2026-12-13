"""Independent public bAbI (QA1, QA2, QA3) zero-shot candidate-ranked calibration evaluator.

Implements Codex Section 2 protocol cleanly:
  - Parses official Facebook bAbI v1.2 English test files (`qa1_single-supporting-fact_test.txt`,
    `qa2_two-supporting-facts_test.txt`, `qa3_three-supporting-facts_test.txt`).
  - Preserves original English facts, questions, and answers while stripping line numbers,
    supporting-fact annotations, and prior answer labels from the story context.
  - Scores complete candidate continuations (supporting both single-token answers like
    `" kitchen"` and multi-token answers like `" hallway"`) over the task's answer vocabulary.
  - Reports full-test accuracy, single-token-answer subset accuracy, question-only baseline,
    and most-recent-location baseline, explicitly labeled `zero_shot_candidate_ranked_babi`.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from aro.geometry import work_float_dtype
from aro.models.aro_lm import AROLanguageModel, to_lm_log_probs
from aro.nn_utils import module_device

if TYPE_CHECKING:
    from pathlib import Path

    from tokenizers import Tokenizer

    from aro.models.baselines import StandardGPTBaseline
    from aro.recursive_mediator import RecursiveRunOptions

BENCHMARK_PROTOCOL_LABEL = "zero_shot_candidate_ranked_babi"


@dataclass(frozen=True, slots=True)
class BabiExample:
    """One parsed official bAbI test query with clean facts and zero prior-answer leakage."""

    task_name: str
    story_index: int
    question_index: int
    facts_text: str
    question_text: str
    prompt: str
    answer: str
    answer_vocab: tuple[str, ...]
    is_single_token_answer: bool


@dataclass(frozen=True, slots=True)
class BabiEvalReport:
    """Zero-shot candidate-ranked bAbI calibration report for one model and task."""

    protocol_label: str
    checkpoint_label: str
    task_name: str
    num_examples: int
    num_single_token: int
    full_test_acc: float
    single_token_answer_acc: float
    question_only_acc: float
    most_recent_location_acc: float
    answer_vocab: tuple[str, ...]
    per_example_correct: tuple[bool, ...] = ()


def parse_babi_text(raw_text: str, task_name: str, tokenizer: Tokenizer, *, max_examples: int = 0) -> tuple[BabiExample, ...]:
    """Parse official bAbI task text stripping line numbers, supporting-fact IDs, and prior answers."""
    raw_items: list[tuple[int, int, str, str, str]] = []
    story_facts: list[str] = []
    story_idx = -1
    q_idx = 0

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        space_pos = line.find(" ")
        if space_pos <= 0:
            continue
        line_num = int(line[:space_pos])
        body = line[space_pos + 1 :].strip()
        if line_num == 1:
            story_facts = []
            story_idx += 1
            q_idx = 0
        if "\t" in body:
            parts = body.split("\t")
            question = parts[0].strip()
            answer = parts[1].strip()
            facts_str = " ".join(story_facts)
            raw_items.append((story_idx, q_idx, facts_str, question, answer))
            q_idx += 1
        else:
            story_facts.append(body)

    answer_vocab = tuple(sorted({item[4] for item in raw_items}))
    if max_examples > 0:
        raw_items = raw_items[:max_examples]
    examples: list[BabiExample] = []
    for s_idx, q_i, facts_str, question, answer in raw_items:
        prompt = f"{facts_str} {question}" if facts_str else question
        is_single = len(tokenizer.encode(" " + answer).ids) == 1
        examples.append(
            BabiExample(
                task_name=task_name,
                story_index=s_idx,
                question_index=q_i,
                facts_text=facts_str,
                question_text=question,
                prompt=prompt,
                answer=answer,
                answer_vocab=answer_vocab,
                is_single_token_answer=is_single,
            )
        )
    return tuple(examples)


def load_babi_file(path: Path, task_name: str, tokenizer: Tokenizer, *, max_examples: int = 0) -> tuple[BabiExample, ...]:
    """Load and parse one official bAbI `.txt` file from disk."""
    return parse_babi_text(path.read_text(encoding="utf-8"), task_name, tokenizer, max_examples=max_examples)


def load_babi_jsonl(
    path: Path,
    task_id: int,
    tokenizer: Tokenizer,
    *,
    max_examples: int = 0,
) -> tuple[BabiExample, ...]:
    """Load one official bAbI task (`task_id` in 1..20) from HuggingFace `babi_test.jsonl`."""
    rows: list[tuple[str, str, str]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = cast("dict[str, object]", json.loads(line))
        if int(str(rec["task"])) != task_id:
            continue
        facts = " ".join(str(rec["passage"]).split())
        rows.append((facts, str(rec["question"]).strip(), str(rec["answer"]).strip()))
    vocab = tuple(sorted({r[2] for r in rows}))
    if max_examples > 0:
        rows = rows[:max_examples]
    task_name = f"qa{task_id}"
    return tuple(
        BabiExample(
            task_name=task_name,
            story_index=idx,
            question_index=0,
            facts_text=facts,
            question_text=question,
            prompt=f"{facts} {question}" if facts else question,
            answer=answer,
            answer_vocab=vocab,
            is_single_token_answer=len(tokenizer.encode(" " + answer).ids) == 1,
        )
        for idx, (facts, question, answer) in enumerate(rows)
    )


def sample_stratified_babi(
    examples: tuple[BabiExample, ...],
    count: int = 24,
    *,
    seed: int = 42,
) -> tuple[BabiExample, ...]:
    """Deterministically draw `count` answer-stratified examples while preserving full `answer_vocab`."""
    if count <= 0:
        raise ValueError("count must be >= 1")
    if len(examples) <= count:
        return examples
    rng = random.Random(seed)  # noqa: S311
    buckets: dict[str, list[BabiExample]] = {}
    for ex in examples:
        buckets.setdefault(ex.answer, []).append(ex)
    ordered_keys = sorted(buckets)
    for key in ordered_keys:
        rng.shuffle(buckets[key])
    picked: list[BabiExample] = []
    idx = 0
    while len(picked) < count:
        for key in ordered_keys:
            bucket = buckets[key]
            if idx < len(bucket):
                picked.append(bucket[idx])
                if len(picked) == count:
                    break
        idx += 1
    return tuple(picked)


def _length_sorted_batches(seqs: list[list[int]]) -> list[list[int]]:
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        s_len = len(seqs[idx])
        if cur and (len(cur) >= 32 or (len(cur) + 1) * s_len > 4096 or s_len > 768):
            batches.append(cur)
            cur = []
        cur.append(idx)
    batches.append(cur)
    return batches


@torch.no_grad()
def _forward_log_probs_batch(
    model: AROLanguageModel | StandardGPTBaseline,
    seqs: list[list[int]],
    options: RecursiveRunOptions | None,
) -> torch.Tensor:
    dev = module_device(model)
    max_len = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), max_len), dtype=torch.long, device=dev)
    for row, s in enumerate(seqs):
        ids[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
    if isinstance(model, AROLanguageModel):
        return to_lm_log_probs(
            model.forward(ids, recursive_options=options), already_log_probs=model.outputs_log_probs
        )
    raw_logits = model.forward(ids)
    return torch.log_softmax(raw_logits.to(work_float_dtype(raw_logits.dtype)), dim=-1)


def _most_recent_candidate(facts_text: str, candidates: tuple[str, ...]) -> str:
    words = [m.group(0).lower() for m in re.finditer(r"[A-Za-z]+", facts_text)]
    best_cand = candidates[0]
    best_pos = -1
    for cand in candidates:
        c_lo = cand.lower()
        for pos, w in enumerate(words):
            if w == c_lo and pos > best_pos:
                best_pos = pos
                best_cand = cand
    return best_cand


def _rank_unique_texts(
    model: AROLanguageModel | StandardGPTBaseline,
    texts: list[str],
    cand_id_map: dict[str, list[int]],
    tokenizer: Tokenizer,
    options: RecursiveRunOptions | None,
) -> dict[str, str]:
    uniq = list(dict.fromkeys(texts))
    p_seqs = [[int(i) for i in tokenizer.encode(t).ids] for t in uniq]
    scores: list[dict[str, float]] = [{} for _ in uniq]
    single_cands = [(c, ids[0]) for c, ids in cand_id_map.items() if len(ids) == 1]
    if single_cands:
        for batch_idx in _length_sorted_batches(p_seqs):
            lps = _forward_log_probs_batch(model, [p_seqs[i] for i in batch_idx], options)
            for r_i, u_i in enumerate(batch_idx):
                last_lp = lps[(r_i, len(p_seqs[u_i]) - 1)]
                for cand, cid in single_cands:
                    scores[u_i][cand] = float(last_lp[cid].item())
    for cand, c_ids in cand_id_map.items():
        if len(c_ids) <= 1:
            continue
        ext_seqs = [p + c_ids[:-1] for p in p_seqs]
        for batch_idx in _length_sorted_batches(ext_seqs):
            lps = _forward_log_probs_batch(model, [ext_seqs[i] for i in batch_idx], options)
            for r_i, u_i in enumerate(batch_idx):
                p_len = len(p_seqs[u_i])
                scores[u_i][cand] = sum(
                    float(lps[(r_i, p_len - 1 + s_i, tid)].item()) for s_i, tid in enumerate(c_ids)
                )
    return {
        txt: max(cand_id_map, key=lambda c, sc=sc_map: sc[c])
        for txt, sc_map in zip(uniq, scores, strict=True)
    }


@torch.no_grad()
def evaluate_babi_examples(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    examples: tuple[BabiExample, ...],
    *,
    checkpoint_label: str,
    options: RecursiveRunOptions | None = None,
) -> BabiEvalReport:
    """Evaluate zero-shot candidate-ranked bAbI accuracy with question-only and recency baselines."""
    if not examples:
        raise ValueError("examples must be non-empty")
    _ = model.eval()
    vocab = examples[0].answer_vocab
    cand_id_map = {cand: [int(i) for i in tokenizer.encode(" " + cand).ids] for cand in vocab}
    prompt_preds = _rank_unique_texts(
        model, [ex.prompt for ex in examples], cand_id_map, tokenizer, options
    )
    q_preds = _rank_unique_texts(
        model, [ex.question_text for ex in examples], cand_id_map, tokenizer, options
    )

    n_ok = n_single_tot = n_single_ok = n_q_only = n_recent = 0
    per_ok: list[bool] = []
    for ex in examples:
        ok = prompt_preds[ex.prompt] == ex.answer
        per_ok.append(ok)
        n_ok += int(ok)
        if ex.is_single_token_answer:
            n_single_tot += 1
            n_single_ok += int(ok)
        if q_preds[ex.question_text] == ex.answer:
            n_q_only += 1
        if _most_recent_candidate(ex.facts_text, vocab) == ex.answer:
            n_recent += 1

    n_all = float(len(examples))
    return BabiEvalReport(
        protocol_label=BENCHMARK_PROTOCOL_LABEL,
        checkpoint_label=checkpoint_label,
        task_name=examples[0].task_name,
        num_examples=len(examples),
        num_single_token=n_single_tot,
        full_test_acc=float(n_ok) / n_all,
        single_token_answer_acc=float(n_single_ok) / float(max(1, n_single_tot)),
        question_only_acc=float(n_q_only) / n_all,
        most_recent_location_acc=float(n_recent) / n_all,
        answer_vocab=vocab,
        per_example_correct=tuple(per_ok),
    )
