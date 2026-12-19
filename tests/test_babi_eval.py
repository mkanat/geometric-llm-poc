"""Tests for official zero-shot candidate-ranked bAbI (QA1-QA3) parser and evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tokenizers import Tokenizer

from aro.data.babi_eval import (
    evaluate_babi_examples,
    load_babi_file,
    load_babi_jsonl,
    parse_babi_text,
    sample_stratified_babi,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
from aro.models.baselines import GPTConfig, StandardGPTBaseline

if TYPE_CHECKING:
    from aro.data.babi_eval import BabiExample

_TOKENIZER_PATH = str(Path(__file__).parent / "testdata" / "tokenizer.json")

_SAMPLE_BABI = """
1 Mary moved to the kitchen.
2 John went to the garden.
3 Where is Mary?\tkitchen\t1
4 Where is John?\tgarden\t2
5 Mary journeyed to the hallway.
6 Where is Mary?\thallway\t5

malformedline
1 Sandra travelled to the supercalifragilistic.
2 Where is Sandra?\tsupercalifragilistic\t1
"""


def _tiny_models(vocab_size: int) -> tuple[AROLanguageModel, StandardGPTBaseline]:
    _ = torch.default_generator.manual_seed(0)
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab_size,
            spatial_dim=4,
            num_channels=8,
            n_layers=1,
            n_heads=2,
            scalar_dim=0,
            max_seq_len=128,
            readout_mode="alg_gap",
            attn_kernel="algebraic",
            gate_mode="algebraic",
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
        )
    )
    gpt = StandardGPTBaseline(
        GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=128,
            d_model=16,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
        )
    )
    _ = aro.eval()
    _ = gpt.eval()
    return aro, gpt


def test_parse_and_load_babi_text_and_jsonl(tmp_path: Path) -> None:
    tok = Tokenizer.from_file(_TOKENIZER_PATH)
    exs = parse_babi_text(_SAMPLE_BABI, "qa1", tok)
    assert len(exs) == 4
    # No prior answer or line numbers leaked into third question's story facts
    assert "Where is Mary?" not in exs[2].facts_text
    assert "\t" not in exs[2].facts_text
    assert (
        exs[2].facts_text
        == "Mary moved to the kitchen. John went to the garden. Mary journeyed to the hallway."
    )
    assert exs[0].is_single_token_answer is True
    assert exs[3].is_single_token_answer is False

    # max_examples truncation preserves full answer_vocab
    exs_cut = parse_babi_text(_SAMPLE_BABI, "qa1", tok, max_examples=2)
    assert len(exs_cut) == 2
    assert exs_cut[0].answer_vocab == exs[0].answer_vocab

    # Stratified subsampling preserves full answer_vocab and covers edge cases
    with pytest.raises(ValueError, match="count must be >= 1"):
        _ = sample_stratified_babi(exs, count=0)
    assert sample_stratified_babi(exs, count=10) == exs
    pool = exs + exs[2:4] + exs[2:3]
    exs_strat = sample_stratified_babi(pool, count=5, seed=7)
    assert len(exs_strat) == 5
    # Round-robin over answers: every answer is drawn before any answer is drawn twice.
    assert {e.answer for e in exs_strat[:4]} == {e.answer for e in exs}
    assert all(e in pool for e in exs_strat)
    assert sample_stratified_babi(pool, count=5, seed=7) == exs_strat

    # File loader
    txt_file = tmp_path / "qa1_test.txt"
    _ = txt_file.write_text(_SAMPLE_BABI, encoding="utf-8")
    loaded = load_babi_file(txt_file, "qa1", tok)
    assert loaded == exs

    # JSONL loader (covers blank lines, other tasks skipped, max_examples break, and no-break)
    jsonl_file = tmp_path / "babi_test.jsonl"
    rows = [
        json.dumps(
            {
                "task": 2,
                "passage": "Ignore me.",
                "question": "Where?",
                "answer": "kitchen",
            }
        ),
        "",
        json.dumps(
            {
                "task": 1,
                "passage": "Mary went to the kitchen.",
                "question": "Where is Mary?",
                "answer": "kitchen",
            }
        ),
        json.dumps(
            {
                "task": 1,
                "passage": "",
                "question": "Where is John?",
                "answer": "supercalifragilistic",
            }
        ),
        json.dumps(
            {
                "task": 1,
                "passage": "John went to the garden.",
                "question": "Where is John?",
                "answer": "garden",
            }
        ),
    ]
    _ = jsonl_file.write_text("\n".join(rows), encoding="utf-8")
    j_all = load_babi_jsonl(jsonl_file, 1, tok)
    assert len(j_all) == 3
    assert j_all[1].prompt == "Where is John?"
    j_cut = load_babi_jsonl(jsonl_file, 1, tok, max_examples=2)
    assert len(j_cut) == 2
    assert j_cut[0].answer_vocab == j_all[0].answer_vocab


def _direct_predictions(
    model: AROLanguageModel | StandardGPTBaseline,
    tok: Tokenizer,
    exs: tuple[BabiExample, ...],
) -> tuple[bool, ...]:
    """Rank each candidate by the summed log-prob of its full continuation, one prompt at a time."""
    out: list[bool] = []
    for ex in exs:
        p_ids = tok.encode(ex.prompt).ids
        scores: dict[str, float] = {}
        for cand in ex.answer_vocab:
            c_ids = tok.encode(" " + cand).ids
            with torch.no_grad():
                raw = model.forward(torch.tensor([p_ids + c_ids[:-1]]))
            lp = (
                to_lm_log_probs(raw, already_log_probs=model.outputs_log_probs)
                if isinstance(model, AROLanguageModel)
                else torch.log_softmax(raw.double(), dim=-1)
            )[0]
            scores[cand] = sum(
                float(lp[(len(p_ids) - 1 + i, t)]) for i, t in enumerate(c_ids)
            )
        out.append(max(scores, key=lambda c: scores[c]) == ex.answer)
    return tuple(out)


def test_evaluate_babi_examples_matches_direct_candidate_ranking() -> None:
    tok = Tokenizer.from_file(_TOKENIZER_PATH)
    aro, gpt = _tiny_models(tok.get_vocab_size())
    exs = parse_babi_text(_SAMPLE_BABI, "qa1", tok)
    assert any(e.is_single_token_answer for e in exs)
    assert not all(e.is_single_token_answer for e in exs)

    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_babi_examples(aro, tok, (), checkpoint_label="aro")

    for model in (aro, gpt):
        rep = evaluate_babi_examples(model, tok, exs, checkpoint_label="m")
        assert rep.per_example_correct == _direct_predictions(model, tok, exs)
        assert rep.full_test_acc == pytest.approx(
            sum(rep.per_example_correct) / len(exs)
        )
        single = [
            ok
            for ok, e in zip(rep.per_example_correct, exs, strict=True)
            if e.is_single_token_answer
        ]
        assert rep.num_single_token == len(single)
        assert rep.single_token_answer_acc == pytest.approx(sum(single) / len(single))
        # The most recently mentioned candidate is wrong only for the first question.
        assert rep.most_recent_location_acc == pytest.approx(0.75)

    # A vocabulary of only multi-token answers is ranked by full continuations alone.
    mt_exs = parse_babi_text(
        "1 Sandra travelled to the supercalifragilistic.\n2 Where is Sandra?\tsupercalifragilistic\t1\n",
        "qa1",
        tok,
    )
    mt_rep = evaluate_babi_examples(aro, tok, mt_exs, checkpoint_label="aro_mt")
    assert mt_rep.num_single_token == 0
    assert mt_rep.full_test_acc == pytest.approx(1.0)


def test_evaluate_babi_examples_splits_large_batches_consistently() -> None:
    tok = Tokenizer.from_file(_TOKENIZER_PATH)
    _, gpt = _tiny_models(tok.get_vocab_size())
    many = "\n".join(
        f"1 Mary moved {i} times to the {'kitchen' if i % 2 else 'garden'}.\n"
        + f"2 Where is Mary?\t{'kitchen' if i % 2 else 'garden'}\t1"
        for i in range(35)
    )
    exs = parse_babi_text(many, "qa1", tok)
    rep = evaluate_babi_examples(gpt, tok, exs, checkpoint_label="many")
    assert rep.num_examples == 35
    assert rep.per_example_correct == _direct_predictions(gpt, tok, exs)
