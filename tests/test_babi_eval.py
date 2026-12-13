"""Tests for official zero-shot candidate-ranked bAbI (QA1-QA3) parser and evaluator."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from tokenizers import Tokenizer

from aro.data.babi_eval import (
    BENCHMARK_PROTOCOL_LABEL,
    evaluate_babi_examples,
    load_babi_file,
    load_babi_jsonl,
    parse_babi_text,
    sample_stratified_babi,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline

if TYPE_CHECKING:
    from pathlib import Path

_TOKENIZER_PATH = "/home/mkanat/projects/ai/data/tokenizer.json"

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
        GPTConfig(vocab_size=vocab_size, max_seq_len=128, d_model=16, n_layers=1, n_heads=2, ffn_mult=2)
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
    assert exs[2].facts_text == "Mary moved to the kitchen. John went to the garden. Mary journeyed to the hallway."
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
    exs_strat = sample_stratified_babi(exs + exs[2:4], count=5, seed=7)
    assert len(exs_strat) == 5
    assert exs_strat[0].answer_vocab == exs[0].answer_vocab
    exs_strat2 = sample_stratified_babi(exs + exs[2:4] + exs[2:3], count=6, seed=7)
    assert len(exs_strat2) == 6

    # File loader
    txt_file = tmp_path / "qa1_test.txt"
    _ = txt_file.write_text(_SAMPLE_BABI, encoding="utf-8")
    loaded = load_babi_file(txt_file, "qa1", tok)
    assert loaded == exs

    # JSONL loader (covers blank lines, other tasks skipped, max_examples break, and no-break)
    jsonl_file = tmp_path / "babi_test.jsonl"
    rows = [
        json.dumps({"task": 2, "passage": "Ignore me.", "question": "Where?", "answer": "kitchen"}),
        "",
        json.dumps({"task": 1, "passage": "Mary went to the kitchen.", "question": "Where is Mary?", "answer": "kitchen"}),
        json.dumps({"task": 1, "passage": "", "question": "Where is John?", "answer": "supercalifragilistic"}),
        json.dumps({"task": 1, "passage": "John went to the garden.", "question": "Where is John?", "answer": "garden"}),
    ]
    _ = jsonl_file.write_text("\n".join(rows), encoding="utf-8")
    j_all = load_babi_jsonl(jsonl_file, 1, tok)
    assert len(j_all) == 3
    assert j_all[1].prompt == "Where is John?"
    j_cut = load_babi_jsonl(jsonl_file, 1, tok, max_examples=2)
    assert len(j_cut) == 2
    assert j_cut[0].answer_vocab == j_all[0].answer_vocab


def test_evaluate_babi_examples_aro_and_gpt() -> None:
    tok = Tokenizer.from_file(_TOKENIZER_PATH)
    aro, gpt = _tiny_models(tok.get_vocab_size())
    exs = parse_babi_text(_SAMPLE_BABI, "qa1", tok)

    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_babi_examples(aro, tok, (), checkpoint_label="aro")

    r_aro = evaluate_babi_examples(aro, tok, exs, checkpoint_label="aro_test")
    assert r_aro.protocol_label == BENCHMARK_PROTOCOL_LABEL
    # Multi-token-only candidate vocabulary branch
    mt_exs = parse_babi_text(
        "1 Sandra travelled to the supercalifragilistic.\n2 Where is Sandra?\tsupercalifragilistic\t1\n",
        "qa1",
        tok,
    )
    assert evaluate_babi_examples(aro, tok, mt_exs, checkpoint_label="aro_mt").num_examples == 1
    assert r_aro.task_name == "qa1"
    assert r_aro.num_examples == 4
    assert r_aro.num_single_token < 4
    assert 0.0 <= r_aro.full_test_acc <= 1.0
    assert 0.0 <= r_aro.single_token_answer_acc <= 1.0
    assert 0.0 <= r_aro.question_only_acc <= 1.0
    assert 0.0 <= r_aro.most_recent_location_acc <= 1.0

    r_gpt = evaluate_babi_examples(gpt, tok, exs, checkpoint_label="gpt_test")
    assert r_gpt.protocol_label == BENCHMARK_PROTOCOL_LABEL
    assert r_gpt.num_examples == 4
    # Verify exact batched vs. single-example parity and multi-batch splitting (>32 unique prompts)
    single_ok = tuple(
        evaluate_babi_examples(aro, tok, (e,), checkpoint_label="one").per_example_correct[0] for e in exs
    )
    assert r_aro.per_example_correct == single_ok
    many = "\n".join(f"1 Mary moved {i} times to the kitchen.\n2 Where is Mary?\tkitchen\t1" for i in range(35))
    r_many = evaluate_babi_examples(gpt, tok, parse_babi_text(many, "qa1", tok), checkpoint_label="many")
    assert r_many.num_examples == 35
