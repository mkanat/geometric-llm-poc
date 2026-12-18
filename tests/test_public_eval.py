"""Unit tests for aro.train.public_eval."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train import public_eval as pe

if TYPE_CHECKING:
    from pathlib import Path


def _tiny_byte_tokenizer() -> Tokenizer:
    vocab = {chr(i): i for i in range(128)}
    vocab["th"] = 128
    vocab["the"] = 129
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("t", "h"), ("th", "e")]))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    return tok


def _tiny_aro_model(vocab_size: int = 160) -> AROLanguageModel:
    _ = torch.Generator().manual_seed(7)
    cfg = AROLMConfig(
        vocab_size=vocab_size,
        max_seq_len=64,
        n_layers=2,
        scalar_dim=32,
        scalar_ffn_hidden_dims=(64, 64),
        n_heads=2,
        scalar_metric_head_dims=(8, 8),
        num_channels=2,
        spatial_dim=8,
        emergent_frame_dim=8,
        emergent_frame_method="qr",
        scalar_separate_qk=True,
        time_ruler_mode="rational_subquad",
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        readout_log2_power=4,
        scalar_ffn_activation="rational_silu",
        use_witness=True,
        witness_match_channels=1,
        witness_hops=1,
        projection_precision="fp32",
    )
    return AROLanguageModel(cfg).float().eval()


def test_encode_continuation_span_handles_bpe_boundary_merge() -> None:
    vocab = {chr(i): i for i in range(128)}
    vocab["ab"] = 128
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("a", "b")]))
    full_ids, start = pe.encode_continuation_span(tok, "xa", "bc")
    assert full_ids == [ord("x"), 128, ord("c")]
    assert start == 1


def test_batched_score_token_spans_matches_serial_batch1() -> None:
    model = _tiny_aro_model(vocab_size=160)
    spans = [
        ([1, 2, 3, 4, 5], 3),
        ([10, 11, 12, 13, 14, 15, 16, 17, 18], 5),
        ([20, 21, 22], 2),
        ([30, 31, 32, 33, 34, 35, 36], 4),
    ]
    batched_lp, batched_ex = pe.score_token_spans(model, spans, max_batch_tokens=20, max_batch_size=3)
    serial_lp, serial_ex = pe.score_token_spans(model, spans, max_batch_tokens=100, max_batch_size=1)
    assert batched_ex == serial_ex
    for a, b in zip(batched_lp, serial_lp, strict=True):
        assert math.isclose(a, b, rel_tol=0.0, abs_tol=1e-5)


def test_evaluate_choice_task_raw_vs_byte_normalized_and_bpb() -> None:
    tok = _tiny_byte_tokenizer()
    model = _tiny_aro_model(vocab_size=160)
    examples = [
        pe.ChoiceExample(prompt="hello", choices=(" a", " longer answer"), answer=0),
        pe.ChoiceExample(prompt="world", choices=(" x", " yz"), answer=1),
    ]
    out = pe.evaluate_choice_task(model, tok, examples)
    assert out["n_examples"] == 2
    assert 0.0 <= cast("float", out["acc"]) <= 1.0
    assert 0.0 <= cast("float", out["acc_norm"]) <= 1.0
    gold_bytes = cast("int", out["gold_utf8_bytes"])
    assert gold_bytes == len(b" a") + len(b" yz")
    gold_nll = cast("float", out["gold_nll"])
    gold_tokens = cast("int", out["gold_tokens"])
    expected_bpb = (gold_nll * gold_tokens) / (math.log(2.0) * gold_bytes)
    assert math.isclose(cast("float", out["gold_bpb"]), expected_bpb, rel_tol=1e-12)


def test_evaluate_lambada_exact_math() -> None:
    tok = _tiny_byte_tokenizer()
    model = _tiny_aro_model(vocab_size=160)
    examples = [
        pe.LambadaExample(prompt="the quick brown", target=" fox"),
        pe.LambadaExample(prompt="a small", target=" cat"),
    ]
    out = pe.evaluate_lambada(model, tok, examples)
    assert out["n_examples"] == 2
    assert 0.0 <= cast("float", out["acc"]) <= 1.0
    assert out["target_utf8_bytes"] == len(b" fox") + len(b" cat")
    assert math.isclose(cast("float", out["word_ppl"]), math.exp(cast("float", out["word_nll"])), rel_tol=1e-12)
    assert math.isclose(cast("float", out["token_ppl"]), math.exp(cast("float", out["token_nll"])), rel_tol=1e-12)


def test_evaluate_long_lm_texts_paired_lengths() -> None:
    tok = _tiny_byte_tokenizer()
    model = _tiny_aro_model(vocab_size=160)
    texts = [
        "the quick brown fox jumps over the lazy dog again and again " * 4,
        "a small cat sat quietly on the mat watching the rain fall down " * 4,
    ]
    out = pe.evaluate_long_lm_texts(model, tok, texts, lengths=(16, 32), tail_tokens=8)
    assert out["n_docs"] == 2
    assert out["total_targets"] == 16
    lengths = cast("dict[str, dict[str, float]]", out["lengths"])
    assert set(lengths.keys()) == {"16", "32"}
    for metrics in lengths.values():
        assert metrics["nll_on"] > 0.0
        assert metrics["bpb_on"] > 0.0
        assert math.isclose(metrics["delta_witness_nll"], metrics["nll_off"] - metrics["nll_on"], abs_tol=1e-12)


def test_load_strict_fp32_master_verifies_sha(tmp_path: Path) -> None:
    model = _tiny_aro_model(vocab_size=160)
    ckpt_path = tmp_path / "master.pt"
    torch.save({"model_cfg": asdict(model.cfg), "state_dict": model.state_dict()}, ckpt_path)
    good_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    loaded, meta = pe.load_strict_fp32_master(ckpt_path, good_sha, torch.device("cpu"))
    assert meta["checkpoint_sha256"] == good_sha
    assert meta["vocab_size"] == 160
    assert loaded.cfg.projection_precision == "fp32"
    with pytest.raises(ValueError, match="SHA mismatch"):
        _ = pe.load_strict_fp32_master(ckpt_path, "0" * 64, torch.device("cpu"))
