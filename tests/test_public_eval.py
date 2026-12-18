"""Unit tests for aro.train.public_eval."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train import public_eval as pe

if TYPE_CHECKING:
    from pathlib import Path


_score_single_task = pe._score_single_task  # pyright: ignore[reportPrivateUsage]
_TASK_FETCHERS = pe._TASK_FETCHERS  # pyright: ignore[reportPrivateUsage]
_load_or_cache_task = pe._load_or_cache_task  # pyright: ignore[reportPrivateUsage]
_load_pg19 = pe._load_pg19  # pyright: ignore[reportPrivateUsage]


def _tiny_byte_tokenizer() -> Tokenizer:
    vocab = {chr(i): i for i in range(128)}
    vocab["th"] = 128
    vocab["the"] = 129
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("t", "h"), ("th", "e")]))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    return tok


def _tiny_aro_model(vocab_size: int = 160) -> AROLanguageModel:
    _ = torch.default_generator.manual_seed(7)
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
    assert model.cfg.use_witness
    assert model.token_emb.device.type == "cpu"
    assert model.frame_contrasts.dtype == model.token_emb.dtype == torch.float32
    spans = [
        ([1, 2, 3, 4, 5], 3),
        ([10, 11, 12, 13, 14, 15, 16, 17, 18], 5),
        ([20, 21, 22], 2),
        ([30, 31, 32, 33, 34, 35, 36], 4),
    ]
    batched_lp, batched_ex = pe.score_token_spans(
        model, spans, max_batch_tokens=100, max_batch_size=4
    )
    serial_lp, serial_ex = pe.score_token_spans(
        model, spans, max_batch_tokens=100, max_batch_size=1
    )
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
    assert math.isclose(
        cast("float", out["word_ppl"]),
        math.exp(cast("float", out["word_nll"])),
        rel_tol=1e-12,
    )
    assert math.isclose(
        cast("float", out["token_ppl"]),
        math.exp(cast("float", out["token_nll"])),
        rel_tol=1e-12,
    )


def test_evaluate_long_lm_texts_paired_lengths() -> None:
    tok = _byte_level()
    model = _tiny_aro_model(vocab_size=256)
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
        assert math.isclose(
            metrics["delta_witness_nll"],
            metrics["nll_off"] - metrics["nll_on"],
            abs_tol=1e-12,
        )


def test_load_strict_fp32_master_verifies_sha(tmp_path: Path) -> None:
    model = _tiny_aro_model(vocab_size=160)
    ckpt_path = tmp_path / "master.pt"
    torch.save(
        {"model_cfg": asdict(model.cfg), "state_dict": model.state_dict()}, ckpt_path
    )
    good_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    loaded, meta = pe.load_strict_fp32_master(ckpt_path, good_sha, torch.device("cpu"))
    assert meta["checkpoint_sha256"] == good_sha
    assert meta["vocab_size"] == 160
    assert loaded.cfg.projection_precision == "fp32"
    with pytest.raises(ValueError, match="SHA mismatch"):
        _ = pe.load_strict_fp32_master(ckpt_path, "0" * 64, torch.device("cpu"))


def _byte_level() -> Tokenizer:
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return tok


def test_long_split_utf8_and_matched_targets() -> None:
    tok = _byte_level()
    model = _tiny_aro_model(256)
    text = "abcéz"
    out = pe.evaluate_long_lm_texts(model, tok, [text], lengths=(2, 4), tail_tokens=2)
    assert out["total_utf8_bytes"] == 2
    ids = tok.encode(text).ids
    for length, metrics in cast("dict[str,dict[str,float]]", out["lengths"]).items():
        sums, _ = pe.score_token_spans(
            model, [(ids[-(int(length) + 2) :], int(length))]
        )
        assert math.isclose(metrics["nll_on"], -sums[0] / 2, abs_tol=1e-5)
        for mode in ("on", "off"):
            nll = metrics[f"nll_{mode}"]
            assert metrics[f"bpb_{mode}"] == nll / math.log(2)
            assert metrics[f"ppl_{mode}"] == math.exp(nll)


def test_single_token_merge_and_space() -> None:
    tok = Tokenizer(
        models.BPE(
            vocab={"a": 0, "b": 1, "ab": 2, " ": 3, " b": 4},
            merges=[("a", "b"), (" ", "b")],
        )
    )
    assert pe.encode_continuation_span(tok, "aa", "b") == ([0, 2], 1)
    assert pe.encode_continuation_span(tok, "a", " b") == ([0, 4], 1)
    assert pe.encode_continuation_span(tok, "a ", "b") == ([0, 4], 1)
    with pytest.raises(ValueError, match="preceding"):
        _ = pe.encode_continuation_span(tok, "a", "b")
    for target in ("", "x"):
        with pytest.raises(ValueError, match="continuation"):
            _ = pe.encode_continuation_span(tok, "a", target)


def test_wino_suffix_only(monkeypatch: pytest.MonkeyPatch) -> None:
    row = {
        "sentence": "_ went home.",
        "option1": "Jo",
        "option2": "Alexander",
        "answer": "2",
    }
    monkeypatch.setattr(pe, "_hf_load_dataset", Mock(return_value=[row]))
    items = _TASK_FETCHERS["winogrande"]()
    tok = _byte_level()
    model = _tiny_aro_model(256)
    result = _score_single_task(model, tok, "winogrande", items)
    suffix = " went home."
    scores, _ = pe.score_token_spans(
        model,
        [(tok.encode(name + suffix).ids, len(name)) for name in ("Jo", "Alexander")],
        max_batch_size=1,
    )
    assert result["gold_utf8_bytes"] == result["gold_tokens"] == len(suffix)
    assert result["acc"] == result["acc_norm"] == int(scores[1] > scores[0])
    assert math.isclose(
        cast("float", result["gold_nll"]), -scores[1] / len(suffix), abs_tol=1e-5
    )


def test_byte_normalization_and_word_match(monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _byte_level()
    model = _tiny_aro_model(256)
    monkeypatch.setattr(
        pe, "score_token_spans", Mock(return_value=([-2.0, -2.5], [True, False]))
    )
    result = pe.evaluate_choice_task(
        model, tok, [pe.ChoiceExample("Q", (" x", " é"), 1)]
    )
    assert result["acc"] == 0
    assert result["acc_norm"] == 1
    assert result["gold_bpb"] == pytest.approx(2.5 / (3 * math.log(2)))
    out = pe.evaluate_lambada(
        model, tok, [pe.LambadaExample("a", " x"), pe.LambadaExample("b", " é")]
    )
    assert out["acc"] == pytest.approx(0.5)
    assert out["word_ppl"] == math.exp(4.5 / 2)
    assert out["token_ppl"] == math.exp(4.5 / 5)
    assert out["bpb"] == pytest.approx(4.5 / (5 * math.log(2)))


def test_cache_commit_and_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [{"text": "book"}]
    path = tmp_path / "wikitext103.json"
    commits: list[str] = []

    class Volume:
        @staticmethod
        def commit() -> None:
            commits.append(path.read_text())

    monkeypatch.setattr(pe, "runs_vol", Volume())
    monkeypatch.setitem(_TASK_FETCHERS, "wikitext103", lambda: items)
    for _ in range(2):
        assert _load_or_cache_task("wikitext103", tmp_path) == (
            items,
            pe.stable_digest(items),
        )
    assert len(commits) == 1
    _ = path.write_text(commits[0].replace("book", "bad"))
    with pytest.raises(ValueError, match="corrupt"):
        _ = _load_or_cache_task("wikitext103", tmp_path)


def test_legacy_and_invalid_master(tmp_path: Path) -> None:
    model = _tiny_aro_model(173)
    cfg = asdict(model.cfg)
    del cfg["legacy_frame_sqrt"]
    path = tmp_path / "legacy.pt"
    state = model.state_dict()
    torch.save({"model_cfg": cfg, "state_dict": state}, path)
    loaded, _ = pe.load_strict_fp32_master(path, "", torch.device("cpu"))
    assert loaded.cfg.legacy_frame_sqrt
    assert loaded.frame_contrasts.dtype == torch.float32
    state["frame_contrasts"] = torch.zeros_like(model.frame_contrasts)
    torch.save({"model_cfg": cfg, "state_dict": state}, path)
    with pytest.raises(ValueError, match="frame_contrasts"):
        _ = pe.load_strict_fp32_master(path, "", torch.device("cpu"))
    del state["frame_contrasts"]
    state["token_emb"] = model.token_emb.to(torch.float16)
    torch.save({"model_cfg": cfg, "state_dict": state}, path)
    with pytest.raises(ValueError, match="non-FP32"):
        _ = pe.load_strict_fp32_master(path, "", torch.device("cpu"))


def test_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = Mock(return_value=[{"text": "A word café"}])
    monkeypatch.setattr(pe, "_hf_load_dataset", loader)
    assert _TASK_FETCHERS["lambada_openai"]() == [
        {"prompt": "A word", "target": " café"}
    ]
    loader.assert_called_once_with("EleutherAI/lambada_openai", "default", split="test")
    loader.return_value = [
        {
            "support": "",
            "question": "Why?",
            "correct_answer": "yes",
            "distractor1": "a",
            "distractor2": "b",
            "distractor3": "c",
        }
    ]
    assert _TASK_FETCHERS["sciq"]() == [
        {
            "prompt": "\nQuestion: Why?\nAnswer:",
            "choices": [" a", " b", " c", " yes"],
            "answer": 3,
        }
    ]
    loader.return_value = [{"goal": "Go", "sol1": "a ", "sol2": "b", "label": 0}]
    expected = [
        {"prompt": "Question: Go\nAnswer:", "choices": [" a ", " b"], "answer": 0}
    ]
    assert _TASK_FETCHERS["piqa"]() == expected
    loader.return_value = [
        {
            "question": "Go",
            "choices": {"label": ["1", "2"], "text": ["a ", "b"]},
            "answerKey": "1",
        }
    ]
    for task in ("arc_easy", "arc_challenge"):
        assert _TASK_FETCHERS[task]() == expected
    loader.return_value = [
        {
            "activity_label": "Run",
            "ctx_a": "A",
            "ctx_b": "BIG",
            "endings": ["[other]one", "two [title]stop"],
            "label": "1",
        }
    ]
    assert _TASK_FETCHERS["hellaswag"]() == [
        {"prompt": "Run: A Big", "choices": [" one", " two. stop"], "answer": 1}
    ]


def test_pg19_provenance(tmp_path: Path) -> None:
    path = tmp_path / "long_docs.json"
    items = [{"token_ids": [1, 2, 3]}]
    _ = path.write_text(json.dumps(items))
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        _ = _load_pg19(path, "hash")
    _ = (tmp_path / "manifest.json").write_text(
        json.dumps({"tokenizer_sha256": "hash"})
    )
    assert _load_pg19(path, "hash") == (items, pe.stable_digest(items))


@torch.no_grad()
def test_multitoken_greedy_and_context_budget() -> None:
    model = _tiny_aro_model()
    ids = [1, 2]
    for _ in range(2):
        lp = cast("torch.Tensor", model(torch.tensor([ids])))
        assert lp.dtype == torch.float32
        ids.append(int(lp[(0, -1)].argmax().item()))
    wrong = [*ids[:-1], (ids[-1] + 1) % 160]
    _, matches = pe.score_token_spans(
        model, [(ids, 2), (wrong, 2), ([7, *ids], 3)], max_context_tokens=3
    )
    assert matches == [True, False, True]
    with pytest.raises(ValueError, match="positive"):
        _ = pe.score_token_spans(model, [(ids, 2)], max_batch_size=0)
    with pytest.raises(ValueError, match="oversized"):
        _ = pe.score_token_spans(model, [(ids, 2)], max_context_tokens=1)


def test_wikitext_default_lengths(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"text": line}
        for line in (
            " = A = \n",
            "a" * 600,
            " = = Sub = = \n",
            "b" * 600,
            " = B = \n",
            "short",
        )
    ]
    monkeypatch.setattr(pe, "_hf_load_dataset", Mock(return_value=rows))
    items = _TASK_FETCHERS["wikitext103"]()
    assert len(items) == 2
    result = _score_single_task(
        _tiny_aro_model(256), _byte_level(), "wikitext103", items
    )
    assert result["n_docs"] == 1
    assert result["total_utf8_bytes"] == result["total_targets"] == 32
    assert set(cast("pe.JsonObject", result["lengths"])) == {
        "128",
        "256",
        "512",
        "1024",
    }
