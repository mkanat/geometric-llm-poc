"""Unit tests for aro.train.public_eval."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from dataclasses import asdict
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from aro.data.benchmark_registry import BENCHMARK_SPECS_BY_TASK, stable_json_sha256
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train import public_eval as pe
from tools.build_context_panel import LEVELS, checked_span
from tools.compare_base_evals import verify_pairs
from tools.modal_context_eval import (
    MATCHED,
    NAMES,
    paired_bpb,
    rolling_rows,
    swap_prefix,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


_TASK_FETCHERS = pe._TASK_FETCHERS  # pyright: ignore[reportPrivateUsage]
_load_or_cache_task = pe._load_or_cache_task  # pyright: ignore[reportPrivateUsage]

_VOCAB = 256
_CAFE = "café"


def _tiny_byte_tokenizer() -> Tokenizer:
    vocab = {chr(i): i for i in range(128)}
    vocab["th"] = 128
    vocab["the"] = 129
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("t", "h"), ("th", "e")]))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    return tok


def _byte_level() -> Tokenizer:
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return tok


def test_context_scores_use_paired_books_and_total_bytes() -> None:
    """Unequal sizes distinguish a ratio of sums from an unweighted mean."""
    baseline = [math.log(2) * 2, math.log(2) * 3]
    curve = [baseline for _ in LEVELS]
    curve[-1] = [math.log(2), math.log(2) * 3]
    scores = dict.fromkeys(NAMES, curve)
    result = paired_bpb({"target_bytes": [1, 3], "nll": scores})
    assert result["gain_2k_to_32k"] == pytest.approx([0.25] * 3)
    assert result["difference_ci95"] == [[0, 0], [0, 0]]
    assert result["books_improved"] == [1, 1, 1]
    with pytest.raises(ValueError, match="dimensions"):
        _ = paired_bpb({"target_bytes": [1], "nll": scores})


def test_matched_context_deltas() -> None:
    """Positive context gain means a lower loss with the real long prefix."""
    base = [math.log(2), math.log(2) * 3]
    scores = {key: [base for _ in LEVELS] for key in MATCHED}
    scores[MATCHED[1]][-1] = [math.log(2) * 2, math.log(2) * 6]
    controls = {
        name: {"rolling-2048": base, "swap-2048": base, "swap-4096": base, "swap-8192": base}
        for name in MATCHED
    }
    report = paired_bpb({"models": MATCHED, "target_bytes": [1, 3], "nll": scores, "controls": controls})
    assert report["aro_minus_olmo_gain"] == pytest.approx([1])
    assert cast("list[list[float]]", report["difference_ci95"])[0] == pytest.approx([1, 1])
    effect = cast("dict[str, list[list[float]]]", report["rolling_minus_intact"])
    assert effect["bpb"][1][-1] == pytest.approx(-1)
    assert effect["bpb"][0][-1] == pytest.approx(0)
    controls[MATCHED[0]]["swap-2048"] = [float("nan"), 0]
    with pytest.raises(ValueError, match="controls"):
        _ = paired_bpb({"models": MATCHED, "target_bytes": [1, 3], "nll": scores, "controls": controls})


def test_matched_prefix_controls() -> None:
    """Book swaps preserve recent tokens, target positions and variable target lengths."""
    rows = [(5, [1, 2, 3, 4, 5, 6], 2), (17, [7, 8, 9, 10, 11, 12], 1)]
    assert swap_prefix(rows) == [(5, [7, 8, 3, 4, 5, 6], 2), (17, [1, 2, 9, 10, 11, 12], 1)]
    assert rolling_rows(rows, 4) == [
        (5, [1, 2, 3, 4, 5], 1), (5, [2, 3, 4, 5, 6], 1), (17, [8, 9, 10, 11, 12], 1),
    ]
    with pytest.raises(ValueError, match="Insufficient"):
        _ = rolling_rows(rows, 5)
    with pytest.raises(ValueError, match="another book"):
        _ = swap_prefix(rows[:1])


def test_public_comparison_requires_identical_examples() -> None:
    """A shared item number alone cannot establish matching."""
    row: pe.JsonObject = {"kind": "choice", "prompt": "Who", "choices": ["a", "b"], "answer": 0,
                          "suffix": " ran", "bytes": [4, 4], "correct_raw": True}
    original = {"winogrande": {0: row}}
    verify_pairs(original, {"winogrande": {0: {**row, "correct_raw": False}}})
    with pytest.raises(ValueError, match="Mismatched inputs"):
        verify_pairs(original, {"winogrande": {0: {**row, "suffix": " ate"}}})
    with pytest.raises(ValueError, match="indices"):
        verify_pairs(original, {"winogrande": {1: row}})


def test_matched_context_boundaries() -> None:
    """A split may look valid to one tokenizer while another merges across it."""
    plain = _byte_level()
    plain.decoder = decoders.ByteLevel()
    merged = Tokenizer(models.BPE(vocab={"t": 0, "h": 1, "th": 2}, merges=[("t", "h")]))
    merged.decoder = decoders.Fuse()
    span = checked_span((plain, merged), "th", 0)
    assert span.utf8_bytes == 2
    assert span.tokens == (2, 1)
    assert checked_span((plain,), _CAFE, 4).utf8_bytes == 5
    with pytest.raises(ValueError, match="boundary"):
        _ = checked_span((plain, merged), "t", 0, "h")
    with pytest.raises(ValueError, match="round trip"):
        _ = checked_span((plain, merged), _CAFE, 0)
    _ = plain.add_special_tokens(["<control>"])  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(ValueError, match="round trip"):
        _ = checked_span((plain,), "<control>", 0)


@pytest.fixture(scope="module")
def model() -> AROLanguageModel:
    """Shared read-only model; every evaluator under test runs under `torch.no_grad`."""
    _ = torch.default_generator.manual_seed(7)
    cfg = AROLMConfig(
        vocab_size=_VOCAB,
        max_seq_len=64,
        n_layers=1,
        scalar_dim=8,
        scalar_ffn_hidden_dims=(16,),
        n_heads=2,
        scalar_metric_head_dims=(4,),
        num_channels=2,
        spatial_dim=4,
        emergent_frame_dim=4,
        readout_log2_power=4,
    )
    return AROLanguageModel(cfg).float().eval()


def _fetch(
    monkeypatch: pytest.MonkeyPatch, task: str, rows: Sequence[dict[str, object]]
) -> list[pe.JsonObject]:
    """Fetch a task from a stand-in Hugging Face hub that only serves the task's pinned dataset."""
    spec = BENCHMARK_SPECS_BY_TASK[task]
    pinned = (
        (spec.hf_repo,) if spec.hf_config is None else (spec.hf_repo, spec.hf_config)
    )

    def _load_dataset(
        *location: str, split: str, revision: str
    ) -> Sequence[dict[str, object]]:
        assert location == pinned
        assert (split, revision) == (spec.hf_split, spec.hf_revision)
        return rows

    monkeypatch.setitem(
        sys.modules, "datasets", SimpleNamespace(load_dataset=_load_dataset)
    )
    return _TASK_FETCHERS[task]()


def test_encode_continuation_span_handles_bpe_boundary_merge() -> None:
    vocab = {chr(i): i for i in range(128)}
    vocab["ab"] = 128
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("a", "b")]))
    full_ids, start = pe.encode_continuation_span(tok, "xa", "bc")
    assert full_ids == [ord("x"), 128, ord("c")]
    assert start == 1


def test_encode_continuation_span_single_token_merges_and_errors() -> None:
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
    for target, error in (
        ("", "empty continuation"),
        ("x", "continuation produced no tokens"),
    ):
        with pytest.raises(ValueError, match=error):
            _ = pe.encode_continuation_span(tok, "a", target)


def test_continuation_utf8_bytes_counts_bytes_and_rejects_empty() -> None:
    assert pe.continuation_utf8_bytes(" " + _CAFE) == 6
    with pytest.raises(ValueError, match="empty continuation"):
        _ = pe.continuation_utf8_bytes("")


def test_batched_score_token_spans_matches_serial_batch1(
    model: AROLanguageModel,
) -> None:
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
    # Exercise the external-model path on the same weights and unevenly padded rows.
    tail_lp, tail_ex = pe.score_token_spans(StaticInferenceSession(model), spans)
    assert tail_lp == pytest.approx(serial_lp, abs=1e-5)
    assert tail_ex == serial_ex
    for a, b in zip(batched_lp, serial_lp, strict=True):
        assert math.isclose(a, b, rel_tol=0.0, abs_tol=1e-5)

    # The span score is the summed log-prob of the targets under a plain forward pass.
    full, start = spans[1]
    with torch.no_grad():
        lp = cast("torch.Tensor", model(torch.tensor([full[:-1]])))[0]
    expected = sum(float(lp[(pos - 1, full[pos])]) for pos in range(start, len(full)))
    assert math.isclose(serial_lp[1], expected, abs_tol=1e-5)


@torch.no_grad()
def test_score_token_spans_greedy_match_and_context_budget(
    model: AROLanguageModel,
) -> None:
    ids = [1, 2]
    for _ in range(2):
        lp = cast("torch.Tensor", model(torch.tensor([ids])))
        ids.append(int(lp[(0, -1)].argmax().item()))
    wrong = [*ids[:-1], (ids[-1] + 1) % _VOCAB]
    _, matches = pe.score_token_spans(
        model, [(ids, 2), (wrong, 2), ([7, *ids], 3)], max_context_tokens=3
    )
    assert matches == [True, False, True]
    assert pe.score_token_spans(model, []) == ([], [])
    with pytest.raises(ValueError, match="positive"):
        _ = pe.score_token_spans(model, [(ids, 2)], max_batch_size=0)
    with pytest.raises(ValueError, match="oversized"):
        _ = pe.score_token_spans(model, [(ids, 2)], max_context_tokens=1)


def test_evaluate_choice_task_raw_and_byte_normalized_scoring(
    model: AROLanguageModel,
) -> None:
    tok = _tiny_byte_tokenizer()
    examples = [
        pe.ChoiceExample(prompt="hello", choices=(" a", " longer answer"), answer=0),
        pe.ChoiceExample(prompt="world", choices=(" x", " yz", " the"), answer=1),
    ]
    out = pe.evaluate_choice_task(model, tok, examples)

    spans = [
        pe.encode_continuation_span(tok, ex.prompt, c)
        for ex in examples
        for c in ex.choices
    ]
    # Compare the FP32 kernels at the existing per-span tolerance, then check
    # aggregation on identical inputs so the bits conversion cannot amplify drift.
    serial, _ = pe.score_token_spans(model, spans, max_batch_size=1)
    lps, _ = pe.score_token_spans(model, spans)
    assert lps == pytest.approx(serial, abs=1e-5)
    n_bytes = [len(c.encode()) for ex in examples for c in ex.choices]
    acc = acc_norm = 0
    cursor = 0
    gold_lp = 0.0
    gold_tokens = gold_bytes = 0
    for ex in examples:
        idx = range(cursor, cursor + len(ex.choices))
        acc += int(max(idx, key=lambda i: lps[i]) - cursor == ex.answer)
        acc_norm += int(
            max(idx, key=lambda i: lps[i] / n_bytes[i]) - cursor == ex.answer
        )
        gold_lp += lps[cursor + ex.answer]
        gold_tokens += len(spans[cursor + ex.answer][0]) - spans[cursor + ex.answer][1]
        gold_bytes += n_bytes[cursor + ex.answer]
        cursor += len(ex.choices)

    assert out["n_examples"] == 2
    assert out["acc"] == acc / 2
    assert out["acc_norm"] == acc_norm / 2
    assert out["acc"] != out["acc_norm"]  # these examples tell the two rankings apart
    assert out["gold_utf8_bytes"] == gold_bytes == len(b" a") + len(b" yz")
    assert out["gold_tokens"] == gold_tokens
    assert cast("float", out["gold_nll"]) == pytest.approx(
        -gold_lp / gold_tokens, abs=1e-6
    )
    assert cast("float", out["gold_bpb"]) == pytest.approx(
        -gold_lp / (math.log(2.0) * gold_bytes), abs=1e-6
    )
    with pytest.raises(ValueError, match="empty"):
        _ = pe.evaluate_choice_task(model, tok, [])
    with pytest.raises(ValueError, match="invalid choice"):
        _ = pe.evaluate_choice_task(model, tok, [pe.ChoiceExample("q", (" a",), 0)])


def test_evaluate_lambada_word_token_and_byte_metrics(model: AROLanguageModel) -> None:
    tok = _byte_level()
    examples = [
        pe.LambadaExample(prompt="the quick brown", target=" fox"),
        pe.LambadaExample(prompt="a small", target=" " + _CAFE),
        pe.LambadaExample(prompt="in the", target="W"),  # the model's greedy next token
    ]
    out = pe.evaluate_lambada(model, tok, examples)

    spans = [pe.encode_continuation_span(tok, ex.prompt, ex.target) for ex in examples]
    lps, exact = pe.score_token_spans(model, spans, max_batch_size=1)
    total_nll = -sum(lps)
    n_tokens = sum(len(full) - start for full, start in spans)
    n_bytes = len(b" fox") + len((" " + _CAFE).encode()) + len(b"W")
    assert exact == [False, False, True]
    assert out["n_examples"] == 3
    assert out["acc"] == pytest.approx(1 / 3)
    assert out["target_tokens"] == n_tokens == 11  # one token per byte
    assert out["target_utf8_bytes"] == n_bytes == 11
    assert cast("float", out["word_nll"]) == pytest.approx(total_nll / 3, rel=1e-5)
    assert cast("float", out["token_nll"]) == pytest.approx(
        total_nll / n_tokens, rel=1e-5
    )
    assert cast("float", out["word_ppl"]) == pytest.approx(
        math.exp(cast("float", out["word_nll"])), rel=1e-12
    )
    assert cast("float", out["token_ppl"]) == pytest.approx(
        math.exp(cast("float", out["token_nll"])), rel=1e-12
    )
    assert cast("float", out["bpb"]) == pytest.approx(
        total_nll / (math.log(2.0) * n_bytes), abs=1e-6
    )
    with pytest.raises(ValueError, match="empty"):
        _ = pe.evaluate_lambada(model, tok, [])


def test_long_lm_texts_score_matched_tail_targets(model: AROLanguageModel) -> None:
    tok = _byte_level()
    text = "abc" + _CAFE[-1] + "z"  # the accented letter is two byte tokens
    out = pe.evaluate_long_lm_texts(
        model, tok, [text, "ab"], lengths=(2, 4), tail_tokens=2
    )
    # The too-short document is skipped; the scored tail is the second byte of the accent plus "z".
    assert out["n_docs"] == 1
    assert out["total_targets"] == 2
    assert out["total_utf8_bytes"] == 2
    ids = tok.encode(text).ids
    lengths = cast("dict[str, dict[str, float]]", out["lengths"])
    assert set(lengths) == {"2", "4"}
    for length, metrics in lengths.items():
        sums, _ = pe.score_token_spans(
            model, [(ids[-(int(length) + 2) :], int(length))]
        )
        assert math.isclose(metrics["nll_on"], -sums[0] / 2, abs_tol=1e-5)
        nll = metrics["nll_on"]
        assert metrics["bpb_on"] == pytest.approx(nll / math.log(2))
        assert metrics["ppl_on"] == pytest.approx(math.exp(nll))
    with pytest.raises(ValueError, match="no eligible"):
        _ = pe.evaluate_long_lm_texts(model, tok, ["ab"], lengths=(2, 4), tail_tokens=2)
    with pytest.raises(ValueError, match="positive"):
        _ = pe.evaluate_long_lm_texts(model, tok, [text], lengths=(0,), tail_tokens=2)


def test_select_long_docs_truncates_and_skips_short_documents() -> None:
    docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10, 11, 12]]
    assert pe.select_long_docs(docs, num_tokens=3) == [
        [1, 2, 3],
        [6, 7, 8],
        [10, 11, 12],
    ]


def test_corrupt_oldest_half_takes_the_next_documents_tokens() -> None:
    docs = [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]]
    assert pe.corrupt_oldest_half(docs, context_len=6) == [
        [8, 9, 10, 4, 5, 6, 7],
        [1, 2, 3, 11, 12, 13, 14],
    ]
    # Only the final context_len + 1 tokens of each document are kept.
    assert pe.corrupt_oldest_half(docs, context_len=4) == [
        [10, 11, 5, 6, 7],
        [3, 4, 12, 13, 14],
    ]
    with pytest.raises(ValueError, match=">= 2 documents"):
        _ = pe.corrupt_oldest_half([docs[0]], context_len=6)


def test_score_long_context_matches_span_scores(model: AROLanguageModel) -> None:
    session = StaticInferenceSession(model)
    docs = [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]]
    scores = pe.score_long_context(session, docs, (4, 6), 2, corrupt=True)
    assert [s.context_len for s in scores] == [4, 6]
    for score in scores:
        length = score.context_len
        intact = [doc[-(length + 1) :] for doc in docs]
        corrupted = pe.corrupt_oldest_half(docs, length)
        assert score.corrupted is not None
        for nll, windows in ((score.intact, intact), (score.corrupted, corrupted)):
            sums, _ = pe.score_token_spans(model, [(w, length - 1) for w in windows])
            assert nll.tolist() == pytest.approx([-s for s in sums], abs=1e-4)
    (intact_only,) = pe.score_long_context(session, docs, (4,), 2)
    assert intact_only.corrupted is None


def test_score_long_context_rejects_invalid_requests(model: AROLanguageModel) -> None:
    session = StaticInferenceSession(model)
    docs = [[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]]
    with pytest.raises(ValueError, match="non-empty"):
        _ = pe.score_long_context(session, [], (4,), 2)
    with pytest.raises(ValueError, match=">= 2 documents"):
        _ = pe.score_long_context(session, [docs[0]], (4,), 2, corrupt=True)
    with pytest.raises(ValueError, match="target_window"):
        _ = pe.score_long_context(session, docs, (4,), 5)
    with pytest.raises(ValueError, match="Every document"):
        _ = pe.score_long_context(session, [*docs, [15, 16]], (4,), 2)


def test_long_lm_texts_require_fp32_log_probs(model: AROLanguageModel) -> None:
    other = AROLanguageModel(model.cfg).double().eval()
    with pytest.raises(ValueError, match="FP32"):
        _ = pe.evaluate_long_lm_texts(
            other, _byte_level(), ["abcdefgh"], lengths=(2, 4), tail_tokens=2
        )
    with pytest.raises(ValueError, match="FP32"):
        _ = pe.score_token_spans(other, [([1, 2, 3], 1)])


def test_pg19_documents_reject_special_tokens(model: AROLanguageModel) -> None:
    """Pre-tokenized PG-19 books must not contain zero-byte (special) or out-of-vocab IDs."""
    tok = _byte_level()
    _ = tok.add_special_tokens(["<|endoftext|>"])  # pyright: ignore[reportUnknownMemberType]
    eod = tok.token_to_id("<|endoftext|>")
    assert eod is not None
    clean = tok.encode("abcdefgh").ids
    for bad in (eod, -1):
        with pytest.raises(ValueError, match="invalid or special token"):
            _ = pe.score_public_task(
                model, tok, "pg19", [{"token_ids": [*clean[:3], bad, *clean[3:]] * 300}]
            )


def test_load_strict_fp32_master_roundtrip_and_sha(
    model: AROLanguageModel, tmp_path: Path
) -> None:
    ckpt_path = tmp_path / "master.pt"
    torch.save(
        {
            "model_kind": "aro",
            "model_cfg": asdict(model.cfg),
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    good_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    loaded, meta = pe.load_strict_fp32_master(
        ckpt_path, good_sha.upper(), torch.device("cpu")
    )
    assert meta["checkpoint_sha256"] == good_sha
    assert meta["checkpoint_sha256_verified"] is True
    for unchecked in ("", None):
        _, unverified = pe.load_strict_fp32_master(
            ckpt_path, unchecked, torch.device("cpu")
        )
        assert unverified["checkpoint_sha256"] == good_sha
        assert unverified["checkpoint_sha256_verified"] is False
    assert meta["parameters"] == sum(p.numel() for p in model.parameters())
    ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids), model(ids), rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="SHA mismatch"):
        _ = pe.load_strict_fp32_master(ckpt_path, "0" * 64, torch.device("cpu"))


def test_load_strict_fp32_master_rejects_non_fp32_or_nonfinite_weights(
    model: AROLanguageModel, tmp_path: Path
) -> None:
    cfg = asdict(model.cfg)
    path = tmp_path / "bad.pt"
    fp32_state = cast("dict[str, torch.Tensor]", model.state_dict())
    fp64_state = {k: v.double() for k, v in fp32_state.items()}
    torch.save({"model_kind": "aro", "model_cfg": cfg, "state_dict": fp64_state}, path)
    with pytest.raises(ValueError, match="non-FP32"):
        _ = pe.load_strict_fp32_master(path, "", torch.device("cpu"))
    state = dict(fp32_state)
    state["token_emb"] = torch.full_like(state["token_emb"], float("nan"))
    torch.save({"model_kind": "aro", "model_cfg": cfg, "state_dict": state}, path)
    with pytest.raises(ValueError, match="nonfinite"):
        _ = pe.load_strict_fp32_master(path, "", torch.device("cpu"))
    torch.save({"model_kind": "gpt", "model_cfg": cfg, "state_dict": state}, path)
    with pytest.raises(ValueError, match="model_kind"):
        _ = pe.load_strict_fp32_master(path, "", torch.device("cpu"))


def test_winogrande_scores_shared_suffix_only(
    model: AROLanguageModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: dict[str, object] = {
        "sentence": "_ went home.",
        "option1": "Jo",
        "option2": "Alexander",
        "answer": "2",
    }
    items = _fetch(monkeypatch, "winogrande", [row] * 1_200)[:1]
    tok = _byte_level()
    result = pe.score_public_task(model, tok, "winogrande", items)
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


def test_benchmark_rows_are_rendered_into_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _render(task: str, row: dict[str, object]) -> list[pe.JsonObject]:
        """Fetch the smallest accepted split made of one repeated row, and return that row's item."""
        n_rows = BENCHMARK_SPECS_BY_TASK[task].expected_min_rows
        items = _fetch(monkeypatch, task, [row] * n_rows)
        assert len(items) == n_rows
        return items[:1]

    assert _render("lambada_openai", {"text": "A word " + _CAFE}) == [
        {"prompt": "A word", "target": " " + _CAFE}
    ]
    with pytest.raises(ValueError, match="LAMBADA"):
        _ = _render("lambada_openai", {"text": "single"})
    sciq_row: dict[str, object] = {
        "support": "",
        "question": "Why?",
        "correct_answer": "yes",
        "distractor1": "a",
        "distractor2": "b",
        "distractor3": "c",
    }
    assert _render("sciq", sciq_row) == [
        {
            "prompt": "\nQuestion: Why?\nAnswer:",
            "choices": [" a", " b", " c", " yes"],
            "answer": 3,
        }
    ]
    expected = [
        {"prompt": "Question: Go\nAnswer:", "choices": [" a ", " b"], "answer": 0}
    ]
    assert (
        _render("piqa", {"goal": "Go", "sol1": "a ", "sol2": "b", "label": 0})
        == expected
    )
    arc_row: dict[str, object] = {
        "question": "Go",
        "choices": {"label": ["1", "2"], "text": ["a ", "b"]},
        "answerKey": "1",
    }
    for task in ("arc_easy", "arc_challenge"):
        assert _render(task, arc_row) == expected
    hs_row: dict[str, object] = {
        "activity_label": "Run",
        "ctx": "A BIG",
        "ctx_a": "A",
        "ctx_b": "BIG",
        "endings": ["[other]one", "two [title]stop"],
        "label": "1",
    }
    assert _render("hellaswag", hs_row) == [
        {"prompt": "Run: A Big", "choices": [" one", " two. stop"], "answer": 1}
    ]
    for answer, index in ((False, 0), (True, 1)):
        (boolq,) = _render(
            "boolq", {"passage": "P.", "question": "is it", "answer": answer}
        )
        assert (boolq["choices"], boolq["answer"]) == ([" no", " yes"], index)


def test_benchmark_fetch_rejects_incomplete_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row: dict[str, object] = {"goal": "Go", "sol1": "a", "sol2": "b", "label": 0}
    with pytest.raises(RuntimeError, match="returned 1 rows"):
        _ = _fetch(monkeypatch, "piqa", [row])
    del row["label"]
    with pytest.raises(RuntimeError, match=r"missing required columns \['label'\]"):
        _ = _fetch(monkeypatch, "piqa", [row] * 1_800)


def test_wikitext_articles_split_on_top_level_headings(
    model: AROLanguageModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = (" = A = \n", "a" * 600, " = = Sub = = \n", "b" * 600, " = B = \n", "short")
    # Blank rows, common in the real split, bring it up to the accepted size.
    padding = [""] * (4_000 - len(lines))
    items = _fetch(
        monkeypatch, "wikitext103", [{"text": line} for line in (*lines, *padding)]
    )
    # Subsection headings stay inside their article.
    assert items == [
        {"text": "".join(lines[:4]).strip()},
        {"text": "".join(lines[4:]).strip()},
    ]
    result = pe.score_public_task(model, _byte_level(), "wikitext103", items)
    # Only the first article is long enough for the 1024-token context plus the 32-token tail.
    assert result["n_docs"] == 1
    assert result["total_utf8_bytes"] == result["total_targets"] == 32


def test_task_cache_commits_once_and_detects_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items: list[pe.JsonObject] = [{"text": "book"}]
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
            stable_json_sha256(items),
        )
    assert len(commits) == 1
    _ = path.write_text(commits[0].replace("book", "bad"))
    with pytest.raises(ValueError, match="corrupt"):
        _ = _load_or_cache_task("wikitext103", tmp_path)
    with pytest.raises(ValueError, match="unsupported task"):
        _ = _load_or_cache_task("bogus", tmp_path)
    monkeypatch.setitem(_TASK_FETCHERS, "piqa", list)
    with pytest.raises(ValueError, match="empty dataset"):
        _ = _load_or_cache_task("piqa", tmp_path)


def test_pg19_requires_tokenizer_provenance(tmp_path: Path) -> None:
    path = tmp_path / "pg19_eval.json"
    items = [{"token_ids": [1, 2, 3]}]
    _ = path.write_text(json.dumps(items), encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        _ = pe.load_pg19_eval(path, "hash")
    raw_bytes = json.dumps({"tokenizer_sha256": "hash", "docs": items}).encode("utf-8")
    _ = path.write_bytes(raw_bytes)
    assert pe.load_pg19_eval(path, "hash") == (
        items,
        hashlib.sha256(raw_bytes).hexdigest(),
    )
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        _ = pe.load_pg19_eval(path, "other")
    _ = path.write_text(
        json.dumps({"tokenizer_sha256": "hash", "docs": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no documents"):
        _ = pe.load_pg19_eval(path, "hash")


def test_predictions_out_records_agree_with_metrics(  # noqa: PLR0914
    model: AROLanguageModel,
) -> None:
    """Per-example records of a one-example task reproduce its metrics, and capturing leaves metrics unchanged."""
    tok = _byte_level()
    preds: list[pe.JsonObject] = []
    choice_exs = [pe.ChoiceExample("Q:", (" a", " bb"), 1)]
    lambada_exs = [pe.LambadaExample("in the", "W")]
    texts = ["abcdefghij"]
    choice_res = pe.evaluate_choice_task(
        model, tok, choice_exs, task="sciq", predictions_out=preds
    )
    lam_res = pe.evaluate_lambada(model, tok, lambada_exs, predictions_out=preds)
    long_res = pe.evaluate_long_lm_texts(
        model, tok, texts, lengths=(2, 4), tail_tokens=2, predictions_out=preds
    )
    assert choice_res == pe.evaluate_choice_task(model, tok, choice_exs)
    assert lam_res == pe.evaluate_lambada(model, tok, lambada_exs)
    assert long_res == pe.evaluate_long_lm_texts(
        model, tok, texts, lengths=(2, 4), tail_tokens=2
    )
    choice, lambada, long_lm = preds

    assert (choice["task"], choice["kind"]) == ("sciq", "choice")
    log_probs = cast("list[float]", choice["log_probs"])
    norm_scores = cast("list[float]", choice["norm_scores"])
    assert choice["bytes"] == [2, 3]
    assert norm_scores == pytest.approx([log_probs[0] / 2, log_probs[1] / 3], abs=1e-5)
    assert choice["pred_raw"] == log_probs.index(max(log_probs))
    assert choice["pred_norm"] == norm_scores.index(max(norm_scores))
    assert choice_res["acc"] == int(bool(choice["correct_raw"]))
    assert choice_res["acc_norm"] == int(bool(choice["correct_norm"]))
    assert choice["gold_bpb"] == pytest.approx(choice_res["gold_bpb"], abs=1e-5)
    # Margins compare the gold choice with its only rival.
    assert choice["margin_raw"] == pytest.approx(log_probs[1] - log_probs[0], abs=1e-5)
    assert choice["margin_norm"] == pytest.approx(
        norm_scores[1] - norm_scores[0], abs=1e-5
    )

    assert (lambada["task"], lambada["kind"]) == ("lambada_openai", "lambada")
    assert lambada["correct"] is True
    log_prob = cast("float", lambada["log_prob"])
    assert log_prob == pytest.approx(-cast("float", lam_res["word_nll"]), abs=1e-5)
    assert lambada["bpb"] == pytest.approx(lam_res["bpb"], abs=1e-5)
    top5 = cast("list[dict[str, object]]", lambada["top5"])
    probs = [cast("float", entry["prob"]) for entry in top5]
    assert len(probs) == 5
    assert probs == sorted(probs, reverse=True)
    assert top5[0]["token"] == lambada["pred_text"]
    assert probs[0] == pytest.approx(math.exp(log_prob), abs=1e-4)

    assert (long_lm["task"], long_lm["kind"]) == ("wikitext103", "long_lm")
    assert long_lm["tail_bytes"] == 2
    metrics = cast("dict[str, dict[str, float]]", long_res["lengths"])
    records = cast("dict[str, dict[str, float]]", long_lm["lengths"])
    assert set(records) == {"2", "4"}
    for length, record in records.items():
        assert record["nll"] == pytest.approx(metrics[length]["nll_on"], abs=1e-5)
        assert record["bpb"] == pytest.approx(metrics[length]["bpb_on"], abs=1e-5)


def test_predictions_jsonl_gz_roundtrip() -> None:
    rows: list[pe.JsonObject] = [{"text": "a\nb " + _CAFE}, {"scores": [0.5, -1.0]}]
    lines = gzip.decompress(pe.encode_predictions_jsonl_gz(rows)).decode().splitlines()
    assert [json.loads(line) for line in lines] == rows
    assert gzip.decompress(pe.encode_predictions_jsonl_gz([])) == b""


def test_p1_4_intra_task_public_eval_deadline_stops_after_first_batch(
    model: AROLanguageModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An expired intra-task deadline stops multi-batch choice, LAMBADA, and long-LM scoring after batch 1."""
    tok = _byte_level()
    real_score_batch = pe._score_batch  # pyright: ignore[reportPrivateUsage]
    now = [1000.0]
    deadline = 1005.0
    batch_calls = [0]

    def _counting_score_batch(
        mdl: AROLanguageModel,
        batch: Sequence[pe._PreparedSpan],  # pyright: ignore[reportPrivateUsage]
        device: torch.device,
        *,
        capture_details: bool = False,
    ) -> list[tuple[int, float, bool, pe._SpanDetail | None]]:  # pyright: ignore[reportPrivateUsage]
        batch_calls[0] += 1
        out = real_score_batch(mdl, batch, device, capture_details=capture_details)
        now[0] = deadline + 1.0
        return out

    monkeypatch.setattr(pe, "_wall_time", lambda: now[0])
    monkeypatch.setattr(pe, "_score_batch", _counting_score_batch)

    # 1. Multi-batch choice task stops after batch 1 and reports truncation.
    choice_exs = [
        pe.ChoiceExample(prompt=f"prompt {i} hello world", choices=(" yes", " no"), answer=0)
        for i in range(6)
    ]
    c_res = pe.evaluate_choice_task(
        model, tok, choice_exs, max_batch_tokens=20, task="boolq", stop_deadline_unix=deadline
    )
    assert batch_calls[0] == 1
    assert c_res["truncated_by_deadline"] is True
    assert c_res["n_examples"] == 0

    # 2. Multi-batch LAMBADA stops after batch 1 and reports truncation.
    now[0] = 1000.0
    batch_calls[0] = 0
    lam_exs = [pe.LambadaExample(prompt=f"the quick brown fox {i}", target=" jumps") for i in range(6)]
    l_res = pe.evaluate_lambada(
        model, tok, lam_exs, max_batch_tokens=25, stop_deadline_unix=deadline
    )
    assert batch_calls[0] == 1
    assert l_res["truncated_by_deadline"] is True
    assert l_res["n_examples"] == 0

    # 3. Multi-length long-LM stops after first batch and reports truncation.
    now[0] = 1000.0
    lm_batches = [0]
    real_nll_sums = pe._target_nll_sums  # pyright: ignore[reportPrivateUsage]

    def _counting_nll_sums(
        lp: torch.Tensor, targets: torch.Tensor
    ) -> object:
        lm_batches[0] += 1
        res = real_nll_sums(lp, targets)
        now[0] = deadline + 1.0
        return res

    monkeypatch.setattr(pe, "_target_nll_sums", _counting_nll_sums)
    wt_res = pe.evaluate_long_lm_texts(
        model, tok, ["abcdefghij" * 2], lengths=(2, 4, 8), tail_tokens=2, stop_deadline_unix=deadline
    )
    assert lm_batches[0] == 1
    assert wt_res["truncated_by_deadline"] is True
    assert wt_res["n_docs"] == 0


def test_p1_4_worker_cached_public_macro_intra_task_deadline(
    model: AROLanguageModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker `_score_cached_public_macro` stops mid-task on deadline and reports `truncated_by_deadline=True`."""
    import time as _time  # noqa: PLC0415

    from aro.train import posttrain_worker as pw  # noqa: PLC0415

    tok = _byte_level()
    real_score_batch = pe._score_batch  # pyright: ignore[reportPrivateUsage]
    deadline = _time.time() + 3600.0
    now = [deadline - 10.0]
    batch_calls = [0]

    def _counting_score_batch(
        mdl: AROLanguageModel,
        batch: Sequence[pe._PreparedSpan],  # pyright: ignore[reportPrivateUsage]
        device: torch.device,
        *,
        capture_details: bool = False,
    ) -> list[tuple[int, float, bool, pe._SpanDetail | None]]:  # pyright: ignore[reportPrivateUsage]
        batch_calls[0] += 1
        out = real_score_batch(mdl, batch, device, capture_details=capture_details)
        now[0] = deadline + 1.0
        return out

    monkeypatch.setattr(pe, "_wall_time", lambda: now[0])
    monkeypatch.setattr(pe, "_score_batch", _counting_score_batch)

    # Force >1 batch via `evaluate_choice_task`'s default `max_batch_size=64` (>64 spans = 33 2-choice items).
    hs_items = [
        {"prompt": f"Activity {i}: do step", "choices": [" one", " two"], "answer": 0}
        for i in range(40)
    ]
    _ = (tmp_path / "hellaswag.json").write_text(
        json.dumps({"task": "hellaswag", "sha256": stable_json_sha256(hs_items), "items": hs_items}),
        encoding="utf-8",
    )
    boolq_items = [
        {"prompt": f"Passage {i}\nQuestion: ok?\nAnswer:", "choices": [" no", " yes"], "answer": 1}
        for i in range(4)
    ]
    _ = (tmp_path / "boolq.json").write_text(
        json.dumps({"task": "boolq", "sha256": stable_json_sha256(boolq_items), "items": boolq_items}),
        encoding="utf-8",
    )
    details: dict[str, object] = {}
    macro = pw._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
        model,
        tok,
        cache_dir=tmp_path,
        details_out=details,
        stop_deadline_unix=deadline,
    )
    assert macro is None
    assert batch_calls[0] == 1
    assert details["truncated_by_deadline"] is True
    assert details["scored_tasks"] == []
