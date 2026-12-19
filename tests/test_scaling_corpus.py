"""Tests for lossless byte-level BPE repair, corpus certification, and deterministic packing."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.data.scaling_corpus import (
    EOD_MARKER,
    PackedCorpusConfig,
    atomic_write_json,
    certify_tokenizer,
    collect_certified_reasoning_words,
    compute_bpb,
    pack_document_corpus,
    repair_lossless_byte_bpe,
    sha256_file,
    verify_corpus_manifest,
)

if TYPE_CHECKING:
    from pathlib import Path


def _train_incomplete_byte_bpe(tmp_path: Path, vocab_size: int = 380) -> Path:
    corpus_txt = tmp_path / "mini.txt"
    non_space_lines = "\n".join(
        f"word{i}alpha-beta{i}gamma_delta{i}" for i in range(25)
    )
    text = (
        "Once upon a time a little dog and a big cat saw Mary and Lily near the garden.\n"
        + "The coin was inside the brown case by the river while Tom held a warm lamp.\n"
        + non_space_lines
        + "\n"
    ) * 15
    _ = corpus_txt.write_text(text, encoding="utf-8")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    partial_alpha = sorted(pre_tokenizers.ByteLevel.alphabet())[:-4]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOD_MARKER, "<|pad|>"],
        initial_alphabet=partial_alpha,
    )
    tok.train([str(corpus_txt)], trainer=trainer)
    out = tmp_path / "incomplete_tok.json"
    tok.save(str(out))
    return out


def test_repair_and_certify_lossless_byte_bpe(tmp_path: Path) -> None:
    incomplete_path = _train_incomplete_byte_bpe(tmp_path, vocab_size=380)
    repaired_path = tmp_path / "repaired_tok.json"

    before_cert = certify_tokenizer(
        incomplete_path, ["The dog saw Mary."], certified_words=("dog",)
    )
    assert before_cert.missing_byte_symbols > 0
    assert len(before_cert.roundtrip_failures) > 0

    orig_size = Tokenizer.from_file(str(incomplete_path)).get_vocab_size()
    rep = repair_lossless_byte_bpe(
        incomplete_path, repaired_path, protected_tokens=("dog", "Mary")
    )
    assert rep.vocab_size == orig_size
    assert rep.missing_before == len(rep.added_symbols)
    assert rep.missing_before > 0
    assert len(rep.replaced_tokens) == rep.missing_before
    assert rep.sha256 == sha256_file(repaired_path)

    # Re-running repair on already-lossless tokenizer is an idempotent no-op
    rep_noop = repair_lossless_byte_bpe(repaired_path, tmp_path / "repaired_copy.json")
    assert rep_noop.missing_before == 0
    assert rep_noop.replaced_tokens == ()
    assert rep_noop.added_symbols == ()

    after_cert = certify_tokenizer(
        repaired_path,
        ["The dog saw Mary near the supercalifragilisticexpialidocious river."],
        certified_words=("dog", "supercalifragilisticexpialidocious"),
    )
    assert after_cert.missing_byte_symbols == 0
    assert after_cert.roundtrip_failures == ()
    assert "supercalifragilisticexpialidocious" in after_cert.boundary_failures
    assert "dog" not in after_cert.boundary_failures

    # Exercise string-formatted merges and insufficient replaceable merges error
    raw = cast(
        "dict[str, object]", json.loads(incomplete_path.read_text(encoding="utf-8"))
    )
    model = cast("dict[str, object]", raw["model"])
    merges = cast("list[list[str]]", model["merges"])
    model["merges"] = [f"{a} {b}" for a, b in merges[:2]]
    tiny_merges_path = tmp_path / "tiny_merges.json"
    _ = tiny_merges_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="replaceable late merges"):
        _ = repair_lossless_byte_bpe(tiny_merges_path, tmp_path / "fail_tok.json")


def test_collect_certified_words_and_bpb() -> None:
    words = collect_certified_reasoning_words()
    assert {"coin", "Mary", "peach"} <= set(words)

    bpb = compute_bpb(math.log(2.0), 100, 200)
    assert bpb == pytest.approx(0.5)
    with pytest.raises(ValueError, match="positive"):
        _ = compute_bpb(1.0, 0, 10)
    with pytest.raises(ValueError, match="positive"):
        _ = compute_bpb(1.0, 10, 0)


def test_pack_document_corpus_and_verify_manifest(tmp_path: Path) -> None:
    incomplete_path = _train_incomplete_byte_bpe(tmp_path, vocab_size=380)
    tok_path = tmp_path / "tok_lossless.json"
    rep = repair_lossless_byte_bpe(incomplete_path, tok_path)

    long_doc = " ".join(["The dog and cat walked near the warm river."] * 25)
    short_docs = [
        f"Story {idx}: the little dog saw Mary by the garden." for idx in range(30)
    ]
    docs = ["   ", *short_docs, long_doc, long_doc]

    out_dir = tmp_path / "packed"
    cfg = PackedCorpusConfig(
        output_dir=out_dir,
        corpus_name="mini_test",
        tokenizer_path=tok_path,
        seq_len=16,
        max_train_tokens=50,
        dev_tokens=40,
        final_tokens=40,
        min_long_doc_tokens=80,
        max_long_docs=1,
        seed=42,
        shuffle_buffer_docs=6,
    )
    manifest = pack_document_corpus(docs, cfg)
    assert manifest.long_docs_count == 1
    assert manifest.dev.num_tokens == 40
    assert manifest.final.num_tokens == 40
    assert manifest.train.num_tokens == 50

    verified = verify_corpus_manifest(out_dir, expected_tokenizer_sha256=rep.sha256)
    assert verified == manifest
    # Packing is deterministic for a fixed seed.
    again_dir = tmp_path / "packed_again"
    _ = pack_document_corpus(docs, replace(cfg, output_dir=again_dir))
    for name in ("train.bin", "dev.bin", "final.bin", "long_docs.json"):
        assert (again_dir / name).read_bytes() == (out_dir / name).read_bytes()

    # Exercise trailing train buffer flush when corpus ends before filling target
    small_dir = tmp_path / "packed_small"
    small_cfg = PackedCorpusConfig(
        output_dir=small_dir,
        corpus_name="mini_partial",
        tokenizer_path=tok_path,
        seq_len=16,
        max_train_tokens=5000,
        dev_tokens=20,
        final_tokens=20,
        min_long_doc_tokens=500,
        max_long_docs=1,
        seed=42,
        shuffle_buffer_docs=100,
    )
    m_small = pack_document_corpus(short_docs[:8], small_cfg)
    assert m_small.train.num_tokens > 0
    assert m_small.train.num_tokens < 5000

    # Exercise manifest verification errors
    with pytest.raises(ValueError, match="Tokenizer hash mismatch"):
        _ = verify_corpus_manifest(out_dir, expected_tokenizer_sha256="deadbeef")

    _ = (out_dir / "dev.bin").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match=r"Checksum mismatch for dev\.bin"):
        _ = verify_corpus_manifest(out_dir)
    _ = verify_corpus_manifest(small_dir, verify_train=False)

    _ = (small_dir / "long_docs.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Checksum mismatch for long_docs\.json"):
        _ = verify_corpus_manifest(small_dir)


def test_pack_document_corpus_missing_eod(tmp_path: Path) -> None:
    tok_path = _train_incomplete_byte_bpe(tmp_path, vocab_size=380)
    no_eod_raw = cast(
        "dict[str, object]", json.loads(tok_path.read_text(encoding="utf-8"))
    )
    no_eod_model = cast("dict[str, object]", no_eod_raw["model"])
    no_eod_vocab = cast("dict[str, int]", no_eod_model["vocab"])
    _ = no_eod_vocab.pop(EOD_MARKER)
    no_eod_raw["added_tokens"] = []
    no_eod_path = tmp_path / "no_eod.json"
    _ = no_eod_path.write_text(json.dumps(no_eod_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required"):
        _ = pack_document_corpus(
            ["hello"],
            PackedCorpusConfig(
                output_dir=tmp_path / "bad_eod",
                corpus_name="bad",
                tokenizer_path=no_eod_path,
            ),
        )


def _packed_mini_corpus(tmp_path: Path) -> Path:
    tok_path = tmp_path / "tok_lossless.json"
    _ = repair_lossless_byte_bpe(_train_incomplete_byte_bpe(tmp_path), tok_path)
    out_dir = tmp_path / "packed"
    _ = pack_document_corpus(
        [f"Story {idx}: the little dog saw Mary by the garden." for idx in range(12)],
        PackedCorpusConfig(
            output_dir=out_dir,
            corpus_name="mini",
            tokenizer_path=tok_path,
            seq_len=16,
            max_train_tokens=30,
            dev_tokens=20,
            final_tokens=20,
            min_long_doc_tokens=500,
            max_long_docs=1,
        ),
    )
    return out_dir


def test_pack_document_corpus_rejects_documents_containing_eod(tmp_path: Path) -> None:
    tok_path = _train_incomplete_byte_bpe(tmp_path)
    with pytest.raises(ValueError, match="Unexpected EOD inside document 1"):
        _ = pack_document_corpus(
            ["The dog saw Mary.", f"The cat {EOD_MARKER} saw Lily."],
            PackedCorpusConfig(
                output_dir=tmp_path / "packed",
                corpus_name="eod_in_doc",
                tokenizer_path=tok_path,
            ),
        )


@pytest.mark.parametrize(
    ("token_dtype", "message"),
    [("int8", "Unknown token dtype"), ("uint32", "Token count or dtype mismatch")],
)
def test_verify_corpus_manifest_rejects_wrong_token_dtype(
    tmp_path: Path, token_dtype: str, message: str
) -> None:
    out_dir = _packed_mini_corpus(tmp_path)
    _ = verify_corpus_manifest(out_dir)
    manifest_path = out_dir / "manifest.json"
    raw = cast(
        "dict[str, object]", json.loads(manifest_path.read_text(encoding="utf-8"))
    )
    raw["token_dtype"] = token_dtype
    _ = manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _ = verify_corpus_manifest(out_dir)


def test_atomic_write_json_round_trips_and_returns_file_hash(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "state.json"
    sha_written = atomic_write_json(target, {"k": [1, 2]})
    assert sha_written == sha256_file(target)
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": [1, 2]}

    # Overwriting replaces the content in place.
    _ = atomic_write_json(target, {"k": [3]})
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": [3]}
    assert sorted(p.name for p in target.parent.iterdir()) == ["state.json"]


def test_atomic_write_json_failure_leaves_no_temp_files(tmp_path: Path) -> None:
    occupied = tmp_path / "dir_as_file"
    occupied.mkdir()
    with pytest.raises(IsADirectoryError):
        _ = atomic_write_json(occupied, {"x": 1})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dir_as_file"]

    with pytest.raises(TypeError):
        _ = atomic_write_json(tmp_path / "bad.json", {"x": object()})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dir_as_file"]
