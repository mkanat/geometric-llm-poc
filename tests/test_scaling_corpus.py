"""Tests for deterministic corpus packing and the verified monolithic/sharded corpus loader."""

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
    compute_bpb,
    load_long_documents,
    pack_document_corpus,
    select_eval_split,
    sha256_file,
    verify_corpus_manifest,
)
from tests.tiny_corpus import write_tiny_sota_v4_corpus

if TYPE_CHECKING:
    from pathlib import Path


def _train_byte_bpe(tmp_path: Path, vocab_size: int = 380) -> Path:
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
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOD_MARKER, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train([str(corpus_txt)], trainer=trainer)
    out = tmp_path / "tok.json"
    tok.save(str(out))
    return out


def test_compute_bpb() -> None:
    bpb = compute_bpb(math.log(2.0), 100, 200)
    assert bpb == pytest.approx(0.5)
    with pytest.raises(ValueError, match="positive"):
        _ = compute_bpb(1.0, 0, 10)
    with pytest.raises(ValueError, match="positive"):
        _ = compute_bpb(1.0, 10, 0)


def test_pack_document_corpus_and_verify_manifest(tmp_path: Path) -> None:
    tok_path = _train_byte_bpe(tmp_path, vocab_size=380)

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

    verified = verify_corpus_manifest(
        out_dir, expected_tokenizer_sha256=sha256_file(tok_path)
    )
    assert verified == manifest
    assert not verified.sharded
    assert select_eval_split(verified, "final") == manifest.final
    long_docs = load_long_documents(out_dir, verified)
    assert len(long_docs) == 1
    assert long_docs[0].num_tokens >= 80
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
    tok_path = _train_byte_bpe(tmp_path, vocab_size=380)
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
    tok_path = _train_byte_bpe(tmp_path)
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
    tok_path = _train_byte_bpe(tmp_path)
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


def test_select_eval_split_rejects_unknown_split_names(tmp_path: Path) -> None:
    manifest = verify_corpus_manifest(_packed_mini_corpus(tmp_path))
    assert select_eval_split(manifest, "dev") == manifest.dev
    with pytest.raises(ValueError, match="Unsupported split_name 'test'"):
        _ = select_eval_split(manifest, "test")


def test_load_long_documents_rejects_a_count_the_manifest_does_not_record(
    tmp_path: Path,
) -> None:
    out_dir = _packed_mini_corpus(tmp_path)
    manifest = verify_corpus_manifest(out_dir)
    assert load_long_documents(out_dir, manifest) == []
    with pytest.raises(ValueError, match="holds 0 documents, manifest records 2"):
        _ = load_long_documents(out_dir, replace(manifest, long_docs_count=2))


def test_verify_corpus_manifest_loads_sharded_v4_phases(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "v4"
    vocab_size = write_tiny_sota_v4_corpus(corpus_dir)

    main = verify_corpus_manifest(corpus_dir)
    assert main == verify_corpus_manifest(corpus_dir, phase="main")
    assert main.sharded
    assert main.vocab_size == vocab_size
    assert main.train.filename == "main/blocks.json"
    assert main.train.num_tokens == 1024
    assert main.seq_len == 8
    assert (main.dev.filename, main.final.filename) == (
        "eval/dev.bin",
        "eval/final.bin",
    )
    assert main.dev.num_tokens == 256
    assert main.long_docs_count == 1
    docs = load_long_documents(corpus_dir, main)
    assert [d.num_tokens for d in docs] == [16]

    ext = verify_corpus_manifest(corpus_dir, phase="extension")
    assert ext.train.filename == "extension/blocks.json"
    assert ext.train.num_tokens == 512
    assert ext.seq_len == 16
    # Both phases bind to the same recipe so main -> extension resume stays verified.
    assert ext.train.sha256 == main.train.sha256
    assert (ext.dev, ext.final) == (main.dev, main.final)


@pytest.mark.parametrize("split", ["dev.bin", "final.bin"])
def test_verify_corpus_manifest_hashes_sharded_eval_splits(
    tmp_path: Path, split: str
) -> None:
    corpus_dir = tmp_path / "v4"
    _ = write_tiny_sota_v4_corpus(corpus_dir)
    path = corpus_dir / "eval" / split
    raw = bytearray(path.read_bytes())
    raw[0] ^= 1
    _ = path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match=rf"Checksum mismatch for eval/{split}"):
        _ = verify_corpus_manifest(corpus_dir)


def test_sharded_long_documents_must_match_the_recorded_count(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "v4"
    _ = write_tiny_sota_v4_corpus(corpus_dir)
    _ = (corpus_dir / "eval" / "long_docs.json").write_text("[]", encoding="utf-8")
    manifest = verify_corpus_manifest(corpus_dir)
    with pytest.raises(ValueError, match="holds 0 documents, manifest records 1"):
        _ = load_long_documents(corpus_dir, manifest)
    _ = (corpus_dir / "eval" / "long_docs.json").write_text("[{}]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Checksum mismatch for eval/long_docs\.json"):
        _ = load_long_documents(corpus_dir, manifest)


def test_sharded_manifest_with_no_blocks_is_rejected(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "v4"
    _ = write_tiny_sota_v4_corpus(corpus_dir)
    _ = (corpus_dir / "extension" / "blocks.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="lists no training blocks"):
        _ = verify_corpus_manifest(corpus_dir, phase="extension")
