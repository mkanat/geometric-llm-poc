"""Tests for atomic JSON writes and the verified `sota_v5` corpus loader."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.scaling_corpus import (
    atomic_write_json,
    sha256_file,
    verify_corpus_manifest,
)
from tests.tiny_corpus import write_tiny_v5_corpus

if TYPE_CHECKING:
    from pathlib import Path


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


def test_verify_corpus_manifest_loads_sharded_v5_phases(tmp_path: Path) -> None:
    corpus_dir = write_tiny_v5_corpus(
        tmp_path / "v5_tiny",
        vocab_size=128,
        main_updates=8,
        ext_updates=4,
        update_tokens=64,
        seq_len=16,
        ext_seq_len=32,
        dev_tokens=256,
        final_tokens=256,
        seed=7,
    )
    tok_sha = sha256_file(corpus_dir / "tokenizer.json")

    main = verify_corpus_manifest(corpus_dir, expected_tokenizer_sha256=tok_sha)
    assert main == verify_corpus_manifest(corpus_dir, phase="main")
    assert main == verify_corpus_manifest(corpus_dir, phase="main", verify_train=False)
    assert main.vocab_size == 128
    assert main.seed == 7
    assert main.train.filename == "main/blocks.json"
    assert main.train.num_tokens == 8 * 64
    assert main.seq_len == 16
    assert (main.dev.filename, main.final.filename) == ("eval/dev.bin", "eval/final.bin")
    assert main.dev.num_tokens >= 256
    assert main.long_docs_count == 1

    ext = verify_corpus_manifest(corpus_dir, phase="extension")
    assert ext.train.filename == "extension/blocks.json"
    assert ext.train.num_tokens == 4 * 64
    assert ext.seq_len == 32
    # Both phases bind to the same manifest root so main -> extension resume stays verified.
    assert ext.train.sha256 == main.train.sha256
    assert (ext.dev, ext.final) == (main.dev, main.final)

    with pytest.raises(ValueError, match="Tokenizer hash mismatch"):
        _ = verify_corpus_manifest(corpus_dir, expected_tokenizer_sha256="deadbeef")


@pytest.mark.parametrize("split", ["dev.bin", "final.bin"])
def test_verify_corpus_manifest_hashes_sharded_eval_splits(
    tmp_path: Path, split: str
) -> None:
    corpus_dir = write_tiny_v5_corpus(tmp_path / "v5_eval")
    path = corpus_dir / "eval" / split
    raw = bytearray(path.read_bytes())
    raw[0] ^= 1
    _ = path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match=rf"Checksum mismatch for eval/{split}"):
        _ = verify_corpus_manifest(corpus_dir)


def test_verify_corpus_manifest_rejects_eval_size_and_long_docs_mismatch(tmp_path: Path) -> None:
    corpus_dir = write_tiny_v5_corpus(tmp_path / "v5_size")
    # Tamper long_docs.json
    long_path = corpus_dir / "eval" / "long_docs.json"
    orig_long = long_path.read_text(encoding="utf-8")
    _ = long_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Checksum mismatch for eval/long_docs\.json"):
        _ = verify_corpus_manifest(corpus_dir)
    _ = long_path.write_text(orig_long, encoding="utf-8")

    # Wrong num_tokens recorded in dev_stats (matching sha256, mismatched byte size)
    manifest_path = corpus_dir / "manifest.json"
    raw = cast("dict[str, object]", json.loads(manifest_path.read_text(encoding="utf-8")))
    dev_stats = cast("dict[str, object]", raw["dev_stats"])
    dev_stats["num_tokens"] = int(str(dev_stats["num_tokens"])) + 1
    _ = manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Token count or dtype mismatch for eval/dev\.bin"):
        _ = verify_corpus_manifest(corpus_dir)


def test_sharded_manifest_with_no_blocks_is_rejected(tmp_path: Path) -> None:
    corpus_dir = write_tiny_v5_corpus(tmp_path / "v5_empty_blocks")
    blocks_path = corpus_dir / "extension" / "blocks.json"
    empty_sha = atomic_write_json(blocks_path, [])
    manifest_path = corpus_dir / "manifest.json"
    raw = cast("dict[str, object]", json.loads(manifest_path.read_text(encoding="utf-8")))
    raw["extension_blocks_sha256"] = empty_sha
    _ = manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="lists no training blocks"):
        _ = verify_corpus_manifest(corpus_dir, phase="extension")


def test_verify_corpus_manifest_loads_extension_only_child_release(tmp_path: Path) -> None:
    import shutil  # noqa: PLC0415

    parent_dir = write_tiny_v5_corpus(tmp_path / "b01", main_updates=8, ext_updates=4, seq_len=16, ext_seq_len=32)
    parent_manifest = verify_corpus_manifest(parent_dir, phase="main")
    assert parent_manifest.parent_manifest_root_sha256 is None

    # Build an extension-only child release (`cd2_01`) with NO `main/` directory or main metadata.
    child_dir = tmp_path / "cd2_01"
    child_dir.mkdir()
    for name in ("tokenizer.json", "token_byte_lengths.bin", "COMPLETE.json"):
        _ = shutil.copy2(parent_dir / name, child_dir / name)
    _ = shutil.copytree(parent_dir / "eval", child_dir / "eval")
    _ = shutil.copytree(parent_dir / "extension", child_dir / "extension")

    parent_raw = cast("dict[str, object]", json.loads((parent_dir / "manifest.json").read_text(encoding="utf-8")))
    child_raw: dict[str, object] = {
        k: v
        for k, v in parent_raw.items()
        if not k.startswith("main_") and k != "manifest_root_sha256"
    }
    child_raw["parent_manifest_root_sha256"] = parent_manifest.train.sha256
    child_raw["parent_main_blocks_sha256"] = parent_raw["main_blocks_sha256"]
    child_raw["manifest_root_sha256"] = "c" * 64
    _ = atomic_write_json(child_dir / "manifest.json", child_raw)

    assert not (child_dir / "main").exists()
    child_manifest = verify_corpus_manifest(child_dir, phase="extension")
    assert child_manifest.parent_manifest_root_sha256 == parent_manifest.train.sha256
    assert child_manifest.train.sha256 == "c" * 64
    assert child_manifest.train.filename == "extension/blocks.json"
    assert child_manifest.seq_len == 32
