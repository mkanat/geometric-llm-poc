"""Verified loader and tokenizer byte-table utilities for sharded `sota_v5` scaling corpora.

Implements P0 data hygiene for ARO scaling studies (`src/aro/SCALING.md`):
  - `verify_corpus_manifest` loads `schema=='sota_v5'` sharded releases (`main/blocks.json`,
    `extension/blocks.json`, `long_extension/blocks.json`, `eval/dev.bin`, `eval/final.bin`,
    `eval/long_docs.json`) with full SHA-256 verification of tokenizer, byte table, training
    blocks, and eval splits.
  - Lossless ByteLevel UTF-8 byte tables and `load_verified_tokenizer`.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from tokenizers import Tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

EOD_MARKER = "<|endoftext|>"

type CorpusPhase = Literal["auto", "main", "extension", "long_extension"]
type ShardedPhase = Literal["main", "extension", "long_extension"]


@dataclass(frozen=True, slots=True)
class LongDocumentRecord:
    """One natural contiguous held-out document stored for context extrapolation."""

    doc_id: int
    num_tokens: int
    num_utf8_bytes: int
    token_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PackedSplitStats:
    """Exact token, byte, document, and SHA-256 digest record for one binary split."""

    filename: str
    num_tokens: int
    num_utf8_bytes: int
    num_docs: int
    sha256: str


@dataclass(frozen=True, slots=True)
class PackedCorpusManifest:
    """Immutable content-hashed manifest for one versioned `sota_v5` sharded corpus.

    Filenames are relative to the corpus directory. `train.filename` names the phase's
    `blocks.json` and `train.sha256` binds to `manifest_root_sha256`.
    """

    seq_len: int
    seed: int
    tokenizer_sha256: str
    eod_token_id: int
    vocab_size: int
    train: PackedSplitStats
    dev: PackedSplitStats
    final: PackedSplitStats
    long_docs_filename: str
    long_docs_count: int
    long_docs_sha256: str
    parent_manifest_root_sha256: str | None = None


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of `path` using streaming 1 MiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: object, *, indent: int = 2) -> str:
    """Write JSON atomically via temp file + `os.replace`, returning the file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    raw = json.dumps(payload, indent=indent, sort_keys=True).encode("utf-8")
    try:
        _ = tmp_path.write_bytes(raw)
        _ = tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return hashlib.sha256(raw).hexdigest()


def _parse_split_stats(raw: dict[str, object], *, prefix: str = "") -> PackedSplitStats:
    return PackedSplitStats(
        filename=f"{prefix}{raw['filename']}",
        num_tokens=int(str(raw["num_tokens"])),
        num_utf8_bytes=int(str(raw["num_utf8_bytes"])),
        num_docs=int(str(raw["num_docs"])),
        sha256=str(raw["sha256"]),
    )


def _verify_sota_v5_manifest(
    corpus_dir: Path,
    raw: dict[str, object],
    phase: ShardedPhase,
    *,
    verify_train: bool,
    require_complete: bool,
) -> tuple[str, list[dict[str, object]]]:
    """Verify a `schema=='sota_v5'` release has its required files and matching SHA-256 digests."""
    if raw.get("schema") != "sota_v5":
        raise ValueError(f"Expected schema=='sota_v5', got {raw.get('schema')!r}")
    if require_complete and not (corpus_dir / "COMPLETE.json").is_file():
        raise ValueError(f"sota_v5 release incomplete: missing {corpus_dir / 'COMPLETE.json'}")
    tok_path = corpus_dir / "tokenizer.json"
    if not tok_path.is_file() or sha256_file(tok_path) != str(raw["tokenizer_sha256"]):
        raise ValueError("sota_v5 tokenizer.json missing or SHA-256 mismatch")
    bt_path = corpus_dir / "token_byte_lengths.bin"
    if not bt_path.is_file() or sha256_file(bt_path) != str(raw["byte_table_sha256"]):
        raise ValueError("sota_v5 token_byte_lengths.bin missing or SHA-256 mismatch")
    blocks_path = corpus_dir / phase / "blocks.json"
    expected_blocks_sha = str(raw[f"{phase}_blocks_sha256"])
    if not blocks_path.is_file() or sha256_file(blocks_path) != expected_blocks_sha:
        raise ValueError(f"Missing or mismatched {phase}/blocks.json")
    blocks = cast("list[dict[str, object]]", json.loads(blocks_path.read_text(encoding="utf-8")))
    if not blocks:
        raise ValueError(f"{phase}/blocks.json lists no training blocks")
    if verify_train:
        for blk in blocks:
            bin_path = corpus_dir / str(blk["filename"])
            if not bin_path.is_file():
                raise ValueError(f"Missing training shard binary: {blk['filename']}")
            if bin_path.stat().st_size != int(str(blk["token_count"])) * 2:
                raise ValueError(f"Size mismatch for {blk['filename']}")
            if sha256_file(bin_path) != str(blk["binary_sha256"]):
                raise ValueError(f"Binary SHA-256 mismatch for {blk['filename']}")
    return str(raw["manifest_root_sha256"]), blocks


def _load_sharded_manifest(
    raw: dict[str, object],
    phase: ShardedPhase,
    *,
    verified_root_sha: str,
    blocks: list[dict[str, object]],
) -> PackedCorpusManifest:
    blocks_name = f"{phase}/blocks.json"
    long_docs_name = "eval/long_docs.json"
    return PackedCorpusManifest(
        seq_len=int(str(blocks[0]["seq_len"])),
        seed=int(str(raw["seed"])),
        tokenizer_sha256=str(raw["tokenizer_sha256"]),
        eod_token_id=int(str(raw["eod_token_id"])),
        vocab_size=int(str(raw["vocab_size"])),
        train=PackedSplitStats(
            filename=blocks_name,
            num_tokens=int(str(raw[f"{phase}_tokens"])),
            num_utf8_bytes=int(str(raw[f"{phase}_utf8_bytes"])),
            num_docs=0,  # not recorded for sharded splits
            sha256=verified_root_sha,
        ),
        dev=_parse_split_stats(cast("dict[str, object]", raw["dev_stats"]), prefix="eval/"),
        final=_parse_split_stats(cast("dict[str, object]", raw["final_stats"]), prefix="eval/"),
        long_docs_filename=long_docs_name,
        long_docs_count=int(str(raw["long_eval_docs"])),
        long_docs_sha256=str(raw["long_docs_sha256"]),
        parent_manifest_root_sha256=(
            str(raw["parent_manifest_root_sha256"]) if raw.get("parent_manifest_root_sha256") else None
        ),
    )


def _verify_split(corpus_dir: Path, split: PackedSplitStats) -> None:
    path = corpus_dir / split.filename
    actual = sha256_file(path)
    if actual != split.sha256:
        raise ValueError(f"Checksum mismatch for {split.filename}: {actual} != {split.sha256}")
    if path.stat().st_size != split.num_tokens * 2:
        raise ValueError(f"Token count or dtype mismatch for {split.filename}")


def verify_corpus_manifest(
    corpus_dir: Path,
    *,
    phase: CorpusPhase = "auto",
    expected_tokenizer_sha256: str | None = None,
    verify_train: bool = True,
    require_complete: bool = True,
) -> PackedCorpusManifest:
    """Load a `sota_v5` sharded corpus manifest and verify its blocks and eval splits' SHA-256 digests."""
    raw = cast(
        "dict[str, object]",
        json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8")),
    )
    resolved_phase: ShardedPhase = "main" if phase == "auto" else phase
    verified_root, verified_blocks = _verify_sota_v5_manifest(
        corpus_dir,
        raw,
        resolved_phase,
        verify_train=verify_train,
        require_complete=require_complete,
    )
    manifest = _load_sharded_manifest(
        raw,
        resolved_phase,
        verified_root_sha=verified_root,
        blocks=verified_blocks,
    )
    if expected_tokenizer_sha256 is not None and manifest.tokenizer_sha256 != expected_tokenizer_sha256:
        raise ValueError(
            f"Tokenizer hash mismatch: manifest={manifest.tokenizer_sha256}, "
            + f"expected={expected_tokenizer_sha256}"
        )
    for split in (manifest.dev, manifest.final):
        _verify_split(corpus_dir, split)
    long_actual = sha256_file(corpus_dir / manifest.long_docs_filename)
    if long_actual != manifest.long_docs_sha256:
        raise ValueError(
            f"Checksum mismatch for {manifest.long_docs_filename}: {long_actual} != {manifest.long_docs_sha256}"
        )
    return manifest


def byte_level_unicode_to_byte() -> dict[str, int]:
    """Return the exact GPT-2 ByteLevel unicode-character to raw byte (`0..255`) mapping."""
    raw_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    codepoints = list(raw_bytes)
    extra = 0
    for byte_val in range(256):
        if byte_val not in raw_bytes:
            raw_bytes.append(byte_val)
            codepoints.append(256 + extra)
            extra += 1
    return {chr(cp): byte_val for byte_val, cp in zip(raw_bytes, codepoints, strict=True)}


def token_id_byte_table(
    tokenizer: Tokenizer,
    *,
    special_ids: set[int] | None = None,
) -> tuple[bytes, ...]:
    """Map every token ID `0..V-1` to its exact raw UTF-8 byte sequence (`b''` for special IDs)."""
    u2b = byte_level_unicode_to_byte()
    v_size = int(tokenizer.get_vocab_size())
    spec: set[int] = (
        set(special_ids)
        if special_ids is not None
        else {
            int(tid)
            for tid, added in tokenizer.get_added_tokens_decoder().items()
            if added.special
        }
    )
    eod_id = tokenizer.token_to_id(EOD_MARKER)
    if eod_id is not None:
        spec.add(int(eod_id))
    table: list[bytes] = []
    for tid in range(v_size):
        if tid in spec:
            table.append(b"")
            continue
        tok_str = tokenizer.id_to_token(tid) or ""
        table.append(bytes(u2b[ch] for ch in tok_str))
    return tuple(table)


def token_utf8_byte_lengths(
    tokenizer: Tokenizer,
    *,
    special_ids: set[int] | None = None,
) -> tuple[int, ...]:
    """Return exact UTF-8 byte length for each token ID (`0` for boundary special tokens)."""
    return tuple(len(raw) for raw in token_id_byte_table(tokenizer, special_ids=special_ids))


def decode_token_ids_to_bytes(ids: Sequence[int], byte_table: Sequence[bytes]) -> bytes:
    """Concatenate exact raw bytes for `ids` (lossless even across invalid UTF-8 split points)."""
    return b"".join(byte_table[int(tid)] for tid in ids)


def require_eod_token_id(tokenizer: Tokenizer) -> int:
    """Return the tokenizer's `<|endoftext|>` ID, raising if the tokenizer has none."""
    eod_id = tokenizer.token_to_id(EOD_MARKER)
    if eod_id is None:
        raise ValueError(f"tokenizer has no {EOD_MARKER!r} token")
    return int(eod_id)


def load_verified_tokenizer(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_vocab_size: int | None = None,
    expected_eod_id: int | None = None,
    expected_special_tokens: Sequence[str] | None = None,
) -> Tokenizer:
    """Load a ByteLevel tokenizer with literal-special encoding enabled and optional contract checks.

    Always disables padding/truncation and sets `encode_special_tokens = True` (which Hugging Face
    `tokenizers` resets to `False` on `Tokenizer.from_file` reload).
    """
    if expected_sha256 is not None:
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha256.lower():
            raise ValueError(
                f"Tokenizer SHA-256 mismatch for {path}: {actual_sha} != {expected_sha256.lower()}"
            )
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    tok.encode_special_tokens = True
    v_size = int(tok.get_vocab_size())
    if expected_vocab_size is not None and v_size != expected_vocab_size:
        raise ValueError(f"Tokenizer vocab_size={v_size} != expected {expected_vocab_size}")
    if expected_eod_id is not None:
        eod_id = require_eod_token_id(tok)
        if eod_id != expected_eod_id:
            raise ValueError(f"Tokenizer EOD ID={eod_id} != expected {expected_eod_id}")
    if expected_special_tokens is not None:
        for idx, sp in enumerate(expected_special_tokens):
            tid = tok.token_to_id(sp)
            if tid != idx:
                raise ValueError(f"Tokenizer special token {sp!r} has ID {tid}, expected {idx}")
    return tok


def collect_exact_utf8_byte_prefix(texts: Iterable[str], max_utf8_bytes: int) -> tuple[list[str], int]:
    """Collect up to `max_utf8_bytes` UTF-8 bytes from `texts`, ending at the last complete char."""
    if max_utf8_bytes <= 0:
        raise ValueError("max_utf8_bytes must be positive")
    out: list[str] = []
    total = 0
    for text in texts:
        if not text:
            continue
        raw = text.encode("utf-8")
        rem = max_utf8_bytes - total
        if len(raw) <= rem:
            out.append(text)
            total += len(raw)
        else:
            cut = rem
            while cut > 0 and (raw[cut] & 0xC0) == 0x80:
                cut -= 1
            if cut > 0:
                out.append(raw[:cut].decode("utf-8"))
                total += cut
            break
        if total >= max_utf8_bytes:
            break
    return out, total
