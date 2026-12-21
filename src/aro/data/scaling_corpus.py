"""Deterministic document packing and the one verified loader for packed scaling corpora.

Implements P0 data hygiene for ARO scaling studies (`src/aro/SCALING.md`):
  - Deterministically assigns documents in stream order into strictly disjoint `dev`,
    `final`, `long_docs`, and `train` partitions with explicit `<|endoftext|>` markers, immutable
    SHA-256 content hashes, and UTF-8 byte counts for bits-per-byte (BPB) evaluation.
  - `verify_corpus_manifest` loads either layout with full SHA-256 checks of every eval split:
    monolithic `scaling_v1..v3` (`train.bin`, `dev.bin`, `final.bin`, `long_docs.json`) or
    sharded `scaling_v4` (`main/blocks.json`, `extension/blocks.json`, `eval/dev.bin`,
    `eval/final.bin`, `eval/long_docs.json`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal, cast, final

import numpy as np
from tokenizers import Tokenizer

from aro.spec_parsing import parse_choice

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

EOD_MARKER = "<|endoftext|>"

type CorpusPhase = Literal["auto", "main", "extension", "long_extension"]
type ShardedPhase = Literal["main", "extension", "long_extension"]
type EvalSplitName = Literal["dev", "final"]

@dataclass(frozen=True, slots=True)
class PackedCorpusConfig:
    """Configuration for deterministic document-disjoint corpus packing."""

    output_dir: Path
    corpus_name: str
    tokenizer_path: Path
    seq_len: int = 128
    max_train_tokens: int = 500_000_000
    dev_tokens: int = 2_000_000
    final_tokens: int = 2_000_000
    min_long_doc_tokens: int = 2049
    max_long_docs: int = 2048
    seed: int = 2026
    shuffle_buffer_docs: int = 16_384
    eod_marker: str = EOD_MARKER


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
    """Immutable content-hashed manifest for one versioned packed corpus.

    Filenames are relative to the corpus directory. A `sharded` (`scaling_v4`) manifest names
    its phase's `blocks.json` as `train.filename` and binds `train.sha256` to the recipe hash.
    """

    corpus_name: str
    seq_len: int
    seed: int
    tokenizer_sha256: str
    eod_token_id: int
    train: PackedSplitStats
    dev: PackedSplitStats
    final: PackedSplitStats
    long_docs_filename: str
    long_docs_count: int
    long_docs_sha256: str
    vocab_size: int | None = None
    token_dtype: str = "uint16"
    sharded: bool = False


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


def compute_bpb(mean_nll_nats: float, num_tokens: int, num_utf8_bytes: int) -> float:
    """Convert mean per-token NLL (nats) into exact tokenizer-independent bits per byte."""
    if num_tokens <= 0 or num_utf8_bytes <= 0:
        raise ValueError("num_tokens and num_utf8_bytes must be positive")
    return (mean_nll_nats * float(num_tokens)) / (math.log(2.0) * float(num_utf8_bytes))


@final
class _BinarySplitWriter:
    """Streaming integer binary writer tracking tokens, UTF-8 bytes, and document count."""

    def __init__(self, path: Path, target_tokens: int, token_dtype: str) -> None:
        self.path = path
        self.target_tokens = target_tokens
        self.token_dtype = token_dtype
        self.num_tokens = 0
        self.num_utf8_bytes = 0
        self.num_docs = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("wb")

    @property
    def is_full(self) -> bool:
        return self.num_tokens >= self.target_tokens

    def write_doc(self, token_ids: list[int], utf8_bytes: int, eod_id: int) -> None:
        with_eod = [*token_ids, eod_id]
        remaining = self.target_tokens - self.num_tokens
        if len(with_eod) > remaining:
            frac = float(remaining) / float(len(with_eod))
            with_eod = with_eod[:remaining]
            utf8_bytes = max(1, round(float(utf8_bytes) * frac))
        arr = np.asarray(with_eod, dtype=self.token_dtype)
        _ = self._fh.write(arr.tobytes())
        self.num_tokens += len(with_eod)
        self.num_utf8_bytes += utf8_bytes
        self.num_docs += 1

    def finalize(self) -> PackedSplitStats:
        self._fh.close()
        return PackedSplitStats(
            filename=self.path.name,
            num_tokens=self.num_tokens,
            num_utf8_bytes=self.num_utf8_bytes,
            num_docs=self.num_docs,
            sha256=sha256_file(self.path),
        )


def _flush_train_buffer(
    buf: list[tuple[list[int], int]],
    rng: random.Random,
    writer: _BinarySplitWriter,
    eod_id: int,
) -> None:
    rng.shuffle(buf)
    for ids, n_bytes in buf:
        if writer.is_full:
            break
        writer.write_doc(ids, n_bytes, eod_id)
    buf.clear()


def pack_document_corpus(
    documents: Iterable[str],
    cfg: PackedCorpusConfig,
) -> PackedCorpusManifest:
    """Deterministically pack `documents` into strictly disjoint train/dev/final/long-doc splits."""
    tok = Tokenizer.from_file(str(cfg.tokenizer_path))
    tok.no_padding()
    tok.no_truncation()
    vocab_size = max(tok.get_vocab().values()) + 1
    token_dtype = "uint16" if vocab_size <= 65536 else "uint32"
    eod_id = tok.token_to_id(cfg.eod_marker)
    if eod_id is None:
        raise ValueError(f"Tokenizer {cfg.tokenizer_path} is missing required {cfg.eod_marker!r} token")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    dev_w = _BinarySplitWriter(cfg.output_dir / "dev.bin", cfg.dev_tokens, token_dtype)
    final_w = _BinarySplitWriter(cfg.output_dir / "final.bin", cfg.final_tokens, token_dtype)
    train_w = _BinarySplitWriter(cfg.output_dir / "train.bin", cfg.max_train_tokens, token_dtype)
    long_docs: list[LongDocumentRecord] = []
    train_buf: list[tuple[list[int], int]] = []
    rng = random.Random(cfg.seed)  # noqa: S311

    for doc_id, raw_doc in enumerate(documents):
        text = raw_doc.strip()
        if not text:
            continue
        ids = tok.encode(text, add_special_tokens=False).ids
        if eod_id in ids:
            raise ValueError(f"Unexpected EOD inside document {doc_id}")
        n_bytes = len(text.encode("utf-8"))
        if not dev_w.is_full:
            dev_w.write_doc(ids, n_bytes, eod_id)
            continue
        if not final_w.is_full:
            final_w.write_doc(ids, n_bytes, eod_id)
            continue
        if len(long_docs) < cfg.max_long_docs and len(ids) >= cfg.min_long_doc_tokens:
            long_docs.append(
                LongDocumentRecord(
                    doc_id=doc_id,
                    num_tokens=len(ids),
                    num_utf8_bytes=n_bytes,
                    token_ids=tuple(ids),
                )
            )
            continue
        if not train_w.is_full:
            train_buf.append((ids, n_bytes))
            if len(train_buf) >= cfg.shuffle_buffer_docs:
                _flush_train_buffer(train_buf, rng, train_w, eod_id)
        if dev_w.is_full and final_w.is_full and train_w.is_full and len(long_docs) >= cfg.max_long_docs:
            break

    if train_buf and not train_w.is_full:
        _flush_train_buffer(train_buf, rng, train_w, eod_id)

    long_path = cfg.output_dir / "long_docs.json"
    _ = long_path.write_text(
        json.dumps([asdict(d) for d in long_docs]),
        encoding="utf-8",
    )
    manifest = PackedCorpusManifest(
        corpus_name=cfg.corpus_name,
        seq_len=cfg.seq_len,
        seed=cfg.seed,
        tokenizer_sha256=sha256_file(cfg.tokenizer_path),
        eod_token_id=int(eod_id), vocab_size=vocab_size, token_dtype=token_dtype,
        train=train_w.finalize(),
        dev=dev_w.finalize(),
        final=final_w.finalize(),
        long_docs_filename=long_path.name,
        long_docs_count=len(long_docs),
        long_docs_sha256=sha256_file(long_path),
    )
    manifest_path = cfg.output_dir / "manifest.json"
    _ = manifest_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return manifest


def _parse_split_stats(raw: dict[str, object], *, prefix: str = "") -> PackedSplitStats:
    return PackedSplitStats(
        filename=f"{prefix}{raw['filename']}",
        num_tokens=int(str(raw["num_tokens"])),
        num_utf8_bytes=int(str(raw["num_utf8_bytes"])),
        num_docs=int(str(raw["num_docs"])),
        sha256=str(raw["sha256"]),
    )


def _load_monolithic_manifest(raw: dict[str, object]) -> PackedCorpusManifest:
    return PackedCorpusManifest(
        corpus_name=str(raw["corpus_name"]),
        seq_len=int(str(raw["seq_len"])),
        seed=int(str(raw["seed"])),
        tokenizer_sha256=str(raw["tokenizer_sha256"]),
        eod_token_id=int(str(raw["eod_token_id"])),
        vocab_size=int(str(raw["vocab_size"])) if raw.get("vocab_size") is not None else None,
        token_dtype=str(raw.get("token_dtype", "uint16")),
        train=_parse_split_stats(cast("dict[str, object]", raw["train"])),
        dev=_parse_split_stats(cast("dict[str, object]", raw["dev"])),
        final=_parse_split_stats(cast("dict[str, object]", raw["final"])),
        long_docs_filename=str(raw["long_docs_filename"]),
        long_docs_count=int(str(raw["long_docs_count"])),
        long_docs_sha256=str(raw["long_docs_sha256"]),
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
    return str(raw.get("manifest_root_sha256") or raw["recipe_sha256"]), blocks


def _load_sharded_manifest(
    corpus_dir: Path,
    raw: dict[str, object],
    phase: ShardedPhase,
    *,
    verified_root_sha: str | None = None,
    blocks: list[dict[str, object]] | None = None,
) -> tuple[PackedCorpusManifest, bool]:
    blocks_name = f"{phase}/blocks.json"
    if blocks is None:
        blocks = cast(
            "list[dict[str, object]]",
            json.loads((corpus_dir / blocks_name).read_text(encoding="utf-8")),
        )
        if not blocks:
            raise ValueError(f"{blocks_name} lists no training blocks")
    long_docs_name = "eval/long_docs.json"
    recorded_long_sha = raw.get("long_docs_sha256")
    has_recorded_long_sha = isinstance(recorded_long_sha, str) and bool(recorded_long_sha)
    long_docs_sha = (
        str(recorded_long_sha)
        if has_recorded_long_sha
        else sha256_file(corpus_dir / long_docs_name)
    )
    if verified_root_sha is not None:
        corpus_bind_sha = verified_root_sha
    else:
        recorded_root_sha = raw.get("manifest_root_sha256")
        corpus_bind_sha = (
            str(recorded_root_sha)
            if isinstance(recorded_root_sha, str) and recorded_root_sha
            else str(raw["recipe_sha256"])
        )
    return (
        PackedCorpusManifest(
            corpus_name=f"{raw['preset_name']}_{phase}",
            seq_len=int(str(blocks[0]["seq_len"])),
            # Sharded corpora fix their data order in the block layout; 42 is the recorded seed.
            seed=int(str(raw.get("seed", 42))),
            tokenizer_sha256=str(raw["tokenizer_sha256"]),
            eod_token_id=int(str(raw["eod_token_id"])),
            vocab_size=int(str(raw["vocab_size"])),
            token_dtype="uint16",  # noqa: S106
            train=PackedSplitStats(
                filename=blocks_name,
                num_tokens=int(str(raw[f"{phase}_tokens"])),
                num_utf8_bytes=int(str(raw[f"{phase}_utf8_bytes"])),
                num_docs=0,  # not recorded for sharded splits
                # Bind resume verification to the immutable corpus root (v5) or recipe hash (v4).
                sha256=corpus_bind_sha,
            ),
            dev=_parse_split_stats(cast("dict[str, object]", raw["dev_stats"]), prefix="eval/"),
            final=_parse_split_stats(cast("dict[str, object]", raw["final_stats"]), prefix="eval/"),
            long_docs_filename=long_docs_name,
            long_docs_count=int(str(raw["long_eval_docs"])),
            long_docs_sha256=long_docs_sha,
            sharded=True,
        ),
        has_recorded_long_sha,
    )


def _verify_split(corpus_dir: Path, split: PackedSplitStats, token_dtype: str) -> None:
    path = corpus_dir / split.filename
    actual = sha256_file(path)
    if actual != split.sha256:
        raise ValueError(f"Checksum mismatch for {split.filename}: {actual} != {split.sha256}")
    if path.stat().st_size != split.num_tokens * np.dtype(token_dtype).itemsize:
        raise ValueError(f"Token count or dtype mismatch for {split.filename}")


def verify_corpus_manifest(
    corpus_dir: Path,
    *,
    phase: CorpusPhase = "auto",
    expected_tokenizer_sha256: str | None = None,
    verify_train: bool = True,
    require_complete: bool = True,
    require_schema: Literal["sota_v5", "any"] = "any",
) -> PackedCorpusManifest:
    """Load a monolithic or sharded corpus manifest and verify its splits' SHA-256 digests."""
    raw = cast(
        "dict[str, object]",
        json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8")),
    )
    is_v5 = require_schema == "sota_v5" or raw.get("schema") == "sota_v5"
    if phase == "auto" and not (corpus_dir / "main" / "blocks.json").is_file():
        if is_v5:
            raise ValueError("sota_v5 release missing main/blocks.json")
        manifest = _load_monolithic_manifest(raw)
        verify_long_docs = True
    else:
        resolved_phase: ShardedPhase = "main" if phase == "auto" else phase
        verified_root: str | None = None
        verified_blocks: list[dict[str, object]] | None = None
        if is_v5:
            verified_root, verified_blocks = _verify_sota_v5_manifest(
                corpus_dir,
                raw,
                resolved_phase,
                verify_train=verify_train,
                require_complete=require_complete,
            )
        manifest, verify_long_docs = _load_sharded_manifest(
            corpus_dir,
            raw,
            resolved_phase,
            verified_root_sha=verified_root,
            blocks=verified_blocks,
        )
    if manifest.token_dtype not in {"uint16", "uint32"}:
        raise ValueError("Unknown token dtype")
    if expected_tokenizer_sha256 is not None and manifest.tokenizer_sha256 != expected_tokenizer_sha256:
        raise ValueError(
            f"Tokenizer hash mismatch: manifest={manifest.tokenizer_sha256}, "
            + f"expected={expected_tokenizer_sha256}"
        )
    hash_train = verify_train and not manifest.sharded
    splits = (manifest.train, manifest.dev, manifest.final) if hash_train else (manifest.dev, manifest.final)
    for split in splits:
        _verify_split(corpus_dir, split, manifest.token_dtype)
    if verify_long_docs:
        long_actual = sha256_file(corpus_dir / manifest.long_docs_filename)
        if long_actual != manifest.long_docs_sha256:
            raise ValueError(
                f"Checksum mismatch for {manifest.long_docs_filename}: {long_actual} != {manifest.long_docs_sha256}"
            )
    return manifest


def select_eval_split(manifest: PackedCorpusManifest, split_name: str) -> PackedSplitStats:
    """Return the `dev` or `final` split stats, rejecting any other `split_name`."""
    name: EvalSplitName = parse_choice("split_name", split_name, ("dev", "final"))
    return manifest.dev if name == "dev" else manifest.final


def load_long_documents(corpus_dir: Path, manifest: PackedCorpusManifest) -> list[LongDocumentRecord]:
    """Load the held-out long documents, checking their digest and recorded count."""
    path = corpus_dir / manifest.long_docs_filename
    actual = sha256_file(path)
    if actual != manifest.long_docs_sha256:
        raise ValueError(f"Checksum mismatch for {manifest.long_docs_filename}: {actual} != {manifest.long_docs_sha256}")
    raw = cast("list[dict[str, object]]", json.loads(path.read_text(encoding="utf-8")))
    if len(raw) != manifest.long_docs_count:
        raise ValueError(
            f"{manifest.long_docs_filename} holds {len(raw)} documents, manifest records {manifest.long_docs_count}"
        )
    return [
        LongDocumentRecord(
            doc_id=int(str(d["doc_id"])),
            num_tokens=int(str(d["num_tokens"])),
            num_utf8_bytes=int(str(d["num_utf8_bytes"])),
            token_ids=tuple(int(str(t)) for t in cast("list[object]", d["token_ids"])),
        )
        for d in raw
    ]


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


def verify_byte_roundtrip_cases(
    tokenizer: Tokenizer,
    cases: Sequence[str],
    *,
    eod_id: int,
    byte_table: Sequence[bytes],
    byte_lengths: Sequence[int],
) -> tuple[str, ...]:
    """Verify byte-exact encoding, no boundary ID injection, and exact byte-length sums."""
    rt_fail: list[str] = []
    for case in cases:
        ids = tokenizer.encode(case, add_special_tokens=False).ids
        raw_expected = case.encode("utf-8")
        raw_actual = decode_token_ids_to_bytes(ids, byte_table)
        byte_sum = sum(byte_lengths[tid] for tid in ids)
        if eod_id in ids or raw_actual != raw_expected or byte_sum != len(raw_expected):
            rt_fail.append(case[:60])
    return tuple(rt_fail)
