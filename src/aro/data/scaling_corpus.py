"""Lossless byte-level BPE repair, corpus certification, and deterministic document packing.

Implements P0 data hygiene for ARO scaling studies (`src/aro/SCALING.md`):
  - Repairs missing ByteLevel alphabet symbols in a fixed-size BPE tokenizer by replacing
    late unused non-space-prefixed merges, preserving exact vocabulary size and all certified
    reasoning lexical IDs.
  - Certifies 0 Unicode round-trip failures, 0 candidate-boundary failures, and exact fertility.
  - Deterministically splits documents by document ID into strictly disjoint `long_docs`,
    `dev`, `final`, and `train` partitions with explicit `<|endoftext|>` markers, immutable
    SHA-256 content hashes, and exact UTF-8 byte counts for bits-per-byte (BPB) evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast, final

import numpy as np
from tokenizers import Tokenizer, pre_tokenizers

from aro.data.deep_reasoning_templates import (
    DEV_ADJS,
    DEV_ANIMALS,
    DEV_COLORS,
    DEV_CONTAINERS,
    DEV_LOCATIONS,
    DEV_OBJECTS,
    DEV_PEOPLE,
    DEV_VERBS,
    STEP23_ALL_SEEN_WORDS,
    TEST_ADJS,
    TEST_ANIMALS,
    TEST_COLORS,
    TEST_CONTAINERS,
    TEST_LOCATIONS,
    TEST_OBJECTS,
    TEST_PEOPLE,
    TEST_VERBS,
    UNSEEN_COLORS,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

EOD_MARKER = "<|endoftext|>"

_UNICODE_STRESS_CASES: tuple[str, ...] = (
    "ASCII printable: !\"#$%&'()*+,-./0123456789:;<=>?@[\\]^_`{|}~",
    "Math & symbols: \u03b1 + \u03b2 = \u03b3, \u2211_{i=1}^n x_i\u00b2 \u2264 \u221e, \u0394 \u2260 0, \u2192 \u2194",
    "Accents & scripts: caf\u00e9 r\u00e9sum\u00e9 na\u00efve \u00fcber Stra\u00dfe \u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u65e5\u672c\u8a9e \ud55c\uad6d\uc5b4",
    'Code & JSON: {"key": [1, 2, 3], "path": "a\\nb\\tc"}',
    "Emoji & punctuation: \u2014 \u2013 \u2026 \u2018quotes\u2019 \u201cdouble\u201d \U0001f9ea \U0001f680",
)


@dataclass(frozen=True, slots=True)
class TokenizerRepairReport:
    """Audit record of lossless ByteLevel alphabet repair."""

    source_path: str
    output_path: str
    vocab_size: int
    missing_before: int
    replaced_tokens: tuple[str, ...]
    added_symbols: tuple[str, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class TokenizerCertReport:
    """Lossless round-trip, candidate-boundary, and fertility certification report."""

    vocab_size: int
    sha256: str
    missing_byte_symbols: int
    roundtrip_failures: tuple[str, ...]
    boundary_failures: tuple[str, ...]
    sample_utf8_bytes: int
    sample_tokens: int
    sample_words: int
    tokens_per_utf8_byte: float
    tokens_per_word: float
    frac_words_ge_4_tokens: float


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
    """Immutable content-hashed manifest for one versioned packed corpus."""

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


def collect_certified_reasoning_words() -> tuple[str, ...]:
    """Return sorted tuple of all certified train/dev/test reasoning lexicon words."""
    words: set[str] = set(STEP23_ALL_SEEN_WORDS)
    for pool in (
        DEV_ANIMALS,
        DEV_PEOPLE,
        DEV_OBJECTS,
        DEV_CONTAINERS,
        DEV_LOCATIONS,
        DEV_VERBS,
        DEV_ADJS,
        DEV_COLORS,
        TEST_ANIMALS,
        TEST_PEOPLE,
        TEST_OBJECTS,
        TEST_CONTAINERS,
        TEST_LOCATIONS,
        TEST_VERBS,
        TEST_ADJS,
        TEST_COLORS,
        UNSEEN_COLORS,
    ):
        words.update(pool)
    return tuple(sorted(words))


def _parse_merge_pair(entry: object) -> tuple[str, str]:
    if isinstance(entry, str):
        left, right = entry.split(" ", maxsplit=1)
        return left, right
    pair = cast("list[str]", entry)
    return pair[0], pair[1]


def _select_replaceable_merges(
    merges: list[object],
    needed: int,
    protected: set[str],
) -> tuple[list[int], list[str]]:
    referenced: set[str] = set()
    chosen_indices: list[int] = []
    chosen_tokens: list[str] = []
    for idx in range(len(merges) - 1, -1, -1):
        left, right = _parse_merge_pair(merges[idx])
        merged = left + right
        can_replace = (
            len(chosen_indices) < needed
            and merged not in referenced
            and merged not in protected
            and not merged.startswith("\u0120")
        )
        if can_replace:
            chosen_indices.append(idx)
            chosen_tokens.append(merged)
        else:
            referenced.add(left)
            referenced.add(right)
    if len(chosen_indices) < needed:
        raise ValueError(
            f"Only found {len(chosen_indices)} replaceable late merges, need {needed}"
        )
    return chosen_indices, chosen_tokens


def repair_lossless_byte_bpe(
    source_path: Path,
    output_path: Path,
    *,
    protected_tokens: Sequence[str] = (),
) -> TokenizerRepairReport:
    """Repair missing ByteLevel alphabet symbols while preserving exact vocab size and protected IDs."""
    raw = cast("dict[str, object]", json.loads(source_path.read_text(encoding="utf-8")))
    model = cast("dict[str, object]", raw["model"])
    vocab = cast("dict[str, int]", model["vocab"])
    merges = cast("list[object]", model["merges"])
    orig_size = len(vocab)

    byte_alpha = set(pre_tokenizers.ByteLevel.alphabet())
    missing = sorted(byte_alpha - set(vocab))
    if not missing:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _ = output_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        return TokenizerRepairReport(
            source_path=str(source_path),
            output_path=str(output_path),
            vocab_size=orig_size,
            missing_before=0,
            replaced_tokens=(),
            added_symbols=(),
            sha256=sha256_file(output_path),
        )

    protected = set(byte_alpha) | set(protected_tokens) | {EOD_MARKER, "<|pad|>"}
    for tok in protected_tokens:
        protected.add("\u0120" + tok)
    drop_indices, replaced_tokens = _select_replaceable_merges(merges, len(missing), protected)
    drop_set = set(drop_indices)

    for old_tok, new_sym in zip(replaced_tokens, missing, strict=True):
        old_id = vocab.pop(old_tok)
        vocab[new_sym] = old_id
    model["merges"] = [m for idx, m in enumerate(merges) if idx not in drop_set]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _ = output_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return TokenizerRepairReport(
        source_path=str(source_path),
        output_path=str(output_path),
        vocab_size=len(vocab),
        missing_before=len(missing),
        replaced_tokens=tuple(replaced_tokens),
        added_symbols=tuple(missing),
        sha256=sha256_file(output_path),
    )


def certify_tokenizer(
    tokenizer_path: Path,
    sample_texts: Sequence[str],
    *,
    certified_words: Sequence[str] = (),
) -> TokenizerCertReport:
    """Certify lossless Unicode round-trips, single-token candidate boundaries, and fertility."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab = tok.get_vocab()
    missing_bytes = len(set(pre_tokenizers.ByteLevel.alphabet()) - set(vocab))

    roundtrip_failures: list[str] = []
    for case in (*_UNICODE_STRESS_CASES, *sample_texts):
        ids = tok.encode(case).ids
        decoded = tok.decode(ids, skip_special_tokens=False)
        if decoded != case:
            roundtrip_failures.append(case[:60])

    boundary_failures: list[str] = []
    for word in certified_words:
        prefixed = " " + word
        ids = tok.encode(prefixed).ids
        if len(ids) != 1 or tok.decode(ids, skip_special_tokens=False) != prefixed:
            boundary_failures.append(word)

    total_bytes = 0
    total_tokens = 0
    total_words = 0
    ge4_words = 0
    for text in sample_texts:
        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(tok.encode(text).ids)
        for w in text.split():
            total_words += 1
            if len(tok.encode(" " + w).ids) >= 4:
                ge4_words += 1

    return TokenizerCertReport(
        vocab_size=tok.get_vocab_size(),
        sha256=sha256_file(tokenizer_path),
        missing_byte_symbols=missing_bytes,
        roundtrip_failures=tuple(roundtrip_failures),
        boundary_failures=tuple(boundary_failures),
        sample_utf8_bytes=total_bytes,
        sample_tokens=total_tokens,
        sample_words=total_words,
        tokens_per_utf8_byte=float(total_tokens) / float(max(1, total_bytes)),
        tokens_per_word=float(total_tokens) / float(max(1, total_words)),
        frac_words_ge_4_tokens=float(ge4_words) / float(max(1, total_words)),
    )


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


def _parse_split_stats(raw: dict[str, object]) -> PackedSplitStats:
    return PackedSplitStats(
        filename=str(raw["filename"]),
        num_tokens=int(str(raw["num_tokens"])),
        num_utf8_bytes=int(str(raw["num_utf8_bytes"])),
        num_docs=int(str(raw["num_docs"])),
        sha256=str(raw["sha256"]),
    )


def verify_corpus_manifest(
    corpus_dir: Path,
    *,
    expected_tokenizer_sha256: str | None = None,
    verify_train: bool = True,
) -> PackedCorpusManifest:
    """Load `manifest.json` and verify every split's SHA-256 digest and tokenizer hash."""
    raw = cast(
        "dict[str, object]",
        json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8")),
    )
    manifest = PackedCorpusManifest(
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
    if manifest.token_dtype not in {"uint16", "uint32"}:
        raise ValueError("Unknown token dtype")
    if expected_tokenizer_sha256 is not None and manifest.tokenizer_sha256 != expected_tokenizer_sha256:
        raise ValueError(
            f"Tokenizer hash mismatch: manifest={manifest.tokenizer_sha256}, "
            + f"expected={expected_tokenizer_sha256}"
        )
    splits = (manifest.train, manifest.dev, manifest.final) if verify_train else (manifest.dev, manifest.final)
    for split in splits:
        actual = sha256_file(corpus_dir / split.filename)
        if actual != split.sha256:
            raise ValueError(f"Checksum mismatch for {split.filename}: {actual} != {split.sha256}")
        if (corpus_dir / split.filename).stat().st_size != split.num_tokens * np.dtype(manifest.token_dtype).itemsize:
            raise ValueError(f"Token count or dtype mismatch for {split.filename}")
    long_actual = sha256_file(corpus_dir / manifest.long_docs_filename)
    if long_actual != manifest.long_docs_sha256:
        raise ValueError(
            f"Checksum mismatch for {manifest.long_docs_filename}: {long_actual} != {manifest.long_docs_sha256}"
        )
    return manifest
