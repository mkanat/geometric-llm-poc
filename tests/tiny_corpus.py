"""Tiny on-disk byte-level BPE and `sota_v5` sharded corpora for tests."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.data.chat_format import (
    EOD_ID,
    V5_PRETOKENIZER_REGEX,
    V5_SPECIAL_TOKENS,
    EncodedStructuredRecord,
)
from aro.data.scaling_corpus import (
    LongDocumentRecord,
    atomic_write_json,
    sha256_file,
    token_utf8_byte_lengths,
)
from aro.data.v5_packer import (
    LengthIndexedFillerPool,
    PackableRecord,
    ProportionalRawMixer,
    _fill_raw_gap,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    pack_v5_block,
    write_v5_blocks_manifest,
)
from aro.data.v5_recipe import (
    write_v5_capability_eval_panel,
    write_v5_complete_marker,
    write_v5_raw_eval_split,
    write_v5_root_manifest,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from aro.data.v5_packer import PackedBlockResult


def raw_mixer(records: Iterable[PackableRecord]) -> ProportionalRawMixer:
    """Wrap raw test records in the production mixer, targeting each source's full supply."""
    by_src: dict[str, list[PackableRecord]] = {}
    for rec in records:
        by_src.setdefault(rec.source, []).append(rec)
    if not by_src:
        return ProportionalRawMixer({"empty": 1}, {"empty": iter(())})
    return ProportionalRawMixer(
        {src: sum(r.label_len for r in recs) for src, recs in by_src.items()},
        {src: iter(recs) for src, recs in by_src.items()},
    )


def filler_pool(records: Iterable[PackableRecord] | LengthIndexedFillerPool) -> LengthIndexedFillerPool:
    """Return `records` as a production filler pool."""
    return records if isinstance(records, LengthIndexedFillerPool) else LengthIndexedFillerPool(records)


def pack_block(  # noqa: PLR0913
    *,
    root_dir: Path,
    subdir: str,
    block_id: int,
    updates: int,
    streams: int,
    seq_len: int,
    atomic_by_update: Mapping[int, Sequence[PackableRecord]],
    raw_stream: Iterable[PackableRecord] | ProportionalRawMixer,
    filler_records: Iterable[PackableRecord] | LengthIndexedFillerPool,
    byte_lengths: NDArray[np.uint16],
    tokenizer_sha256: str,
    byte_table_sha256: str,
    source_revision: str,
    provenance: str,
    deduplication: str,
    previous_manifest_sha256: str | None = None,
    pending_raw: deque[PackableRecord] | None = None,
    on_commit: Callable[[PackableRecord], None] | None = None,
    seen_atomic_parents: set[tuple[str, str]] | None = None,
) -> PackedBlockResult:
    """Call `pack_v5_block` with production input types built from plain test records."""
    mixer = raw_stream if isinstance(raw_stream, ProportionalRawMixer) else raw_mixer(raw_stream)
    return pack_v5_block(
        root_dir=root_dir,
        subdir=subdir,
        block_id=block_id,
        updates=updates,
        streams=streams,
        seq_len=seq_len,
        atomic_by_update=atomic_by_update,
        raw_stream=mixer,
        filler_pool=filler_pool(filler_records),
        byte_lengths=byte_lengths,
        tokenizer_sha256=tokenizer_sha256,
        byte_table_sha256=byte_table_sha256,
        source_revision=source_revision,
        provenance=provenance,
        deduplication=deduplication,
        previous_manifest_sha256=previous_manifest_sha256,
        pending_raw=deque() if pending_raw is None else pending_raw,
        on_commit=mixer.record_committed if on_commit is None else on_commit,
        seen_atomic_parents=set() if seen_atomic_parents is None else seen_atomic_parents,
    )


def fill_gap(  # noqa: PLR0913, PLR0917
    buf: NDArray[np.uint16],
    pos: int,
    gap: int,
    deferred: deque[PackableRecord],
    raw: Iterable[PackableRecord] | ProportionalRawMixer | None,
    pool: LengthIndexedFillerPool,
    targets_by_source: dict[str, int],
    *,
    seq_len: int,
    on_commit: Callable[[PackableRecord], None] | None = None,
) -> tuple[int, int]:
    """Call `_fill_raw_gap` for one gap starting at `pos` with production input types."""
    mixer = raw if isinstance(raw, ProportionalRawMixer) else raw_mixer(raw or ())
    return _fill_raw_gap(
        buf,
        pos,
        gap,
        deferred,
        mixer,
        pool,
        targets_by_source,
        seq_len=seq_len,
        on_commit=mixer.record_committed if on_commit is None else on_commit,
        update_source_targets=[{} for _ in range(gap // seq_len + 1)],
        stream_start=pos,
    )


@dataclass(frozen=True, slots=True)
class TinyCorpus:
    """Paths of a tokenized train/val split and its tokenizer."""

    train_bin: Path
    val_bin: Path
    tokenizer_path: Path


def _write_bin(path: Path, tok: Tokenizer, text: str) -> None:
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint16)
    _ = path.write_bytes(ids.tobytes())
    _ = path.with_suffix(".bin.dtype").write_text("uint16", encoding="ascii")


def write_tiny_corpus(
    data_dir: Path, train_text: str, *, vocab_size: int, val_text: str | None = None
) -> TinyCorpus:
    """Train a byte-level BPE tokenizer on `train_text` and write uint16 `train.bin`/`val.bin`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>"],
    )
    tok.train_from_iterator(train_text.splitlines(keepends=True), trainer=trainer)
    corpus = TinyCorpus(
        train_bin=data_dir / "train.bin",
        val_bin=data_dir / "val.bin",
        tokenizer_path=data_dir / "tokenizer.json",
    )
    tok.save(str(corpus.tokenizer_path))
    _write_bin(corpus.train_bin, tok, train_text)
    _write_bin(corpus.val_bin, tok, train_text if val_text is None else val_text)
    return corpus


def train_tiny_v5_tokenizer(vocab_size: int) -> Tokenizer:
    """Train a tokenizer with the v5 pre-tokenizer and special tokens on a few seed lines."""
    if vocab_size < len(V5_SPECIAL_TOKENS) + 16:
        raise ValueError(f"vocab_size must be >= {len(V5_SPECIAL_TOKENS) + 16}, got {vocab_size}")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(V5_PRETOKENIZER_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet() if vocab_size >= len(V5_SPECIAL_TOKENS) + 256 else []
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        initial_alphabet=alphabet,
        special_tokens=list(V5_SPECIAL_TOKENS),
    )
    seed_lines = [
        "The quick brown fox jumps over the lazy dog 0123456789.\n",
        "ALPHA BETA GAMMA DELTA EPSILON ZETA ETA THETA IOTA KAPPA.\n",
        '{"id":"c0","name":"lookup","arguments":{"sku":"SKU-101","qty":4}}\n',
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        *[f"tokenword{i} sample_{i} geometry_{i} physics_{i} algebra_{i}\n" for i in range(60)],
    ] * 4
    tok.train_from_iterator(seed_lines, trainer=trainer)
    tok.encode_special_tokens = True
    return tok


def write_tiny_v5_corpus(  # noqa: PLR0913, PLR0914
    corpus_dir: Path,
    *,
    vocab_size: int = 128,
    main_updates: int = 8,
    ext_updates: int = 4,
    update_tokens: int = 64,
    seq_len: int = 16,
    ext_seq_len: int = 32,
    dev_tokens: int = 256,
    final_tokens: int = 256,
    seed: int = 42,
    include_extension: bool = True,
    include_long_docs: bool = True,
    with_cap_eval: bool = False,
) -> Path:
    """Write a minimal valid `sota_v5` sharded corpus release and return `corpus_dir`."""
    if update_tokens % seq_len != 0:
        raise ValueError(f"update_tokens ({update_tokens}) must be divisible by seq_len ({seq_len})")
    if include_extension and update_tokens % ext_seq_len != 0:
        raise ValueError(
            f"update_tokens ({update_tokens}) must be divisible by ext_seq_len ({ext_seq_len})"
        )

    corpus_dir.mkdir(parents=True, exist_ok=True)
    tok = train_tiny_v5_tokenizer(vocab_size)
    actual_vocab = int(tok.get_vocab_size())
    tok_path = corpus_dir / "tokenizer.json"
    tok.save(str(tok_path))
    tok_sha = sha256_file(tok_path)

    special_count = len(V5_SPECIAL_TOKENS)
    blens = np.asarray(
        token_utf8_byte_lengths(tok),
        dtype="<u2",
    )
    bt_path = corpus_dir / "token_byte_lengths.bin"
    _ = bt_path.write_bytes(blens.tobytes())
    bt_sha = sha256_file(bt_path)

    ordinary_span = actual_vocab - special_count
    recipe_sha = f"{seed:064x}"

    def _tok_id(offset: int) -> int:
        return special_count + (offset % ordinary_span)

    def _pack_phase(subdir: str, updates: int, phase_seq_len: int, salt: int) -> tuple[str, int, int]:
        streams = update_tokens // phase_seq_len
        n_docs = updates * streams
        body_len = phase_seq_len - 1
        raw_docs = [
            PackableRecord(
                "fineweb",
                f"{subdir}_{i}",
                tuple(_tok_id(salt + i * 7 + j) for j in range(body_len)),
                atomic=False,
            )
            for i in range(n_docs)
        ]
        blk = pack_block(
            root_dir=corpus_dir,
            subdir=subdir,
            block_id=0,
            updates=updates,
            streams=streams,
            seq_len=phase_seq_len,
            atomic_by_update={},
            raw_stream=raw_docs,
            filler_records=[],
            byte_lengths=blens,
            tokenizer_sha256=tok_sha,
            byte_table_sha256=bt_sha,
            source_revision=recipe_sha,
            provenance=f"tiny_v5_{subdir}",
            deduplication="tiny_v5_test",
        )
        blocks_sha = write_v5_blocks_manifest(corpus_dir, subdir, [blk])
        return blocks_sha, blk.scored_targets, blk.record.utf8_bytes

    main_blocks_sha, main_tokens, main_utf8_bytes = _pack_phase("main", main_updates, seq_len, salt=0)

    def _eval_docs(min_labels: int, salt: int) -> list[list[int]]:
        body_len = min(31, max(1, min_labels - 1))
        n_docs = (min_labels + body_len) // (body_len + 1) + 1
        return [[_tok_id(salt + i * 11 + j) for j in range(body_len)] for i in range(n_docs)]

    dev_stats = write_v5_raw_eval_split(
        corpus_dir / "eval" / "dev.bin",
        _eval_docs(dev_tokens, salt=101),
        min_labels=dev_tokens,
        byte_lengths=blens,
    )
    final_stats = write_v5_raw_eval_split(
        corpus_dir / "eval" / "final.bin",
        _eval_docs(final_tokens, salt=202),
        min_labels=final_tokens,
        byte_lengths=blens,
    )

    long_docs_payload: list[dict[str, object]] = []
    if include_long_docs:
        long_len = max(32, ext_seq_len)
        long_ids = tuple(_tok_id(303 + j) for j in range(long_len))
        long_bytes = int(np.sum(blens[np.asarray(long_ids, dtype=np.int64)], dtype=np.int64))
        long_docs_payload.append(asdict(LongDocumentRecord(0, long_len, long_bytes, long_ids)))
    long_docs_sha = atomic_write_json(corpus_dir / "eval" / "long_docs.json", long_docs_payload)

    manifest_fields: dict[str, object] = {
        "schema": "sota_v5",
        "preset_name": corpus_dir.name,
        "recipe_sha256": recipe_sha,
        "seed": seed,
        "vocab_size": actual_vocab,
        "eod_token_id": EOD_ID,
        "tokenizer_sha256": tok_sha,
        "byte_table_sha256": bt_sha,
        "main_blocks_sha256": main_blocks_sha,
        "main_tokens": main_tokens,
        "main_utf8_bytes": main_utf8_bytes,
        "dev_stats": asdict(dev_stats),
        "final_stats": asdict(final_stats),
        "long_eval_docs": len(long_docs_payload),
        "long_docs_sha256": long_docs_sha,
    }

    if include_extension:
        ext_blocks_sha, ext_tokens, ext_utf8_bytes = _pack_phase(
            "extension", ext_updates, ext_seq_len, salt=505
        )
        manifest_fields["extension_blocks_sha256"] = ext_blocks_sha
        manifest_fields["extension_tokens"] = ext_tokens
        manifest_fields["extension_utf8_bytes"] = ext_utf8_bytes

    if with_cap_eval:
        cap_rec = EncodedStructuredRecord(
            (_tok_id(1), _tok_id(2)),
            (False, False),
            (True, True),
            "chat",
        )
        manifest_fields["dev_capability_panel"] = write_v5_capability_eval_panel(
            corpus_dir / "eval" / "dev_capability.jsonl", [("magpie", "p0", cap_rec)]
        )
        manifest_fields["final_capability_panel"] = write_v5_capability_eval_panel(
            corpus_dir / "eval" / "final_capability.jsonl", [("magpie", "p1", cap_rec)]
        )

    _ = write_v5_complete_marker(corpus_dir, manifest_fields, write_v5_root_manifest(corpus_dir, manifest_fields))
    return corpus_dir
