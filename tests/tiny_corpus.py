"""Tiny on-disk byte-level BPE corpus for training and evaluation tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.data.sota_corpus import (
    BenchmarkFirewall,
    SotaCorpusRecipe,
    SotaSourceSpec,
    build_sota_corpus_from_streams,
    train_sota_byte_bpe,
)

if TYPE_CHECKING:
    from pathlib import Path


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


def write_tiny_sota_v4_corpus(corpus_dir: Path) -> int:
    """Build a tiny sharded `scaling_v4` corpus (`main` L=8, `extension` L=16) and return its vocab size."""
    seed_texts = [
        f"Sentence {i}: alpha beta gamma delta epsilon {i * 3}.\n" for i in range(50)
    ]
    tok_rep = train_sota_byte_bpe(
        seed_texts, corpus_dir, vocab_size=320, max_utf8_bytes=32_000
    )
    recipe = SotaCorpusRecipe(
        preset_name="smoke100m",
        vocab_size=tok_rep.vocab_size,
        main_tokens=1024,
        extension_tokens=512,
        dev_tokens=256,
        final_tokens=256,
        long_eval_docs=1,
        long_eval_min_tokens=16,
        shard_tokens=512,
        main_seq_len=8,
        extension_seq_len=16,
        update_tokens=32,
        tokenizer_fit_bytes=32_000,
        main_sources=(SotaSourceSpec("w", "r", None, "train", "text", "web", 1.0),),
        extension_sources=(
            SotaSourceSpec("lw", "r", None, "train", "text", "web", 1.0),
        ),
        eval_holdout_mod=6,
    )
    _ = build_sota_corpus_from_streams(
        recipe,
        corpus_dir,
        tokenizer_report=tok_rep,
        main_raw_streams={
            "w": [
                (f"Main text {i} about physics and geometry {i}.\n", None, None)
                for i in range(250)
            ]
        },
        extension_raw_streams={
            "lw": [
                (f"Long text {i} " + "word " * 25 + "\n", None, None)
                for i in range(120)
            ]
        },
        firewall=BenchmarkFirewall(ngram_words=6),
    )
    return tok_rep.vocab_size
