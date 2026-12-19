"""Tiny on-disk byte-level BPE corpus for training and evaluation tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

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
