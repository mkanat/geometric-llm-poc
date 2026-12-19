"""Real-corpus downloader, BPE tokenizer trainer, and integer binary dataset builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

if TYPE_CHECKING:
    from pathlib import Path

TINYSTORIES_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    + "TinyStoriesV2-GPT4-train.txt"
)
TINYSTORIES_VAL_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    + "TinyStoriesV2-GPT4-valid.txt"
)


@dataclass(frozen=True, slots=True)
class CorpusConfig:
    """Configuration for downloading, tokenizing, and binarizing a text corpus."""

    data_dir: Path
    vocab_size: int = 4096
    max_train_bytes: int = 80_000_000
    max_val_bytes: int = 4_000_000
    train_url: str = TINYSTORIES_TRAIN_URL
    val_url: str = TINYSTORIES_VAL_URL
    tokenizer_path: Path | None = None


@dataclass(frozen=True, slots=True)
class CorpusArtifacts:
    """Paths produced by `prepare_corpus`."""

    train_txt: Path
    val_txt: Path
    tokenizer_path: Path
    train_bin: Path
    val_bin: Path
    train_tokens: int
    val_tokens: int
    vocab_size: int = 4096
    token_dtype: str = "uint16"


def download_prefix(
    url: str,
    dest: Path,
    *,
    max_bytes: int,
    timeout: float = 60.0,
    transport: httpx.BaseTransport | None = None,
) -> int:
    """Stream-download up to `max_bytes` from `url` into `dest`, trimming at newline."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    headers = {"Range": f"bytes=0-{max_bytes - 1}"}
    with (
        httpx.Client(follow_redirects=True, timeout=timeout, transport=transport) as client,
        client.stream("GET", url, headers=headers) as resp,
        dest.open("wb") as out_f,
    ):
        _ = resp.raise_for_status()
        for chunk in resp.iter_bytes(chunk_size=65_536):
            remaining = max_bytes - written
            if remaining <= 0:
                break
            piece = chunk[:remaining]
            _ = out_f.write(piece)
            written += len(piece)
    return written


def train_bpe_tokenizer(
    files: list[Path],
    output_path: Path,
    *,
    vocab_size: int = 4096,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on `files` and save JSON to `output_path`."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>"],
    )
    tok.train([str(p) for p in files], trainer=trainer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(output_path))
    return tok


def encode_file_to_bin(
    text_path: Path,
    tokenizer: Tokenizer,
    bin_path: Path,
    *,
    chunk_chars: int = 2_000_000,
) -> int:
    """Encode a UTF-8 text file into a flat unsigned integer binary file."""
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if max(tokenizer.get_vocab().values()) < 65536 else np.uint32
    total_tokens = 0
    with text_path.open("r", encoding="utf-8", errors="replace") as in_f, bin_path.open("wb") as out_f:
        while True:
            text = in_f.read(chunk_chars)
            if not text:
                break
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            arr = np.asarray(ids, dtype=dtype)
            _ = out_f.write(arr.tobytes())
            total_tokens += len(ids)
    # Raw splits have no packed-corpus manifest. Record the width alongside
    # the file so readers never have to guess from the padded model size.
    _ = bin_path.with_suffix(bin_path.suffix + ".dtype").write_text(np.dtype(dtype).name, encoding="ascii")
    return total_tokens


def prepare_corpus(
    cfg: CorpusConfig,
    *,
    transport: httpx.BaseTransport | None = None,
) -> CorpusArtifacts:
    """Download (if absent), train BPE tokenizer, and binarize train/val splits."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    train_txt = cfg.data_dir / "train.txt"
    val_txt = cfg.data_dir / "val.txt"
    tok_path = cfg.data_dir / "tokenizer.json"
    train_bin = cfg.data_dir / "train.bin"
    val_bin = cfg.data_dir / "val.bin"

    if not train_txt.exists():
        n_bytes = download_prefix(
            cfg.train_url, train_txt, max_bytes=cfg.max_train_bytes, transport=transport
        )
        print(f"Downloaded {n_bytes / 1e6:.2f} MB to {train_txt}")
    if not val_txt.exists():
        n_bytes = download_prefix(
            cfg.val_url, val_txt, max_bytes=cfg.max_val_bytes, transport=transport
        )
        print(f"Downloaded {n_bytes / 1e6:.2f} MB to {val_txt}")

    if cfg.tokenizer_path is not None:
        tok = Tokenizer.from_file(str(cfg.tokenizer_path))
        tok.no_padding()
        tok.no_truncation()
        if cfg.tokenizer_path.resolve() != tok_path.resolve():
            tok.save(str(tok_path))
    else:
        tok = (
            Tokenizer.from_file(str(tok_path))
            if tok_path.exists()
            else train_bpe_tokenizer([train_txt], tok_path, vocab_size=cfg.vocab_size)
        )
    size = max(tok.get_vocab().values()) + 1
    width = 2 if size <= 65536 else 4
    train_toks = (
        train_bin.stat().st_size // width
        if cfg.tokenizer_path is None and train_bin.exists()
        else encode_file_to_bin(train_txt, tok, train_bin)
    )
    val_toks = (
        val_bin.stat().st_size // width
        if cfg.tokenizer_path is None and val_bin.exists()
        else encode_file_to_bin(val_txt, tok, val_bin)
    )
    return CorpusArtifacts(
        train_txt=train_txt,
        val_txt=val_txt,
        tokenizer_path=tok_path,
        train_bin=train_bin,
        val_bin=val_bin,
        train_tokens=train_toks,
        val_tokens=val_toks, vocab_size=size, token_dtype=f"uint{width * 8}",
    )
