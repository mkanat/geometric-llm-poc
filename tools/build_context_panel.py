"""Pin identical UTF-8 contexts and continuations for 717M CD2 and two Qwen base models.

Inputs and reconstruction commands are in src/aro/EXPERIMENT_LEDGER.md.
All offsets are Python string indices into the NFC-normalized validation book.
No model outputs enter selection. The manifest contains no book text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aro.data.scaling_corpus import load_verified_tokenizer

if TYPE_CHECKING:
    from tokenizers import Tokenizer


BOOKS_SHA = "4f8b9439e027dc5acbe02da3f96fef8feeb5a079f6329655df68dc935aea508f"
EXCERPTS_SHA = "89bbb79add64a379e47bf6a46f9a16b0e9f5b35be5ddc07b3357ce42e0227b11"
TOKENIZERS = {
    "aro": "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849",
    "Qwen3-0.6B-Base": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "Qwen3.5-0.8B-Base": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
}
LEVELS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


@dataclass(frozen=True)
class Span:
    """One shared span with independently checked token counts in model order."""

    start: int
    utf8_bytes: int
    sha256: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Book:
    """Contexts end at target.start. The target ends just before stop."""

    index: int
    stop: int
    target: Span
    contexts: tuple[Span, ...]


def _ids(tok: Tokenizer, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def checked_span(
    tokenizers: tuple[Tokenizer, ...], text: str, start: int, continuation: str = "",
) -> Span:
    """Reject silent text changes, embedded control tokens and merges across the split."""
    if not text or not tokenizers:
        raise ValueError("Empty span or missing tokenizers")
    counts: list[int] = []
    for tok in tokenizers:
        ids = _ids(tok, text)
        if tok.decode(ids, skip_special_tokens=False) != text or set(tok.get_added_tokens_decoder()).intersection(ids):
            raise ValueError("Span failed lossless plain text round trip")
        if continuation and ids + _ids(tok, continuation) != _ids(tok, text + continuation):
            raise ValueError("Target boundary changes tokenization")
        counts.append(len(ids))
    raw = text.encode()
    return Span(start, len(raw), hashlib.sha256(raw).hexdigest(), tuple(counts))


def _book(index: int, raw: str, tokenizers: tuple[Tokenizer, ...]) -> Book:
    text = unicodedata.normalize("NFC", raw)
    offsets = tokenizers[0].encode(text, add_special_tokens=False).offsets
    # Leave room for the longest level when possible, avoiding the last page on longer books.
    pos = offsets[min(LEVELS[-1] + 128, len(offsets) - 1)][0]
    end = text.find(" ", min(len(text) - 512, max(int(len(text) * 0.7), pos)))
    stop = text.find(" ", end + 192)
    if end <= 0 or stop <= end:
        raise ValueError("Missing target boundary")
    tail = text[end:stop]
    target = checked_span(tokenizers, tail, end)
    prefix = tokenizers[0].encode(text[:end], add_special_tokens=False).offsets
    contexts: list[Span] = []
    for level in LEVELS:
        # Keep the 2K reference inside ARO's training window even for the last prediction.
        left = 2049 - target.tokens[0] if level == 2048 else level
        if len(prefix) < left:
            break
        start = text.find(" ", prefix[-left][0], end)
        if start < 0:
            raise ValueError("Missing context boundary")
        span = checked_span(tokenizers, text[start:end], start, tail)
        if level <= 2048 and span.tokens[0] + target.tokens[0] - 1 > 2048:
            raise ValueError("Reference exceeds ARO training length")
        # Teacher forcing consumes all but the last token. ARO extrapolation is intentional.
        if span.tokens[1] + target.tokens[1] - 1 > 32768:
            break
        if span.tokens[2] + target.tokens[2] - 1 > 262144:
            raise ValueError("Qwen3.5 input exceeds configured capacity")
        contexts.append(span)
    return Book(index, stop, target, tuple(contexts))


def _verified(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected input digest for {path}")
    return raw


def build(books: Path, excerpts: Path, paths: tuple[Path, ...]) -> dict[str, object]:
    """Validate the full revision against the B01 excerpts and build a nested panel."""
    texts = cast("list[str]", json.loads(_verified(books, BOOKS_SHA)))
    stored = cast("dict[str, list[dict[str, object]]]", json.loads(_verified(excerpts, EXCERPTS_SHA)))
    tokenizers = tuple(
        load_verified_tokenizer(path, expected_sha256=sha)
        for path, sha in zip(paths, TOKENIZERS.values(), strict=True)
    )
    rows: list[Book] = []
    for i, (text, doc) in enumerate(zip(texts, stored["docs"], strict=True)):
        if doc["doc_id"] != i or _ids(tokenizers[0], text[:65_000])[:8192] != doc["token_ids"]:
            raise ValueError(f"PG-19 excerpt mismatch at index {i}")
        rows.append(_book(i, text, tokenizers))
    if len({r.target.sha256 for r in rows}) != len(rows):
        raise ValueError("Duplicate target")
    complete = [r.index for r in rows if len(r.contexts) == len(LEVELS)]
    if not complete:
        raise ValueError("No complete context curves")
    return {
        "books_sha256": BOOKS_SHA, "tokenizer_sha256": TOKENIZERS, "model_order": list(TOKENIZERS),
        "nominal_aro_contexts": LEVELS, "complete_indices": complete, "books": [asdict(r) for r in rows],
    }


def main() -> None:
    """Read pinned inputs locally and write a new manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("books", "excerpts", "aro", "qwen3", "qwen35", "out"):
        _ = parser.add_argument(f"--{key}", type=Path, required=True)
    args = cast("dict[str, Path]", vars(parser.parse_args()))
    panel = build(args["books"], args["excerpts"], (args["aro"], args["qwen3"], args["qwen35"]))
    with args["out"].open("x", encoding="utf-8") as stream:
        json.dump(panel, stream, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    main()
