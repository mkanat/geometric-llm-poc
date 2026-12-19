"""Sentence-aligned TinyStories validation and neutral synthetic backgrounds with zero leakage.

Splits `val.bin` on exact `<|endoftext|>` (`tid == eod_token_id`, from the corpus manifest) boundaries into strictly disjoint `dev`
(even story indices) and `test` (odd story indices) pools, excludes any story containing
forbidden entities or candidate answers, trims cleanly at sentence boundaries, and records
`(doc_index, start_token_offset, sha256_hex)` provenance hashes.

Note: `val.bin` is held out from LM training, with prior evaluation exposure from validation PPL.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch
    from tokenizers import Tokenizer

    from aro.data.deep_reasoning_templates import PoolSplit

type BackgroundSource = Literal["neutral_synthetic", "tinystories_val"]

# Neutral prose sentences strictly distinct from `reasoning_suites._NEUTRAL_FILLER_BLOCK`
# and free of all DEV/TEST evaluation animals, names, objects, containers, locations, and colors.
NEUTRAL_SYNTHETIC_SENTENCES: tuple[str, ...] = (
    "Warm wind drifted softly across the quiet afternoon.",
    "Bright clouds floated high above the distant horizon.",
    "Gentle rain tapped steadily against the wooden sill.",
    "Soft music played slowly until the evening grew calm.",
    "Sunlight shimmered warmly over the peaceful hillside.",
    "Cool air swept gently through the tall quiet pines.",
    "Early twilight settled smoothly across the open sky.",
    "Autumn leaves rustled quietly along the winding lane.",
    "Morning dew sparkled faintly in the crisp dawn air.",
    "Distant thunder rumbled softly beyond the misty ridge.",
    "Steady waves rolled calmly toward the sandy cove.",
    "Amber light faded slowly as dusk arrived outside.",
    "Fresh snow drifted silently across the quiet lawn.",
    "Spring blossoms swayed lightly in the pleasant breeze.",
    "Summer crickets chirped softly through the still dusk.",
    "Clear stars glimmered faintly above the sleeping hills.",
)

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


@dataclass(frozen=True, slots=True)
class StoryDocument:
    """One complete `<|endoftext|>`-delimited document from `val.bin` with provenance."""

    doc_index: int
    start_offset: int
    end_offset: int
    text: str
    sentences: tuple[str, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class BackgroundRequest:
    """Specification for assembling one clean leak-free background passage."""

    source: BackgroundSource
    pool_split: PoolSplit
    target_tokens: int
    forbidden_words: frozenset[str]
    start_cursor: int


@dataclass(frozen=True, slots=True)
class BackgroundExcerpt:
    """One verified leak-free background passage with exact provenance metadata."""

    source: BackgroundSource
    pool_split: PoolSplit
    text: str
    token_count: int
    doc_indices: tuple[int, ...]
    start_offsets: tuple[int, ...]
    sha256: str


def extract_val_documents(
    val_ids: torch.Tensor,
    tokenizer: Tokenizer,
    *,
    eod_token_id: int,
    pool_split: PoolSplit,
    max_docs: int = 600,
) -> tuple[StoryDocument, ...]:
    """Split `val_ids` on `eod_token_id` into disjoint `dev`/`test` story documents."""
    eos_tensor = (val_ids == eod_token_id).nonzero(as_tuple=False).flatten()
    eos_positions = [int(eos_tensor[i].item()) for i in range(int(eos_tensor.numel()))]
    boundaries = [0, *[pos + 1 for pos in eos_positions], len(val_ids)]
    want_mod = 0 if pool_split == "dev" else 1
    docs: list[StoryDocument] = []
    for doc_idx in range(len(boundaries) - 1):
        if doc_idx % 2 != want_mod:
            continue
        s0, s1 = boundaries[doc_idx], boundaries[doc_idx + 1]
        if s1 - s0 < 20:
            continue
        seg = val_ids[s0:s1]
        raw_ids = [int(tid) for tid in seg[seg != eod_token_id]]
        text = " ".join(tokenizer.decode(raw_ids).split())
        sents = tuple(m.group(0).strip() for m in _SENTENCE_RE.finditer(text) if len(m.group(0).strip()) >= 12)
        if len(sents) < 2:
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        docs.append(StoryDocument(doc_idx, s0, s1, text, sents, digest))
        if len(docs) >= max_docs:
            break
    return tuple(docs)


def contains_forbidden_word(text: str, forbidden_lower: frozenset[str]) -> bool:
    """Return True if any whole alphabetic word in `text` collides with `forbidden_lower`."""
    return any(m.group(0).lower() in forbidden_lower for m in re.finditer(r"[A-Za-z]+", text))


def _collect_synthetic(req: BackgroundRequest, forb: frozenset[str], tokenizer: Tokenizer) -> list[str]:
    n_pool = len(NEUTRAL_SYNTHETIC_SENTENCES)
    chosen: list[str] = []
    tok_count = 0
    for step in range(n_pool * 16):
        sent = NEUTRAL_SYNTHETIC_SENTENCES[(req.start_cursor + step) % n_pool]
        if contains_forbidden_word(sent, forb):
            continue
        s_toks = len(tokenizer.encode(" " + sent).ids)
        if tok_count > 0 and tok_count + s_toks > req.target_tokens + 10:
            break
        chosen.append(sent)
        tok_count += s_toks
        if tok_count >= req.target_tokens:
            break
    return chosen


def _collect_val_docs(
    req: BackgroundRequest,
    forb: frozenset[str],
    tokenizer: Tokenizer,
    val_docs: tuple[StoryDocument, ...],
) -> tuple[list[str], list[int], list[int]]:
    if not val_docs:
        raise ValueError("val_docs must be non-empty for source='tinystories_val'")
    chosen: list[str] = []
    used_docs: list[int] = []
    used_offsets: list[int] = []
    tok_count = 0
    n_docs = len(val_docs)
    for step in range(n_docs):
        doc = val_docs[(req.start_cursor + step) % n_docs]
        if contains_forbidden_word(doc.text, forb):
            continue
        added = False
        for sent in doc.sentences:
            s_toks = len(tokenizer.encode(" " + sent).ids)
            if tok_count > 0 and tok_count + s_toks > req.target_tokens + 12:
                break
            chosen.append(sent)
            tok_count += s_toks
            added = True
            if tok_count >= req.target_tokens:
                break
        if added:
            used_docs.append(doc.doc_index)
            used_offsets.append(doc.start_offset)
        if tok_count >= req.target_tokens:
            break
    return chosen, used_docs, used_offsets


def build_clean_background(
    req: BackgroundRequest,
    tokenizer: Tokenizer,
    *,
    val_docs: tuple[StoryDocument, ...] = (),
) -> BackgroundExcerpt:
    """Assemble a sentence-aligned background of `~req.target_tokens` strictly free of `forbidden_words`."""
    if req.target_tokens <= 0:
        return BackgroundExcerpt(
            source=req.source,
            pool_split=req.pool_split,
            text="",
            token_count=0,
            doc_indices=(),
            start_offsets=(),
            sha256=hashlib.sha256(b"").hexdigest()[:16],
        )
    forb = frozenset(w.lower() for w in req.forbidden_words)
    if req.source == "neutral_synthetic":
        chosen = _collect_synthetic(req, forb, tokenizer)
        used_docs: list[int] = []
        used_offsets: list[int] = []
    else:
        chosen, used_docs, used_offsets = _collect_val_docs(req, forb, tokenizer, val_docs)
    text = " ".join(chosen)
    actual_toks = len(tokenizer.encode(text).ids) if text else 0
    return BackgroundExcerpt(
        source=req.source,
        pool_split=req.pool_split,
        text=text,
        token_count=actual_toks,
        doc_indices=tuple(used_docs),
        start_offsets=tuple(used_offsets),
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    )
