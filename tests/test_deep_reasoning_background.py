"""Tests for sentence-aligned TinyStories and neutral synthetic backgrounds."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from aro.data.deep_reasoning_background import (
    NEUTRAL_SYNTHETIC_SENTENCES,
    BackgroundRequest,
    build_clean_background,
    contains_forbidden_word,
    extract_val_documents,
)

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer.json"


def _load_tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TOKENIZER_PATH))


def test_extract_val_documents_disjoint_dev_test_and_short_skip() -> None:
    tok = _load_tok()
    s_short = tok.encode("Hi there.").ids
    s_one_sent = tok.encode(
        "This single continuous narrative sentence runs for more than twenty tokens without ending early anywhere in the middle."
    ).ids
    s_dev = tok.encode(
        "The gentle breeze blew steadily across the tall sunlit hills today. Everyone smiled and watched the bright clouds pass slowly."
    ).ids
    s_test = tok.encode(
        "A quiet stream flowed softly past the mossy river stones today. Distant songbirds called brightly above the open meadow."
    ).ids
    val_ids = torch.tensor(
        [
            *s_dev,
            0,
            *s_short,
            0,
            *s_dev,
            0,
            *s_one_sent,
            0,
            *s_dev,
            0,
            *s_test,
            0,
            *s_dev,
            0,
            *s_test,
        ],
        dtype=torch.long,
    )

    dev_docs = extract_val_documents(
        val_ids, tok, eod_token_id=0, pool_split="dev", max_docs=1
    )
    test_docs = extract_val_documents(
        val_ids, tok, eod_token_id=0, pool_split="test", max_docs=10
    )
    assert len(dev_docs) == 1
    assert len(test_docs) == 2
    assert {d.doc_index for d in dev_docs}.isdisjoint({d.doc_index for d in test_docs})
    assert all(d.doc_index % 2 == 0 for d in dev_docs)
    assert all(d.doc_index % 2 == 1 for d in test_docs)


def test_extract_val_documents_splits_on_nonzero_eod_id() -> None:
    words = ["the", "a", "fox", "ran", "over", "hill", "and", "sat", "down", "by"]
    words += ["river", "quietly", ".", "[UNK]"]
    vocab = {w: i for i, w in enumerate(words)}
    eod = len(words)
    vocab["<|endoftext|>"] = eod
    tok = Tokenizer(WordLevel(vocab, "[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    assert tok.token_to_id("<|endoftext|>") == eod
    story = (
        "the fox ran over the hill and the river quietly . "
        "a fox sat down by the river and ran over the hill ."
    )
    s_ids = tok.encode(story).ids
    assert vocab["the"] == 0
    assert 0 in s_ids
    val_ids = torch.tensor([*s_ids, eod, *s_ids, eod, *s_ids], dtype=torch.long)

    docs = extract_val_documents(val_ids, tok, eod_token_id=eod, pool_split="dev")
    assert [d.doc_index for d in docs] == [0, 2]
    assert all(d.text == story for d in docs)
    assert all(len(d.sentences) == 2 for d in docs)
    assert [d.start_offset for d in docs] == [0, 2 * (len(s_ids) + 1)]
    # Token id 0 ("the") is ordinary text, never a document boundary.
    test_docs = extract_val_documents(val_ids, tok, eod_token_id=eod, pool_split="test")
    assert [d.doc_index for d in test_docs] == [1]


def test_build_clean_background_synthetic_val_zero_and_leak_filtering() -> None:
    tok = _load_tok()
    # Zero target tokens
    bg0 = build_clean_background(
        BackgroundRequest("neutral_synthetic", "test", 0, frozenset(), 0), tok
    )
    assert bg0.text == ""
    assert bg0.token_count == 0

    # Neutral synthetic skips forbidden words cleanly
    bg_syn = build_clean_background(
        BackgroundRequest(
            "neutral_synthetic", "test", 45, frozenset({"wind", "rain", "clouds"}), 0
        ),
        tok,
    )
    assert bg_syn.token_count >= 30
    assert not contains_forbidden_word(
        bg_syn.text, frozenset({"wind", "rain", "clouds"})
    )

    # TinyStories val_docs requires non-empty docs
    with pytest.raises(ValueError, match="val_docs must be non-empty"):
        _ = build_clean_background(
            BackgroundRequest("tinystories_val", "test", 40, frozenset(), 0),
            tok,
            val_docs=(),
        )

    # Extract docs with one forbidden doc and two clean docs (>= 20 tokens each)
    bad_story = tok.encode(
        "Mary carried a bright coin down the long quiet corridor today. Then Mary gently set the shining coin beside the tall doorway."
    ).ids
    ok_story1 = tok.encode(
        "Warm breezes moved slowly across the open lawn. Soft evening shadows drifted gently across the silent hillside toward the quiet coastal ridge."
    ).ids
    ok_story2 = tok.encode(
        "Gentle shimmering ripples drifted steadily across the calm blue harbor as distant fishermen folded their woven nets. Distant hills turned violet at sunset."
    ).ids
    val_ids = torch.tensor(
        [
            *bad_story,
            0,
            *bad_story,
            0,
            *ok_story1,
            0,
            *ok_story1,
            0,
            *ok_story2,
            0,
            *ok_story2,
        ],
        dtype=torch.long,
    )
    docs = extract_val_documents(
        val_ids, tok, eod_token_id=0, pool_split="test", max_docs=10
    )

    # Small target triggers sentence break inside ok_story1 AND skips ok_story2 (added=False)
    bg_small = build_clean_background(
        BackgroundRequest(
            "tinystories_val", "test", 10, frozenset({"mary", "coin"}), 0
        ),
        tok,
        val_docs=docs,
    )
    assert not contains_forbidden_word(bg_small.text, frozenset({"mary", "coin"}))
    assert len(bg_small.doc_indices) == 1

    bg_large = build_clean_background(
        BackgroundRequest(
            "tinystories_val", "test", 45, frozenset({"mary", "coin"}), 0
        ),
        tok,
        val_docs=docs,
    )
    assert not contains_forbidden_word(bg_large.text, frozenset({"mary", "coin"}))
    assert bg_large.token_count >= 25

    # Target larger than all available clean docs still terminates cleanly without looping
    bg_huge = build_clean_background(
        BackgroundRequest(
            "tinystories_val", "test", 500, frozenset({"mary", "coin"}), 0
        ),
        tok,
        val_docs=docs,
    )
    assert not contains_forbidden_word(bg_huge.text, frozenset({"mary", "coin"}))

    # Synthetic loop exhaustion when every synthetic sentence contains a forbidden word
    all_syn_words = frozenset(
        m.group(0).lower()
        for s in NEUTRAL_SYNTHETIC_SENTENCES
        for m in re.finditer(r"[A-Za-z]+", s)
    )
    bg_empty = build_clean_background(
        BackgroundRequest("neutral_synthetic", "test", 50, all_syn_words, 0), tok
    )
    assert bg_empty.token_count == 0
