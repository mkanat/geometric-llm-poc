"""Tiny byte-level BPE tokenizer with the v5 special tokens, shared by the post-training tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.chat_format import V5_SPECIAL_TOKENS

if TYPE_CHECKING:
    from collections.abc import Iterable


def train_tiny_tokenizer(samples: Iterable[str], *, vocab_size: int = 384, min_frequency: int = 1) -> Tokenizer:
    """Train a byte-level BPE tokenizer on `samples` with literal-special encoding enabled."""
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        samples,
        trainer=BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    return tok
