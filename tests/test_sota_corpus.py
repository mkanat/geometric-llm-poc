"""Behavior tests for SOTA V=49,152 lossless v5 tokenizer, benchmark firewall, dedup, and shard records."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np
import pytest
from tokenizers import Tokenizer

from aro.data.chat_format import V5_SPECIAL_TOKENS
from aro.data.scaling_corpus import token_utf8_byte_lengths
from aro.data.sota_corpus import (
    BenchmarkFirewall,
    ExactDocDeduplicator,
    SotaShardRecord,
    SotaTokenizerReport,
    accept_code_document,
    canonicalize_url,
    exact_token_bytes,
    train_sota_byte_bpe,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_train_sota_byte_bpe_lossless_digits_and_unicode(tmp_path: Path) -> None:
    texts = [
        "The year 2026 brings 12345 new scientific discoveries in physics and algebra.\n",
        "    def compute_norm(xs: list[float]) -> float:\n        return sum(x * x for x in xs)\n",
        "Supplementary plane \U00040000 and literal <|endoftext|> stay lossless.\n",
    ] * 25
    rep = train_sota_byte_bpe(
        texts, tmp_path, vocab_size=384, max_utf8_bytes=64_000
    )
    assert rep.eod_token_id == 0
    assert rep.special_tokens == V5_SPECIAL_TOKENS
    assert rep.individual_digits_verified is True
    assert rep.unicode_supplementary_verified is True
    tok = Tokenizer.from_file(rep.tokenizer_path)
    tok.encode_special_tokens = True
    # Digits must never merge into multi-digit tokens.
    enc = tok.encode("9876543210", add_special_tokens=False)
    assert all(sum(c.isdigit() for c in t) <= 1 for t in enc.tokens)

    # Default byte table derives all special token IDs from tokenizer metadata.
    assert token_utf8_byte_lengths(tok)[: len(V5_SPECIAL_TOKENS)] == (0,) * len(V5_SPECIAL_TOKENS)
    # Special tokens have 0 text bytes in token_byte_lengths.bin.
    blens = np.frombuffer((tmp_path / "token_byte_lengths.bin").read_bytes(), dtype=np.uint16)
    blens_list = [int(x) for x in blens.tolist()]
    for idx in range(len(V5_SPECIAL_TOKENS)):
        assert blens_list[idx] == 0
    sample = "Exact UTF-8 byte count \U00040000 42!\n"
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert exact_token_bytes(np.asarray([*ids, 0], dtype=np.uint16), blens) == len(sample.encode("utf-8"))


def test_benchmark_firewall_ngram_and_short_question_matching() -> None:
    fw = BenchmarkFirewall(ngram_words=13)
    long_q = (
        "Which planet in our solar system has the largest ring system made mostly of water ice"
    )
    short_q = "What is the boiling point of water at sea level?"
    assert fw.add_benchmark_texts("sciq_test", [long_q, short_q]) == 2
    assert (
        fw.match_task(
            "In astronomy, which planet in our solar system has the largest ring system made mostly of water ice and rock?"
        )
        == "sciq_test"
    )
    assert fw.match_task("Quiz: What is the boiling point of water at sea level? 100C.") == "sciq_test"
    assert fw.match_task("Completely unrelated essay about marine biology and coral reefs.") is None
    rep = fw.report()
    assert rep.rejected_docs == 2
    assert rep.rejections_by_task == {"sciq_test": 2}


def test_dedup_and_code_filtering() -> None:
    assert accept_code_document("def f(x):\n    return x + 1\n", "mit")
    assert not accept_code_document("def f(x): return x\n", "gpl-3.0")
    assert not accept_code_document("# DO NOT EDIT - auto-generated\nx = 1\n", "mit")
    assert not accept_code_document("x = 1\n", None)
    assert not accept_code_document("   ", "mit")
    assert not accept_code_document("x = 1\x00\n", "mit")
    assert canonicalize_url("https://www.Example.COM/a/b/") == canonicalize_url("http://example.com/a/b")
    assert canonicalize_url("   ") == ""

    dd = ExactDocDeduplicator()
    d1 = ExactDocDeduplicator.content_digest("Hello   WORLD")
    d2 = ExactDocDeduplicator.content_digest("hello world")
    d3 = ExactDocDeduplicator.content_digest("Distinct body text")
    u1 = hashlib.blake2b(canonicalize_url("https://www.example.com/doc/").encode(), digest_size=16).digest()
    u2 = hashlib.blake2b(canonicalize_url("https://other.test/x").encode(), digest_size=16).digest()
    u3 = hashlib.blake2b(canonicalize_url("http://example.com/doc").encode(), digest_size=16).digest()
    assert d1 == d2
    assert u1 == u3
    assert dd.accept_digest(d1, url_digest=u1) is True
    assert dd.accept_digest(d2, url_digest=u2) is False
    assert dd.accept_digest(d3, url_digest=u3) is False
    assert (dd.seen_docs, dd.dropped_content, dd.dropped_url) == (3, 1, 1)
    # Code deduplication preserves case & indentation.
    dc1 = ExactDocDeduplicator.content_digest("def F():\n    return 1\n", preserve_code_format=True)
    dc2 = ExactDocDeduplicator.content_digest("def f():\n    return 1\n", preserve_code_format=True)
    assert dc1 != dc2
    assert dd.accept_digest(dc1) is True
    assert dd.accept_digest(dc2) is True


def test_from_dict_roundtrips_and_validation_edges(tmp_path: Path) -> None:
    tok_rep = train_sota_byte_bpe(
        ["hello world 2026\n"] * 20, tmp_path, vocab_size=384, max_utf8_bytes=4096
    )
    assert SotaTokenizerReport.from_dict(asdict(tok_rep)) == tok_rep
    blens = np.frombuffer((tmp_path / "token_byte_lengths.bin").read_bytes(), dtype=np.uint16)
    assert exact_token_bytes(np.asarray([], dtype=np.uint16), blens) == 0

    rec = SotaShardRecord(
        block_id=0,
        filename="main/train-00000.bin",
        binary_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        byte_table_sha256="c" * 64,
        source_revision="r",
        document_provenance="p",
        deduplication="d",
        previous_manifest_sha256=None,
        token_count=65,
        utf8_bytes=128,
        num_docs=4,
        streams=4,
        seq_len=16,
    )
    assert len(rec.manifest_sha256()) == 64

    fw = BenchmarkFirewall(ngram_words=6)
    assert fw.add_benchmark_texts("empty", ["   ", "too short"]) == 0
    assert fw.discarded_spans == 2
    assert fw.match_task("   ") is None
    with pytest.raises(ValueError, match="empty"):
        _ = train_sota_byte_bpe([], tmp_path / "empty_tok", vocab_size=384, max_utf8_bytes=1024)
