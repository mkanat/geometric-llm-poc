"""Behavior tests for SOTA V=49,152 lossless tokenizer, benchmark firewall, dedup, and sharding."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from tokenizers import Tokenizer

from aro.data.sota_corpus import (
    SOTA_SPECIAL_TOKENS,
    BenchmarkFirewall,
    ExactDocDeduplicator,
    SotaCorpusRecipe,
    SotaSourceSpec,
    accept_code_document,
    build_sota_corpus_from_streams,
    build_sota_recipe,
    canonicalize_url,
    exact_token_bytes,
    train_sota_byte_bpe,
)
from aro.train.train_lm import BlockManifest, StridedBlock, StridedBlockReader

if TYPE_CHECKING:
    from pathlib import Path


def test_presets_and_recipe_validation() -> None:
    for name in ("smoke100m", "sota10b", "sota21b"):
        rec = build_sota_recipe(name)
        assert rec.vocab_size == 49_152
        assert rec.recipe_sha256() == build_sota_recipe(name).recipe_sha256()
        assert sum(s.share for s in rec.main_sources) == pytest.approx(1.0)
        assert sum(s.share for s in rec.extension_sources) == pytest.approx(1.0)
    bad = build_sota_recipe("smoke100m")
    with pytest.raises(ValueError, match="special_tokens"):
        _ = replace(bad, special_tokens=("<|pad|>",))
    with pytest.raises(ValueError, match="vocab_size"):
        _ = replace(bad, vocab_size=64)
    with pytest.raises(ValueError, match="uint16"):
        _ = replace(bad, vocab_size=70_000)
    with pytest.raises(ValueError, match="divisible"):
        _ = replace(bad, update_tokens=100)
    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        _ = replace(bad, main_sources=(replace(bad.main_sources[0], share=0.5),))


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
    assert rep.individual_digits_verified is True
    assert rep.unicode_supplementary_verified is True
    tok = Tokenizer.from_file(rep.tokenizer_path)
    tok.encode_special_tokens = True
    # Digits must never merge into multi-digit tokens.
    enc = tok.encode("9876543210", add_special_tokens=False)
    assert all(sum(c.isdigit() for c in t) <= 1 for t in enc.tokens)
    from aro.data.scaling_corpus import token_utf8_byte_lengths  # noqa: PLC0415

    # Default byte table derives all special token IDs from tokenizer metadata.
    assert token_utf8_byte_lengths(tok)[: len(SOTA_SPECIAL_TOKENS)] == (0,) * len(SOTA_SPECIAL_TOKENS)
    # Special tokens have 0 text bytes in token_byte_lengths.bin.
    blens = np.frombuffer((tmp_path / "token_byte_lengths.bin").read_bytes(), dtype=np.uint16)
    blens_list = [int(x) for x in blens.tolist()]
    for idx in range(len(SOTA_SPECIAL_TOKENS)):
        assert blens_list[idx] == 0
    sample = "Exact UTF-8 byte count \U00040000 42!\n"
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert exact_token_bytes([*ids, 0], blens) == len(sample.encode("utf-8"))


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
    assert canonicalize_url("https://www.Example.COM/a/b/") == canonicalize_url("http://example.com/a/b")

    dd = ExactDocDeduplicator()
    ok1, d1 = dd.accept("Hello   WORLD", url="https://www.example.com/doc/")
    ok2, d2 = dd.accept("hello world", url="https://other.test/x")
    ok3, _ = dd.accept("Distinct body text", url="http://example.com/doc")
    assert (ok1, ok2, ok3) == (True, False, False)
    assert d1 == d2
    # Code deduplication preserves case & indentation.
    ok_c1, _ = dd.accept("def F():\n    return 1\n", preserve_code_format=True)
    ok_c2, _ = dd.accept("def f():\n    return 1\n", preserve_code_format=True)
    assert (ok_c1, ok_c2) == (True, True)


def test_build_sota_corpus_sharded_blocks_compatible_with_strided_reader(  # noqa: PLR0914
    tmp_path: Path,
) -> None:
    tok_dir = tmp_path / "out"
    seed_texts = [
        f"Document {i}: alpha beta gamma delta epsilon zeta eta theta iota kappa.\n"
        for i in range(60)
    ] + [
        f"    def func_{i}(val: int) -> int:\n        return val + {i}\n"
        for i in range(40)
    ]
    tok_rep = train_sota_byte_bpe(seed_texts, tok_dir, vocab_size=384, max_utf8_bytes=64_000)
    main_srcs = (
        SotaSourceSpec("web_a", "r", None, "train", "text", "web", 0.6),
        SotaSourceSpec("code_b", "r", None, "train", "content", "code", 0.4),
    )
    ext_srcs = (
        SotaSourceSpec("long_web", "r", None, "train", "text", "web", 0.7, min_tokens=40, max_tokens_per_doc=80),
        SotaSourceSpec("fresh_web", "r", None, "train", "text", "web", 0.3, min_tokens=1),
    )
    recipe = SotaCorpusRecipe(
        preset_name="smoke100m",
        vocab_size=tok_rep.vocab_size,
        main_tokens=2048,
        extension_tokens=1024,
        dev_tokens=256,
        final_tokens=256,
        long_eval_docs=2,
        long_eval_min_tokens=40,
        shard_tokens=900,
        main_seq_len=16,
        extension_seq_len=32,
        update_tokens=64,
        tokenizer_fit_bytes=64_000,
        main_sources=main_srcs,
        extension_sources=ext_srcs,
        eval_holdout_mod=6,
    )
    fw = BenchmarkFirewall(ngram_words=6)
    _ = fw.add_benchmark_texts("tiny_eval", ["forbidden benchmark prompt string right here"])
    main_raw = {
        "web_a": [
            ("", None, None),
            ("forbidden benchmark prompt string right here", None, None),
            ("Duplicate doc body text repeated twice.\n", None, None),
            ("Duplicate doc body text repeated twice.\n", None, None),
            *[
                (f"  Leading spaces preserved in web doc {i} about oceans and stars {i * 7}.\n", f"https://a.test/{i}", None)
                for i in range(300)
            ],
        ],
        "code_b": [
            ("def bad_lic(): return 0\n", None, "gpl-3.0"),
            *[
                (f"def helper_{i}(x):\n    return x * {i + 1}\n", None, "mit")
                for i in range(300)
            ],
        ],
    }
    ext_raw = {
        "long_web": [
            ("Tiny.\n", "https://l.test/tiny", None),
            # A doc too short for min_tokens must not claim its URL from a later full-length copy.
            ("alpha beta gamma delta epsilon zeta eta theta iota kappa.\n", "https://l.test/page", None),
            (" ".join(f"page_word_{j}" for j in range(60)) + "\n", "https://l.test/page", None),
            *[
                (" ".join(f"longdoc_{i}_word_{j}" for j in range(60)) + "\n", None, None)
                for i in range(120)
            ],
        ],
        "fresh_web": [
            (f"Fresh short extension doc {i} with numbers {i * 13}.\n", None, None)
            for i in range(120)
        ],
    }
    summary = build_sota_corpus_from_streams(
        recipe,
        tok_dir,
        tokenizer_report=tok_rep,
        main_raw_streams=main_raw,
        extension_raw_streams=ext_raw,
        firewall=fw,
    )
    assert (tok_dir / "COMPLETE.json").is_file()
    assert summary.firewall.rejected_docs == 1
    assert (summary.dedup_dropped_content, summary.dedup_dropped_url) == (1, 0)
    assert summary.main_tokens == 2048
    assert summary.main_shards >= 2
    assert summary.extension_tokens == 1024
    assert summary.dev_stats.num_tokens == 256
    assert summary.final_stats.num_tokens == 256
    assert summary.long_eval_docs == 2
    # Main proportions should closely track the 60/40 target share.
    web_frac = summary.main_tokens_by_source["web_a"] / summary.main_tokens
    assert 0.50 <= web_frac <= 0.70

    # Verify `main/blocks.json` loads directly into `BlockManifest` and `StridedBlockReader`!
    raw_blocks = cast(
        "list[dict[str, object]]",
        json.loads((tok_dir / "main" / "blocks.json").read_text(encoding="utf-8")),
    )
    strided_blocks = tuple(
        StridedBlock(
            block_id=int(cast("int", b["block_id"])),
            filename=str(b["filename"]),
            binary_sha256=str(b["binary_sha256"]),
            tokenizer_sha256=str(b["tokenizer_sha256"]),
            byte_table_sha256=str(b["byte_table_sha256"]),
            source_revision=str(b["source_revision"]),
            document_provenance=str(b["document_provenance"]),
            deduplication=str(b["deduplication"]),
            previous_manifest_sha256=cast("str | None", b["previous_manifest_sha256"]),
            token_count=int(cast("int", b["token_count"])),
            streams=int(cast("int", b["streams"])),
            seq_len=int(cast("int", b["seq_len"])),
            reader_version=str(b["reader_version"]),
        )
        for b in raw_blocks
    )
    manifest = BlockManifest(strided_blocks)
    reader = StridedBlockReader(tok_dir, manifest)
    xb0, yb0 = reader.batch(0)
    assert xb0.shape == yb0.shape == (4, 16)
    # Also read from the second shard to verify appended EOD=0 invariant!
    xb_next, yb_next = reader.batch(strided_blocks[0].usable_updates)
    assert xb_next.shape == yb_next.shape == (4, 16)


def test_from_dict_roundtrips_and_validation_edges(tmp_path: Path) -> None:
    from dataclasses import asdict, replace  # noqa: PLC0415

    import pytest  # noqa: PLC0415

    from aro.data.sota_corpus import (  # noqa: PLC0415
        SotaTokenizerReport,
        mix_token_streams,
    )

    recipe = build_sota_recipe("smoke100m")
    assert SotaCorpusRecipe.from_dict(asdict(recipe)) == recipe
    with pytest.raises(ValueError, match="Unsupported domain"):
        _ = SotaSourceSpec.from_dict({**asdict(recipe.main_sources[0]), "domain": "invalid"})

    tok_rep = train_sota_byte_bpe(
        ["hello world 2026\n"] * 20, tmp_path, vocab_size=320, max_utf8_bytes=4096
    )
    assert SotaTokenizerReport.from_dict(asdict(tok_rep)) == tok_rep
    assert canonicalize_url("   ") == ""
    blens = np.frombuffer((tmp_path / "token_byte_lengths.bin").read_bytes(), dtype=np.uint16)
    assert exact_token_bytes([], blens) == 0

    # Verify exhausted stream handling and target_tokens truncation in mix_token_streams.
    s1 = SotaSourceSpec("a", "r", None, "train", "text", "web", 0.5)
    s2 = SotaSourceSpec("b", "r", None, "train", "text", "web", 0.5)
    empty_ids: list[int] = []
    mixed = list(
        mix_token_streams(
            (s1, s2),
            {"a": iter([([10, 11], b"a" * 16)]), "b": iter([(empty_ids, b"b" * 16)])},
            target_tokens=100,
        )
    )
    assert len(mixed) == 1
    assert mixed[0][0] == "a"

    # Cover recipe validation invariants.
    with pytest.raises(ValueError, match="special_tokens"):
        _ = replace(recipe, special_tokens=("<|pad|>",))
    with pytest.raises(ValueError, match="vocab_size"):
        _ = replace(recipe, vocab_size=100)
    with pytest.raises(ValueError, match="divisible"):
        _ = replace(recipe, update_tokens=500)
    with pytest.raises(ValueError, match="non-empty"):
        _ = replace(recipe, main_sources=())
    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        _ = replace(recipe, main_sources=(s1,))

    # Cover empty firewall/dedup/code-filter/writer edge branches.
    fw = BenchmarkFirewall(ngram_words=6)
    assert fw.add_benchmark_texts("empty", ["   ", "too short"]) == 0
    assert fw.discarded_spans == 2
    assert fw.match_task("   ") is None
    assert accept_code_document("x = 1\n", None)
    assert not accept_code_document("   ", "mit")
    assert not accept_code_document("x = 1\x00\n", "mit")
    with pytest.raises(ValueError, match="empty"):
        _ = train_sota_byte_bpe([], tmp_path / "empty_tok", vocab_size=320, max_utf8_bytes=1024)


def test_buffered_writers_edge_and_large_doc_flush(tmp_path: Path) -> None:
    from aro.data.sota_corpus import ExactFlatWriter, ShardedSplitWriter  # noqa: PLC0415

    blens = np.full(64, 2, dtype=np.uint16)
    blens[0] = 0

    flat_w = ExactFlatWriter(tmp_path / "flat.bin", target_tokens=3, byte_lengths=blens, eod_id=0)
    assert flat_w.write_doc([]) == 0
    assert flat_w.write_doc([10, 11, 12, 13]) == 3
    assert flat_w.write_doc([10]) == 0
    _ = flat_w.finalize()

    sh_w = ShardedSplitWriter(
        tmp_path,
        "sh_edge",
        target_tokens=10,
        shard_tokens=4,
        byte_lengths=blens,
        tokenizer_sha256="t",
        byte_table_sha256="b",
        streams=1,
        seq_len=2,
        source_revision="r",
        provenance="p",
        deduplication="d",
    )
    assert sh_w.write_doc([]) == 0
    assert sh_w.write_doc([10, 11]) == 3  # remaining_shard becomes 1 -> forces rollover on next doc
    assert sh_w.write_doc([10, 11]) == 3
    assert sh_w.write_doc([10, 11, 12, 13, 14]) == 2
    assert sh_w.total_tokens == 10
    assert sh_w.write_doc([10]) == 0
    _ = sh_w.finalize()

    # Cover large-doc direct flush path (>buf_cap) and buffer rollover on both writers.
    big_doc = np.full(24, 10, dtype="<u2")
    flat_big = ExactFlatWriter(
        tmp_path / "flat_big.bin", target_tokens=60, byte_lengths=blens, eod_id=0, buf_cap=16
    )
    assert flat_big.write_doc_array(np.full(10, 10, dtype="<u2")) == 11
    assert flat_big.write_doc_array(big_doc) == 25
    _ = flat_big.finalize()

    sh_big = ShardedSplitWriter(
        tmp_path,
        "sh_big",
        target_tokens=60,
        shard_tokens=60,
        byte_lengths=blens,
        tokenizer_sha256="t",
        byte_table_sha256="b",
        streams=1,
        seq_len=2,
        source_revision="r",
        provenance="p",
        deduplication="d",
        buf_cap=16,
    )
    assert sh_big.write_doc_array(np.full(10, 10, dtype="<u2")) == 11
    assert sh_big.write_doc_array(big_doc) == 25
    _ = sh_big.finalize()
