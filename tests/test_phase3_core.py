"""Tests for Phase 3 corpus/tokenizer hygiene, exact-byte eval, copy controls, and model hooks."""

from __future__ import annotations

import hashlib
import math
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from aro.data.phase3_corpus import (
    ExactEvalDocument,
    Phase3RawDoc,
    audit_split_leakage,
    byte_level_unicode_to_byte,
    classify_prose_span,
    cluster_near_duplicates,
    collect_exact_utf8_byte_prefix,
    decode_token_ids_to_bytes,
    deterministic_cluster_sort_key,
    load_exact_eval_panel,
    load_phase3_tokenizer,
    normalized_content_sha256,
    pack_exact_eval_panel,
    save_exact_eval_panel,
    token_id_byte_table,
    token_utf8_byte_lengths,
    train_phase3_byte_bpe,
    verify_byte_roundtrip_cases,
    word_5shingles,
)
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import build_adamw, configure_highest_precision, seed_all
from aro.qualify import (
    ParityExecutionPair,
    cross_eval_prob_matrix,
    eager_accum_fb,
    measure_causal_leakage,
    measure_sim_invariance_breakdown,
    verify_training_parity,
)
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.phase3_eval import (
    CacheScoreInputs,
    ExactDocScore,
    ExactPanelEvalConfig,
    RollingScoreOptions,
    answer_blind_successor_edit,
    classify_long_target_strata,
    empirical_distant_cache_probs,
    evaluate_exact_doc_panel,
    evaluate_exact_doc_panel_serial,
    fit_ngram_cache_weights,
    paired_doc_ratio_bootstrap,
    reduce_dev_windows,
    score_exact_rolling_windows,
    score_ngram_cache_nll,
    slice_exact_panel_targets,
    target_conditioned_bigram_removal,
)
from aro.train.train_lm import (
    FINEWEB_BLOCK_ZERO,
    BlockManifest,
    CudaGraphStepRunner,
    StridedBlockReader,
    make_lm_loss_fn,
    next_strided_packed_batch,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from aro.train.train_lm import StridedBlock


def test_phase3_tokenizer_byte_exact_and_prefix_truncation(tmp_path: Path) -> None:
    """Verify exact UTF-8 byte prefixing, literal EOD handling, and partial multibyte counts."""
    with pytest.raises(ValueError, match="positive"):
        _ = collect_exact_utf8_byte_prefix(["a"], 0)
    sel, used = collect_exact_utf8_byte_prefix(["", "ab\U0001f680", "more"], 4)
    assert sel == ["ab"]
    assert used == 2
    assert collect_exact_utf8_byte_prefix(["abcd", "efgh"], 4) == (["abcd"], 4)
    assert collect_exact_utf8_byte_prefix(["\U0001f680"], 2) == ([], 0)

    with pytest.raises(ValueError, match="zero bytes"):
        _ = train_phase3_byte_bpe(["", ""], tmp_path / "empty.json", vocab_size=300)

    docs = [
        "  Leading spaces and trailing newline.\n",
        "Photosynthesis converts sunlight and water into glucose and oxygen.",
        "Caf\u00e9 na\u00efve \u03b1+\u03b2 \U0001f680 literal <|endoftext|> marker inside text.",
    ] * 10
    tok_path = tmp_path / "p3_bpe.json"
    rep, byte_lens = train_phase3_byte_bpe(
        docs, tok_path, vocab_size=320, max_utf8_bytes=4096, extra_roundtrip_texts=["  <|endoftext|>  "]
    )
    assert rep.missing_byte_symbols == 0
    assert rep.roundtrip_failures == ()
    assert rep.partial_multibyte_verified is True
    assert rep.eod_token_id == 0
    assert byte_lens[0] == 0
    assert len(byte_level_unicode_to_byte()) == 256

    tok = load_phase3_tokenizer(tok_path)
    btab = token_id_byte_table(tok)
    assert token_utf8_byte_lengths(tok) == byte_lens
    sample = "  literal <|endoftext|> \U0001f680  "
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert 0 not in ids
    assert decode_token_ids_to_bytes(ids, btab) == sample.encode("utf-8")
    assert sum(byte_lens[i] for i in ids) == len(sample.encode("utf-8"))
    assert len(verify_byte_roundtrip_cases(tok, ["abc"], eod_id=0, byte_table=btab, byte_lengths=[0] * len(byte_lens))) == 1
    no_eod = Tokenizer(models.BPE())
    no_eod.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    no_eod.train_from_iterator(
        ["hello"],
        trainer=trainers.BpeTrainer(vocab_size=260, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )
    assert len(token_id_byte_table(no_eod)) == no_eod.get_vocab_size()


def test_phase3_dedup_leakage_and_prose_screen() -> None:
    """Test exact + MinHash LSH Jaccard clustering, split leakage audit, and prose screening."""
    assert word_5shingles("too short") == frozenset()
    with pytest.raises(ValueError, match="divisible"):
        _ = cluster_near_duplicates([], num_perm=10, num_bands=3)

    base = "The quick brown fox jumps over the lazy dog near the quiet river bank every morning."
    near = "The quick brown fox jumps over the lazy dog near the quiet river bank every evening."
    other = "Quantum mechanics describes wave functions and operators in complex Hilbert spaces."
    raw_docs = [
        Phase3RawDoc("d0", "s0", "https://a.example/0", base, normalized_content_sha256(base)),
        Phase3RawDoc("d1", "s0", "", "diff same src", normalized_content_sha256("diff same src")),
        Phase3RawDoc("d2", "s2", "https://a.example/0", "diff same url", normalized_content_sha256("diff same url")),
        Phase3RawDoc("d3", "s3", "https://a.example/3", "  " + base.upper(), normalized_content_sha256(base)),
        Phase3RawDoc("d4", "s4", "https://a.example/4", near, normalized_content_sha256(near)),
        Phase3RawDoc("d5", "s5", "https://a.example/5", other, normalized_content_sha256(other)),
        Phase3RawDoc("d6", "", "", "tiny", normalized_content_sha256("tiny")),
    ]
    crep = cluster_near_duplicates(raw_docs, jaccard_threshold=0.75, num_perm=64, num_bands=16)
    assert crep.exact_merges == 3
    assert crep.verified_jaccard_merges == 1
    assert len(set(crep.cluster_ids[:5])) == 1
    assert crep.cluster_ids[5] != crep.cluster_ids[0]
    assert len(deterministic_cluster_sort_key("c0")) == 64

    clean = audit_split_leakage({"train": [raw_docs[0]], "dev": [raw_docs[5]]}, historical_hashes={"deadbeef"})
    assert clean.passed is True
    dirty = audit_split_leakage(
        {"train": [raw_docs[0]], "dev": [raw_docs[3]]},
        historical_sources={"s0"},
        historical_urls={"https://a.example/0"},
        historical_hashes={raw_docs[0].normalized_sha256},
    )
    assert dirty.passed is False
    assert dirty.cross_split_hash_overlaps == 1
    assert dirty.historical_source_overlaps == 1

    assert classify_prose_span("").is_clean_prose is False
    assert classify_prose_span("   \n\n  ").is_clean_prose is False
    assert classify_prose_span("CHAPTER ONE\nIII\nSection ...... 12\n").is_clean_prose is False
    prose = (
        "In the nineteenth century, botanists observed that leaves absorb light and produce sugars. "
        "Careful experiments later mapped every step of the metabolic pathway in chloroplasts."
    )
    assert classify_prose_span(prose).is_clean_prose is True


def test_phase3_pack_save_load_eval_panel(tmp_path: Path) -> None:
    """Test exact evaluation panel packing, serialization, and boundary-ID rejection."""
    t0 = "The quick brown fox jumps over the lazy dog near the quiet river."
    t1 = "Quantum mechanics describes wave functions in complex Hilbert spaces."
    tok_path = tmp_path / "tok.json"
    rep, blens = train_phase3_byte_bpe([t0, t1] * 10, tok_path, vocab_size=300, max_utf8_bytes=4096)
    tok = load_phase3_tokenizer(tok_path)
    docs = [
        Phase3RawDoc("empty", "", "", "", ""),
        Phase3RawDoc("d0", "s0", "", t0, normalized_content_sha256(t0)),
        Phase3RawDoc("d1", "s1", "", t1, normalized_content_sha256(t1)),
    ]
    with pytest.raises(ValueError, match="positive"):
        _ = pack_exact_eval_panel(docs, tok, blens, target_text_tokens=0, eod_id=0)
    full_panel, nt_all, _ = pack_exact_eval_panel(docs, tok, blens, target_text_tokens=500, eod_id=rep.eod_token_id)
    assert len(full_panel) == 2
    assert nt_all < 500
    panel, nt, nb = pack_exact_eval_panel(docs, tok, blens, target_text_tokens=20, eod_id=rep.eod_token_id)
    assert nt == 20
    assert nb == sum(d.num_utf8_bytes for d in panel)
    p_path = tmp_path / "panel.json"
    _ = save_exact_eval_panel(p_path, panel, eod_id=0, tokenizer_sha256=rep.tokenizer_sha256)
    loaded = load_exact_eval_panel(p_path)
    assert loaded[1] == 0
    assert loaded[2] == rep.tokenizer_sha256
    assert loaded[0] == panel

    tok.encode_special_tokens = False
    with pytest.raises(ValueError, match="boundary eod_id"):
        _ = pack_exact_eval_panel(
            [Phase3RawDoc("bad", "sb", "", "a <|endoftext|> b", "h")], tok, blens, target_text_tokens=10, eod_id=0
        )


def test_exact_doc_panel_eval_matches_serial_and_bootstrap() -> None:
    """Verify batched exact-byte eval matches serial reference on ARO and GPT + ratio bootstrap."""
    seed_all(0)
    dev = torch.device("cpu")
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=32, max_seq_len=64, num_channels=4, spatial_dim=4, n_layers=2, n_heads=2,
            scalar_dim=8, time_ruler_mode="linear", attn_kernel="algebraic", gate_mode="algebraic",
            readout_mode="alg_gap", use_witness=True, witness_heads=1, witness_match_channels=2,
        )
    )
    gpt = StandardGPTBaseline(GPTConfig(vocab_size=32, max_seq_len=64, d_model=16, n_heads=2, n_layers=2))
    blens = [0] + [2] * 31
    docs = [
        ExactEvalDocument("d0", "s0", "h0", tuple(range(1, 14)), 13, 26),
        ExactEvalDocument("d1", "s1", "h1", tuple(range(2, 9)), 7, 14),
    ]
    top_mask = torch.zeros(32, dtype=torch.bool)
    top_mask[:8] = True
    cfg = ExactPanelEvalConfig(eod_id=0, seq_len=8, batch_windows=2, top256_mask=top_mask)

    for model in (aro, gpt):
        fast = evaluate_exact_doc_panel(model, docs, cfg, device=dev)
        serial = evaluate_exact_doc_panel_serial(model, docs, eod_id=0, device=dev, seq_len=8)
        assert fast.num_text_targets == 20
        assert fast.num_utf8_bytes == 40
        assert abs(fast.nll - serial.nll) < 1e-6
        assert abs(fast.bpb - serial.bpb) < 1e-6
        assert abs(fast.ppl - math.exp(fast.nll)) < 1e-6
        assert math.isclose(fast.top1_acc, serial.top1_acc, abs_tol=1e-12)

    sliced = slice_exact_panel_targets(docs, blens, max_targets=15)
    assert sum(d.num_text_targets for d in sliced) == 15
    assert sliced[1].num_utf8_bytes == 4
    assert len(slice_exact_panel_targets(docs, blens, max_targets=13)) == 1
    with pytest.raises(ValueError, match="positive"):
        _ = slice_exact_panel_targets(docs, blens, max_targets=0)
    with pytest.raises(ValueError, match="positive"):
        _ = evaluate_exact_doc_panel(aro, docs, ExactPanelEvalConfig(eod_id=0, seq_len=0), device=dev)
    with pytest.raises(ValueError, match="document boundary"):
        _ = evaluate_exact_doc_panel(aro, docs, ExactPanelEvalConfig(eod_id=0, max_targets=5), device=dev)
    assert evaluate_exact_doc_panel(aro, docs, ExactPanelEvalConfig(eod_id=0, max_targets=13), device=dev).num_text_targets == 13
    assert evaluate_exact_doc_panel(aro, docs, ExactPanelEvalConfig(eod_id=0, max_targets=20), device=dev).num_text_targets == 20
    assert math.isclose(
        evaluate_exact_doc_panel(
            aro, docs, ExactPanelEvalConfig(eod_id=0, seq_len=8, top256_mask=torch.ones(32, dtype=torch.bool)), device=dev
        ).rare_nll,
        0.0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        evaluate_exact_doc_panel(
            aro, docs, ExactPanelEvalConfig(eod_id=0, seq_len=8, top256_mask=torch.zeros(32, dtype=torch.bool)), device=dev
        ).freq_nll,
        0.0,
        abs_tol=1e-12,
    )
    with pytest.raises(ValueError, match="at least one"):
        _ = evaluate_exact_doc_panel(aro, [], ExactPanelEvalConfig(eod_id=0), device=dev)

    fa = evaluate_exact_doc_panel(aro, docs, ExactPanelEvalConfig(eod_id=0, seq_len=8), device=dev)
    fb = evaluate_exact_doc_panel(gpt, docs, ExactPanelEvalConfig(eod_id=0, seq_len=8), device=dev)
    boot = paired_doc_ratio_bootstrap(fa.docs, fb.docs, num_resamples=100, seed=42)
    assert abs(boot["diff_nll"] - (fa.nll - fb.nll)) < 1e-12
    assert boot["diff_bpb_ci95_lo"] <= boot["diff_bpb"] <= boot["diff_bpb_ci95_hi"]
    with pytest.raises(ValueError, match="identically aligned"):
        _ = paired_doc_ratio_bootstrap([], fb.docs)
    with pytest.raises(ValueError, match="Mismatched"):
        _ = paired_doc_ratio_bootstrap([ExactDocScore("x", 1, 2, 1.0)], [ExactDocScore("y", 1, 2, 1.0)])


def test_paired_bpb_across_tokenizers() -> None:
    """Match the bytes actually scored, even for a prefix ending mid-character."""
    seed_all(42)
    model = AROLanguageModel(AROLMConfig(
        vocab_size=32, num_channels=4, spatial_dim=4, n_layers=1, n_heads=2, scalar_dim=8,
    ))
    cfg = ExactPanelEvalConfig(eod_id=0, seq_len=4, byte_table=(b"", b"a", b"\xc3", b"a\xc3", b"b\xc3"))
    doc = ExactEvalDocument("prefix", "src", "same", (1, 2), 2, 2)

    def score(d: ExactEvalDocument) -> tuple[ExactDocScore, ...]:
        return evaluate_exact_doc_panel(model, [d], cfg, device=torch.device("cpu")).docs

    a = score(doc)
    b = score(replace(doc, token_ids=(3,), num_text_targets=1))
    result = paired_doc_ratio_bootstrap(a, b, bpb_only=True)
    assert not any("nll" in key for key in result)
    expected = (a[0].sum_nll - b[0].sum_nll) / (2 * math.log(2))
    assert result["diff_bpb"] == result["diff_bpb_ci95_lo"] == result["diff_bpb_ci95_hi"] == expected
    with pytest.raises(ValueError, match="target counts"):
        _ = paired_doc_ratio_bootstrap(a, b)
    other = score(replace(doc, token_ids=(4,), num_text_targets=1))
    with pytest.raises(ValueError, match="alignment"):
        _ = paired_doc_ratio_bootstrap(b, other, bpb_only=True)
    with pytest.raises(ValueError, match="alignment"):
        _ = paired_doc_ratio_bootstrap(a, [replace(a[0], num_utf8_bytes=1)])
    legacy = [replace(a[0], scored_bytes_sha256=None)]
    with pytest.raises(ValueError, match="digest"):
        _ = paired_doc_ratio_bootstrap(legacy, legacy, bpb_only=True)
    with pytest.raises(ValueError, match="unique"):
        _ = paired_doc_ratio_bootstrap(a * 2, a * 2)
    with pytest.raises(ValueError, match="Invalid counts"):
        _ = paired_doc_ratio_bootstrap(a, [replace(a[0], sum_nll=math.nan)])
    with pytest.raises(ValueError, match="target count"):
        _ = score(replace(doc, num_text_targets=1))
    with pytest.raises(ValueError, match="byte count"):
        _ = score(replace(doc, num_utf8_bytes=3))
    with pytest.raises(ValueError, match="special token"):
        _ = score(replace(doc, token_ids=(0, 1)))


def test_step2_strata_and_causal_edits() -> None:
    """Test Step 2 strata classification, answer-blind swaps, and target bigram removal."""
    span = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 10, 11, 12, 13, 14, 15, 2, 3, 9, 3, 10, 2, 99]
    strata = classify_long_target_strata(span, base_len=6, long_len=20, n_targets=4)
    assert strata[0].category == "neither_bigram"
    assert strata[1].category == "distant_bigram_only"
    assert strata[3].in_distant_unigram is False
    span2 = [1, 5, 6, 2, 3, 4, 5, 6, 7, 8, 9, 10, 5, 6, 7, 11, 12, 5, 6, 5, 6, 12]
    assert classify_long_target_strata(span2, base_len=6, long_len=20, n_targets=2)[0].category == "both_bigram"
    span3 = [1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 5, 6, 18, 19, 5, 6]
    assert classify_long_target_strata(span3, base_len=6, long_len=20, n_targets=1)[0].category == "recent_bigram_only"
    with pytest.raises(ValueError, match="Span length"):
        _ = classify_long_target_strata([1, 2, 3], base_len=2, long_len=4, n_targets=2)

    # Include repeated tokens across quartiles so exact (pos_quartile, freq_bucket) sham bins exist.
    d_pref = [
        10, 2, 3, 11, 12, 11, 13, 14, 15, 2, 3, 16, 17, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27
    ]
    ab = answer_blind_successor_edit(d_pref, prev_tok=2, seed=42, max_swaps=8)
    assert ab.feasible is True
    assert ab.num_swaps >= 1
    assert sorted(ab.edited_d) == sorted(d_pref)
    assert sorted(ab.sham_d) == sorted(d_pref)
    assert ab.edited_d[0] == d_pref[0]
    assert ab.edited_d[-1] == d_pref[-1]
    assert answer_blind_successor_edit(d_pref, prev_tok=2, seed=42, max_swaps=1).num_swaps == 1
    assert answer_blind_successor_edit([1, 2, 3], prev_tok=1, seed=0).feasible is False
    # Exercise tight sham pools, adjacent skips, no-partner skip, and freq>=5 bucket
    ab_tight = answer_blind_successor_edit([1, 2, 3, 2, 3, 4, 4, 4, 4, 4, 5], prev_tok=2, seed=1, max_swaps=4)
    assert ab_tight.original_matches == 2
    ab_nopart = answer_blind_successor_edit([1, 2, 3, 2, 3, 2, 3, 2], prev_tok=2, seed=1, max_swaps=4)
    assert ab_nopart.num_swaps == 0
    ab_one_sham = answer_blind_successor_edit([1, 2, 3, 9, 2, 4, 2, 5, 8], prev_tok=2, seed=2, max_swaps=4)
    assert ab_one_sham.feasible is False
    ab_two_exhaust = answer_blind_successor_edit(
        [1, 2, 3, 9, 2, 4, 2, 7, 8, 2, 5, 1], prev_tok=2, seed=3, max_swaps=4
    )
    assert ab_two_exhaust.original_matches >= 2

    tc = target_conditioned_bigram_removal(d_pref, prev_tok=2, target_tok=3, seed=42)
    assert tc.feasible is True
    assert tc.original_matches == 2
    assert tc.edited_matches == 0
    assert tc.sham_matches == 2
    assert sorted(tc.edited_d) == sorted(d_pref)
    assert sorted(tc.sham_d) == sorted(d_pref)
    tc_zero = target_conditioned_bigram_removal(d_pref, prev_tok=99, target_tok=3, seed=42)
    assert tc_zero.feasible is True
    assert tc_zero.num_swaps == 0
    assert target_conditioned_bigram_removal([2, 3, 4], prev_tok=2, target_tok=3, seed=42).feasible is False
    assert target_conditioned_bigram_removal([2, 3, 2, 3, 2, 3], prev_tok=2, target_tok=3, seed=42, max_attempts=4).feasible is False
    assert target_conditioned_bigram_removal([2, 3, 2, 4, 2], prev_tok=2, target_tok=3, seed=1).feasible is False


def _changed_hist(orig: list[int], mod: tuple[int, ...]) -> dict[tuple[int, int], int]:
    n = len(orig)
    counts = {tok: orig.count(tok) for tok in set(orig)}
    out: dict[tuple[int, int], int] = {}
    for idx, (old, new) in enumerate(zip(orig, mod, strict=True)):
        if old != new:
            q = min(3, (idx * 4) // n)
            c = counts[old]
            fb = 0 if c <= 1 else (1 if c <= 4 else 2)
            out[(q, fb)] = out.get((q, fb), 0) + 1
    return out


def test_step2_exact_sham_histogram_parity_and_negatives() -> None:
    """Verify exact changed-position (quartile, freq) histogram parity & rejection of unmatched/identical swaps."""
    d_pref = [
        10, 2, 3, 11, 12, 11, 13, 14, 15, 2, 3, 16, 17, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27
    ]
    ab = answer_blind_successor_edit(d_pref, prev_tok=2, seed=42, max_swaps=8)
    assert ab.feasible is True
    assert _changed_hist(d_pref, ab.edited_d) == _changed_hist(d_pref, ab.sham_d)
    assert sum(_changed_hist(d_pref, ab.edited_d).values()) == 2 * ab.num_swaps

    tc = target_conditioned_bigram_removal(d_pref, prev_tok=2, target_tok=3, seed=42)
    assert tc.feasible is True
    assert _changed_hist(d_pref, tc.edited_d) == _changed_hist(d_pref, tc.sham_d)
    assert sum(_changed_hist(d_pref, tc.edited_d).values()) == 2 * tc.num_swaps

    # Negative: unmatched frequency bin -> no fallback allowed (infeasible, zero unmatched swaps).
    no_bin = [10, 2, 3, 11, 12, 13, 14, 2, 3, 15, 16, 17, 18, 19, 20, 21]
    ab_unmatched = answer_blind_successor_edit(no_bin, prev_tok=2, seed=42, max_swaps=4)
    assert ab_unmatched.feasible is False
    assert ab_unmatched.num_swaps == 0
    assert ab_unmatched.edited_d == ab_unmatched.sham_d
    tc_unmatched = target_conditioned_bigram_removal(no_bin, prev_tok=2, target_tok=3, seed=42, max_attempts=16)
    assert tc_unmatched.feasible is False
    assert tc_unmatched.num_swaps == 0

    # Negative: identical-token sham candidates only -> never creates a zero-change or smaller sham.
    ident_pool = [10, 2, 3, 11, 12, 11, 11, 11, 2, 3, 13, 14, 15, 16, 17, 18]
    ab_ident = answer_blind_successor_edit(ident_pool, prev_tok=2, seed=42, max_swaps=4)
    assert _changed_hist(ident_pool, ab_ident.edited_d) == _changed_hist(ident_pool, ab_ident.sham_d)
    assert sum(_changed_hist(ident_pool, ab_ident.sham_d).values()) == 2 * ab_ident.num_swaps


def test_step2_answer_blind_protects_future_successors_and_falls_back() -> None:
    """Verify answer-blind matching avoids blocking future successors and falls back deterministically."""
    # Length 48 (12 indices per quartile) so sham pools are never starved.
    # Place successors of prev_tok=2 at indices 2, 14, 26, 38; every non-adjacent partner
    # pool has both safe partners and partners adjacent to future successors (13, 15, 25, 27, 37, 39).
    d_protect = [100 + i for i in range(48)]
    for idx, succ_tok in ((1, 2), (2, 3), (13, 2), (14, 4), (25, 2), (26, 5), (37, 2), (38, 6)):
        d_protect[idx] = succ_tok
    for seed in range(20):
        ab = answer_blind_successor_edit(d_protect, prev_tok=2, seed=seed, max_swaps=8)
        assert ab.feasible is True
        assert ab.original_matches == 4
        assert ab.num_swaps == 4
        assert _changed_hist(d_protect, ab.edited_d) == _changed_hist(d_protect, ab.sham_d)
        assert sum(_changed_hist(d_protect, ab.edited_d).values()) == 8

    # Fallback: every non_succ index {3, 6, 9, 12} is adjacent to a successor in {2, 5, 8, 11, 14},
    # so safe_partners is empty on the first successor and deterministic fallback to non_succ must fire.
    d_fallback = [10, 2, 3, 11, 2, 4, 12, 2, 5, 13, 2, 6, 14, 2, 7, 15]
    ab_fb = answer_blind_successor_edit(d_fallback, prev_tok=2, seed=0, max_swaps=4)
    assert ab_fb.feasible is True
    assert ab_fb.num_swaps >= 1
    assert _changed_hist(d_fallback, ab_fb.edited_d) == _changed_hist(d_fallback, ab_fb.sham_d)
    assert sum(_changed_hist(d_fallback, ab_fb.edited_d).values()) == 2 * ab_fb.num_swaps


def test_step2_rolling_scoring_and_cache_fit() -> None:
    """Test rolling scoring and empirical distant-prefix n-gram cache fitting."""
    seed_all(1)
    dev = torch.device("cpu")
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=32, max_seq_len=32, num_channels=4, spatial_dim=4, n_layers=1, n_heads=2,
            scalar_dim=0, time_ruler_mode="linear", attn_kernel="algebraic", gate_mode="algebraic",
            readout_mode="alg_gap", use_witness=False,
        )
    )
    nlls, probs = score_exact_rolling_windows(
        aro, [[1, 2, 3, 4], [2, 3, 4, 5]], [5, 6], device=dev,
        options=RollingScoreOptions(batch_size=1, return_probs=True),
    )
    assert nlls.shape == (2,)
    assert probs is not None
    assert probs.shape == (2, 32)
    nlls2, probs2 = score_exact_rolling_windows(aro, [[1, 2, 3, 4]], [5], device=dev)
    assert nlls2.shape == (1,)
    assert probs2 is None
    gpt = StandardGPTBaseline(GPTConfig(vocab_size=32, max_seq_len=32, d_model=16, n_heads=2, n_layers=1))
    nlls_g, _ = score_exact_rolling_windows(gpt, [[1, 2, 3, 4]], [5], device=dev)
    assert nlls_g.shape == (1,)
    with pytest.raises(ValueError, match="non-empty"):
        _ = score_exact_rolling_windows(aro, [], [], device=dev)

    pu, pb, ho = empirical_distant_cache_probs([10, 2, 3, 11, 2, 7, 12], prev_tok=2, target_tok=3)
    assert ho is True
    assert abs(pb - 0.5) < 1e-12
    assert pu > 0.0
    assert empirical_distant_cache_probs([], 2, 3) == (0.0, 0.0, False)
    assert empirical_distant_cache_probs([1, 4, 5], 2, 3)[2] is False

    c_in = CacheScoreInputs(
        roll_target_probs=np.array([0.05, 0.10, 0.20]),
        d_uni_probs=np.array([0.10, 0.10, 0.00]),
        d_bi_probs=np.array([0.90, 0.00, 0.00]),
        has_outgoing=np.array([True, False, False]),
    )
    full_fit = fit_ngram_cache_weights(c_in, unigram_only=False)
    uni_fit = fit_ngram_cache_weights(c_in, unigram_only=True)
    assert full_fit[1] > 0.0
    assert math.isclose(uni_fit[1], 0.0, abs_tol=1e-12)
    assert uni_fit[0] >= 0.0
    assert full_fit[0] >= 0.0
    assert score_ngram_cache_nll(c_in, weight_uni=full_fit[0], weight_bi=full_fit[1]).shape == (3,)


def test_anchor_only_witness_and_cross_eval_matrix() -> None:
    """Test anchor-only witness mask agreement (eager vs static session) and cross-eval matrix."""
    seed_all(2)
    cfg = AROLMConfig.from_dict(
        {
            "vocab_size": 24, "max_seq_len": 32, "num_channels": 8, "spatial_dim": 4, "n_layers": 1,
            "n_heads": 2, "scalar_dim": 0, "use_witness": True, "witness_heads": 2,
            "witness_match_channels": 4, "witness_window": 8, "witness_anchor_only_window": True,
        },
        strict=True,
    )
    model = AROLanguageModel(cfg)
    assert model.witness_layer is not None
    anc_w, rel_w, q_ent_w, q_rel_w = model.witness_layer.bank_weights()
    assert anc_w.shape == (2, 8)
    assert float(anc_w[:, 4:].sum().item()) > 0.0
    assert float(rel_w[:, 5:].abs().max().item()) < 1e-12
    assert float(q_ent_w[:, 5:].abs().max().item()) < 1e-12
    assert float(q_rel_w[:, 5:].abs().max().item()) < 1e-12

    ids = torch.randint(0, 24, (2, 12))
    _ = model.eval()
    sess = StaticInferenceSession(model)
    with torch.no_grad():
        p_eager = model.forward_pure_probs(ids)
        p_static = torch.exp(sess.forward_tail_log_probs(ids, n_tail=12))
        assert float((p_eager - p_static).abs().max().item()) < 1e-5

    mat = cross_eval_prob_matrix(
        model.forward_pure_probs,
        model.forward_pure_probs,
        lambda x: torch.exp(sess.forward_tail_log_probs(x, n_tail=12)),
        lambda x: torch.exp(sess.forward_tail_log_probs(x, n_tail=12)),
        ids,
    )
    assert mat.eager_weight_drift < 1e-12
    assert mat.ref_w_kernel_diff < 1e-5


def test_recursive_2x2_ctx_center_and_rms_flags() -> None:
    """Verify 2x2 recursive_ctx_center x recursive_ctx_rms legacy parity and distinct off-diagonals."""
    base_d: dict[str, object] = {
        "vocab_size": 24, "max_seq_len": 16, "num_channels": 8, "spatial_dim": 4, "n_layers": 1,
        "n_heads": 2, "scalar_dim": 0, "use_witness": False, "use_recursive_mediator": True,
        "recursive_channels": 4, "recursive_rounds": 1, "recursive_hops": 1,
        "recursive_struct_heads": 2, "recursive_use_contextual_struct": True,
    }
    x_seq = torch.randint(0, 24, (1, 8))
    opt = RecursiveRunOptions(n_rounds=1, n_hops=1)

    def _run(extra: dict[str, object]) -> torch.Tensor:
        seed_all(7)
        m = AROLanguageModel(AROLMConfig.from_dict({**base_d, **extra}, strict=True))
        with torch.no_grad():
            tr, _, _, _, _, _ = m.trace_recursive_branch(x_seq, recursive_options=opt)
            return tr.pred_pts

    out_lo = _run({"recursive_ctx_norm": False})
    out_oo = _run({"recursive_ctx_center": False, "recursive_ctx_rms": False})
    out_ln = _run({"recursive_ctx_norm": True})
    out_nn = _run({"recursive_ctx_center": True, "recursive_ctx_rms": True})
    out_co = _run({"recursive_ctx_center": True, "recursive_ctx_rms": False})
    out_ro = _run({"recursive_ctx_center": False, "recursive_ctx_rms": True})
    assert torch.equal(out_lo, out_oo)
    assert torch.equal(out_ln, out_nn)
    assert float((out_co - out_oo).abs().max().item()) > 1e-6
    assert float((out_ro - out_oo).abs().max().item()) > 1e-6


def test_verify_training_parity_enforces_all_steps() -> None:
    """Verify `verify_training_parity` catches post-step-0 loss errors and rejects empty eval_ids."""
    configure_highest_precision()
    seed_all(5)
    dev = torch.device("cpu")
    cfg = GPTConfig(vocab_size=16, max_seq_len=8, d_model=8, n_heads=2, n_layers=1)
    ref, cand = StandardGPTBaseline(cfg), StandardGPTBaseline(cfg)
    _ = cand.load_state_dict(ref.state_dict())
    ref_opt = build_adamw(ref.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False)
    cand_opt = build_adamw(cand.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False)
    ref_loss = make_lm_loss_fn(ref, ref.forward, use_direct_loss=False)
    cand_loss = make_lm_loss_fn(cand, cand.forward, use_direct_loss=False)
    step_counter = [0]

    def _cand_fb(mbs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        loss = eager_accum_fb(cand_loss, cand_opt, mbs, dev)
        idx = step_counter[0]
        step_counter[0] += 1
        return loss + (1.0 if idx >= 1 else 0.0)

    mbs = [[(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))] for _ in range(2)]
    pair = ParityExecutionPair(
        ref_model=ref,
        cand_model=cand,
        ref_opt=ref_opt,
        cand_opt=cand_opt,
        ref_step_fb=lambda b: eager_accum_fb(ref_loss, ref_opt, b, dev),
        cand_step_fb=_cand_fb,
    )
    with pytest.raises(ValueError, match="non-empty"):
        _ = verify_training_parity(pair, mbs, eval_ids=torch.empty((0, 4), dtype=torch.long))
    rep = verify_training_parity(pair, mbs, eval_ids=torch.randint(0, 16, (1, 4)))
    assert not rep.passed
    assert rep.loss_diff >= 0.99
    assert any("loss_diff" in f for f in rep.failures)


def test_verify_training_parity_rejects_unnormalized_probs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_post_step_prob_diff` flags unnormalized or non-finite pure probabilities."""
    configure_highest_precision()
    seed_all(6)
    dev = torch.device("cpu")
    aro_cfg = AROLMConfig(
        vocab_size=16, max_seq_len=8, num_channels=4, spatial_dim=4, n_layers=1, n_heads=2,
        scalar_dim=0, time_ruler_mode="linear", attn_kernel="algebraic", gate_mode="algebraic",
        readout_mode="alg_gap", use_witness=False,
    )
    a_ref, a_cand = AROLanguageModel(aro_cfg), AROLanguageModel(aro_cfg)
    _ = a_cand.load_state_dict(a_ref.state_dict())
    a_ref_opt = build_adamw(a_ref.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False)
    a_cand_opt = build_adamw(a_cand.parameters(), lr=1e-3, weight_decay=0.0, use_fused=False)
    a_rl = make_lm_loss_fn(a_ref, a_ref.forward, use_direct_loss=True)
    a_cl = make_lm_loss_fn(a_cand, a_cand.forward, use_direct_loss=True)
    orig_pure = a_cand.forward_pure_probs

    def _scaled_pure(x: torch.Tensor) -> torch.Tensor:
        return orig_pure(x) * 2.0

    def _nan_pure(x: torch.Tensor) -> torch.Tensor:
        return torch.full_like(orig_pure(x), float("nan"))

    monkeypatch.setattr(a_cand, "forward_pure_probs", _scaled_pure)
    mbs = [[(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))]]
    a_pair = ParityExecutionPair(
        ref_model=a_ref,
        cand_model=a_cand,
        ref_opt=a_ref_opt,
        cand_opt=a_cand_opt,
        ref_step_fb=lambda b: eager_accum_fb(a_rl, a_ref_opt, b, dev),
        cand_step_fb=lambda b: eager_accum_fb(a_cl, a_cand_opt, b, dev),
    )
    a_rep = verify_training_parity(a_pair, mbs, eval_ids=torch.randint(0, 16, (1, 4)))
    assert not a_rep.passed
    assert a_rep.nonfinite_count >= 1
    monkeypatch.setattr(a_cand, "forward_pure_probs", _nan_pure)
    a_rep_nan = verify_training_parity(a_pair, mbs, eval_ids=torch.randint(0, 16, (1, 4)))
    assert not a_rep_nan.passed
    assert a_rep_nan.nonfinite_count >= 1


def test_verify_training_parity_rejects_noop_missing_grads() -> None:
    """Verify no-op backward calls fail on both missing trainable grads and non-advancing step counters."""
    configure_highest_precision()
    seed_all(8)
    cfg = GPTConfig(vocab_size=16, max_seq_len=8, d_model=8, n_heads=2, n_layers=1)
    ref, cand = StandardGPTBaseline(cfg), StandardGPTBaseline(cfg)
    _ = cand.load_state_dict(ref.state_dict())
    # Freeze one parameter so both requires_grad=False (allowed None) and requires_grad=True (missing) run
    first_ref = next(ref.parameters())
    first_cand = next(cand.parameters())
    first_ref.requires_grad = False
    first_cand.requires_grad = False
    ref_opt = build_adamw(list(ref.parameters()), lr=1e-3, weight_decay=0.0, use_fused=False)
    cand_opt = build_adamw(list(cand.parameters()), lr=1e-3, weight_decay=0.0, use_fused=False)

    def _noop_fb(_mbs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        return torch.tensor(1.0)

    mbs = [[(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))] for _ in range(2)]
    pair = ParityExecutionPair(
        ref_model=ref,
        cand_model=cand,
        ref_opt=ref_opt,
        cand_opt=cand_opt,
        ref_step_fb=_noop_fb,
        cand_step_fb=_noop_fb,
    )
    rep = verify_training_parity(pair, mbs, eval_ids=torch.randint(0, 16, (1, 4)))
    assert not rep.passed
    assert any("Missing trainable gradients" in f for f in rep.failures)
    assert any("Optimizer step counter" in f for f in rep.failures)


def test_qualify_sim_nan_and_training_mode_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Sim(N) NaN rejection and training-flag preservation across invariance/causality checks."""
    configure_highest_precision()
    seed_all(9)
    aro_cfg = AROLMConfig(
        vocab_size=64, max_seq_len=12, num_channels=4, spatial_dim=8, n_layers=1, n_heads=2,
        scalar_dim=4, readout_mode="alg_gap", use_witness=True, witness_heads=1,
        witness_match_channels=2, witness_window=4, witness_memory_mode="delta_rule",
    )
    m1 = AROLanguageModel(aro_cfg)
    assert m1.witness_layer is not None
    assert not m1.witness_layer.beta_match_raw.requires_grad
    _ = m1.train(mode=True)
    ev = torch.randint(0, 64, (1, 6))
    sim_ok = measure_sim_invariance_breakdown(m1, ev)
    assert math.isfinite(sim_ok.max_error)
    assert sim_ok.max_error <= 1e-4
    assert m1.training is True
    _ = measure_causal_leakage(m1, ev)
    assert m1.training is True

    call_n = [0]
    orig_pure = m1.forward_pure_probs

    def _nan_on_refl(token_ids: torch.Tensor, *, emb_override: torch.Tensor | None = None) -> torch.Tensor:
        out = orig_pure(token_ids, emb_override=emb_override)
        idx = call_n[0]
        call_n[0] += 1
        if idx == 2:
            return torch.full_like(out, float("nan"))
        return out

    monkeypatch.setattr(m1, "forward_pure_probs", _nan_on_refl)
    sim_nan = measure_sim_invariance_breakdown(m1, ev)
    assert math.isnan(sim_nan.reflection_error)
    assert math.isinf(sim_nan.max_error)


def test_qualify_delta_rule_cooldown_oracle_and_stalled_param() -> None:
    """Verify delta-rule parity, dynamic cooldown LR oracle sync, and per-param stalled counter failure."""
    configure_highest_precision()
    seed_all(10)
    dev = torch.device("cpu")
    aro_cfg = AROLMConfig(
        vocab_size=16, max_seq_len=12, num_channels=4, spatial_dim=4, n_layers=1, n_heads=2,
        scalar_dim=4, use_witness=True, witness_heads=1, witness_match_channels=2,
        witness_window=4, witness_memory_mode="delta_rule",
    )
    m1, m2 = AROLanguageModel(aro_cfg), AROLanguageModel(aro_cfg)
    _ = m2.load_state_dict(m1.state_dict())
    ev = torch.randint(0, 16, (1, 6))
    o1 = build_adamw([p for p in m1.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.05, use_fused=False)
    o2 = build_adamw([p for p in m2.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.05, use_fused=False)
    l1, l2 = make_lm_loss_fn(m1, m1.forward, use_direct_loss=True), make_lm_loss_fn(m2, m2.forward, use_direct_loss=True)
    ctrs = [0, 0]

    def _fb(
        loss_f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        opt_f: torch.optim.Optimizer,
        slot: int,
        b: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        for pg in opt_f.param_groups:
            pg["lr"] = (1e-3, 8e-4, 6e-4)[ctrs[slot]]
        ctrs[slot] += 1
        return eager_accum_fb(loss_f, opt_f, b, dev)

    mbs = [[(torch.randint(0, 16, (2, 6)), torch.randint(0, 16, (2, 6)))] for _ in range(3)]
    rep_cd = verify_training_parity(
        ParityExecutionPair(m1, m2, o1, o2, lambda b: _fb(l1, o1, 0, b), lambda b: _fb(l2, o2, 1, b)),
        mbs,
        eval_ids=ev,
    )
    assert rep_cd.passed
    assert rep_cd.max_unexplained_param_diff is not None
    assert rep_cd.max_unexplained_param_diff <= 1e-7

    def _stall_fb(
        loss_f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        opt_f: torch.optim.Optimizer,
        mod: AROLanguageModel,
        b: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        out_l = eager_accum_fb(loss_f, opt_f, b, dev)
        next(p for p in mod.parameters() if p.requires_grad).grad = None
        return out_l

    rep_stall = verify_training_parity(
        ParityExecutionPair(
            m1, m2, o1, o2,
            lambda b: _stall_fb(l1, o1, m1, b),
            lambda b: _stall_fb(l2, o2, m2, b),
        ),
        [mbs[0]],
        eval_ids=ev,
    )
    assert not rep_stall.passed
    assert any("Optimizer step counter" in f for f in rep_stall.failures)


def test_exact_doc_panel_overflow_safe_uncapped_ppl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact-byte panel scoring uses overflow-safe uncapped PPL when NLL > 709.78."""
    seed_all(0)
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=32, max_seq_len=64, num_channels=4, spatial_dim=4, n_layers=1, n_heads=2,
            scalar_dim=8, time_ruler_mode="linear", attn_kernel="algebraic", gate_mode="algebraic",
            readout_mode="alg_gap", use_witness=False,
        )
    )
    docs = [ExactEvalDocument("d0", "s0", "h0", (1, 2, 3, 4), 4, 8)]

    def _huge_loss_lp(_m: object, xb: torch.Tensor) -> torch.Tensor:
        logits = torch.full((*xb.shape, 32), -1000.0, dtype=torch.float32)
        logits[(..., 0)] = 0.0
        return torch.log_softmax(logits, dim=-1)

    monkeypatch.setattr("aro.train.phase3_eval._model_log_probs", _huge_loss_lp)
    res = evaluate_exact_doc_panel(aro, docs, ExactPanelEvalConfig(eod_id=0, seq_len=8), device=torch.device("cpu"))
    assert res.nll > 900.0
    assert math.isinf(res.ppl)


@pytest.mark.parametrize(("dtype", "wide"), [(torch.float32, False), (torch.float32, True), (torch.float64, True)])
def test_dev_window_reductions_are_exact(dtype: torch.dtype, *, wide: bool) -> None:
    seed_all(93)
    lengths = [128, 1, 77, 5, 99]
    y = torch.randint(0, 30, (5, 128))
    pred = torch.randint(0, 30, (5, 128))
    values = torch.rand(5, 128, dtype=dtype)
    if wide:
        values *= 2.0 ** torch.randint(-58, 10, values.shape).float()
    mask = torch.arange(30) < 8
    expected: list[torch.Tensor] = []
    for i, size in enumerate(lengths):
        values[i, size:] = torch.nan
        row = values[i, :size].double()
        common = mask[y[i, :size]]
        hits = (y[i, :size] == pred[i, :size]).sum()
        expected.append(torch.stack((
            row.sum(), hits, row[common].sum(), common.sum(), row[~common].sum(), (~common).sum(),
        )))
    assert torch.equal(reduce_dev_windows(values, y, pred, lengths, mask), torch.stack(expected))


def test_strided_manifest_schedule() -> None:
    b = FINEWEB_BLOCK_ZERO
    assert b.usable_updates == 48_828
    assert b.schedule_sha256(14_650) == "0497f008ec83f7f5ccbd1d55bdc9e4bc46800a552902aa132c70db0137344709"
    assert b.schedule_sha256(43_950) == "a60782e945ccde27897d04a75092ad008ed6f05460dbe5c9202e6f83f0912d29"
    with pytest.raises(ValueError, match="wrap"):
        _ = b.schedule_sha256(48_829)


def _make_blocks(tmp_path: Path) -> tuple[list[StridedBlock], list[torch.Tensor]]:
    blocks: list[StridedBlock] = []
    data: list[torch.Tensor] = []
    for i, count in enumerate((99, 68)):
        tokens = (torch.arange(count) * (i + 1)).to(torch.uint16)
        data.append(tokens)
        raw = tokens.numpy().tobytes()
        name = f"train{i}.bin"
        _ = (tmp_path / name).write_bytes(raw)
        blocks.append(replace(
            FINEWEB_BLOCK_ZERO, block_id=i, filename=name, binary_sha256=hashlib.sha256(raw).hexdigest(),
            token_count=count, streams=4, seq_len=4,
            previous_manifest_sha256=None if i == 0 else blocks[0].manifest_sha256,
        ))
    return blocks, data


def test_strided_manifest_append(tmp_path: Path) -> None:
    blocks, data = _make_blocks(tmp_path)
    original = BlockManifest((blocks[0],))
    prefix = StridedBlockReader(tmp_path, original).checkpoint(5)
    extended = original.append(blocks[1])
    reader = StridedBlockReader(tmp_path, extended)
    assert reader.checkpoint(5) == prefix
    assert len(original.blocks) == 1
    for i in range(10):
        block_id, local = (0, i) if i < 6 else (1, i - 6)
        assert extended.locate(i) == (block_id, local)
        x, y, _ = next_strided_packed_batch(data[block_id], local, 4, 4)
        xb, yb = reader.batch(i)
        assert torch.equal(x, xb)
        assert torch.equal(y, yb)
    for invalid in (-1, 10):
        with pytest.raises(IndexError):
            _ = reader.batch(invalid)
    with pytest.raises(ValueError, match="chain"):
        _ = original.append(replace(blocks[1], previous_manifest_sha256=None))
    with pytest.raises(ValueError, match="tokenizer"):
        _ = original.append(replace(blocks[1], tokenizer_sha256="f" * 64))
    _ = (tmp_path / blocks[1].filename).write_bytes(bytes(136))
    with pytest.raises(ValueError, match="SHA-256"):
        _ = StridedBlockReader(tmp_path, extended).batch(6)
    invalid_boundary = b"\x01\x00" + bytes(134)
    _ = (tmp_path / blocks[1].filename).write_bytes(invalid_boundary)
    bad = replace(blocks[1], binary_sha256=hashlib.sha256(invalid_boundary).hexdigest())
    with pytest.raises(ValueError, match="EOD"):
        _ = StridedBlockReader(tmp_path, original.append(bad)).batch(6)


@pytest.mark.parametrize(("start", "end", "factor"), [(0, 6, 1), (1, 5, 2), (2, 6, 4), (6, 10, 2)])
def test_long_context_preserves_original_streams(tmp_path: Path, start: int, end: int, factor: int) -> None:
    blocks, _ = _make_blocks(tmp_path)
    reader = StridedBlockReader(tmp_path, BlockManifest(tuple(blocks)))
    for base in range(start, end, factor):
        expected = [reader.batch(i) for i in range(base, base + factor)]
        actual = [
            reader.long_context_batch(i, start_update=start, end_update=end, seq_len=4 * factor)
            for i in reversed(range(base, base + factor))
        ]
        for x, y in actual:
            assert x.shape == y.shape == (4 // factor, 4 * factor)
            assert torch.equal(x[:, 1:], y[:, :-1])
        for col in (0, 1):
            original = torch.cat([pair[col] for pair in expected], dim=1)
            longer = torch.cat([pair[col] for pair in reversed(actual)])
            assert torch.equal(original, longer)


def test_long_context_rejects_partial_groups_and_cross_block_reads(tmp_path: Path) -> None:
    blocks, _ = _make_blocks(tmp_path)
    reader = StridedBlockReader(tmp_path, BlockManifest(tuple(blocks)))
    for length in (0, 6, 12, 32):
        with pytest.raises(ValueError, match="complete groups"):
            _ = reader.long_context_batch(1, start_update=1, end_update=5, seq_len=length)
    with pytest.raises(ValueError, match="complete groups"):
        _ = reader.long_context_batch(1, start_update=1, end_update=4, seq_len=8)
    with pytest.raises(ValueError, match="block boundary"):
        _ = reader.long_context_batch(5, start_update=4, end_update=8, seq_len=8)
    with pytest.raises(IndexError, match="interval"):
        _ = reader.long_context_batch(5, start_update=1, end_update=5, seq_len=8)


def _mock_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    class Graph:
        def replay(self) -> None:
            pass

    class Stream:
        def wait_stream(self, _other: object) -> None:
            pass

    def stream(**_kwargs: object) -> Stream:
        return Stream()

    def context(_obj: object) -> nullcontext[None]:
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "Stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", stream)
    monkeypatch.setattr(torch.cuda, "stream", context)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", context)


@pytest.mark.parametrize("steps", [1, 3])
def test_graph_capture_first_backward_owns_grads(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    _mock_graph_capture(monkeypatch)
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    unused = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([p, unused])
    p.grad = torch.full_like(p, 1e4)
    unused.grad = torch.ones_like(unused)
    seen: list[torch.Tensor | None] = []

    def loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        seen.append(p.grad)
        return ((p * x) - y).sum()

    x = torch.tensor([3.0, -6.0])
    _ = CudaGraphStepRunner(loss, opt, (x, x), grad_accum_steps=steps)
    assert seen[0] is None
    assert seen[2:4] == [None, None]
    assert (seen[1] is not None) == (steps > 1)
    assert unused.grad is None
    if steps > 1:
        assert seen[4] is p.grad
    assert torch.equal(p.grad, x * ((2 if steps > 1 else 1) / steps))


def test_graph_host_input_copy_reuses_static_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_graph_capture(monkeypatch)
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []
    p = torch.nn.Parameter(torch.ones(1))

    def loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        captured.append((x, y))
        return p.sum()

    sample = torch.zeros((3, 8), dtype=torch.long)
    runner = CudaGraphStepRunner(loss, torch.optim.AdamW([p]), (sample, sample))
    x, y = captured[-1]
    for step in (0, 1):
        xb, yb, _ = next_strided_packed_batch(torch.arange(100), step, 3, 8)
        assert not xb.is_contiguous()
        _ = runner.forward_backward(xb, yb)
        assert torch.equal(x, xb)
        assert torch.equal(y, yb)
