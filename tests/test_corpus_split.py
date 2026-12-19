"""Tests for parallel Gate-0A corpus deduplication, exclusion indexing, and cross-bucket disjointness."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from aro.data.corpus_split import (
    ExactExclusionIndex,
    build_exact_exclusion_index,
    compute_doc_fingerprint,
    fast_cluster_near_duplicates,
    minhash_signature,
    prehashed_span_start,
    scheme_agnostic_url,
    screen_near_duplicates_against_history,
    verify_cross_bucket_disjointness,
)
from aro.data.phase3_corpus import (
    Phase3RawDoc,
    cluster_near_duplicates,
    normalized_content_sha256,
)

if TYPE_CHECKING:
    from pathlib import Path


def _prose(seed: int, n_words: int = 80) -> str:
    words = [
        f"tok{(seed * 31 + i * 7 + (i // 5) * (seed + 1)) % 97}" for i in range(n_words)
    ]
    return " ".join(words)


def test_url_span_minhash_and_fingerprint_edge_cases() -> None:
    assert scheme_agnostic_url("") == ""
    assert scheme_agnostic_url("   ") == ""
    assert scheme_agnostic_url("http://www.Example.COM/a/b/") == "example.com/a/b"
    assert scheme_agnostic_url("https://example.com/a/b#frag") == "example.com/a/b"
    assert scheme_agnostic_url("https://example.com/a?x=1") == "example.com/a?x=1"
    assert scheme_agnostic_url("https://#onlyfrag") == "https://#onlyfrag"

    s1 = prehashed_span_start("doc1", 200, span_len=100, salt="s")
    assert s1 == prehashed_span_start("doc1", 200, span_len=100, salt="s")
    assert 0 <= s1 <= 100
    with pytest.raises(ValueError, match="positive"):
        _ = prehashed_span_start("doc1", 200, span_len=0, salt="s")
    with pytest.raises(ValueError, match="too short"):
        _ = prehashed_span_start("doc1", 50, span_len=100, salt="s")

    assert minhash_signature(frozenset()) == ()
    with pytest.raises(ValueError, match="positive"):
        _ = minhash_signature(frozenset({1, 2}), num_perm=0)

    short_fp = compute_doc_fingerprint("one two")
    assert short_fp.shingles == frozenset()
    assert short_fp.signature == ()
    assert short_fp.prefix256_sha256 == ""
    long_fp = compute_doc_fingerprint(_prose(1, n_words=80))
    assert long_fp.shingles
    assert long_fp.prefix256_sha256
    assert compute_doc_fingerprint(_prose(1, n_words=80)) == long_fp
    sig16 = minhash_signature(long_fp.shingles, num_perm=16)
    assert len(sig16) == 16
    assert sig16 == long_fp.signature[:16]


def test_exact_exclusion_index_serial_parallel_and_gz_roundtrip(tmp_path: Path) -> None:
    empty = build_exact_exclusion_index([])
    assert empty == ExactExclusionIndex(
        frozenset(), frozenset(), frozenset(), frozenset()
    )
    with pytest.raises(ValueError, match="positive"):
        _ = build_exact_exclusion_index([], num_workers=0)

    rows = [
        ("id1", "http://www.Example.com/x/", "hello world text"),
        ("", "", ""),
        ("id2", "   ", "second doc"),
        ("id3", "https://foo.org/bar", "third doc"),
    ]
    idx_serial = build_exact_exclusion_index(rows, num_workers=1, batch_size=2)
    idx_parallel = build_exact_exclusion_index(rows, num_workers=2, batch_size=2)
    assert idx_serial == idx_parallel
    assert "id1" in idx_serial.source_ids
    assert "example.com/x" in idx_serial.scheme_urls
    assert normalized_content_sha256("hello world text") in idx_serial.norm_hashes

    gz_path = tmp_path / "sub" / "excl.json.gz"
    idx_serial.save_gz(gz_path)
    loaded = ExactExclusionIndex.load_gz(gz_path)
    assert loaded == idx_serial


def test_screen_near_duplicates_against_history_serial_and_parallel() -> None:
    with pytest.raises(ValueError, match="divisible"):
        _ = screen_near_duplicates_against_history(
            ["a"], [("h", "b")], num_perm=10, num_bands=3
        )
    with pytest.raises(ValueError, match="positive"):
        _ = screen_near_duplicates_against_history(["a"], [("h", "b")], num_workers=0)

    empty_rep = screen_near_duplicates_against_history([], [("h", "b")])
    assert empty_rep.lsh_pairs_checked == 0
    assert empty_rep.dropped_indices == frozenset()

    base = _prose(5, n_words=100)
    near_jacc_diff_prefix = "leadone leadtwo " + base
    contained_sub = " ".join(
        base.split()[:50]
    )  # shares prefix256 + 100% contained in base!
    # Same prefix-256 boilerplate, completely different remainder so low Jaccard/containment
    shared_prefix = base[:270] + " " + _prose(99, n_words=120)
    distinct = _prose(42, n_words=100)
    tiny = "a b"

    fresh = [near_jacc_diff_prefix, contained_sub, shared_prefix, distinct, tiny]
    hist = [
        ("h0", base),
        ("h1", base + " extra1 extra2"),
        ("h2", "leadone leadtwo " + base + " extra3 extra4 extra5"),
        ("h3", "x y"),
    ]
    rep_s = screen_near_duplicates_against_history(
        fresh, hist, num_workers=1, batch_size=1
    )
    rep_one_batch = screen_near_duplicates_against_history(
        fresh, hist, num_workers=1, batch_size=10
    )
    rep_p = screen_near_duplicates_against_history(
        fresh, hist, num_workers=2, batch_size=1
    )
    assert rep_s.dropped_indices == rep_p.dropped_indices
    assert rep_s.dropped_indices == rep_one_batch.dropped_indices
    assert 0 in rep_s.flagged_jaccard
    assert 1 in rep_s.flagged_containment
    assert 3 not in rep_s.dropped_indices
    assert any(idx == 2 for idx, _ in rep_s.prefix256_hits)


def test_verify_cross_bucket_disjointness_clean_and_all_overlap_kinds() -> None:
    with pytest.raises(ValueError, match="divisible"):
        _ = verify_cross_bucket_disjointness({}, num_perm=5, num_bands=2)

    def _doc(did: str, sid: str, url: str, txt: str) -> Phase3RawDoc:
        return Phase3RawDoc(
            doc_id=did,
            source_id=sid,
            canonical_url=url,
            text=txt,
            normalized_sha256=normalized_content_sha256(txt),
        )

    t1 = _prose(1, n_words=90)
    t2 = _prose(2, n_words=90)
    t3 = _prose(3, n_words=90)
    clean = verify_cross_bucket_disjointness(
        {
            "a": [
                _doc("d1", "s1", "https://a.org/1", t1),
                _doc("d_short", "", "", "a b"),
            ],
            "b": [_doc("d2", "s2", "https://b.org/2", t2)],
        }
    )
    assert clean.passed is True
    assert clean.to_dict()["passed"] is True

    # Also verify cross-bucket LSH candidate pair below threshold stays clean
    mostly_shared = " ".join(t1.split()[:78]) + " " + " ".join(t2.split()[:15])
    below_thresh = verify_cross_bucket_disjointness(
        {
            "a": [_doc("da", "sa", "https://a.org/sub", t1)],
            "b": [_doc("db", "sb", "https://b.org/sub", mostly_shared)],
        },
        jaccard_threshold=0.95,
        containment_threshold=0.95,
    )
    assert below_thresh.passed is True
    assert below_thresh.uncapped_lsh_pairs >= 1

    # Exact source_id, canonical_url, scheme-agnostic url, hash, Jaccard, and containment overlaps
    dirty = verify_cross_bucket_disjointness(
        {
            "a": [
                _doc("d1", "dup_s", "https://a.org/exact", t1),
                _doc("d2", "s2", "http://www.scheme.org/p/", t2),
                _doc("d3", "s3", "https://c.org/3", t3),
                _doc("d4", "s4", "https://c.org/4", t3 + " endw"),
            ],
            "b": [
                _doc("d5", "dup_s", "https://a.org/exact", t1),
                _doc("d6", "s6", "https://scheme.org/p", _prose(10, n_words=90)),
                _doc("d7", "s7", "https://d.org/7", t3 + " tailw"),
                _doc("d8", "s8", "https://d.org/8", " ".join(t2.split()[:25])),
            ],
        }
    )
    assert dirty.passed is False
    assert dirty.source_overlaps >= 1
    assert dirty.canonical_url_overlaps >= 1
    assert dirty.scheme_agnostic_url_overlaps >= 1
    assert dirty.hash_overlaps >= 1
    assert dirty.jaccard_overlaps >= 1
    assert dirty.containment_overlaps >= 1


def test_fast_cluster_near_duplicates_matches_reference_serial_and_parallel() -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = fast_cluster_near_duplicates([], num_perm=0)
    empty = fast_cluster_near_duplicates([])
    assert empty.num_docs == 0
    assert empty.num_clusters == 0

    def _doc(did: str, sid: str, url: str, txt: str) -> Phase3RawDoc:
        return Phase3RawDoc(did, sid, url, txt, normalized_content_sha256(txt))

    t1 = _prose(11, n_words=90)
    t2 = _prose(12, n_words=90)
    mostly_t1 = " ".join(t1.split()[:78]) + " " + " ".join(t2.split()[:15])
    docs = [
        _doc("d0", "s0", "https://x.org/0", t1),
        _doc("d1", "s0", "https://x.org/0", t1),  # exact dup
        _doc("d2", "s2", "https://x.org/2", t1 + " extraword"),  # near dup >= 0.8
        _doc(
            "d3", "s3", "https://x.org/3", t1 + " extraword"
        ),  # transitive exact+near dup
        _doc("d4", "s4", "https://x.org/4", mostly_t1),  # LSH candidate < 0.8
        _doc("d5", "s5", "https://x.org/5", t2),
        _doc("d6", "", "", "a b"),
    ]
    ref = cluster_near_duplicates(docs)
    fast_s = fast_cluster_near_duplicates(docs, num_workers=1)
    fast_p = fast_cluster_near_duplicates(docs, num_workers=2)
    assert fast_s == ref
    assert fast_p == ref
    # Also test DSU path compression & union ordering
    fast_rev = fast_cluster_near_duplicates(list(reversed(docs)), num_workers=2)
    assert fast_rev.num_clusters == ref.num_clusters
