"""Reusable parallel Gate-0A corpus deduplication, exclusion indexing, and disjointness auditing.

Provides fast, multiprocessed primitives for certifying zero exact, URL, scheme-agnostic URL,
and 5-shingle near-duplicate (Jaccard & directional containment) overlap between fresh evaluation
panels and historical training/evaluation corpora.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

import numpy as np

from aro.data.phase3_corpus import (
    NearDupClusterReport,
    Phase3RawDoc,
    audit_split_leakage,
    normalize_text_for_dedup,
    normalized_content_sha256,
    word_5shingles,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

DEFAULT_NUM_PERM = 64
DEFAULT_NUM_BANDS = 16
DEFAULT_JACCARD_THRESHOLD = 0.80
DEFAULT_CONTAINMENT_THRESHOLD = 0.80
_PREFIX_256_LEN = 256
_U64_MASK = (1 << 64) - 1
_MINHASH_A_MULT = 2_654_435_761
_MINHASH_B_MULT = 1_013_904_223
_MINHASH_B_OFFSET = 17
_HASH_BYTES_U64 = 8


def scheme_agnostic_url(url: str) -> str:
    """Normalize a URL by stripping scheme, leading `www.`, fragment, and trailing slash."""
    raw = url.strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    host = parsed.netloc.lower()
    host = host.removeprefix("www.")
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    if not host and not path:
        return raw.lower().rstrip("/")
    return f"{host}{path}{query}"


def prehashed_span_start(
    doc_id: str,
    total_tokens: int,
    *,
    span_len: int,
    salt: str,
) -> int:
    """Return a deterministic prehashed span start offset within `[0, total_tokens - span_len]`."""
    if span_len <= 0:
        raise ValueError("span_len must be positive")
    if total_tokens < span_len:
        raise ValueError(f"Document {doc_id!r} too short ({total_tokens} < {span_len})")
    max_start = total_tokens - span_len
    digest = hashlib.sha256(f"{salt}:span:{doc_id}".encode()).digest()
    return int.from_bytes(digest[:_HASH_BYTES_U64], "little") % (max_start + 1)


_DEFAULT_A_VEC = np.fromiter(
    (((p_idx * _MINHASH_A_MULT + 1) | 1) & _U64_MASK for p_idx in range(DEFAULT_NUM_PERM)),
    dtype=np.uint64,
    count=DEFAULT_NUM_PERM,
)
_DEFAULT_B_VEC = np.fromiter(
    ((p_idx * _MINHASH_B_MULT + _MINHASH_B_OFFSET) & _U64_MASK for p_idx in range(DEFAULT_NUM_PERM)),
    dtype=np.uint64,
    count=DEFAULT_NUM_PERM,
)


def minhash_signature(shingles: frozenset[int], *, num_perm: int = DEFAULT_NUM_PERM) -> tuple[int, ...]:
    """Compute a deterministic `num_perm`-length 64-bit MinHash signature via vectorized `uint64` NumPy."""
    if num_perm <= 0:
        raise ValueError("num_perm must be positive")
    if not shingles:
        return ()
    if num_perm == DEFAULT_NUM_PERM:
        a_vec, b_vec = _DEFAULT_A_VEC, _DEFAULT_B_VEC
    else:
        a_vec = np.fromiter(
            (((p_idx * _MINHASH_A_MULT + 1) | 1) & _U64_MASK for p_idx in range(num_perm)),
            dtype=np.uint64,
            count=num_perm,
        )
        b_vec = np.fromiter(
            ((p_idx * _MINHASH_B_MULT + _MINHASH_B_OFFSET) & _U64_MASK for p_idx in range(num_perm)),
            dtype=np.uint64,
            count=num_perm,
        )
    sh_arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    with np.errstate(over="ignore"):
        mins = (sh_arr[:, None] * a_vec + b_vec).min(axis=0)
    return tuple(int(v) for v in cast("list[int]", mins.tolist()))


@dataclass(frozen=True, slots=True)
class DocFingerprint:
    """5-shingle set, MinHash signature, and normalized prefix-256 digest for one document."""

    shingles: frozenset[int]
    signature: tuple[int, ...]
    prefix256_sha256: str


def compute_doc_fingerprint(text: str, *, num_perm: int = DEFAULT_NUM_PERM) -> DocFingerprint:
    """Compute 5-shingles, MinHash signature, and normalized prefix-256 SHA-256."""
    shingles = word_5shingles(text)
    sig = minhash_signature(shingles, num_perm=num_perm)
    norm = normalize_text_for_dedup(text)
    p256 = hashlib.sha256(norm[:_PREFIX_256_LEN].encode("utf-8")).hexdigest() if len(norm) >= _PREFIX_256_LEN else ""
    return DocFingerprint(shingles=shingles, signature=sig, prefix256_sha256=p256)


@dataclass(frozen=True, slots=True)
class ExactExclusionIndex:
    """Serializable exact source-ID, canonical URL, scheme-agnostic URL, and content-hash exclusion sets."""

    source_ids: frozenset[str]
    canonical_urls: frozenset[str]
    scheme_urls: frozenset[str]
    norm_hashes: frozenset[str]

    def save_gz(self, path: Path) -> None:
        """Persist exclusion sets as deterministic gzip-compressed JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_ids": sorted(self.source_ids),
            "canonical_urls": sorted(self.canonical_urls),
            "scheme_urls": sorted(self.scheme_urls),
            "norm_hashes": sorted(self.norm_hashes),
        }
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))

    @classmethod
    def load_gz(cls, path: Path) -> ExactExclusionIndex:
        """Load exclusion sets from gzip-compressed JSON."""
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            raw = cast("dict[str, list[str]]", json.load(fh))
        return cls(
            source_ids=frozenset(raw["source_ids"]),
            canonical_urls=frozenset(raw["canonical_urls"]),
            scheme_urls=frozenset(raw["scheme_urls"]),
            norm_hashes=frozenset(raw["norm_hashes"]),
        )


def _hash_row_batch(rows: Sequence[tuple[str, str, str]]) -> tuple[set[str], set[str], set[str], set[str]]:
    src_ids: set[str] = set()
    canon_urls: set[str] = set()
    s_urls: set[str] = set()
    n_hashes: set[str] = set()
    for sid, url, text in rows:
        if sid:
            src_ids.add(sid)
        if url:
            canon_urls.add(url)
            su = scheme_agnostic_url(url)
            if su:
                s_urls.add(su)
        if text:
            n_hashes.add(normalized_content_sha256(text))
    return src_ids, canon_urls, s_urls, n_hashes


def build_exact_exclusion_index(
    rows: Sequence[tuple[str, str, str]],
    *,
    num_workers: int = 1,
    batch_size: int = 16_384,
) -> ExactExclusionIndex:
    """Build exact/URL/scheme-URL/hash exclusion sets in parallel across `num_workers` CPU cores."""
    if num_workers <= 0 or batch_size <= 0:
        raise ValueError("num_workers and batch_size must be positive")
    if not rows:
        return ExactExclusionIndex(frozenset(), frozenset(), frozenset(), frozenset())
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    if num_workers > 1 and len(batches) > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            parts = list(pool.map(_hash_row_batch, batches))
    else:
        parts = [_hash_row_batch(batch) for batch in batches]
    src_ids: set[str] = set()
    canon_urls: set[str] = set()
    s_urls: set[str] = set()
    n_hashes: set[str] = set()
    for s_i, c_u, s_u, n_h in parts:
        src_ids.update(s_i)
        canon_urls.update(c_u)
        s_urls.update(s_u)
        n_hashes.update(n_h)
    return ExactExclusionIndex(
        source_ids=frozenset(src_ids),
        canonical_urls=frozenset(canon_urls),
        scheme_urls=frozenset(s_urls),
        norm_hashes=frozenset(n_hashes),
    )


@dataclass(frozen=True, slots=True)
class NearDupMatch:
    """Highest-overlap near-duplicate match against a historical document."""

    hist_tag: str
    jaccard: float
    containment_fresh: float
    containment_hist: float


@dataclass(frozen=True, slots=True)
class HistoricalNearDupScreenReport:
    """Uncapped LSH + exact 5-shingle Jaccard and directional containment screening report."""

    lsh_pairs_checked: int
    flagged_jaccard: dict[int, NearDupMatch]
    flagged_containment: dict[int, NearDupMatch]
    prefix256_hits: tuple[tuple[int, NearDupMatch], ...]

    @property
    def dropped_indices(self) -> frozenset[int]:
        """Return union of fresh candidate indices failing Jaccard or directional containment."""
        return frozenset(self.flagged_jaccard.keys()) | frozenset(self.flagged_containment.keys())


@dataclass(slots=True)
class _LshWorkerState:
    buckets: dict[tuple[int, tuple[int, ...]], list[int]]
    shingles: list[frozenset[int]]
    p256_map: dict[str, list[int]]
    num_perm: int
    num_bands: int
    jaccard_threshold: float
    containment_threshold: float


_LSH_STATE: list[_LshWorkerState] = []


def _init_lsh_worker(state: _LshWorkerState) -> None:
    _LSH_STATE.clear()
    _LSH_STATE.append(state)


def _scan_hist_batch(
    texts_with_tags: Sequence[tuple[str, str]],
) -> tuple[int, dict[int, NearDupMatch], dict[int, NearDupMatch], list[tuple[int, NearDupMatch]]]:
    st = _LSH_STATE[0]
    rows_per_band = st.num_perm // st.num_bands
    flagged_jacc: dict[int, NearDupMatch] = {}
    flagged_cont: dict[int, NearDupMatch] = {}
    p256_hits: list[tuple[int, NearDupMatch]] = []
    pairs_checked = 0
    for tag, text in texts_with_tags:
        fp = compute_doc_fingerprint(text, num_perm=st.num_perm)
        cands: set[int] = set()
        if fp.signature:
            for b_idx in range(st.num_bands):
                band = fp.signature[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
                hits = st.buckets.get((b_idx, band))
                if hits:
                    cands.update(hits)
        p_hit_indices = st.p256_map.get(fp.prefix256_sha256, ()) if fp.prefix256_sha256 else ()
        if p_hit_indices:
            cands.update(p_hit_indices)
        hist_n = len(fp.shingles)
        if not cands or hist_n == 0:
            continue
        p_hit_set = set(p_hit_indices)
        for idx in cands:
            pairs_checked += 1
            f_sh = st.shingles[idx]
            fresh_n = len(f_sh)
            inter = len(f_sh & fp.shingles)
            union = fresh_n + hist_n - inter
            jacc = float(inter) / float(union)
            c_fresh = float(inter) / float(fresh_n)
            c_hist = float(inter) / float(hist_n)
            match = NearDupMatch(hist_tag=tag, jaccard=jacc, containment_fresh=c_fresh, containment_hist=c_hist)
            if jacc >= st.jaccard_threshold:
                prev_j = flagged_jacc.get(idx)
                if prev_j is None or jacc > prev_j.jaccard:
                    flagged_jacc[idx] = match
            if c_fresh >= st.containment_threshold or c_hist >= st.containment_threshold:
                prev_c = flagged_cont.get(idx)
                if prev_c is None or max(c_fresh, c_hist) > max(prev_c.containment_fresh, prev_c.containment_hist):
                    flagged_cont[idx] = match
            if idx in p_hit_set:
                p256_hits.append((idx, match))
    return pairs_checked, flagged_jacc, flagged_cont, p256_hits


def screen_near_duplicates_against_history(
    fresh_texts: Sequence[str],
    hist_texts_with_tags: Sequence[tuple[str, str]],
    *,
    num_perm: int = DEFAULT_NUM_PERM,
    num_bands: int = DEFAULT_NUM_BANDS,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    containment_threshold: float = DEFAULT_CONTAINMENT_THRESHOLD,
    num_workers: int = 1,
    batch_size: int = 4_000,
) -> HistoricalNearDupScreenReport:
    """Screen `fresh_texts` against `hist_texts_with_tags` via uncapped MinHash-LSH and exact 5-shingles."""
    if num_perm <= 0 or num_bands <= 0 or num_perm % num_bands != 0:
        raise ValueError("num_perm must be positive and divisible by num_bands")
    if num_workers <= 0 or batch_size <= 0:
        raise ValueError("num_workers and batch_size must be positive")
    if not fresh_texts or not hist_texts_with_tags:
        return HistoricalNearDupScreenReport(
            lsh_pairs_checked=0,
            flagged_jaccard={},
            flagged_containment={},
            prefix256_hits=(),
        )

    rows_per_band = num_perm // num_bands
    shingles: list[frozenset[int]] = []
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    p256_map: dict[str, list[int]] = {}
    for idx, text in enumerate(fresh_texts):
        fp = compute_doc_fingerprint(text, num_perm=num_perm)
        shingles.append(fp.shingles)
        if fp.signature:
            for b_idx in range(num_bands):
                band = fp.signature[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
                buckets.setdefault((b_idx, band), []).append(idx)
        if fp.prefix256_sha256 and fp.shingles:
            p256_map.setdefault(fp.prefix256_sha256, []).append(idx)

    worker_state = _LshWorkerState(
        buckets=buckets,
        shingles=shingles,
        p256_map=p256_map,
        num_perm=num_perm,
        num_bands=num_bands,
        jaccard_threshold=jaccard_threshold,
        containment_threshold=containment_threshold,
    )
    batches = [hist_texts_with_tags[i : i + batch_size] for i in range(0, len(hist_texts_with_tags), batch_size)]
    if num_workers > 1 and len(batches) > 1:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_lsh_worker,
            initargs=(worker_state,),
        ) as pool:
            parts = list(pool.map(_scan_hist_batch, batches))
    else:
        _init_lsh_worker(worker_state)
        parts = [_scan_hist_batch(batch) for batch in batches]

    total_pairs = 0
    flagged_jacc: dict[int, NearDupMatch] = {}
    flagged_cont: dict[int, NearDupMatch] = {}
    all_p256: list[tuple[int, NearDupMatch]] = []
    for pairs_n, fj, fc, p_hits in parts:
        total_pairs += pairs_n
        for idx, m in fj.items():
            prev_j = flagged_jacc.get(idx)
            if prev_j is None or m.jaccard > prev_j.jaccard:
                flagged_jacc[idx] = m
        for idx, m in fc.items():
            prev_c = flagged_cont.get(idx)
            if prev_c is None or max(m.containment_fresh, m.containment_hist) > max(
                prev_c.containment_fresh, prev_c.containment_hist
            ):
                flagged_cont[idx] = m
        all_p256.extend(p_hits)

    return HistoricalNearDupScreenReport(
        lsh_pairs_checked=total_pairs,
        flagged_jaccard=flagged_jacc,
        flagged_containment=flagged_cont,
        prefix256_hits=tuple(all_p256),
    )


@dataclass(frozen=True, slots=True)
class CrossBucketDisjointnessReport:
    """Uncapped exact, scheme-agnostic URL, and 5-shingle Jaccard/containment cross-bucket audit."""

    passed: bool
    source_overlaps: int
    canonical_url_overlaps: int
    scheme_agnostic_url_overlaps: int
    hash_overlaps: int
    uncapped_lsh_pairs: int
    jaccard_overlaps: int
    containment_overlaps: int
    split_leakage_passed: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize report as plain dict for JSON audit logs."""
        return asdict(self)


def verify_cross_bucket_disjointness(
    buckets_by_name: dict[str, Sequence[Phase3RawDoc]],
    *,
    num_perm: int = DEFAULT_NUM_PERM,
    num_bands: int = DEFAULT_NUM_BANDS,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    containment_threshold: float = DEFAULT_CONTAINMENT_THRESHOLD,
) -> CrossBucketDisjointnessReport:
    """Certify zero exact, scheme-agnostic URL, and near-duplicate overlap across named doc buckets."""
    if num_perm <= 0 or num_bands <= 0 or num_perm % num_bands != 0:
        raise ValueError("num_perm must be positive and divisible by num_bands")
    all_docs: list[tuple[str, Phase3RawDoc]] = [
        (bname, doc) for bname, docs in buckets_by_name.items() for doc in docs
    ]

    seen_src: dict[str, str] = {}
    seen_url: dict[str, str] = {}
    seen_surl: dict[str, str] = {}
    seen_hash: dict[str, str] = {}
    src_ov = url_ov = surl_ov = hash_ov = 0
    for bname, doc in all_docs:
        for mp, val, kind in (
            (seen_src, doc.source_id, "src"),
            (seen_url, doc.canonical_url, "url"),
            (seen_surl, scheme_agnostic_url(doc.canonical_url), "surl"),
            (seen_hash, doc.normalized_sha256, "hash"),
        ):
            if not val:
                continue
            prev = mp.get(val)
            if prev is not None and prev != bname:
                if kind == "src":
                    src_ov += 1
                elif kind == "url":
                    url_ov += 1
                elif kind == "surl":
                    surl_ov += 1
                else:
                    hash_ov += 1
            else:
                mp[val] = bname

    rows_per_band = num_perm // num_bands
    shingles = [word_5shingles(doc.text) for _, doc in all_docs]
    lsh: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for idx, sh in enumerate(shingles):
        sig = minhash_signature(sh, num_perm=num_perm)
        if not sig:
            continue
        for b_idx in range(num_bands):
            band = sig[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
            lsh.setdefault((b_idx, band), []).append(idx)

    cand_pairs: set[tuple[int, int]] = set()
    for members in lsh.values():
        if len(members) < 2:
            continue
        for pos, a in enumerate(members):
            for b in members[pos + 1 :]:
                if all_docs[a][0] != all_docs[b][0]:
                    cand_pairs.add((a, b) if a < b else (b, a))

    jacc_ov = 0
    cont_ov = 0
    for a, b in cand_pairs:
        sa, sb = shingles[a], shingles[b]
        inter = len(sa & sb)
        union = len(sa) + len(sb) - inter
        if (float(inter) / float(union)) >= jaccard_threshold:
            jacc_ov += 1
        if (float(inter) / float(len(sa))) >= containment_threshold or (
            float(inter) / float(len(sb))
        ) >= containment_threshold:
            cont_ov += 1

    leak = audit_split_leakage(buckets_by_name)
    passed = (
        leak.passed
        and src_ov == 0
        and url_ov == 0
        and surl_ov == 0
        and hash_ov == 0
        and jacc_ov == 0
        and cont_ov == 0
    )
    return CrossBucketDisjointnessReport(
        passed=passed,
        source_overlaps=src_ov,
        canonical_url_overlaps=url_ov,
        scheme_agnostic_url_overlaps=surl_ov,
        hash_overlaps=hash_ov,
        uncapped_lsh_pairs=len(cand_pairs),
        jaccard_overlaps=jacc_ov,
        containment_overlaps=cont_ov,
        split_leakage_passed=leak.passed,
    )


def _shingles_and_sig_batch(args: tuple[Sequence[str], int]) -> list[tuple[frozenset[int], tuple[int, ...]]]:
    texts, num_perm = args
    out: list[tuple[frozenset[int], tuple[int, ...]]] = []
    for text in texts:
        sh = word_5shingles(text)
        out.append((sh, minhash_signature(sh, num_perm=num_perm)))
    return out


class _ClusterDsu:
    parent: list[int]

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        lo, hi = (ra, rb) if ra < rb else (rb, ra)
        self.parent[hi] = lo
        return True


def fast_cluster_near_duplicates(
    docs: Sequence[Phase3RawDoc],
    *,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    num_perm: int = DEFAULT_NUM_PERM,
    num_bands: int = DEFAULT_NUM_BANDS,
    num_workers: int = 1,
) -> NearDupClusterReport:
    """Parallel vectorized MinHash-LSH equivalent of `phase3_corpus.cluster_near_duplicates`."""
    if num_perm <= 0 or num_bands <= 0 or num_perm % num_bands != 0 or num_workers <= 0:
        raise ValueError("Invalid num_perm, num_bands, or num_workers")
    n_docs = len(docs)
    dsu = _ClusterDsu(n_docs)
    exact_merges = 0
    seen_src: dict[str, int] = {}
    seen_url: dict[str, int] = {}
    seen_hash: dict[str, int] = {}
    for idx, doc in enumerate(docs):
        for mp, key in ((seen_src, doc.source_id), (seen_url, doc.canonical_url), (seen_hash, doc.normalized_sha256)):
            if key:
                prev = mp.setdefault(key, idx)
                if prev != idx and dsu.union(prev, idx):
                    exact_merges += 1

    texts = [d.text for d in docs]
    batch_size = max(1, (n_docs + num_workers - 1) // num_workers) if n_docs else 1
    batches = [(texts[i : i + batch_size], num_perm) for i in range(0, n_docs, batch_size)]
    if num_workers > 1 and len(batches) > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            parts = list(pool.map(_shingles_and_sig_batch, batches))
    else:
        parts = [_shingles_and_sig_batch(b) for b in batches]
    shingles_and_sigs = [item for part in parts for item in part]

    rows_per_band = num_perm // num_bands
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for idx, (_sh, sig) in enumerate(shingles_and_sigs):
        if not sig:
            continue
        for b_idx in range(num_bands):
            band = sig[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
            buckets.setdefault((b_idx, band), []).append(idx)

    candidates: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        capped = members[:64]
        for pos, a in enumerate(capped):
            for b in capped[pos + 1 :]:
                if dsu.find(a) != dsu.find(b):
                    candidates.add((a, b) if a < b else (b, a))

    verified_merges = 0
    for a, b in sorted(candidates):
        sa, sb = shingles_and_sigs[a][0], shingles_and_sigs[b][0]
        inter = len(sa & sb)
        union_n = len(sa) + len(sb) - inter
        if (float(inter) / float(union_n)) >= jaccard_threshold and dsu.union(a, b):
            verified_merges += 1

    roots = tuple(dsu.find(i) for i in range(n_docs))
    return NearDupClusterReport(
        num_docs=n_docs,
        num_clusters=len(set(roots)),
        exact_merges=exact_merges,
        lsh_candidate_pairs=len(candidates),
        verified_jaccard_merges=verified_merges,
        jaccard_threshold=jaccard_threshold,
        num_perm=num_perm,
        num_bands=num_bands,
        cluster_ids=roots,
    )
