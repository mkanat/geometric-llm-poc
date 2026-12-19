"""Phase 3 corpus-matched tokenization and near-duplicate clustering.

Implements Gate 0A of `src/aro/PHASE3.md` and `src/aro/SCALING.md` §4:
  - Lossless ByteLevel byte-BPE training on a fixed UTF-8 byte prefix without silent stripping.
  - Exact per-token UTF-8 byte lengths using the inverse ByteLevel alphabet map (exact even
    across partial multi-byte UTF-8 token fragments) and `encode_special_tokens = True` on load
    so literal marker text round-trips as ordinary bytes without injecting boundary IDs.
  - Deterministic exact + MinHash-LSH 5-shingle Jaccard near-duplicate clustering.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tokenizers import Tokenizer

from aro.data.scaling_corpus import EOD_MARKER, sha256_file

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_PHASE3_STRESS_CASES: tuple[str, ...] = (
    "  leading and trailing whitespace \t\n  ",
    f"literal {EOD_MARKER} marker inside text",
    f"{EOD_MARKER} at start and end {EOD_MARKER}",
    "ASCII: !\"#$%&'()*+,-./0123456789:;<=>?@[\\]^_`{|}~",
    "Unicode: caf\u00e9 na\u00efve \u00fcber Stra\u00dfe \u03b1+\u03b2=\u03b3 \u65e5\u672c\u8a9e \ud55c\uad6d\uc5b4 \U0001f680\U0001f9ea",
    'JSON & escapes: {"a": [1, 2], "s": "x\\ny\\tz"}',
)


def byte_level_unicode_to_byte() -> dict[str, int]:
    """Return the exact GPT-2 ByteLevel unicode-character to raw byte (`0..255`) mapping."""
    raw_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    codepoints = list(raw_bytes)
    extra = 0
    for byte_val in range(256):
        if byte_val not in raw_bytes:
            raw_bytes.append(byte_val)
            codepoints.append(256 + extra)
            extra += 1
    return {chr(cp): byte_val for byte_val, cp in zip(raw_bytes, codepoints, strict=True)}


def token_id_byte_table(
    tokenizer: Tokenizer,
    *,
    special_ids: set[int] | None = None,
) -> tuple[bytes, ...]:
    """Map every token ID `0..V-1` to its exact raw UTF-8 byte sequence (`b''` for special IDs)."""
    u2b = byte_level_unicode_to_byte()
    v_size = int(tokenizer.get_vocab_size())
    spec: set[int] = set(special_ids) if special_ids is not None else set()
    eod_id = tokenizer.token_to_id(EOD_MARKER)
    if eod_id is not None:
        spec.add(int(eod_id))
    table: list[bytes] = []
    for tid in range(v_size):
        if tid in spec:
            table.append(b"")
            continue
        tok_str = tokenizer.id_to_token(tid) or ""
        table.append(bytes(u2b[ch] for ch in tok_str))
    return tuple(table)


def token_utf8_byte_lengths(
    tokenizer: Tokenizer,
    *,
    special_ids: set[int] | None = None,
) -> tuple[int, ...]:
    """Return exact UTF-8 byte length for each token ID (`0` for boundary special tokens)."""
    return tuple(len(raw) for raw in token_id_byte_table(tokenizer, special_ids=special_ids))


def decode_token_ids_to_bytes(ids: Sequence[int], byte_table: Sequence[bytes]) -> bytes:
    """Concatenate exact raw bytes for `ids` (lossless even across invalid UTF-8 split points)."""
    return b"".join(byte_table[int(tid)] for tid in ids)


def require_eod_token_id(tokenizer: Tokenizer) -> int:
    """Return the tokenizer's `<|endoftext|>` ID, raising if the tokenizer has none."""
    eod_id = tokenizer.token_to_id(EOD_MARKER)
    if eod_id is None:
        raise ValueError(f"tokenizer has no {EOD_MARKER!r} token")
    return int(eod_id)


def load_phase3_tokenizer(path: Path) -> Tokenizer:
    """Load a Phase 3 tokenizer with literal special-token encoding enabled."""
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return tok


def collect_exact_utf8_byte_prefix(texts: Iterable[str], max_utf8_bytes: int) -> tuple[list[str], int]:
    """Collect up to `max_utf8_bytes` UTF-8 bytes from `texts`, ending at the last complete char."""
    if max_utf8_bytes <= 0:
        raise ValueError("max_utf8_bytes must be positive")
    out: list[str] = []
    total = 0
    for text in texts:
        if not text:
            continue
        raw = text.encode("utf-8")
        rem = max_utf8_bytes - total
        if len(raw) <= rem:
            out.append(text)
            total += len(raw)
        else:
            # Trim at a valid UTF-8 character boundary without exceeding `rem` bytes.
            cut = rem
            while cut > 0 and (raw[cut] & 0xC0) == 0x80:
                cut -= 1
            if cut > 0:
                out.append(raw[:cut].decode("utf-8"))
                total += cut
            break
        if total >= max_utf8_bytes:
            break
    return out, total


@dataclass(frozen=True, slots=True)
class Phase3TokenizerReport:
    """Audit record for a Phase 3 corpus-matched byte-BPE tokenizer."""

    tokenizer_path: str
    tokenizer_sha256: str
    vocab_size: int
    eod_token_id: int
    fit_utf8_bytes: int
    fit_docs: int
    fit_sha256: str
    missing_byte_symbols: int
    roundtrip_failures: tuple[str, ...]
    partial_multibyte_verified: bool
    token_byte_lengths_sha256: str


def verify_byte_roundtrip_cases(
    tokenizer: Tokenizer,
    cases: Sequence[str],
    *,
    eod_id: int,
    byte_table: Sequence[bytes],
    byte_lengths: Sequence[int],
) -> tuple[str, ...]:
    """Verify byte-exact encoding, no boundary ID injection, and exact byte-length sums."""
    rt_fail: list[str] = []
    for case in cases:
        ids = tokenizer.encode(case, add_special_tokens=False).ids
        raw_expected = case.encode("utf-8")
        raw_actual = decode_token_ids_to_bytes(ids, byte_table)
        byte_sum = sum(byte_lengths[tid] for tid in ids)
        if eod_id in ids or raw_actual != raw_expected or byte_sum != len(raw_expected):
            rt_fail.append(case[:60])
    return tuple(rt_fail)


def _fit_and_save_byte_bpe(selected: Sequence[str], output_path: Path, vocab_size: int) -> tuple[str, list[str]]:
    from tokenizers import decoders, models, pre_tokenizers, trainers  # noqa: PLC0415

    fit_hasher = hashlib.sha256()
    for doc in selected:
        fit_hasher.update(doc.encode())
        fit_hasher.update(b"\x00")
    alpha = pre_tokenizers.ByteLevel.alphabet()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOD_MARKER],
        initial_alphabet=alpha,
    )
    tok.train_from_iterator(selected, trainer=trainer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(output_path))
    return fit_hasher.hexdigest(), alpha


def train_phase3_byte_bpe(
    fit_texts: Iterable[str],
    output_path: Path,
    *,
    vocab_size: int = 4096,
    max_utf8_bytes: int = 50_000_000,
    extra_roundtrip_texts: Sequence[str] = (),
) -> tuple[Phase3TokenizerReport, tuple[int, ...]]:
    """Train and certify a lossless ByteLevel BPE tokenizer on an exact UTF-8 byte prefix."""
    selected, used_bytes = collect_exact_utf8_byte_prefix(fit_texts, max_utf8_bytes)
    if not selected:
        raise ValueError("fit_texts produced zero bytes")
    fit_sha, alpha = _fit_and_save_byte_bpe(selected, output_path, vocab_size)

    reloaded = load_phase3_tokenizer(output_path)
    eod_id = require_eod_token_id(reloaded)
    byte_table = token_id_byte_table(reloaded, special_ids={eod_id})
    byte_lengths = tuple(len(b) for b in byte_table)
    rt_fail = verify_byte_roundtrip_cases(
        reloaded,
        (*_PHASE3_STRESS_CASES, *extra_roundtrip_texts),
        eod_id=eod_id,
        byte_table=byte_table,
        byte_lengths=byte_lengths,
    )
    emoji_ids = reloaded.encode("\U0001f680", add_special_tokens=False).ids
    partial_ok = (
        len(emoji_ids) >= 2
        and decode_token_ids_to_bytes(emoji_ids[:1], byte_table)
        + decode_token_ids_to_bytes(emoji_ids[1:], byte_table)
        == "\U0001f680".encode()
    )
    report = Phase3TokenizerReport(
        tokenizer_path=str(output_path),
        tokenizer_sha256=sha256_file(output_path),
        vocab_size=int(reloaded.get_vocab_size()),
        eod_token_id=int(eod_id),
        fit_utf8_bytes=used_bytes,
        fit_docs=len(selected),
        fit_sha256=fit_sha,
        missing_byte_symbols=len(set(alpha) - set(reloaded.get_vocab())),
        roundtrip_failures=tuple(rt_fail),
        partial_multibyte_verified=partial_ok,
        token_byte_lengths_sha256=hashlib.sha256(json.dumps(list(byte_lengths)).encode()).hexdigest(),
    )
    return report, byte_lengths


def normalize_text_for_dedup(text: str) -> str:
    """Lowercase and collapse whitespace solely for duplicate detection (never for scoring)."""
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def normalized_content_sha256(text: str) -> str:
    """Return SHA-256 digest of whitespace-collapsed lowercased text."""
    return hashlib.sha256(normalize_text_for_dedup(text).encode("utf-8")).hexdigest()


def word_5shingles(text: str) -> frozenset[int]:
    """Return deterministic 64-bit hashes of word 5-shingles from normalized text."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < 5:
        return frozenset()
    out: set[int] = set()
    for idx in range(len(words) - 4):
        shingle = " ".join(words[idx : idx + 5]).encode("utf-8")
        digest = hashlib.blake2b(shingle, digest_size=8).digest()
        out.add(int.from_bytes(digest, "little"))
    return frozenset(out)


def _minhash_signature(shingles: frozenset[int], num_perm: int) -> tuple[int, ...]:
    if not shingles:
        return ()
    mask = (1 << 64) - 1
    sig: list[int] = []
    for p_idx in range(num_perm):
        a_coef = ((p_idx * 2_654_435_761 + 1) | 1) & mask
        b_coef = (p_idx * 1_013_904_223 + 17) & mask
        sig.append(min(((a_coef * s + b_coef) & mask) for s in shingles))
    return tuple(sig)


@dataclass(frozen=True, slots=True)
class Phase3RawDoc:
    """Immutable raw document metadata for Phase 3 deduplication and split assignment."""

    doc_id: str
    source_id: str
    canonical_url: str
    text: str
    normalized_sha256: str


@dataclass(frozen=True, slots=True)
class NearDupClusterReport:
    """Audit record of exact + MinHash-LSH near-duplicate clustering."""

    num_docs: int
    num_clusters: int
    exact_merges: int
    lsh_jaccard_comparisons: int
    verified_jaccard_merges: int
    jaccard_threshold: float
    num_perm: int
    num_bands: int
    cluster_ids: tuple[int, ...]


class _DisjointSet:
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


def _merge_exact_duplicates(docs: Sequence[Phase3RawDoc], dsu: _DisjointSet) -> int:
    exact_merges = 0
    seen_src: dict[str, int] = {}
    seen_url: dict[str, int] = {}
    seen_hash: dict[str, int] = {}
    for idx, doc in enumerate(docs):
        for mapping, key in ((seen_src, doc.source_id), (seen_url, doc.canonical_url), (seen_hash, doc.normalized_sha256)):
            if key:
                prev = mapping.setdefault(key, idx)
                if prev != idx and dsu.union(prev, idx):
                    exact_merges += 1
    return exact_merges


def _lsh_buckets(
    shingle_sets: Sequence[frozenset[int]],
    num_perm: int,
    num_bands: int,
) -> list[list[int]]:
    """Return every LSH band bucket holding `>= 2` documents, in deterministic insertion order."""
    rows_per_band = num_perm // num_bands
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for idx, sh in enumerate(shingle_sets):
        sig = _minhash_signature(sh, num_perm)
        if not sig:
            continue
        for b_idx in range(num_bands):
            band = sig[b_idx * rows_per_band : (b_idx + 1) * rows_per_band]
            buckets.setdefault((b_idx, band), []).append(idx)
    return [members for members in buckets.values() if len(members) >= 2]


def _jaccard(sa: frozenset[int], sb: frozenset[int]) -> float:
    union_n = len(sa | sb)
    return len(sa & sb) / float(union_n) if union_n > 0 else 0.0


def _merge_bucket(
    members: Sequence[int],
    shingle_sets: Sequence[frozenset[int]],
    dsu: _DisjointSet,
    jaccard_threshold: float,
) -> tuple[int, int]:
    """Transitively cluster one LSH bucket; return `(jaccard_comparisons, merges)`.

    Each member is verified against one representative per cluster already present in the bucket
    (not every earlier member), so a bucket of `n` near-duplicates costs `O(n)` comparisons while
    every merge is still backed by a verified pair with Jaccard `>= jaccard_threshold`.
    """
    reps: list[int] = []
    comparisons = 0
    merges = 0
    for idx in members:
        reps = list({dsu.find(r): r for r in reps}.values())
        matched = False
        for rep in reps:
            if dsu.find(rep) == dsu.find(idx):
                matched = True
                continue
            comparisons += 1
            if _jaccard(shingle_sets[rep], shingle_sets[idx]) >= jaccard_threshold:
                merges += int(dsu.union(rep, idx))
                matched = True
        if not matched:
            reps.append(idx)
    return comparisons, merges


def cluster_near_duplicates(
    docs: Sequence[Phase3RawDoc],
    *,
    jaccard_threshold: float = 0.8,
    num_perm: int = 64,
    num_bands: int = 16,
) -> NearDupClusterReport:
    """Cluster documents by exact source/URL/content match and verified 5-shingle Jaccard >= 0.8."""
    if num_perm <= 0 or num_bands <= 0 or num_perm % num_bands != 0:
        raise ValueError("num_perm must be positive and divisible by num_bands")
    n_docs = len(docs)
    dsu = _DisjointSet(n_docs)
    exact_merges = _merge_exact_duplicates(docs, dsu)
    shingle_sets = [word_5shingles(d.text) for d in docs]
    comparisons = 0
    verified_merges = 0
    for members in _lsh_buckets(shingle_sets, num_perm, num_bands):
        n_cmp, n_merge = _merge_bucket(members, shingle_sets, dsu, jaccard_threshold)
        comparisons += n_cmp
        verified_merges += n_merge

    roots = tuple(dsu.find(i) for i in range(n_docs))
    return NearDupClusterReport(
        num_docs=n_docs,
        num_clusters=len(set(roots)),
        exact_merges=exact_merges,
        lsh_jaccard_comparisons=comparisons,
        verified_jaccard_merges=verified_merges,
        jaccard_threshold=jaccard_threshold,
        num_perm=num_perm,
        num_bands=num_bands,
        cluster_ids=roots,
    )
