"""EOD-isolated post-training packing, deduplication, immutable shard publication, and mmap batch reader.

Packs complete SFT records into `[0, body_1, 0, body_2, 0, ..., PAD]` of length `L + 1` with bit-packed
assistant action masks, packs preference pairs atomically into `[0, chosen, 0, rejected, 0, ..., PAD]`,
enforces BenchmarkFirewall + frozen eval exclusion + prompt/code near-dup filtering, certifies builds
via fast vectorized wire-derived verification + publication receipts, and reads batches via memory maps
without silent shard wrapping (`POST_TRAINING.md` §2.4, §3, §7).
"""

from __future__ import annotations

from bisect import bisect_left, insort
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    IM_START_ID,
    PAD_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    ChatConversation,
    encode_literal,
    render_training_record,
)
from aro.data.posttrain_sources import is_concise_code_conversation
from aro.data.scaling_corpus import atomic_write_json, sha256_file

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray
    from tokenizers import Tokenizer

    from aro.data.posttrain_sources import PreferencePair

_WS_NORM_RE = re.compile(r"\s+")
# Bump when the same data recipe and seed can admit different demonstrations.
SFT_BUILD_POLICY = "assistant-prefix-and-quality-v10"
MAX_IDENTICAL_TESTED_SOLUTIONS = 4


@dataclass(frozen=True, slots=True)
class PostTrainRow:
    """One SFT training example ready for deduplication, firewalling, and EOD-isolated packing."""

    row_id: str
    group_id: str
    domain: str
    source: str
    conversation: ChatConversation | None = None
    code_lang: str = ""
    body_ids: Sequence[int] | None = None
    assistant_action_mask: Sequence[bool] | bytes | None = None
    user_fp: str = ""
    is_closed_tool_loop: bool = False
    is_concise_code: bool | None = None
    scored_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class PostTrainBuildRecipe:
    """Configuration for building one immutable post-training data release."""

    build_id: str
    buckets: tuple[int, ...] = (2048,)
    min_utilization: float = 0.0
    seed: int = 42
    firewall_fingerprints: frozenset[str] = frozenset()
    batch_positions: int = 65_536
    balance_block_updates: int = 32
    exclusion_cases_per_domain: int | None = None


@dataclass(frozen=True, slots=True)
class PackedWindow:
    """One packed `L + 1` SFT window with aligned assistant action mask."""

    ids: tuple[int, ...]
    action_mask: tuple[bool, ...]
    record_ids: tuple[str, ...]
    domains: tuple[str, ...]
    used_positions: int
    scored_tokens: int
    sources: tuple[str, ...] = ()
    record_scored_tokens: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class _PackItem:
    row_id: str
    domain: str
    source: str
    body_ids: Sequence[int]
    action_mask: Sequence[bool] | bytes
    scored_tokens: int


@dataclass(frozen=True, slots=True)
class PackedPrefSlot:
    """One atomic preference pair slot `[0, chosen, 0, rejected, 0, ..., PAD]` of length `L + 1`."""

    pair_id: str
    source: str
    ids: tuple[int, ...]
    chosen_mask: tuple[bool, ...]
    rejected_mask: tuple[bool, ...]
    chosen_span: tuple[int, int]
    rejected_span: tuple[int, int]


@dataclass(frozen=True, slots=True)
class BucketStats:
    """Exact shard statistics and SHA-256 digests for one length bucket."""

    bucket_len: int
    num_windows: int
    used_positions: int
    total_positions: int
    utilization: float
    scored_tokens: int
    ids_sha256: str
    mask_sha256: str
    meta_sha256: str


@dataclass(frozen=True, slots=True)
class PostTrainManifest:
    """Immutable verified manifest for a post-training data build."""

    build_id: str
    tokenizer_sha256: str
    buckets: dict[int, BucketStats]
    domain_scored_tokens: dict[str, int]
    unique_groups: int
    dropped_duplicates: int
    dropped_firewall: int
    dropped_overlength: int
    pref_pairs: int
    pref_slot_len: int
    pref_ids_sha256: str
    pref_chosen_mask_sha256: str
    pref_rejected_mask_sha256: str
    pref_meta_sha256: str = ""
    is_fixture: bool = False
    assistant_header_ids: tuple[int, ...] = ()
    seed: int = 42
    exclusion_sha256: str = ""
    exclusion_cases_per_domain: int | None = None
    code_lang_scored_tokens: dict[str, int] = field(default_factory=dict)
    tools_closed_scored_tokens: int = 0
    tools_total_scored_tokens: int = 0
    pref_source_counts: dict[str, int] = field(default_factory=dict)
    scored_tokens_by_source: dict[str, int] = field(default_factory=dict)
    local_records: int = 0
    total_records: int = 0
    think_scored_tokens: int = 0
    concise_python_scored_tokens: int = 0

    @property
    def python_scored_tokens(self) -> int:
        """Total scored tokens for Python code rows."""
        return self.code_lang_scored_tokens.get("python", 0)

    @property
    def local_scored_tokens(self) -> int:
        """Total scored tokens contributed by local sources."""
        return sum(v for s, v in self.scored_tokens_by_source.items() if _is_local_source(s))


def build_receipt_digest(manifest: PostTrainManifest) -> str:
    """Bind a build receipt to the verified manifest, including every shard digest."""
    return hashlib.sha256(json.dumps(asdict(manifest), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verified_code_config_sha256(manifest: PostTrainManifest, receipt: Mapping[str, object]) -> str | None:
    """Require complete shard clearance and execution coverage for a strict campaign."""
    clearance = receipt.get("decoded_shard_public_clearance")
    if (
        manifest.is_fixture
        or not isinstance(clearance, dict)
        or cast("dict[str, object]", clearance).get("checked_sft_records") != manifest.total_records
        or cast("dict[str, object]", clearance).get("hits") != 0
        or receipt.get("sft_build_policy") != SFT_BUILD_POLICY
        or receipt.get("build_id") != manifest.build_id
        or receipt.get("seed") != manifest.seed
        or receipt.get("manifest_digest") != build_receipt_digest(manifest)
    ):
        return None
    counts = manifest.scored_tokens_by_source
    imported = counts.get("opencodeinstruct", 0)
    local = sum(counts.get(name, 0) for name in ("local_code", "local_code_broad", "local_code_contract"))
    if imported + local != manifest.python_scored_tokens or manifest.python_scored_tokens != manifest.domain_scored_tokens.get("code", 0):
        return None
    config_sha = receipt.get("data_config_sha256")
    if not isinstance(config_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", config_sha):
        return None
    return config_sha if _test_counts_match(manifest, receipt) else None


def _python_coverage_matches(stats: Mapping[str, object], rows: int, tokens: int) -> bool:
    """Reject missing or impossible sample-test or repetition counts in a strict receipt."""
    prompt_rows = stats.get("prompt_tested_rows")
    assertions = stats.get("prompt_assertions")
    distinct = stats.get("distinct_solutions")
    maximum = stats.get("max_solution_repeats")
    if type(prompt_rows) is not int or type(assertions) is not int or type(distinct) is not int or type(maximum) is not int:
        return False
    if not (0 <= prompt_rows <= rows and assertions >= prompt_rows and bool(prompt_rows) == bool(assertions)):
        return False
    if not (1 <= maximum <= MAX_IDENTICAL_TESTED_SOLUTIONS and distinct + maximum - 1 <= rows <= distinct * maximum):
        return False
    return (
        type(stats.get("tested_rows")) is int and stats.get("tested_rows") == rows
        and type(stats.get("tested_scored_tokens")) is int and stats.get("tested_scored_tokens") == tokens
    )


def _test_counts_match(manifest: PostTrainManifest, receipt: Mapping[str, object]) -> bool:
    """Check every imported source total so matching accepted/tested counters alone cannot hide lost rows."""
    quarantine = receipt.get("quarantine")
    if not isinstance(quarantine, dict):
        return False
    records = manifest.local_records
    for source, tokens in manifest.scored_tokens_by_source.items():
        if _is_local_source(source):
            continue
        raw = cast("dict[str, object]", quarantine).get(source)
        if not isinstance(raw, dict):
            return False
        stats = cast("dict[str, object]", raw)
        rows = stats.get("accepted")
        if type(rows) is not int or not 0 < rows <= tokens or stats.get("scored_tokens") != tokens:
            return False
        if source == "opencodeinstruct" and not _python_coverage_matches(stats, rows, tokens):
            return False
        records += rows
    return records == manifest.total_records


def read_verified_code_config(build_dir: Path, manifest: PostTrainManifest) -> str | None:
    """Historical releases without test coverage remain available to their original campaigns."""
    path = build_dir / "build_receipt.json"
    if not path.is_file():
        return None
    receipt = cast("object", json.loads(path.read_text(encoding="utf-8")))
    return verified_code_config_sha256(manifest, cast("dict[str, object]", receipt)) if isinstance(receipt, dict) else None


@dataclass(frozen=True, slots=True)
class SftBatch:
    """One `(B, L)` SFT training batch with shifted targets and action mask."""

    x: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class SftUserIndex:
    """Exact user turns from every packed parent window, including multi-turn chats."""

    turn_count: int
    digests: frozenset[bytes]

    def contains(self, tok: Tokenizer, text: str) -> bool:
        """Compare only user content, independently of surrounding system and tool messages."""
        wire = np.asarray(encode_literal(tok, text), dtype="<u2").tobytes()
        return hashlib.sha256(wire).digest() in self.digests


def index_sft_users(build: Path, manifest: PostTrainManifest, tok: Tokenizer) -> SftUserIndex:
    """Scan a verified release in bounded chunks and refuse turns crossing window boundaries."""
    prefix = [IM_START_ID, *encode_literal(tok, "user\n")]
    found: set[bytes] = set()
    count = 0
    for width, info in manifest.buckets.items():
        row_len = width + 1
        ids = np.memmap(
            build / f"sft_L{width}/ids.bin", dtype="<u2", mode="r", shape=(info.num_windows, row_len),
        )
        for start in range(0, info.num_windows, 1024):
            batch = np.asarray(ids[start:start + 1024], dtype=np.uint16).reshape(-1)
            heads = np.flatnonzero(np.equal(batch, IM_START_ID))
            heads = heads[heads % row_len <= row_len - len(prefix)]
            for offset, token in enumerate(prefix[1:], 1):
                heads = heads[batch[heads + offset] == token]
            ends = np.flatnonzero(np.equal(batch, IM_END_ID))
            offsets = np.searchsorted(ends, heads)
            if (offsets >= len(ends)).any() or np.not_equal(heads // row_len, ends[offsets] // row_len).any():
                raise ValueError("Unterminated user turn in SFT parent release")
            starts = cast("list[int]", (heads + len(prefix)).tolist())
            stops = cast("list[int]", ends[offsets].tolist())
            for lo, hi in zip(starts, stops, strict=True):
                found.add(hashlib.sha256(batch[lo:hi].astype("<u2", copy=False).tobytes()).digest())
            count += len(heads)
    if not count:
        raise ValueError("No user turns in SFT parent release")
    return SftUserIndex(count, frozenset(found))


def normalize_fingerprint(text: str) -> str:
    """Compute a normalized SHA-256 fingerprint for prompt/code near-duplicate & firewall matching."""
    norm = _WS_NORM_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def matches_exclusion_fingerprints(
    conv: ChatConversation,
    user_fp: str,
    excl_fps: frozenset[str],
) -> bool:
    """Return True if any normalized conversation or rendered prompt fingerprint is in `excl_fps`."""
    if user_fp in excl_fps:
        return True
    asst_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "assistant"))
    if asst_fp in excl_fps:
        return True
    full_fp = normalize_fingerprint(
        "\n".join(t.content for t in conv.turns if t.role in {"user", "assistant"})
    )
    if full_fp in excl_fps:
        return True
    rendered_prompt_fp = hashlib.sha256(
        "\n---\n".join(f"{t.role}:{t.content}" for t in conv.turns if t.role != "assistant").encode("utf-8")
    ).hexdigest()
    return rendered_prompt_fp in excl_fps


def matches_pair_exclusion_fingerprints(
    pair: PreferencePair,
    prompt_fp: str,
    excl_fps: frozenset[str],
) -> bool:
    """Return True if any normalized prompt, response, full, or rendered pair fingerprint is in `excl_fps`."""
    if prompt_fp in excl_fps:
        return True
    rendered_fp = hashlib.sha256(
        "\n---\n".join(f"{t.role}:{t.content}" for t in pair.prompt_turns).encode("utf-8")
    ).hexdigest()
    if rendered_fp in excl_fps:
        return True
    if normalize_fingerprint(pair.chosen_turn.content) in excl_fps:
        return True
    if normalize_fingerprint(pair.rejected_turn.content) in excl_fps:
        return True
    full_fp = normalize_fingerprint(
        "\n".join(t.content for t in (*pair.prompt_turns, pair.chosen_turn, pair.rejected_turn))
    )
    return full_fp in excl_fps


def _pack_bool_bits_2d(rows: Sequence[Sequence[bool]]) -> bytes:
    return np.packbits(np.asarray(rows, dtype=np.uint8), bitorder="little").tobytes()


def _unpack_bool_bits(raw: bytes, count: int) -> NDArray[np.bool_]:
    packed = np.frombuffer(raw, dtype=np.uint8)
    unpacked = np.unpackbits(packed, bitorder="little")
    if unpacked.shape[0] < count:
        raise ValueError(f"Corrupt bit mask: {unpacked.shape[0]} bits < expected {count}")
    return unpacked[:count].astype(np.bool_)


def _read_mask_rows(mask_path: Path, row_len: int, row_idxs: Sequence[int]) -> NDArray[np.bool_]:
    """Read ONLY the requested bit-packed mask rows without loading the full shard file."""
    out = np.zeros((len(row_idxs), row_len), dtype=np.bool_)
    with mask_path.open("rb") as fh:
        for out_i, r in enumerate(row_idxs):
            bit_start = r * row_len
            bit_end = bit_start + row_len
            byte_start = bit_start // 8
            byte_end = (bit_end + 7) // 8
            _ = fh.seek(byte_start)
            raw = fh.read(byte_end - byte_start)
            if len(raw) < byte_end - byte_start:
                raise ValueError(f"Corrupt bit mask at {mask_path}: truncated row {r}")
            bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
            bit_off = bit_start & 7
            out[out_i] = bits[bit_off : bit_off + row_len].astype(np.bool_)
    return out


def _pack_items_bfd(items: Sequence[_PackItem], length: int) -> list[PackedWindow]:  # noqa: PLR0914
    """Pack `_PackItem` records into EOD-isolated `length + 1` windows via O(N log M) Best-Fit Decreasing."""
    if length < 4:
        raise ValueError(f"Bucket length must be >= 4, got {length}")
    row_len = length + 1
    validated: list[tuple[int, int, _PackItem]] = []
    for orig_idx, item in enumerate(items):
        if len(item.body_ids) != len(item.action_mask):
            raise ValueError(f"Record {item.row_id!r} body/mask length mismatch")
        if EOD_ID in item.body_ids:
            raise ValueError(f"Record {item.row_id!r} contains raw EOD token inside body")
        needed = len(item.body_ids) + 1  # body + closing EOD
        if needed + 1 > row_len:
            raise ValueError(f"Record {item.row_id!r} length {needed + 1} exceeds bucket row_len={row_len}")
        validated.append((needed, orig_idx, item))

    validated.sort(key=lambda entry: (-entry[0], entry[1]))
    open_bins: list[tuple[list[int], list[bool], list[str], list[str], list[str], list[int], int]] = []
    rem_index: list[tuple[int, int]] = []  # sorted (remaining_capacity, bin_idx)
    for needed, _idx, item in validated:
        pos = bisect_left(rem_index, (needed, -1))
        if pos >= len(rem_index):
            cur_ids = [EOD_ID, *item.body_ids, EOD_ID]
            cur_mask = [False, *(bool(m) for m in item.action_mask), False]
            rem = row_len - len(cur_ids)
            bi = len(open_bins)
            open_bins.append((cur_ids, cur_mask, [item.row_id], [item.domain], [item.source], [item.scored_tokens], rem))
            if rem > 0:
                insort(rem_index, (rem, bi))
        else:
            rem, bi = rem_index.pop(pos)
            b_ids, b_mask, b_rids, b_doms, b_srcs, b_sc, _ = open_bins[bi]
            b_ids.extend(item.body_ids)
            b_ids.append(EOD_ID)
            b_mask.extend(bool(m) for m in item.action_mask)
            b_mask.append(False)
            b_rids.append(item.row_id)
            b_doms.append(item.domain)
            b_srcs.append(item.source)
            b_sc.append(item.scored_tokens)
            new_rem = rem - needed
            open_bins[bi] = (b_ids, b_mask, b_rids, b_doms, b_srcs, b_sc, new_rem)
            if new_rem > 0:
                insort(rem_index, (new_rem, bi))

    windows: list[PackedWindow] = []
    for b_ids, b_mask, b_rids, b_doms, b_srcs, b_sc, pad_n in open_bins:
        used = len(b_ids) - 1
        if pad_n > 0:
            b_ids.extend([PAD_ID] * pad_n)
            b_mask.extend([False] * pad_n)
        scored = sum(b_sc)
        windows.append(
            PackedWindow(
                ids=tuple(b_ids),
                action_mask=tuple(b_mask),
                record_ids=tuple(b_rids),
                domains=tuple(b_doms),
                used_positions=used,
                scored_tokens=scored,
                sources=tuple(b_srcs),
                record_scored_tokens=tuple(b_sc),
            )
        )
    return windows


def pack_windows(
    records: Sequence[tuple[str, str, tuple[int, ...], tuple[bool, ...]]],
    length: int,
) -> list[PackedWindow]:
    """Pack `(row_id, domain, body_ids, action_mask)` into EOD-isolated windows via Best-Fit Decreasing.

    Each output window has exact length `length + 1` so `x = ids[:-1]`, `y = ids[1:]`,
    `m = action_mask[1:]`. Never splits a record across windows and minimizes padding waste.
    """
    items = [
        _PackItem(
            row_id=row_id,
            domain=domain,
            source="",
            body_ids=body_ids,
            action_mask=action_mask,
            scored_tokens=sum(1 for m in action_mask if m),
        )
        for row_id, domain, body_ids, action_mask in records
    ]
    return _pack_items_bfd(items, length)


def pack_preference_pair(
    pair: PreferencePair,
    tok: Tokenizer,
    *,
    slot_len: int = 2048,
) -> PackedPrefSlot | None:
    """Pack one preference pair atomically into `[0, chosen, 0, rejected, 0, ..., PAD]` of length `slot_len + 1`."""
    if (
        pair.chosen_body_ids is not None
        and pair.chosen_final_span is not None
        and pair.rejected_body_ids is not None
        and pair.rejected_final_span is not None
    ):
        c_ids = pair.chosen_body_ids
        r_ids = pair.rejected_body_ids
        c_span = pair.chosen_final_span
        r_span = pair.rejected_final_span
    else:
        c_rec = render_training_record(tok, pair.chosen_conversation)
        r_rec = render_training_record(tok, pair.rejected_conversation)
        c_ids = c_rec.record.body_ids
        r_ids = r_rec.record.body_ids
        c_span = c_rec.assistant_spans[-1]
        r_span = r_rec.assistant_spans[-1]
    total_len = 1 + len(c_ids) + 1 + len(r_ids) + 1
    row_len = slot_len + 1
    if total_len > row_len:
        return None
    # Score only the final candidate assistant response on each branch.
    c_start = 1
    r_start = 1 + len(c_ids) + 1
    ids: list[int] = [EOD_ID, *c_ids, EOD_ID, *r_ids, EOD_ID]
    c_mask = [False] * len(ids)
    r_mask = [False] * len(ids)
    for idx in range(c_span[0], c_span[1]):
        c_mask[c_start + idx] = True
    for idx in range(r_span[0], r_span[1]):
        r_mask[r_start + idx] = True
    pad_n = row_len - len(ids)
    if pad_n > 0:
        ids.extend([PAD_ID] * pad_n)
        c_mask.extend([False] * pad_n)
        r_mask.extend([False] * pad_n)
    return PackedPrefSlot(
        pair_id=pair.pair_id,
        source=pair.source,
        ids=tuple(ids),
        chosen_mask=tuple(c_mask),
        rejected_mask=tuple(r_mask),
        chosen_span=(c_start + c_span[0], c_start + c_span[1]),
        rejected_span=(r_start + r_span[0], r_start + r_span[1]),
    )


def _write_bytes_atomic(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    _ = tmp.write_bytes(data)
    _ = tmp.replace(path)
    return hashlib.sha256(data).hexdigest()


def _bfd_open_bin_remainders(lengths: Sequence[int], bucket_len: int) -> list[int]:
    """Compute exact BFD open-bin tail capacities using only integer lengths (zero window allocation)."""
    ordered = sorted(lengths, reverse=True)
    bins_rem: list[int] = []
    rem_index: list[tuple[int, int]] = []
    for needed in ordered:
        pos = bisect_left(rem_index, (needed, -1))
        if pos >= len(rem_index):
            rem = bucket_len - needed
            bi = len(bins_rem)
            bins_rem.append(rem)
            if rem > 0:
                insort(rem_index, (rem, bi))
        else:
            rem, bi = rem_index.pop(pos)
            new_rem = rem - needed
            bins_rem[bi] = new_rem
            if new_rem > 0:
                insort(rem_index, (new_rem, bi))
    return bins_rem


def _backfill_larger_buckets(  # noqa: PLR0912
    bucket_records: dict[int, list[_PackItem]],
    sorted_buckets: Sequence[int],
) -> None:
    """Backfill open tail gaps in larger buckets using shorter records so every bucket clears >=90% util."""
    for b_idx in range(len(sorted_buckets) - 1, 0, -1):
        b_len = sorted_buckets[b_idx]
        own = bucket_records[b_len]
        if not own:
            continue
        smaller: list[tuple[int, int, _PackItem]] = [
            (sb, ri, rec) for sb in sorted_buckets[:b_idx] for ri, rec in enumerate(bucket_records[sb])
        ]
        smaller.sort(key=lambda item: -(len(item[2].body_ids) + 1))
        open_rems = _bfd_open_bin_remainders([len(rec.body_ids) + 1 for rec in own], b_len)
        taken_by_bucket: dict[int, set[int]] = {}
        added: list[_PackItem] = []
        for rem in open_rems:
            if rem < 8:
                continue
            for sb, ri, rec in smaller:
                if ri in taken_by_bucket.get(sb, set()):
                    continue
                need = len(rec.body_ids) + 1
                if need <= rem:
                    taken_by_bucket.setdefault(sb, set()).add(ri)
                    added.append(rec)
                    rem -= need
                    if rem < 8:
                        break
        if added:
            bucket_records[b_len] = [*own, *added]
            for sb, taken in taken_by_bucket.items():
                bucket_records[sb] = [r for ri, r in enumerate(bucket_records[sb]) if ri not in taken]


def _count_think_scored_tokens(body: Sequence[int], asst_mask: Sequence[bool] | bytes) -> int:
    if THINK_OPEN_ID not in body:
        return 0
    in_think = False
    count = 0
    for tid, is_scored in zip(body, asst_mask, strict=True):
        if tid == THINK_OPEN_ID:
            in_think = True
            if is_scored:
                count += 1
        elif tid == THINK_CLOSE_ID:
            if in_think and is_scored:
                count += 1
            in_think = False
        elif in_think and is_scored:
            count += 1
    return count


def _is_local_source(source: str) -> bool:
    return source == "local" or source.startswith("local_")


def _balance_windows_into_updates(
    windows: Sequence[PackedWindow],
    windows_per_update: int,
    rng: random.Random,
) -> list[PackedWindow]:
    """Distribute dense and sparse windows evenly across updates, then seed-shuffle update order."""
    n_win = len(windows)
    if n_win <= 1:
        return list(windows)
    n_updates = n_win // windows_per_update if windows_per_update > 0 else 0
    if n_updates <= 1:
        out = list(windows)
        rng.shuffle(out)
        return out
    ordered = sorted(enumerate(windows), key=lambda item: (-item[1].scored_tokens, item[0]))
    slots: list[list[PackedWindow]] = [[] for _ in range(n_updates)]
    slot_scores = [0] * n_updates
    for _, win in ordered[: n_updates * windows_per_update]:
        best_u = min(
            (u for u in range(n_updates) if len(slots[u]) < windows_per_update),
            key=lambda u: (slot_scores[u], len(slots[u]), u),
        )
        slots[best_u].append(win)
        slot_scores[best_u] += win.scored_tokens
    for slot in slots:
        rng.shuffle(slot)
    update_order = list(range(n_updates))
    rng.shuffle(update_order)
    result: list[PackedWindow] = [w for u in update_order for w in slots[u]]
    rem_tail = [w for _, w in ordered[n_updates * windows_per_update :]]
    if rem_tail:
        rng.shuffle(rem_tail)
        result.extend(rem_tail)
    return result


def _pack_and_write_bucket_balanced(  # noqa: PLR0913, PLR0914, PLR0915
    items: Sequence[_PackItem],
    b_len: int,
    b_dir: Path,
    *,
    seed: int,
    batch_positions: int,
    balance_block_updates: int,
    min_utilization: float,
) -> BucketStats:
    """Pack items in stratified balanced update blocks and stream-write shard files with bounded RAM."""
    b_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.blake2b(f"pack_blocks:{seed}:{b_len}".encode(), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest, "little"))  # noqa: S311

    win_per_upd = batch_positions // b_len if (batch_positions > 0 and batch_positions % b_len == 0) else 1
    blk_updates = max(1, balance_block_updates)
    blk_target_pos = blk_updates * win_per_upd * b_len
    total_needed = sum(len(it.body_ids) + 1 for it in items)
    num_blocks = max(1, round(total_needed / float(blk_target_pos)))

    # Stratified representative dealing across blocks ensures identical domain/source mix per block.
    by_group: dict[tuple[str, str], list[_PackItem]] = {}
    for it in items:
        by_group.setdefault((it.domain, it.source), []).append(it)
    blocks: list[list[_PackItem]] = [[] for _ in range(num_blocks)]
    deal_cursor = 0
    for grp_key in sorted(by_group):
        grp = by_group[grp_key]
        rng.shuffle(grp)
        for it in grp:
            blocks[deal_cursor % num_blocks].append(it)
            deal_cursor += 1
    block_order = list(range(num_blocks))
    rng.shuffle(block_order)

    ids_tmp = b_dir / "ids.bin.tmp"
    mask_tmp = b_dir / "mask.bin.tmp"
    meta_tmp = b_dir / "meta.jsonl.tmp"
    ids_hasher = hashlib.sha256()
    mask_hasher = hashlib.sha256()
    meta_hasher = hashlib.sha256()
    bit_carry = np.empty((0,), dtype=np.uint8)

    total_windows = 0
    total_used_pos = 0
    total_scored = 0
    carry_wins: list[PackedWindow] = []

    with ids_tmp.open("wb") as f_ids, mask_tmp.open("wb") as f_mask, meta_tmp.open("wb") as f_meta:
        for order_i, blk_i in enumerate(block_order):
            blk_items = blocks[blk_i]
            packed = _pack_items_bfd(blk_items, b_len) if blk_items else []
            pool = [*carry_wins, *packed]
            is_last = order_i == len(block_order) - 1
            if not is_last and win_per_upd > 1:
                n_emit = (len(pool) // win_per_upd) * win_per_upd
                to_emit = pool[:n_emit]
                carry_wins = pool[n_emit:]
            else:
                to_emit = pool
                carry_wins = []
            if not to_emit:
                continue
            ordered_wins = _balance_windows_into_updates(to_emit, win_per_upd, rng)

            ids_bytes = np.asarray([w.ids for w in ordered_wins], dtype="<u2").tobytes()
            _ = f_ids.write(ids_bytes)
            ids_hasher.update(ids_bytes)

            flat_bits = np.asarray([w.action_mask for w in ordered_wins], dtype=np.uint8).reshape(-1)
            combined = np.concatenate((bit_carry, flat_bits)) if bit_carry.size > 0 else flat_bits
            full_bytes_bits = (combined.size // 8) * 8
            if full_bytes_bits > 0:
                packed_chunk = np.packbits(combined[:full_bytes_bits], bitorder="little").tobytes()
                _ = f_mask.write(packed_chunk)
                mask_hasher.update(packed_chunk)
            bit_carry = combined[full_bytes_bits:].copy()

            meta_chunk = (
                "\n".join(
                    json.dumps(
                        {
                            "record_ids": list(w.record_ids),
                            "domains": list(w.domains),
                            "sources": list(w.sources),
                            "record_scored_tokens": list(w.record_scored_tokens),
                            "used_positions": w.used_positions,
                            "scored_tokens": w.scored_tokens,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    for w in ordered_wins
                )
                + "\n"
            ).encode("utf-8")
            _ = f_meta.write(meta_chunk)
            meta_hasher.update(meta_chunk)

            total_windows += len(ordered_wins)
            for w in ordered_wins:
                total_used_pos += w.used_positions
                total_scored += w.scored_tokens

        if bit_carry.size > 0:
            tail_bytes = np.packbits(bit_carry, bitorder="little").tobytes()
            _ = f_mask.write(tail_bytes)
            mask_hasher.update(tail_bytes)

    _ = ids_tmp.replace(b_dir / "ids.bin")
    _ = mask_tmp.replace(b_dir / "mask.bin")
    _ = meta_tmp.replace(b_dir / "meta.jsonl")

    total_pos = total_windows * b_len
    util = total_used_pos / float(total_pos)
    if util < min_utilization:
        raise ValueError(f"Bucket L={b_len} utilization {util:.3f} < required {min_utilization:.3f}")
    return BucketStats(
        bucket_len=b_len,
        num_windows=total_windows,
        used_positions=total_used_pos,
        total_positions=total_pos,
        utilization=util,
        scored_tokens=total_scored,
        ids_sha256=ids_hasher.hexdigest(),
        mask_sha256=mask_hasher.hexdigest(),
        meta_sha256=meta_hasher.hexdigest(),
    )


def build_shards(  # noqa: PLR0912, PLR0914, PLR0915
    rows: Sequence[PostTrainRow],
    recipe: PostTrainBuildRecipe,
    tok: Tokenizer,
    out_dir: Path,
    *,
    pairs: Sequence[PreferencePair] = (),
    pref_slot_len: int = 2048,
    tokenizer_sha256: str | None = None,
    publish_complete: bool = True,
    is_fixture: bool = False,
) -> PostTrainManifest:
    """Build deterministic EOD-isolated SFT & preference shards, optionally publishing `COMPLETE.json`."""
    sorted_buckets = tuple(sorted(recipe.buckets))
    if not sorted_buckets:
        raise ValueError("PostTrainBuildRecipe.buckets must be non-empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_sha = (
        tokenizer_sha256
        if tokenizer_sha256 is not None
        else hashlib.sha256(tok.to_str().encode("utf-8")).hexdigest()
    )

    seen_prompt_fps: set[str] = set()
    unique_groups: set[str] = set()
    dropped_dup = 0
    dropped_fw = 0
    dropped_over = 0
    bucket_records: dict[int, list[_PackItem]] = {b: [] for b in sorted_buckets}
    domain_scored: dict[str, int] = {}
    scored_by_source: dict[str, int] = {}
    code_lang_scored: dict[str, int] = {}
    tools_closed_scored = 0
    tools_total_scored = 0
    local_records = 0
    total_records = 0
    think_scored = 0
    concise_python_scored = 0

    for row in rows:
        conv = row.conversation
        if conv is not None:
            user_fp = row.user_fp or normalize_fingerprint(
                "\n".join(t.content for t in conv.turns if t.role == "user")
            )
            if recipe.firewall_fingerprints and matches_exclusion_fingerprints(
                conv, user_fp, recipe.firewall_fingerprints
            ):
                dropped_fw += 1
                continue
        else:
            if not row.user_fp or row.body_ids is None or row.assistant_action_mask is None:
                raise ValueError(
                    f"Compact PostTrainRow {row.row_id!r} requires user_fp, body_ids, and assistant_action_mask"
                )
            user_fp = row.user_fp
            if recipe.firewall_fingerprints and user_fp in recipe.firewall_fingerprints:
                dropped_fw += 1
                continue
        if user_fp in seen_prompt_fps:
            dropped_dup += 1
            continue
        if row.body_ids is not None and row.assistant_action_mask is not None:
            body: Sequence[int] = row.body_ids
            asst_mask: Sequence[bool] | bytes = row.assistant_action_mask
        else:
            assert conv is not None  # noqa: S101
            rendered = render_training_record(tok, conv)
            body = rendered.record.body_ids
            asst_mask = rendered.assistant_action_mask
        chosen_bucket = next((b for b in sorted_buckets if len(body) + 2 <= b + 1), None)
        if chosen_bucket is None:
            dropped_over += 1
            continue
        seen_prompt_fps.add(user_fp)
        unique_groups.add(row.group_id)
        if row.scored_tokens is not None:
            row_scored = row.scored_tokens
        elif isinstance(asst_mask, (bytes, bytearray)):
            row_scored = asst_mask.count(1)
        else:
            row_scored = sum(1 for m in asst_mask if m)
        bucket_records[chosen_bucket].append(
            _PackItem(
                row_id=row.row_id,
                domain=row.domain,
                source=row.source,
                body_ids=body,
                action_mask=asst_mask,
                scored_tokens=row_scored,
            )
        )
        total_records += 1
        domain_scored[row.domain] = domain_scored.get(row.domain, 0) + row_scored
        scored_by_source[row.source] = scored_by_source.get(row.source, 0) + row_scored
        if _is_local_source(row.source):
            local_records += 1
        think_scored += _count_think_scored_tokens(body, asst_mask)
        if row.domain == "code" and row.code_lang:
            code_lang_scored[row.code_lang] = code_lang_scored.get(row.code_lang, 0) + row_scored
            if row.code_lang == "python":
                is_concise = (
                    row.is_concise_code
                    if row.is_concise_code is not None
                    else (is_concise_code_conversation(conv) if conv is not None else False)
                )
                if is_concise:
                    concise_python_scored += row_scored
        if row.domain == "tools":
            tools_total_scored += row_scored
            is_closed_tool = (
                (not conv.call_only and any(t.role == "tool" for t in conv.turns))
                if conv is not None
                else row.is_closed_tool_loop
            )
            if is_closed_tool:
                tools_closed_scored += row_scored

    _backfill_larger_buckets(bucket_records, sorted_buckets)
    bucket_stats: dict[int, BucketStats] = {}
    for b_len in sorted_buckets:
        recs = bucket_records[b_len]
        if not recs:
            continue
        bucket_stats[b_len] = _pack_and_write_bucket_balanced(
            recs,
            b_len,
            out_dir / f"sft_L{b_len}",
            seed=recipe.seed,
            batch_positions=recipe.batch_positions,
            balance_block_updates=recipe.balance_block_updates,
            min_utilization=recipe.min_utilization,
        )

    packed_pairs: list[PackedPrefSlot] = []
    seen_pair_fps: set[str] = set()
    pref_source_counts: dict[str, int] = {}
    for pair in pairs:
        p_prompt_fp = normalize_fingerprint(
            "\n".join(t.content for t in pair.prompt_turns if t.role == "user")
        )
        if recipe.firewall_fingerprints and matches_pair_exclusion_fingerprints(
            pair, p_prompt_fp, recipe.firewall_fingerprints
        ):
            dropped_fw += 1
            continue
        if p_prompt_fp in seen_prompt_fps or p_prompt_fp in seen_pair_fps:
            dropped_dup += 1
            continue
        slot = pack_preference_pair(pair, tok, slot_len=pref_slot_len)
        if slot is None:
            dropped_over += 1
            continue
        seen_pair_fps.add(p_prompt_fp)
        packed_pairs.append(slot)
        pref_source_counts[pair.source] = pref_source_counts.get(pair.source, 0) + 1

    pref_ids_sha = ""
    pref_c_sha = ""
    pref_r_sha = ""
    pref_meta_sha = ""
    if packed_pairs:
        p_dir = out_dir / f"pref_L{pref_slot_len}"
        p_ids_arr = np.asarray([p.ids for p in packed_pairs], dtype="<u2")
        pref_ids_sha = _write_bytes_atomic(p_dir / "ids.bin", p_ids_arr.tobytes())
        pref_c_sha = _write_bytes_atomic(
            p_dir / "chosen_mask.bin", _pack_bool_bits_2d([p.chosen_mask for p in packed_pairs])
        )
        pref_r_sha = _write_bytes_atomic(
            p_dir / "rejected_mask.bin", _pack_bool_bits_2d([p.rejected_mask for p in packed_pairs])
        )
        pref_meta_sha = _write_bytes_atomic(
            p_dir / "meta.jsonl",
            (
                "\n".join(
                    json.dumps(
                        {
                            "pair_id": p.pair_id,
                            "source": p.source,
                            "chosen_span": list(p.chosen_span),
                            "rejected_span": list(p.rejected_span),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    for p in packed_pairs
                )
                + "\n"
            ).encode("utf-8"),
        )

    asst_hdr = (IM_START_ID, *tok.encode("assistant\n", add_special_tokens=False).ids)
    excl_sha = hashlib.sha256(
        "\n".join(sorted(recipe.firewall_fingerprints)).encode("utf-8")
    ).hexdigest()
    manifest = PostTrainManifest(
        build_id=recipe.build_id,
        tokenizer_sha256=tok_sha,
        buckets=bucket_stats,
        domain_scored_tokens=domain_scored,
        unique_groups=len(unique_groups),
        dropped_duplicates=dropped_dup,
        dropped_firewall=dropped_fw,
        dropped_overlength=dropped_over,
        pref_pairs=len(packed_pairs),
        pref_slot_len=pref_slot_len,
        pref_ids_sha256=pref_ids_sha,
        pref_chosen_mask_sha256=pref_c_sha,
        pref_rejected_mask_sha256=pref_r_sha,
        pref_meta_sha256=pref_meta_sha,
        is_fixture=is_fixture,
        assistant_header_ids=asst_hdr,
        seed=recipe.seed,
        exclusion_sha256=excl_sha,
        exclusion_cases_per_domain=recipe.exclusion_cases_per_domain,
        code_lang_scored_tokens=code_lang_scored,
        tools_closed_scored_tokens=tools_closed_scored,
        tools_total_scored_tokens=tools_total_scored,
        pref_source_counts=pref_source_counts,
        scored_tokens_by_source=scored_by_source,
        local_records=local_records,
        total_records=total_records,
        think_scored_tokens=think_scored,
        concise_python_scored_tokens=concise_python_scored,
    )
    payload: dict[str, object] = {
        "build_id": manifest.build_id,
        "tokenizer_sha256": manifest.tokenizer_sha256,
        "buckets": {str(k): asdict(v) for k, v in manifest.buckets.items()},
        "domain_scored_tokens": manifest.domain_scored_tokens,
        "unique_groups": manifest.unique_groups,
        "dropped_duplicates": manifest.dropped_duplicates,
        "dropped_firewall": manifest.dropped_firewall,
        "dropped_overlength": manifest.dropped_overlength,
        "pref_pairs": manifest.pref_pairs,
        "pref_slot_len": manifest.pref_slot_len,
        "pref_ids_sha256": manifest.pref_ids_sha256,
        "pref_chosen_mask_sha256": manifest.pref_chosen_mask_sha256,
        "pref_rejected_mask_sha256": manifest.pref_rejected_mask_sha256,
        "pref_meta_sha256": manifest.pref_meta_sha256,
        "is_fixture": manifest.is_fixture,
        "assistant_header_ids": list(manifest.assistant_header_ids),
        "seed": manifest.seed,
        "exclusion_sha256": manifest.exclusion_sha256,
        "exclusion_cases_per_domain": manifest.exclusion_cases_per_domain,
        "code_lang_scored_tokens": manifest.code_lang_scored_tokens,
        "tools_closed_scored_tokens": manifest.tools_closed_scored_tokens,
        "tools_total_scored_tokens": manifest.tools_total_scored_tokens,
        "pref_source_counts": manifest.pref_source_counts,
        "scored_tokens_by_source": manifest.scored_tokens_by_source,
        "local_records": manifest.local_records,
        "total_records": manifest.total_records,
        "think_scored_tokens": manifest.think_scored_tokens,
        "concise_python_scored_tokens": manifest.concise_python_scored_tokens,
    }
    _ = atomic_write_json(out_dir / "manifest.json", payload)
    if publish_complete:
        _ = publish_complete_marker(out_dir)
    return manifest


def _structural_verification_digest(manifest_sha: str, raw: dict[str, object]) -> str:
    payload = {
        "manifest_sha256": manifest_sha,
        "buckets": raw["buckets"],
        "pref_ids_sha256": raw["pref_ids_sha256"],
        "pref_chosen_mask_sha256": raw["pref_chosen_mask_sha256"],
        "pref_rejected_mask_sha256": raw["pref_rejected_mask_sha256"],
        "pref_meta_sha256": raw["pref_meta_sha256"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def publish_complete_marker(out_dir: Path, *, verify: bool = True) -> str:
    """Bind publication to the shards and to the build receipt whenever one is supplied."""
    if verify:
        _, raw, manifest_sha = _verify_build_raw(out_dir, require_complete=False, verify_masks=True)
    else:
        manifest_bytes = (out_dir / "manifest.json").read_bytes()
        raw = cast("dict[str, object]", json.loads(manifest_bytes.decode("utf-8")))
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    marker = {
        "build_id": str(raw["build_id"]),
        "manifest_sha256": manifest_sha,
        "structural_verification_sha256": _structural_verification_digest(manifest_sha, raw),
    }
    receipt = out_dir / "build_receipt.json"
    if receipt.is_file():
        marker["build_receipt_sha256"] = sha256_file(receipt)
    return atomic_write_json(out_dir / "COMPLETE.json", marker)


def _spans_from_header_hits(
    row_ids: torch.Tensor, hit_cols: Sequence[int], h_len: int
) -> list[tuple[int, int]]:
    """Derive non-overlapping `(start, end)` assistant spans from sorted header hit positions on a 1-D row."""
    n = int(row_ids.shape[0])
    term_pos = torch.nonzero(
        (row_ids == IM_END_ID) | (row_ids == EOD_ID) | (row_ids == PAD_ID),
        as_tuple=False,
    ).reshape(-1)
    spans: list[tuple[int, int]] = []
    cur_end = 0
    for pos in hit_cols:
        if pos < cur_end:
            continue
        start = pos + h_len
        if start >= n:
            break
        t_idx = int(torch.searchsorted(term_pos, start, right=False).item())
        if t_idx >= int(term_pos.numel()):
            end = n
        else:
            stop_i = int(term_pos[t_idx].item())
            end = stop_i + 1 if int(row_ids[stop_i].item()) == IM_END_ID else stop_i
        if end > start:
            spans.append((start, end))
        cur_end = end
    return spans


def _derive_wire_assistant_spans_1d(
    row_ids: torch.Tensor, asst_hdr: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Derive all `(start, end)` assistant spans from a 1-D wire ID tensor using vectorized ops."""
    n = int(row_ids.shape[0])
    h_len = len(asst_hdr)
    if h_len == 0 or n <= h_len:
        return []
    match = torch.ones((n - h_len + 1,), dtype=torch.bool)
    for j, tok_id in enumerate(asst_hdr):
        match &= row_ids[j : n - h_len + 1 + j] == tok_id
    hits = torch.nonzero(match, as_tuple=False).reshape(-1)
    if hits.numel() == 0:
        return []
    return _spans_from_header_hits(row_ids, cast("list[int]", hits.tolist()), h_len)  # pyright: ignore[reportUnknownMemberType]


def _derive_wire_assistant_mask_2d(
    ids_t: torch.Tensor, asst_hdr: tuple[int, ...]
) -> torch.Tensor:
    """Vectorized wire-derived assistant action mask across an entire `(N, L+1)` shard tensor."""
    n_rows = int(ids_t.shape[0])
    row_len = int(ids_t.shape[1])
    out = torch.zeros((n_rows, row_len), dtype=torch.bool)
    h_len = len(asst_hdr)
    if h_len == 0 or row_len <= h_len:
        return out
    match = torch.ones((n_rows, row_len - h_len + 1), dtype=torch.bool)
    for j, tok_id in enumerate(asst_hdr):
        match &= ids_t[:, j : row_len - h_len + 1 + j] == tok_id
    hits = torch.nonzero(match, as_tuple=False)
    if hits.numel() == 0:
        return out
    hits_by_row: dict[int, list[int]] = {}
    for r, c in cast("list[tuple[int, int]]", hits.tolist()):  # pyright: ignore[reportUnknownMemberType]
        hits_by_row.setdefault(r, []).append(c)
    for r, cols in hits_by_row.items():
        for start, end in _spans_from_header_hits(ids_t[r], cols, h_len):
            out[r, start:end] = True
    return out


def _verify_preference_wire_layout_t(
    row_ids: torch.Tensor,
    chosen_m: torch.Tensor,
    rejected_m: torch.Tensor,
    asst_hdr: tuple[int, ...],
) -> None:
    """Certify `[0, chosen, 0, rejected, 0, ..., PAD]` layout, shared prompt prefix, and final-span branch masks."""
    eod_positions = torch.nonzero(row_ids == EOD_ID, as_tuple=False).reshape(-1)
    if int(eod_positions.numel()) < 3 or int(eod_positions[0].item()) != 0:
        raise ValueError("Preference slot missing EOD branch delimiters or leading EOD seed")
    sep1, sep2 = int(eod_positions[1].item()), int(eod_positions[2].item())
    if bool((row_ids[sep2 + 1 :] != PAD_ID).any().item()):
        raise ValueError("Preference slot has non-PAD tokens after closing EOD")
    c_active = torch.nonzero(chosen_m, as_tuple=False).reshape(-1)
    r_active = torch.nonzero(rejected_m, as_tuple=False).reshape(-1)
    if int(c_active.numel()) == 0 or int(r_active.numel()) == 0:
        raise ValueError("Preference branch has zero scored tokens")
    c0, c1 = int(c_active[0].item()), int(c_active[-1].item())
    r0, r1 = int(r_active[0].item()), int(r_active[-1].item())
    if c0 <= 0 or c1 >= sep1:
        raise ValueError("Preference chosen mask outside branch 1 (inverted or misaligned)")
    if r0 <= sep1 or r1 >= sep2:
        raise ValueError("Preference rejected mask outside branch 2 (inverted or misaligned)")
    if int(row_ids[c1].item()) != IM_END_ID or int(row_ids[r1].item()) != IM_END_ID:
        raise ValueError("Preference branch mask does not terminate at IM_END_ID")
    if not torch.equal(row_ids[1:c0], row_ids[sep1 + 1 : r0]):
        raise ValueError("Preference chosen and rejected branches have different prompt prefixes")
    b1_ids = row_ids[1:sep1]
    b2_ids = row_ids[sep1 + 1 : sep2]
    spans1 = _derive_wire_assistant_spans_1d(b1_ids, asst_hdr)
    spans2 = _derive_wire_assistant_spans_1d(b2_ids, asst_hdr)
    if not spans1 or not spans2:
        raise ValueError("Preference branch missing wire assistant turn")
    if any(int(b1_ids[e - 1].item()) != IM_END_ID for _, e in spans1) or any(
        int(b2_ids[e - 1].item()) != IM_END_ID for _, e in spans2
    ):
        raise ValueError("Preference branch contains unclosed assistant turn")
    exp_b1 = torch.zeros((sep1 - 1,), dtype=torch.bool)
    exp_b2 = torch.zeros((sep2 - sep1 - 1,), dtype=torch.bool)
    exp_b1[spans1[-1][0] : spans1[-1][1]] = True
    exp_b2[spans2[-1][0] : spans2[-1][1]] = True
    if not torch.equal(chosen_m[1:sep1], exp_b1) or not torch.equal(rejected_m[sep1 + 1 : sep2], exp_b2):
        raise ValueError("Preference branch masks do not match wire-derived assistant spans")


def _verify_build_raw(  # noqa: PLR0912, PLR0914, PLR0915
    path: Path,
    *,
    require_complete: bool = True,
    verify_masks: bool = True,
) -> tuple[PostTrainManifest, dict[str, object], str]:
    """Certify digests, publication receipt, EOD boundaries, and (when `verify_masks`) wire masks; return `(manifest, raw, manifest_sha)`."""
    complete_path = path / "COMPLETE.json"
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file() or (require_complete and not complete_path.is_file()):
        raise ValueError(f"Incomplete post-training build at {path}: missing COMPLETE.json or manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    man_sha = hashlib.sha256(manifest_bytes).hexdigest()
    raw = cast("dict[str, object]", json.loads(manifest_bytes.decode("utf-8")))
    if require_complete:
        complete = cast("dict[str, object]", json.loads(complete_path.read_text(encoding="utf-8")))
        if man_sha != str(complete["manifest_sha256"]):
            raise ValueError("COMPLETE.json manifest_sha256 mismatch")
        if "build_receipt_sha256" in complete:
            receipt = path / "build_receipt.json"
            if not receipt.is_file() or sha256_file(receipt) != complete["build_receipt_sha256"]:
                raise ValueError("COMPLETE.json build_receipt_sha256 mismatch")
        if not verify_masks:
            # Fast worker-side verification requires a valid publication receipt bound to shard digests!
            exp_receipt = _structural_verification_digest(man_sha, raw)
            if str(complete.get("structural_verification_sha256", "")) != exp_receipt:
                verify_masks = True

    asst_hdr = tuple(int(str(x)) for x in cast("list[object]", raw["assistant_header_ids"]))
    if not asst_hdr:
        raise ValueError("Manifest missing non-empty assistant_header_ids")
    raw_buckets = cast("dict[str, dict[str, object]]", raw["buckets"])
    buckets: dict[int, BucketStats] = {}
    for k_str, entry in raw_buckets.items():
        b_len = int(k_str)
        st = BucketStats(
            bucket_len=b_len,
            num_windows=int(str(entry["num_windows"])),
            used_positions=int(str(entry["used_positions"])),
            total_positions=int(str(entry["total_positions"])),
            utilization=float(str(entry["utilization"])),
            scored_tokens=int(str(entry["scored_tokens"])),
            ids_sha256=str(entry["ids_sha256"]),
            mask_sha256=str(entry["mask_sha256"]),
            meta_sha256=str(entry["meta_sha256"]),
        )
        b_dir = path / f"sft_L{b_len}"
        if sha256_file(b_dir / "ids.bin") != st.ids_sha256:
            raise ValueError(f"Corrupt ids.bin in bucket L={b_len}")
        mask_bytes: bytes | None = None
        if verify_masks:
            mask_bytes = (b_dir / "mask.bin").read_bytes()
            if hashlib.sha256(mask_bytes).hexdigest() != st.mask_sha256:
                raise ValueError(f"Corrupt mask.bin in bucket L={b_len}")
        elif sha256_file(b_dir / "mask.bin") != st.mask_sha256:
            raise ValueError(f"Corrupt mask.bin in bucket L={b_len}")
        if sha256_file(b_dir / "meta.jsonl") != st.meta_sha256:
            raise ValueError(f"Corrupt meta.jsonl in bucket L={b_len}")
        if verify_masks:
            assert mask_bytes is not None  # noqa: S101
            row_len = b_len + 1
            expected_elems = st.num_windows * row_len
            ids_path = b_dir / "ids.bin"
            if ids_path.stat().st_size != expected_elems * 2:
                raise ValueError(f"Bucket L={b_len} ids length {ids_path.stat().st_size // 2} != {expected_elems}")
            ids_mm = np.memmap(ids_path, dtype="<u2", mode="r", shape=(st.num_windows, row_len))
            mask_all = _unpack_bool_bits(mask_bytes, expected_elems).reshape(st.num_windows, row_len)
            chunk_rows = 4096
            first_wire_mismatch: int | None = None
            for start_r in range(0, st.num_windows, chunk_rows):
                end_r = min(st.num_windows, start_r + chunk_rows)
                ids_t = torch.as_tensor(np.asarray(ids_mm[start_r:end_r], dtype=np.int64), dtype=torch.long)
                if not bool((ids_t[:, 0] == EOD_ID).all().item()):
                    raise ValueError(f"Bucket L={b_len} window missing leading EOD seed")
                mask_t = torch.as_tensor(mask_all[start_r:end_r], dtype=torch.bool)
                if bool((mask_t & ((ids_t == EOD_ID) | (ids_t == PAD_ID))).any().item()):
                    raise ValueError(f"Bucket L={b_len} scored an EOD or PAD position")
                if first_wire_mismatch is None:
                    exp_mask_t = _derive_wire_assistant_mask_2d(ids_t, asst_hdr)
                    if not torch.equal(mask_t, exp_mask_t):
                        bad_rows = torch.nonzero((mask_t != exp_mask_t).any(dim=1), as_tuple=False).reshape(-1)
                        first_wire_mismatch = start_r + int(bad_rows[0].item())
            if int(mask_all[:, 1:].sum()) != st.scored_tokens:
                raise ValueError(f"Bucket L={b_len} mask scored count mismatch")
            if first_wire_mismatch is not None:
                raise ValueError(
                    f"Bucket L={b_len} window {first_wire_mismatch} mask does not match wire-derived assistant spans"
                )
        buckets[b_len] = st

    pref_pairs = int(str(raw["pref_pairs"]))
    pref_slot_len = int(str(raw["pref_slot_len"]))
    pref_ids_sha = str(raw["pref_ids_sha256"])
    pref_c_sha = str(raw["pref_chosen_mask_sha256"])
    pref_r_sha = str(raw["pref_rejected_mask_sha256"])
    pref_meta_sha = str(raw["pref_meta_sha256"])
    if pref_pairs > 0:
        p_dir = path / f"pref_L{pref_slot_len}"
        if verify_masks:
            p_cm_bytes = (p_dir / "chosen_mask.bin").read_bytes()
            p_rm_bytes = (p_dir / "rejected_mask.bin").read_bytes()
            p_meta_bytes = (p_dir / "meta.jsonl").read_bytes()
            if (
                sha256_file(p_dir / "ids.bin") != pref_ids_sha
                or hashlib.sha256(p_cm_bytes).hexdigest() != pref_c_sha
                or hashlib.sha256(p_rm_bytes).hexdigest() != pref_r_sha
                or hashlib.sha256(p_meta_bytes).hexdigest() != pref_meta_sha
            ):
                raise ValueError("Corrupt preference shard digest")
            p_expected = pref_pairs * (pref_slot_len + 1)
            p_ids_path = p_dir / "ids.bin"
            if p_ids_path.stat().st_size != p_expected * 2:
                raise ValueError("Corrupt preference ids.bin length")
            p_ids_mm = np.memmap(p_ids_path, dtype="<u2", mode="r")
            p_ids_t = torch.as_tensor(
                np.asarray(p_ids_mm, dtype=np.int64).reshape(pref_pairs, pref_slot_len + 1), dtype=torch.long
            )
            p_cm = torch.as_tensor(
                _unpack_bool_bits(p_cm_bytes, p_expected).reshape(pref_pairs, pref_slot_len + 1),
                dtype=torch.bool,
            )
            p_rm = torch.as_tensor(
                _unpack_bool_bits(p_rm_bytes, p_expected).reshape(pref_pairs, pref_slot_len + 1),
                dtype=torch.bool,
            )
            if bool((p_cm & p_rm).any().item()):
                raise ValueError("Preference chosen and rejected masks overlap")
            bad_pos = (p_ids_t == EOD_ID) | (p_ids_t == PAD_ID)
            if bool(((p_cm | p_rm) & bad_pos).any().item()):
                raise ValueError("Preference mask scored an EOD or PAD position")
            for pair_idx in range(pref_pairs):
                _verify_preference_wire_layout_t(p_ids_t[pair_idx], p_cm[pair_idx], p_rm[pair_idx], asst_hdr)
            meta_lines = [ln for ln in p_meta_bytes.decode("utf-8").splitlines() if ln.strip()]
            if len(meta_lines) != pref_pairs:
                raise ValueError("Preference meta.jsonl row count mismatch")
        elif (
            sha256_file(p_dir / "ids.bin") != pref_ids_sha
            or sha256_file(p_dir / "chosen_mask.bin") != pref_c_sha
            or sha256_file(p_dir / "rejected_mask.bin") != pref_r_sha
            or sha256_file(p_dir / "meta.jsonl") != pref_meta_sha
        ):
            raise ValueError("Corrupt preference shard digest")

    manifest = PostTrainManifest(
        build_id=str(raw["build_id"]),
        tokenizer_sha256=str(raw["tokenizer_sha256"]),
        buckets=buckets,
        domain_scored_tokens={
            str(k): int(str(v))
            for k, v in cast("dict[str, object]", raw["domain_scored_tokens"]).items()
        },
        unique_groups=int(str(raw["unique_groups"])),
        dropped_duplicates=int(str(raw["dropped_duplicates"])),
        dropped_firewall=int(str(raw["dropped_firewall"])),
        dropped_overlength=int(str(raw["dropped_overlength"])),
        pref_pairs=pref_pairs,
        pref_slot_len=pref_slot_len,
        pref_ids_sha256=pref_ids_sha,
        pref_chosen_mask_sha256=pref_c_sha,
        pref_rejected_mask_sha256=pref_r_sha,
        pref_meta_sha256=pref_meta_sha,
        is_fixture=bool(raw["is_fixture"]),
        assistant_header_ids=asst_hdr,
        seed=int(str(raw["seed"])),
        exclusion_sha256=str(raw["exclusion_sha256"]),
        exclusion_cases_per_domain=(
            None
            if raw["exclusion_cases_per_domain"] is None
            else int(str(raw["exclusion_cases_per_domain"]))
        ),
        code_lang_scored_tokens={
            str(k): int(str(v))
            for k, v in cast("dict[str, object]", raw["code_lang_scored_tokens"]).items()
        },
        tools_closed_scored_tokens=int(str(raw["tools_closed_scored_tokens"])),
        tools_total_scored_tokens=int(str(raw["tools_total_scored_tokens"])),
        pref_source_counts={
            str(k): int(str(v))
            for k, v in cast("dict[str, object]", raw["pref_source_counts"]).items()
        },
        scored_tokens_by_source={
            str(k): int(str(v))
            for k, v in cast("dict[str, object]", raw["scored_tokens_by_source"]).items()
        },
        local_records=int(str(raw["local_records"])),
        total_records=int(str(raw["total_records"])),
        think_scored_tokens=int(str(raw["think_scored_tokens"])),
        concise_python_scored_tokens=int(str(raw["concise_python_scored_tokens"])),
    )
    return manifest, raw, man_sha


def verify_build_with_sha(
    path: Path,
    *,
    require_complete: bool = True,
    verify_masks: bool = True,
) -> tuple[PostTrainManifest, str]:
    """Certify digests, publication receipt, EOD boundaries, and (when `verify_masks`) wire masks; return `(manifest, manifest_sha)`."""
    manifest, _, man_sha = _verify_build_raw(
        path, require_complete=require_complete, verify_masks=verify_masks
    )
    return manifest, man_sha


def verify_exclusion_payload(
    raw: Mapping[str, object],
    manifest: PostTrainManifest | None,
    *,
    expected_seed: int | None = None,
    min_cases_per_domain: int | None = None,
) -> frozenset[str]:
    """Verify `eval_exclusions.json` fingerprints, seed, and panel size against manifest identity and eval config."""
    fps = frozenset(str(x) for x in cast("list[object]", raw.get("fingerprints", [])))
    expected_sha = manifest.exclusion_sha256 if manifest is not None else ""
    if expected_sha:
        actual_sha = hashlib.sha256("\n".join(sorted(fps)).encode("utf-8")).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"eval_exclusions.json SHA-256 mismatch: got {actual_sha[:12]}, expected {expected_sha[:12]}"
            )
    raw_seed = raw.get("seed")
    excl_seed = None if raw_seed is None else int(str(raw_seed))
    if manifest is not None and expected_sha and excl_seed != manifest.seed:
        raise ValueError(f"eval_exclusions.json seed {excl_seed} != manifest seed {manifest.seed}")
    if expected_seed is not None and excl_seed is not None and excl_seed != expected_seed:
        raise ValueError(f"eval_exclusions.json seed {excl_seed} != requested eval seed {expected_seed}")
    raw_cases = raw.get("cases_per_domain")
    excl_cases = None if raw_cases is None else int(str(raw_cases))
    if (
        manifest is not None
        and manifest.exclusion_cases_per_domain is not None
        and excl_cases != manifest.exclusion_cases_per_domain
    ):
        raise ValueError(
            f"eval_exclusions.json cases_per_domain {excl_cases} != manifest {manifest.exclusion_cases_per_domain}"
        )
    if min_cases_per_domain is not None and excl_cases is not None and excl_cases < min_cases_per_domain:
        raise ValueError(
            f"eval_exclusions.json froze {excl_cases} cases_per_domain < requested eval cases_per_domain={min_cases_per_domain}"
        )
    return fps


def verify_build(
    path: Path,
    *,
    require_complete: bool = True,
    verify_masks: bool = True,
) -> PostTrainManifest:
    """Certify digests, publication receipt, EOD boundaries, and (when `verify_masks`) vectorized wire masks."""
    manifest, _ = verify_build_with_sha(
        path, require_complete=require_complete, verify_masks=verify_masks
    )
    return manifest


def read_batch(  # noqa: PLR0913
    build_dir: Path,
    step: int,
    rank: int,
    *,
    world_size: int = 1,
    bucket_len: int = 2048,
    local_batch: int = 1,
    allow_wrap: bool = False,
) -> SftBatch:
    """Read a deterministic rank-sharded `(local_batch, bucket_len)` SFT batch via memory-mapped range reads."""
    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} outside [0, {world_size})")
    if step < 0 or local_batch <= 0:
        raise ValueError("step must be non-negative and local_batch positive")
    b_dir = build_dir / f"sft_L{bucket_len}"
    row_len = bucket_len + 1
    ids_path = b_dir / "ids.bin"
    n_win = (ids_path.stat().st_size // 2) // row_len if ids_path.is_file() else 0
    if n_win == 0:
        raise ValueError(f"Empty SFT bucket at {b_dir}")
    ids_mm = np.memmap(ids_path, dtype="<u2", mode="r", shape=(n_win, row_len))
    global_start = step * world_size * local_batch + rank * local_batch
    if not allow_wrap and global_start + local_batch > n_win:
        raise ValueError(
            f"Undersized SFT bucket L={bucket_len}: requested rows [{global_start}, {global_start + local_batch}) "
            + f"exceed available {n_win} windows"
        )
    idxs = [(global_start + i) % n_win for i in range(local_batch)]
    rows_ids = torch.as_tensor(np.asarray(ids_mm[idxs], dtype=np.int64), dtype=torch.long)
    rows_mask = torch.as_tensor(_read_mask_rows(b_dir / "mask.bin", row_len, idxs), dtype=torch.bool)
    return SftBatch(
        x=rows_ids[:, :-1],
        y=rows_ids[:, 1:],
        mask=rows_mask[:, 1:],
    )


def _read_pref_rows_checked(
    p_dir: Path,
    row_len: int,
    n_pairs: int,
    row_idxs: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ids_mm = np.memmap(p_dir / "ids.bin", dtype="<u2", mode="r", shape=(n_pairs, row_len))
    rows_ids = torch.as_tensor(np.asarray(ids_mm[list(row_idxs)], dtype=np.int64), dtype=torch.long)
    c_mask = _read_mask_rows(p_dir / "chosen_mask.bin", row_len, row_idxs)
    r_mask = _read_mask_rows(p_dir / "rejected_mask.bin", row_len, row_idxs)
    return (
        rows_ids[:, :-1],
        rows_ids[:, 1:],
        torch.as_tensor(c_mask, dtype=torch.bool)[:, 1:],
        torch.as_tensor(r_mask, dtype=torch.bool)[:, 1:],
    )


def read_pref_rows(
    build_dir: Path,
    row_idxs: Sequence[int],
    *,
    slot_len: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read `(x, y, chosen_mask, rejected_mask)` for exact `row_idxs` via memory-mapped range reads."""
    p_dir = build_dir / f"pref_L{slot_len}"
    row_len = slot_len + 1
    ids_path = p_dir / "ids.bin"
    n_pairs = (ids_path.stat().st_size // 2) // row_len if ids_path.is_file() else 0
    if n_pairs == 0:
        raise ValueError(f"Empty preference shard at {p_dir}")
    return _read_pref_rows_checked(p_dir, row_len, n_pairs, row_idxs)


def read_pref_batch(  # noqa: PLR0913
    build_dir: Path,
    step: int,
    rank: int,
    *,
    world_size: int = 1,
    slot_len: int = 2048,
    local_pairs: int = 1,
    allow_wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Read `(x, y, chosen_mask, rejected_mask, pair_indices)` via memory-mapped range reads."""
    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} outside [0, {world_size})")
    p_dir = build_dir / f"pref_L{slot_len}"
    row_len = slot_len + 1
    ids_path = p_dir / "ids.bin"
    n_pairs = (ids_path.stat().st_size // 2) // row_len if ids_path.is_file() else 0
    if n_pairs == 0:
        raise ValueError(f"Empty preference shard at {p_dir}")
    global_start = step * world_size * local_pairs + rank * local_pairs
    if not allow_wrap and global_start + local_pairs > n_pairs:
        raise ValueError(
            f"Undersized preference shard L={slot_len}: requested pairs [{global_start}, {global_start + local_pairs}) "
            + f"exceed available {n_pairs} pairs"
        )
    idxs = [(global_start + i) % n_pairs for i in range(local_pairs)]
    x, y, cm, rm = _read_pref_rows_checked(p_dir, row_len, n_pairs, idxs)
    return x, y, cm, rm, tuple(idxs)


def _pick_group_bucket(
    group: Sequence[int],
    weights: Sequence[float],
    credits: list[float],
    used: dict[int, int],
    cap: dict[int, int] | None,
) -> int:
    for idx, w in enumerate(weights):
        credits[idx] += w
    eligible = [
        idx for idx, b in enumerate(group) if cap is None or used.get(b, 0) < cap[b]
    ]
    best = max(eligible, key=lambda idx: credits[idx])
    credits[best] -= 1.0
    b_len = group[best]
    used[b_len] = used.get(b_len, 0) + 1
    return b_len


def plan_bucket_schedule(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    manifest: PostTrainManifest,
    *,
    total_steps: int,
    batch_positions: int,
    world_size: int,
    max_seq_len: int | None = None,
    long_fraction: float | None = None,
    allow_wrap: bool | None = None,
) -> list[tuple[int, int]]:
    """Return deterministic per-step `(bucket_len, local_windows_per_step)` covering valid occupied buckets.

    When `allow_wrap` is False (default for non-fixture builds), caps every bucket to its available
    complete distributed batches and raises `ValueError` if total or long-context quotas exceed capacity.
    """
    buckets = manifest.buckets
    eff_allow_wrap = manifest.is_fixture if allow_wrap is None else allow_wrap
    occupied = sorted(buckets.keys())
    if not occupied:
        raise ValueError("PostTrainManifest contains no occupied SFT buckets")
    valid = [
        b
        for b in occupied
        if (max_seq_len is None or b <= max_seq_len) and batch_positions % (world_size * b) == 0
    ]
    if not valid:
        raise ValueError(
            f"No occupied SFT bucket in {occupied} (<= {max_seq_len}) divides "
            + f"batch_positions={batch_positions} across world_size={world_size}"
        )
    cap_steps: dict[int, int] | None = None
    if not eff_allow_wrap:
        cap_steps = {
            b: buckets[b].num_windows // (batch_positions // b) for b in valid
        }
        schedulable = [b for b in valid if cap_steps[b] > 0]
    else:
        schedulable = list(valid)

    short_b = [b for b in schedulable if b < 4096]
    long_b = [b for b in schedulable if b >= 4096]
    if long_fraction is not None and long_fraction > 0.0 and not long_b:
        raise ValueError(
            f"Requested long_fraction={long_fraction} > 0 requires occupied >=4096 SFT buckets "
            + f"with complete batches; build only has {schedulable}"
        )
    if cap_steps is not None:
        total_avail = sum(cap_steps[b] for b in schedulable)
        if not schedulable or total_avail < total_steps:
            raise ValueError(
                f"Insufficient complete SFT distributed batches across buckets {valid}: "
                + f"available={total_avail} < required total_steps={total_steps} (capacities={cap_steps})"
            )
    used: dict[int, int] = {}
    schedule: list[tuple[int, int]] = []

    def _group_weights(grp: Sequence[int]) -> list[float]:
        raw = [
            float(cap_steps[b] if cap_steps is not None else buckets[b].total_positions)
            for b in grp
        ]
        tot = sum(raw)
        return [w / tot for w in raw]

    if long_fraction is not None and long_fraction > 0.0:
        want_long = round(total_steps * long_fraction) if (short_b and long_fraction < 1.0) else total_steps
        want_short = total_steps - want_long
        if cap_steps is not None:
            avail_long = sum(cap_steps[b] for b in long_b)
            avail_short = sum(cap_steps[b] for b in short_b)
            if avail_long < want_long:
                raise ValueError(
                    f"Insufficient complete >=4096 long SFT batches: available={avail_long} < required={want_long}"
                )
            if avail_short < want_short:
                raise ValueError(
                    f"Insufficient complete <4096 short SFT batches: available={avail_short} < required={want_short}"
                )
        long_w = _group_weights(long_b)
        long_c = [0.0 for _ in long_b]
        short_w = _group_weights(short_b) if short_b else []
        short_c = [0.0 for _ in short_b]
        g_long_credit = 0.0
        g_short_credit = 0.0
        rem_long = want_long
        rem_short = want_short
        for _ in range(total_steps):
            g_long_credit += want_long / float(total_steps)
            g_short_credit += want_short / float(total_steps)
            pick_long = rem_long > 0 and (rem_short == 0 or g_long_credit >= g_short_credit)
            if pick_long:
                g_long_credit -= 1.0
                rem_long -= 1
                b_len = _pick_group_bucket(long_b, long_w, long_c, used, cap_steps)
            else:
                g_short_credit -= 1.0
                rem_short -= 1
                b_len = _pick_group_bucket(short_b, short_w, short_c, used, cap_steps)
            schedule.append((b_len, batch_positions // (world_size * b_len)))
    else:
        weights = _group_weights(schedulable)
        credits = [0.0 for _ in schedulable]
        for _ in range(total_steps):
            b_len = _pick_group_bucket(schedulable, weights, credits, used, cap_steps)
            schedule.append((b_len, batch_positions // (world_size * b_len)))
    return schedule


def _read_bucket_window_meta(build_dir: Path, bucket_len: int) -> list[dict[str, object]]:
    meta_path = build_dir / f"sft_L{bucket_len}" / "meta.jsonl"
    if not meta_path.is_file():
        raise ValueError(f"Missing meta.jsonl for SFT bucket L={bucket_len} at {meta_path}")
    return [
        cast("dict[str, object]", json.loads(line))
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_bucket_metas(
    build_dir: Path,
    buckets: Sequence[int],
) -> dict[int, list[dict[str, object]]]:
    """Read and parse `meta.jsonl` once per bucket in `buckets`."""
    return {b: _read_bucket_window_meta(build_dir, b) for b in buckets}


def _schedule_cumulative_scored(
    sched: Sequence[tuple[int, int]],
    win_scored: Mapping[int, Sequence[int]],
    world_size: int,
    *,
    allow_wrap: bool,
) -> int:
    cursors: dict[int, int] = dict.fromkeys(win_scored, 0)
    total = 0
    for b_len, local_w in sched:
        step_w = local_w * world_size
        arr = win_scored[b_len]
        n_w = len(arr)
        cur = cursors[b_len]
        if allow_wrap:
            total += sum(arr[(cur + i) % n_w] for i in range(step_w))
        else:
            total += sum(arr[cur : cur + step_w])
        cursors[b_len] = cur + step_w
    return total


def resolve_steps_for_scored_target(  # noqa: PLR0912, PLR0913, PLR0914
    manifest: PostTrainManifest,
    build_dir: Path,
    target_scored_tokens: int,
    batch_positions: int,
    world_size: int,
    max_seq_len: int | None = None,
    *,
    long_fraction: float | None = None,
    allow_wrap: bool | None = None,
    meta_by_bucket: Mapping[int, Sequence[dict[str, object]]] | None = None,
) -> int:
    """Resolve exact optimizer steps needed to reach `target_scored_tokens` over complete scheduled batches."""
    if target_scored_tokens <= 0 or batch_positions <= 0 or world_size <= 0:
        raise ValueError("target_scored_tokens, batch_positions, and world_size must be positive")
    occupied = sorted(manifest.buckets.keys())
    valid = [
        b
        for b in occupied
        if (max_seq_len is None or b <= max_seq_len) and batch_positions % (world_size * b) == 0
    ]
    if not valid:
        raise ValueError(
            f"No occupied SFT bucket in {occupied} (<= {max_seq_len}) divides "
            + f"batch_positions={batch_positions} across world_size={world_size}"
        )
    eff_allow_wrap = manifest.is_fixture if allow_wrap is None else allow_wrap
    metas = load_bucket_metas(build_dir, valid) if meta_by_bucket is None else meta_by_bucket
    win_scored: dict[int, list[int]] = {
        b: [int(str(m["scored_tokens"])) for m in metas[b]] for b in valid
    }

    def _scored_at(n_steps: int) -> int:
        sched = plan_bucket_schedule(
            manifest,
            total_steps=n_steps,
            batch_positions=batch_positions,
            world_size=world_size,
            max_seq_len=max_seq_len,
            long_fraction=long_fraction,
            allow_wrap=eff_allow_wrap,
        )
        return _schedule_cumulative_scored(sched, win_scored, world_size, allow_wrap=eff_allow_wrap)

    if not eff_allow_wrap:
        cap = {b: len(win_scored[b]) // (batch_positions // b) for b in valid}
        if long_fraction is not None and long_fraction > 0.0:
            avail_long = sum(cap[b] for b in valid if b >= 4096)
            avail_short = sum(cap[b] for b in valid if b < 4096)
            if avail_long <= 0:
                raise ValueError(
                    f"Requested long_fraction={long_fraction} > 0 requires occupied >=4096 SFT buckets"
                )
            hi = avail_long + avail_short
            while hi > 0:
                want_l = round(hi * long_fraction) if (avail_short > 0 and long_fraction < 1.0) else hi
                if want_l <= avail_long and (hi - want_l) <= avail_short:
                    break
                hi -= 1
        else:
            hi = sum(cap.values())
        if hi <= 0:
            raise ValueError(f"Insufficient complete SFT distributed batches across buckets {valid}")
        max_scored = _scored_at(hi)
        if max_scored < target_scored_tokens:
            raise ValueError(
                f"Insufficient SFT scored tokens in complete batches: available={max_scored} < target={target_scored_tokens}"
            )
    else:
        mean_per_step = max(
            1.0,
            sum(manifest.buckets[b].scored_tokens for b in valid)
            / max(1.0, sum(manifest.buckets[b].total_positions for b in valid) / float(batch_positions)),
        )
        hi = max(1, int(target_scored_tokens / mean_per_step) + 1)
        while _scored_at(hi) < target_scored_tokens:
            hi *= 2

    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _scored_at(mid) >= target_scored_tokens:
            hi = mid
        else:
            lo = mid + 1
    return lo


def scheduled_prefix_stats(  # noqa: PLR0913, PLR0914
    manifest: PostTrainManifest,
    build_dir: Path,
    *,
    total_steps: int,
    batch_positions: int,
    world_size: int,
    max_seq_len: int | None = None,
    long_fraction: float | None = None,
    allow_wrap: bool | None = None,
    meta_by_bucket: Mapping[int, Sequence[dict[str, object]]] | None = None,
    schedule: Sequence[tuple[int, int]] | None = None,
) -> dict[str, object]:
    """Compute exact realized scored tokens, domain/source shares, and per-update counts for a scheduled prefix."""
    eff_allow_wrap = manifest.is_fixture if allow_wrap is None else allow_wrap
    sched = (
        plan_bucket_schedule(
            manifest,
            total_steps=total_steps,
            batch_positions=batch_positions,
            world_size=world_size,
            max_seq_len=max_seq_len,
            long_fraction=long_fraction,
            allow_wrap=eff_allow_wrap,
        )
        if schedule is None
        else schedule
    )
    needed_buckets = sorted({b_len for b_len, _ in sched})
    metas_by_b = (
        load_bucket_metas(build_dir, needed_buckets) if meta_by_bucket is None else meta_by_bucket
    )
    cursors = dict.fromkeys(needed_buckets, 0)
    domain_scored: dict[str, int] = {}
    source_scored: dict[str, int] = {}
    update_scored: list[int] = []
    total_scored = 0

    for b_len, local_w in sched:
        step_w = local_w * world_size
        metas = metas_by_b[b_len]
        n_w = len(metas)
        cur = cursors[b_len]
        upd_sc = 0
        for i in range(step_w):
            m = metas[(cur + i) % n_w] if eff_allow_wrap else metas[cur + i]
            w_sc = int(str(m["scored_tokens"]))
            upd_sc += w_sc
            doms = [str(d) for d in cast("list[object]", m["domains"])]
            srcs = [str(s) for s in cast("list[object]", m["sources"])]
            rec_scs = [int(str(x)) for x in cast("list[object]", m["record_scored_tokens"])]
            for dom, src, r_sc in zip(doms, srcs, rec_scs, strict=True):
                domain_scored[dom] = domain_scored.get(dom, 0) + r_sc
                if src:
                    source_scored[src] = source_scored.get(src, 0) + r_sc
        cursors[b_len] = cur + step_w
        update_scored.append(upd_sc)
        total_scored += upd_sc

    total_pos = total_steps * batch_positions
    domain_shares = {
        d: (v / float(total_scored) if total_scored > 0 else 0.0) for d, v in sorted(domain_scored.items())
    }
    return {
        "total_steps": total_steps,
        "total_packed_positions": total_pos,
        "total_scored_tokens": total_scored,
        "scored_density": total_scored / float(total_pos) if total_pos > 0 else 0.0,
        "domain_scored_tokens": domain_scored,
        "domain_shares": domain_shares,
        "source_scored_tokens": source_scored,
        "update_scored_tokens": update_scored,
    }
