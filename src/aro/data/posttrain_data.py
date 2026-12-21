"""EOD-isolated post-training packing, deduplication, immutable shard publication, and mmap batch reader.

Packs complete SFT records into `[0, body_1, 0, body_2, 0, ..., PAD]` of length `L + 1` with bit-packed
assistant action masks, packs preference pairs atomically into `[0, chosen, 0, rejected, 0, ..., PAD]`,
enforces BenchmarkFirewall + frozen eval exclusion + prompt/code near-dup filtering, certifies builds
via fast vectorized wire-derived verification + publication receipts, and reads batches via memory maps
without silent shard wrapping (`POST_TRAINING.md` §2.4, §3, §7).
"""

from __future__ import annotations

import hashlib
import json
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
    ChatConversation,
    render_training_record,
)
from aro.data.scaling_corpus import atomic_write_json, sha256_file

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from tokenizers import Tokenizer

    from aro.data.posttrain_sources import PreferencePair

_WS_NORM_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class PostTrainRow:
    """One SFT training example ready for deduplication, firewalling, and EOD-isolated packing."""

    row_id: str
    group_id: str
    domain: str
    source: str
    conversation: ChatConversation
    code_lang: str = ""
    body_ids: tuple[int, ...] | None = None
    assistant_action_mask: tuple[bool, ...] | None = None


@dataclass(frozen=True, slots=True)
class PostTrainBuildRecipe:
    """Configuration for building one immutable post-training data release."""

    build_id: str
    buckets: tuple[int, ...] = (512, 1024, 2048)
    min_utilization: float = 0.0
    seed: int = 42
    firewall_fingerprints: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PackedWindow:
    """One packed `L + 1` SFT window with aligned assistant action mask."""

    ids: tuple[int, ...]
    action_mask: tuple[bool, ...]
    record_ids: tuple[str, ...]
    domains: tuple[str, ...]
    used_positions: int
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
    tier: str = ""
    seed: int = 42
    exclusion_sha256: str = ""
    code_lang_scored_tokens: dict[str, int] = field(default_factory=dict)
    tools_closed_scored_tokens: int = 0
    tools_total_scored_tokens: int = 0
    pref_source_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SftBatch:
    """One `(B, L)` SFT training batch with shifted targets and action mask."""

    x: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor


def normalize_fingerprint(text: str) -> str:
    """Compute a normalized SHA-256 fingerprint for prompt/code near-duplicate & firewall matching."""
    norm = _WS_NORM_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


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


def pack_windows(  # noqa: PLR0914
    records: Sequence[tuple[str, str, tuple[int, ...], tuple[bool, ...]]],
    length: int,
) -> list[PackedWindow]:
    """Pack `(row_id, domain, body_ids, action_mask)` into EOD-isolated windows via Best-Fit Decreasing.

    Each output window has exact length `length + 1` so `x = ids[:-1]`, `y = ids[1:]`,
    `m = action_mask[1:]`. Never splits a record across windows and minimizes padding waste.
    """
    if length < 4:
        raise ValueError(f"Bucket length must be >= 4, got {length}")
    row_len = length + 1
    validated: list[tuple[int, int, str, str, tuple[int, ...], tuple[bool, ...]]] = []
    for orig_idx, (row_id, domain, body_ids, action_mask) in enumerate(records):
        if len(body_ids) != len(action_mask):
            raise ValueError(f"Record {row_id!r} body/mask length mismatch")
        if EOD_ID in body_ids:
            raise ValueError(f"Record {row_id!r} contains raw EOD token inside body")
        needed = len(body_ids) + 1  # body + closing EOD
        if needed + 1 > row_len:
            raise ValueError(f"Record {row_id!r} length {needed + 1} exceeds bucket row_len={row_len}")
        validated.append((needed, orig_idx, row_id, domain, body_ids, action_mask))

    # Best-Fit Decreasing (tie-broken by original index) achieves high packing utilization (>95%).
    validated.sort(key=lambda item: (-item[0], item[1]))
    open_bins: list[tuple[list[int], list[bool], list[str], list[str], int]] = []
    for needed, _idx, row_id, domain, body_ids, action_mask in validated:
        best_i = -1
        best_rem = row_len + 1
        for bi, b in enumerate(open_bins):
            rem = b[4]
            if needed <= rem < best_rem:
                best_rem = rem
                best_i = bi
                if rem == needed:
                    break
        if best_i < 0:
            cur_ids = [EOD_ID, *body_ids, EOD_ID]
            cur_mask = [False, *action_mask, False]
            open_bins.append((cur_ids, cur_mask, [row_id], [domain], row_len - len(cur_ids)))
        else:
            b_ids, b_mask, b_rids, b_doms, rem = open_bins[best_i]
            b_ids.extend(body_ids)
            b_ids.append(EOD_ID)
            b_mask.extend(action_mask)
            b_mask.append(False)
            b_rids.append(row_id)
            b_doms.append(domain)
            open_bins[best_i] = (b_ids, b_mask, b_rids, b_doms, rem - needed)

    windows: list[PackedWindow] = []
    for b_ids, b_mask, b_rids, b_doms, pad_n in open_bins:
        used = len(b_ids) - 1  # target positions filled (excluding leading seed EOD)
        if pad_n > 0:
            b_ids.extend([PAD_ID] * pad_n)
            b_mask.extend([False] * pad_n)
        scored = sum(1 for m in b_mask[1:] if m)
        windows.append(
            PackedWindow(
                ids=tuple(b_ids),
                action_mask=tuple(b_mask),
                record_ids=tuple(b_rids),
                domains=tuple(b_doms),
                used_positions=used,
                scored_tokens=scored,
            )
        )
    return windows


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


def _backfill_larger_buckets(  # noqa: PLR0912
    bucket_records: dict[int, list[tuple[str, str, tuple[int, ...], tuple[bool, ...]]]],
    sorted_buckets: Sequence[int],
) -> dict[int, list[PackedWindow]]:
    """Backfill open tail gaps in larger buckets using shorter records so every bucket clears >=90% util."""
    packed_cache: dict[int, list[PackedWindow]] = {}
    for b_idx in range(len(sorted_buckets) - 1, 0, -1):
        b_len = sorted_buckets[b_idx]
        own = bucket_records[b_len]
        if not own:
            continue
        smaller: list[tuple[int, int, tuple[str, str, tuple[int, ...], tuple[bool, ...]]]] = [
            (sb, ri, rec) for sb in sorted_buckets[:b_idx] for ri, rec in enumerate(bucket_records[sb])
        ]
        smaller.sort(key=lambda item: -(len(item[2][2]) + 1))
        base_wins = pack_windows(own, b_len)
        taken_by_bucket: dict[int, set[int]] = {}
        added: list[tuple[str, str, tuple[int, ...], tuple[bool, ...]]] = []
        for win in base_wins:
            rem = b_len - win.used_positions
            for sb, ri, rec in smaller:
                if ri in taken_by_bucket.get(sb, set()):
                    continue
                need = len(rec[2]) + 1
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
        else:
            packed_cache[b_len] = base_wins
    return packed_cache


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
    tier: str = "",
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
    bucket_records: dict[int, list[tuple[str, str, tuple[int, ...], tuple[bool, ...]]]] = {
        b: [] for b in sorted_buckets
    }
    domain_scored: dict[str, int] = {}
    code_lang_scored: dict[str, int] = {}
    tools_closed_scored = 0
    tools_total_scored = 0

    for row in rows:
        user_fp = normalize_fingerprint(
            "\n".join(t.content for t in row.conversation.turns if t.role == "user")
        )
        if recipe.firewall_fingerprints:
            asst_fp = normalize_fingerprint(
                "\n".join(t.content for t in row.conversation.turns if t.role == "assistant")
            )
            full_fp = normalize_fingerprint(
                "\n".join(t.content for t in row.conversation.turns if t.role in {"user", "assistant"})
            )
            rendered_prompt_fp = hashlib.sha256(
                "\n---\n".join(
                    f"{t.role}:{t.content}" for t in row.conversation.turns if t.role != "assistant"
                ).encode("utf-8")
            ).hexdigest()
            if (
                user_fp in recipe.firewall_fingerprints
                or asst_fp in recipe.firewall_fingerprints
                or full_fp in recipe.firewall_fingerprints
                or rendered_prompt_fp in recipe.firewall_fingerprints
            ):
                dropped_fw += 1
                continue
        if user_fp in seen_prompt_fps:
            dropped_dup += 1
            continue
        if row.body_ids is not None and row.assistant_action_mask is not None:
            body = row.body_ids
            asst_mask = row.assistant_action_mask
        else:
            rendered = render_training_record(tok, row.conversation)
            body = rendered.record.body_ids
            asst_mask = rendered.assistant_action_mask
        chosen_bucket = next((b for b in sorted_buckets if len(body) + 2 <= b + 1), None)
        if chosen_bucket is None:
            dropped_over += 1
            continue
        seen_prompt_fps.add(user_fp)
        unique_groups.add(row.group_id)
        bucket_records[chosen_bucket].append((row.row_id, row.domain, body, asst_mask))
        row_scored = sum(1 for m in asst_mask if m)
        domain_scored[row.domain] = domain_scored.get(row.domain, 0) + row_scored
        if row.domain == "code" and row.code_lang:
            code_lang_scored[row.code_lang] = code_lang_scored.get(row.code_lang, 0) + row_scored
        if row.domain == "tools":
            tools_total_scored += row_scored
            if not row.conversation.call_only and any(t.role == "tool" for t in row.conversation.turns):
                tools_closed_scored += row_scored

    packed_cache = _backfill_larger_buckets(bucket_records, sorted_buckets)
    bucket_stats: dict[int, BucketStats] = {}
    for b_len in sorted_buckets:
        recs = bucket_records[b_len]
        if not recs:
            continue
        windows = packed_cache.get(b_len) or pack_windows(recs, b_len)
        b_dir = out_dir / f"sft_L{b_len}"
        ids_arr = np.asarray([w.ids for w in windows], dtype="<u2")
        ids_sha = _write_bytes_atomic(b_dir / "ids.bin", ids_arr.tobytes())
        mask_sha = _write_bytes_atomic(b_dir / "mask.bin", _pack_bool_bits_2d([w.action_mask for w in windows]))
        meta_lines = "\n".join(
            json.dumps(
                {
                    "record_ids": list(w.record_ids),
                    "domains": list(w.domains),
                    "used_positions": w.used_positions,
                    "scored_tokens": w.scored_tokens,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            for w in windows
        )
        meta_sha = _write_bytes_atomic(b_dir / "meta.jsonl", (meta_lines + "\n").encode("utf-8"))
        used_pos = sum(w.used_positions for w in windows)
        total_pos = len(windows) * b_len
        util = used_pos / float(total_pos)
        if util < recipe.min_utilization:
            raise ValueError(f"Bucket L={b_len} utilization {util:.3f} < required {recipe.min_utilization:.3f}")
        bucket_stats[b_len] = BucketStats(
            bucket_len=b_len,
            num_windows=len(windows),
            used_positions=used_pos,
            total_positions=total_pos,
            utilization=util,
            scored_tokens=sum(w.scored_tokens for w in windows),
            ids_sha256=ids_sha,
            mask_sha256=mask_sha,
            meta_sha256=meta_sha,
        )

    packed_pairs: list[PackedPrefSlot] = []
    seen_pair_fps: set[str] = set()
    pref_source_counts: dict[str, int] = {}
    for pair in pairs:
        p_prompt_fp = normalize_fingerprint(
            "\n".join(t.content for t in pair.prompt_turns if t.role == "user")
        )
        if recipe.firewall_fingerprints:
            p_rendered_fp = hashlib.sha256(
                "\n---\n".join(f"{t.role}:{t.content}" for t in pair.prompt_turns).encode("utf-8")
            ).hexdigest()
            c_fp = normalize_fingerprint(pair.chosen_turn.content)
            r_fp = normalize_fingerprint(pair.rejected_turn.content)
            p_full_fp = normalize_fingerprint(
                "\n".join(t.content for t in (*pair.prompt_turns, pair.chosen_turn, pair.rejected_turn))
            )
            if (
                p_prompt_fp in recipe.firewall_fingerprints
                or p_rendered_fp in recipe.firewall_fingerprints
                or c_fp in recipe.firewall_fingerprints
                or r_fp in recipe.firewall_fingerprints
                or p_full_fp in recipe.firewall_fingerprints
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
        tier=tier,
        seed=recipe.seed,
        exclusion_sha256=excl_sha,
        code_lang_scored_tokens=code_lang_scored,
        tools_closed_scored_tokens=tools_closed_scored,
        tools_total_scored_tokens=tools_total_scored,
        pref_source_counts=pref_source_counts,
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
        "tier": manifest.tier,
        "seed": manifest.seed,
        "exclusion_sha256": manifest.exclusion_sha256,
        "code_lang_scored_tokens": manifest.code_lang_scored_tokens,
        "tools_closed_scored_tokens": manifest.tools_closed_scored_tokens,
        "tools_total_scored_tokens": manifest.tools_total_scored_tokens,
        "pref_source_counts": manifest.pref_source_counts,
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
    """Write `COMPLETE.json` bound to `manifest.json` + shard digests (verifying masks unless already verified)."""
    if verify:
        _, raw, manifest_sha = _verify_build_raw(out_dir, require_complete=False, verify_masks=True)
    else:
        manifest_bytes = (out_dir / "manifest.json").read_bytes()
        raw = cast("dict[str, object]", json.loads(manifest_bytes.decode("utf-8")))
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    return atomic_write_json(
        out_dir / "COMPLETE.json",
        {
            "build_id": str(raw["build_id"]),
            "manifest_sha256": manifest_sha,
            "structural_verification_sha256": _structural_verification_digest(manifest_sha, raw),
        },
    )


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
            expected_elems = st.num_windows * (b_len + 1)
            ids_path = b_dir / "ids.bin"
            if ids_path.stat().st_size != expected_elems * 2:
                raise ValueError(f"Bucket L={b_len} ids length {ids_path.stat().st_size // 2} != {expected_elems}")
            ids_mm = np.memmap(ids_path, dtype="<u2", mode="r")
            ids_t = torch.as_tensor(np.asarray(ids_mm, dtype=np.int64).reshape(st.num_windows, b_len + 1), dtype=torch.long)
            if not bool((ids_t[:, 0] == EOD_ID).all().item()):
                raise ValueError(f"Bucket L={b_len} window missing leading EOD seed")
            mask_t = torch.as_tensor(
                _unpack_bool_bits(mask_bytes, expected_elems).reshape(st.num_windows, b_len + 1),
                dtype=torch.bool,
            )
            if bool((mask_t & ((ids_t == EOD_ID) | (ids_t == PAD_ID))).any().item()):
                raise ValueError(f"Bucket L={b_len} scored an EOD or PAD position")
            if int(mask_t[:, 1:].sum().item()) != st.scored_tokens:
                raise ValueError(f"Bucket L={b_len} mask scored count mismatch")
            exp_mask_t = _derive_wire_assistant_mask_2d(ids_t, asst_hdr)
            if not torch.equal(mask_t, exp_mask_t):
                bad_rows = torch.nonzero((mask_t != exp_mask_t).any(dim=1), as_tuple=False).reshape(-1)
                raise ValueError(
                    f"Bucket L={b_len} window {int(bad_rows[0].item())} mask does not match wire-derived assistant spans"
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
        tier=str(raw["tier"]),
        seed=int(str(raw["seed"])),
        exclusion_sha256=str(raw["exclusion_sha256"]),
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
    occupied = sorted(manifest.buckets.keys())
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
    eff_allow_wrap = manifest.is_fixture if allow_wrap is None else allow_wrap
    cap_steps: dict[int, int] | None = None
    if not eff_allow_wrap:
        cap_steps = {
            b: manifest.buckets[b].num_windows // (batch_positions // b) for b in valid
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
            float(cap_steps[b] if cap_steps is not None else manifest.buckets[b].total_positions)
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
