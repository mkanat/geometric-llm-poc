"""Pure-CPU v5 corpus ingestion, canonical clustering, and non-destructive inventory helpers.

Factored out of `tools/modal_build_corpus.py` so every critical ingestion, schema adaptation,
deduplication, filler-reservation, and stage-receipt invariant is directly unit-testable on CPU
without importing Modal.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from aro.data.chat_format import ChatConversation, canonical_json
from aro.data.scaling_corpus import atomic_write_json
from aro.data.sota_corpus import ExactDocDeduplicator, canonicalize_url
from aro.data.v5_packer import LengthIndexedFillerPool, PackableRecord

if TYPE_CHECKING:
    from pathlib import Path

SPLIT_TO_U8: dict[str, int] = {"train": 0, "dev": 1, "final": 2, "long": 3}
U8_TO_SPLIT: tuple[str, ...] = ("train", "dev", "final", "long")
KIND_TO_U8: dict[str, int] = {
    "raw": 0,
    "chat": 1,
    "reasoning": 2,
    "tool_loop": 3,
    "tool_call_only": 4,
    "fim_psm": 5,
}
U8_TO_KIND: tuple[Literal["raw", "chat", "reasoning", "tool_loop", "tool_call_only", "fim_psm"], ...] = (
    "raw",
    "chat",
    "reasoning",
    "tool_loop",
    "tool_call_only",
    "fim_psm",
)


def extract_fineweb_row(row: Mapping[str, object]) -> tuple[str, str | None] | None:
    """Extract `(text, nested_url)` from a `HuggingFaceTB/smollm-corpus` FineWeb Parquet row.

    The pinned FineWeb-Edu-Dedup schema has top-level columns `("text", "id", "metadata")`
    where the URL lives at `metadata["url"]`, NOT a top-level `"url"` column.
    """
    text_obj = row.get("text")
    if not isinstance(text_obj, str) or not text_obj:
        return None
    meta = row.get("metadata")
    url: str | None = None
    if isinstance(meta, Mapping):
        u_obj = cast("Mapping[str, object]", meta).get("url")
        if isinstance(u_obj, str) and u_obj.strip():
            url = u_obj.strip()
    elif meta is not None:
        raise TypeError(f"Expected FineWeb metadata mapping or None, got {type(meta).__name__}")
    return text_obj, url


def conv_firewall_text(conv: ChatConversation) -> str:
    """Render all literal text, tool declaration schemas, calls, and responses for firewalling."""
    parts: list[str] = []
    for t in conv.turns:
        if t.content:
            parts.append(t.content)
        if t.think:
            parts.append(t.think)
        for decl in t.tools:
            parts.append(canonical_json(decl.to_wire_dict()))
        for call in t.tool_calls:
            parts.append(canonical_json(call.to_wire_dict()))
        for resp in t.tool_responses:
            parts.append(canonical_json(resp.to_wire_dict()))
    return "\n".join(parts)


def canonical_raw_cluster_key(
    text: str,
    *,
    url: str | None = None,
    repo_name: str | None = None,
    is_code: bool = False,
) -> tuple[bytes, bytes]:
    """Return `(content_digest, cluster_group_key)` identically across Stage 2, 3, and 4.

    - Code with `repo_name`: `cluster_group_key = blake2b("repo:<lower>")` so all files from a
      repository stay in the same split.
    - Non-code with canonical URL: `cluster_group_key = blake2b("url:<canonical>")` so multiple
      crawls of the same URL stay in the same split and deduplicate globally across workers.
    - Otherwise: `cluster_group_key = content_digest`.
    """
    content_digest = ExactDocDeduplicator.content_digest(text, preserve_code_format=is_code)
    if is_code and repo_name and repo_name.strip():
        g_key = hashlib.blake2b(
            f"repo:{repo_name.strip().lower()}".encode(), digest_size=16
        ).digest()
        return content_digest, g_key
    if not is_code and url:
        canon = canonicalize_url(url)
        if canon:
            g_key = hashlib.blake2b(f"url:{canon}".encode(), digest_size=16).digest()
            return content_digest, g_key
    return content_digest, content_digest


def canonical_cap_cluster_key(
    *,
    source: str,
    raw_identity_text: str,
    template_family: str | None = None,
) -> tuple[bytes, bytes]:
    """Return `(content_digest, cluster_group_key)` for a capability example before adaptation.

    For `local_loops`, `template_family` drives `cluster_group_key` so examples sharing the same
    underlying task family never split across train and eval. For Magpie/SmolTalk2, pass the FULL
    raw conversation text BEFORE deciding full vs first-exchange so Stage 2 and Stage 3 agree 100%.
    """
    content_digest = ExactDocDeduplicator.content_digest(raw_identity_text, preserve_code_format=False)
    if template_family:
        g_key = hashlib.blake2b(
            f"{source}:family:{template_family}".encode(), digest_size=16
        ).digest()
        return content_digest, g_key
    return content_digest, content_digest


@dataclass(frozen=True, slots=True)
class StagedCandidate:
    """One side-effect-free staged record candidate with its content and cluster digests."""

    record: PackableRecord
    content_digest: bytes
    group_digest: bytes


def iter_staged_candidates(  # noqa: PLR0912, PLR0913, PLR0914
    stage_dirs: Sequence[Path],
    source_name: str,
    *,
    blocked_content: set[bytes],
    blocked_groups: set[bytes] | None = None,
    blocked_rendered: set[bytes] | None = None,
    want_split: str | None = None,
    min_label_len: int = 2,
    max_label_len: int | None = None,
    want_kind: str | None = None,
    atomic: bool = False,
    start_shard: int = 0,
    start_doc: int = 0,
    cursor_out: list[int] | None = None,
) -> Iterator[StagedCandidate]:
    """Enumerate staged records strictly side-effect-free (never mutates `blocked_*`).

    Closes each memory-mapped shard explicitly in a `finally:` block so no open mmap handles
    survive across Modal volume commits/reloads.
    """
    for s_idx in range(start_shard, len(stage_dirs)):
        sdir = stage_dirs[s_idx]
        len_file = sdir / "lengths.u32"
        if not len_file.is_file() or len_file.stat().st_size == 0:
            continue
        lengths_arr = np.fromfile(len_file, dtype="<u4")
        doc_start = start_doc if s_idx == start_shard else 0
        if doc_start >= len(lengths_arr):
            continue
        lengths = cast("list[int]", lengths_arr.tolist())
        digests = (sdir / "digests.bin").read_bytes()
        group_file = sdir / "group_digests.bin"
        groups = group_file.read_bytes() if group_file.is_file() else digests
        rend_file = sdir / "rendered_digests.bin"
        rendered = rend_file.read_bytes() if (blocked_rendered is not None and rend_file.is_file()) else None
        splits = (sdir / "splits.u8").read_bytes()
        kinds = (sdir / "kinds.u8").read_bytes()
        tokens_mm = np.memmap(sdir / "tokens.u16", dtype="<u2", mode="r")
        try:
            off = int(np.sum(lengths_arr[:doc_start], dtype=np.int64)) if doc_start > 0 else 0
            for idx in range(doc_start, len(lengths)):
                doc_len = lengths[idx]
                end = off + doc_len
                d_digest = digests[idx * 16 : (idx + 1) * 16]
                g_digest = groups[idx * 16 : (idx + 1) * 16]
                r_digest = rendered[idx * 16 : (idx + 1) * 16] if rendered is not None else None
                sp_str = U8_TO_SPLIT[splits[idx]]
                k_str = U8_TO_KIND[kinds[idx]]
                lbl_len = doc_len + 1
                off = end
                if cursor_out is not None:
                    cursor_out[0] = s_idx
                    cursor_out[1] = idx + 1
                if want_split is not None and sp_str != want_split:
                    continue
                if want_kind is not None and k_str != want_kind:
                    continue
                if lbl_len < min_label_len:
                    continue
                if max_label_len is not None and lbl_len > max_label_len:
                    continue
                if d_digest in blocked_content:
                    continue
                if blocked_groups is not None and g_digest in blocked_groups:
                    continue
                if blocked_rendered and r_digest is not None and r_digest in blocked_rendered:
                    continue
                yield StagedCandidate(
                    record=PackableRecord(
                        source=source_name,
                        parent_id=d_digest.hex(),
                        body_ids=np.array(tokens_mm[end - doc_len : end], dtype="<u2", copy=True),
                        atomic=atomic,
                        kind=k_str,
                    ),
                    content_digest=d_digest,
                    group_digest=g_digest,
                )
        finally:
            close_mm = getattr(getattr(tokens_mm, "_mmap", None), "close", None)
            if callable(close_mm):
                _ = close_mm()
    if cursor_out is not None:
        cursor_out[0] = len(stage_dirs)
        cursor_out[1] = 0


def collect_held_out_digests(stage_dirs: Sequence[Path]) -> tuple[set[bytes], set[bytes]]:
    """Collect ALL non-train (`dev`, `final`, `long`) content & group digests including overflow files."""
    held_content: set[bytes] = set()
    held_groups: set[bytes] = set()
    for sdir in stage_dirs:
        len_file = sdir / "lengths.u32"
        if len_file.is_file() and len_file.stat().st_size > 0:
            digests = (sdir / "digests.bin").read_bytes()
            group_file = sdir / "group_digests.bin"
            groups = group_file.read_bytes() if group_file.is_file() else digests
            splits = (sdir / "splits.u8").read_bytes()
            for idx, sp_code in enumerate(splits):
                if U8_TO_SPLIT[sp_code] != "train":
                    held_content.add(digests[idx * 16 : (idx + 1) * 16])
                    held_groups.add(groups[idx * 16 : (idx + 1) * 16])
        # Also include excess held-out records that were skipped after meeting eval quotas (`P0-G`).
        ov_c = sdir / "overflow_held_content.bin"
        if ov_c.is_file() and ov_c.stat().st_size > 0:
            raw_c = ov_c.read_bytes()
            for off in range(0, len(raw_c), 16):
                held_content.add(raw_c[off : off + 16])
        ov_g = sdir / "overflow_held_groups.bin"
        if ov_g.is_file() and ov_g.stat().st_size > 0:
            raw_g = ov_g.read_bytes()
            for off in range(0, len(raw_g), 16):
                held_groups.add(raw_g[off : off + 16])
    return held_content, held_groups


def load_digest_set(path: Path) -> set[bytes]:
    """Load a packed 16-byte BLAKE2b digest file into a `set[bytes]`."""
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    raw = path.read_bytes()
    if len(raw) % 16 != 0:
        raise ValueError(f"Corrupt 16-byte digest file {path}: size={len(raw)}")
    return {raw[off : off + 16] for off in range(0, len(raw), 16)}


def write_digest_set(path: Path, digests: Iterable[bytes]) -> str:
    """Atomically write sorted unique 16-byte digests to `path` and return its SHA-256."""
    unique = sorted(set(digests))
    for d in unique:
        if len(d) != 16:
            raise ValueError(f"Expected 16-byte digest, got {len(d)} bytes")
    blob = b"".join(unique)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    _ = tmp.write_bytes(blob)
    _ = tmp.replace(path)
    return hashlib.sha256(blob).hexdigest()


def rendered_conv_digest(conv: ChatConversation) -> bytes:
    """Return a canonical 16-byte BLAKE2b digest of a rendered conversation's exact turns."""
    return ExactDocDeduplicator.content_digest(conv_firewall_text(conv), preserve_code_format=False)


def rendered_token_ids_digest(body_ids: Sequence[int]) -> bytes:
    """Return a canonical 16-byte BLAKE2b digest of a derived token sequence (FIM or clipped raw) (`P0-4`)."""
    arr = np.asarray(body_ids, dtype="<u2")
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def collect_held_out_rendered_digests(stage_dirs: Sequence[Path]) -> set[bytes]:
    """Collect ALL non-train (`dev`, `final`, `long`) rendered payload digests including overflow files."""
    held_rendered: set[bytes] = set()
    for sdir in stage_dirs:
        rend_f = sdir / "rendered_digests.bin"
        if rend_f.is_file() and rend_f.stat().st_size > 0:
            raw_r = rend_f.read_bytes()
            splits = (sdir / "splits.u8").read_bytes()
            for idx, sp_code in enumerate(splits):
                if U8_TO_SPLIT[sp_code] != "train":
                    held_rendered.add(raw_r[idx * 16 : (idx + 1) * 16])
        ov_r = sdir / "overflow_held_rendered.bin"
        if ov_r.is_file() and ov_r.stat().st_size > 0:
            raw_ov = ov_r.read_bytes()
            for off in range(0, len(raw_ov), 16):
                held_rendered.add(raw_ov[off : off + 16])
    return held_rendered


def release_unused_filler(
    pool: LengthIndexedFillerPool,
    blocked_content: set[bytes],
    *,
    blocked_groups: set[bytes] | None = None,
    group_by_parent_id: Mapping[str, bytes] | None = None,
) -> int:
    """Drain unused filler records from `pool` and unblock their content & group digests."""
    unused = pool.drain_unused()
    for rec in unused:
        if len(rec.parent_id) == 32:
            blocked_content.discard(bytes.fromhex(rec.parent_id))
        if blocked_groups is not None and group_by_parent_id is not None:
            g_b = group_by_parent_id.get(rec.parent_id)
            if g_b is not None:
                blocked_groups.discard(g_b)
    return len(unused)


def build_non_destructive_filler_pool(  # noqa: PLR0912, PLR0913, PLR0914
    stage_dirs_by_source: Mapping[str, Sequence[Path]],
    *,
    blocked_content: set[bytes],
    blocked_groups: set[bytes],
    blocked_rendered: set[bytes] | None = None,
    min_label_len: int = 65,
    max_label_len: int = 512,
    per_len_cap: int = 200,
    max_docs_per_source: int = 500_000,
    max_labels_by_source: Mapping[str, int] | None = None,
    dedup_group_sources: Collection[str] | None = None,
    group_by_parent_id_out: dict[str, bytes] | None = None,
) -> tuple[LengthIndexedFillerPool, dict[str, int]]:
    """Reserve real raw filler docs WITHOUT consuming skipped/over-cap records.

    Respects optional per-source `max_labels_by_source` surplus caps (`P0-1`) and applies
    matching URL-group blocking for `dedup_group_sources` (`P0-3`). Commits digests ONLY when
    a record is actually retained in the returned `LengthIndexedFillerPool`.
    """
    dedup_set: frozenset[str] = (
        frozenset(dedup_group_sources) if dedup_group_sources is not None else frozenset()
    )
    counts: dict[int, int] = {}
    retained: list[PackableRecord] = []
    reserved_by_source: dict[str, int] = dict.fromkeys(stage_dirs_by_source, 0)
    target_distinct = max_label_len - min_label_len + 1

    for raw_src, sdirs in stage_dirs_by_source.items():
        src_cap = (
            None
            if max_labels_by_source is None
            else max(0, int(max_labels_by_source.get(raw_src, 0)))
        )
        if src_cap is not None and src_cap == 0:
            continue
        use_grp_dedup = raw_src in dedup_set
        scanned = 0
        for cand in iter_staged_candidates(
            sdirs,
            raw_src,
            blocked_content=blocked_content,
            blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered,
            want_split="train",
            want_kind="raw",
            min_label_len=min_label_len,
            max_label_len=max_label_len,
            atomic=False,
        ):
            scanned += 1
            k = cand.record.label_len
            if src_cap is not None and reserved_by_source[raw_src] + k > src_cap:
                if scanned >= max_docs_per_source:
                    break
                continue
            if counts.get(k, 0) < per_len_cap:
                # Commit ONLY when actually kept!
                blocked_content.add(cand.content_digest)
                if use_grp_dedup and cand.group_digest != cand.content_digest:
                    blocked_groups.add(cand.group_digest)
                    if group_by_parent_id_out is not None:
                        group_by_parent_id_out[cand.record.parent_id] = cand.group_digest
                retained.append(cand.record)
                counts[k] = counts.get(k, 0) + 1
                reserved_by_source[raw_src] += k
            if scanned >= max_docs_per_source:
                break
            if src_cap is not None and reserved_by_source[raw_src] >= src_cap:
                break
            if len(counts) >= target_distinct and all(v >= per_len_cap for v in counts.values()):
                break

    refill_cursors: dict[str, list[int]] = {raw_src: [0, 0] for raw_src in stage_dirs_by_source}

    def _refill(needed_gap: int) -> list[PackableRecord]:
        added: list[PackableRecord] = []
        bucket_added: dict[int, int] = {}
        for raw_src, sdirs in stage_dirs_by_source.items():
            cur = refill_cursors[raw_src]
            if cur[0] >= len(sdirs):
                continue
            src_cap = (
                None
                if max_labels_by_source is None
                else max(0, int(max_labels_by_source.get(raw_src, 0)))
            )
            if src_cap is not None and reserved_by_source[raw_src] >= src_cap:
                continue
            use_grp_dedup = raw_src in dedup_set
            for cand in iter_staged_candidates(
                sdirs,
                raw_src,
                blocked_content=blocked_content,
                blocked_groups=blocked_groups,
                blocked_rendered=blocked_rendered,
                want_split="train",
                want_kind="raw",
                min_label_len=min_label_len,
                max_label_len=max_label_len,
                atomic=False,
                start_shard=cur[0],
                start_doc=cur[1],
                cursor_out=cur,
            ):
                k = cand.record.label_len
                if src_cap is not None and reserved_by_source[raw_src] + k > src_cap:
                    continue
                if k == needed_gap or bucket_added.get(k, 0) < 16:
                    blocked_content.add(cand.content_digest)
                    if use_grp_dedup and cand.group_digest != cand.content_digest:
                        blocked_groups.add(cand.group_digest)
                        if group_by_parent_id_out is not None:
                            group_by_parent_id_out[cand.record.parent_id] = cand.group_digest
                    added.append(cand.record)
                    reserved_by_source[raw_src] += k
                    bucket_added[k] = bucket_added.get(k, 0) + 1
                    if k == needed_gap or len(added) >= 2_048:
                        return added
                    if src_cap is not None and reserved_by_source[raw_src] >= src_cap:
                        break
        return added

    return LengthIndexedFillerPool(retained, refill_fn=_refill), reserved_by_source


def census_staged_predicate(  # noqa: PLR0912, PLR0913, PLR0914
    stage_dirs: Sequence[Path],
    *,
    blocked_content: set[bytes],
    blocked_groups: set[bytes],
    blocked_rendered: set[bytes] | None = None,
    seen_out: set[bytes] | None = None,
    seen_groups_out: set[bytes] | None = None,
    dedup_group: bool = False,
    want_split: str = "train",
    want_kind: str = "raw",
    min_label_len: int = 2,
    max_label_len: int | None = None,
) -> tuple[int, int]:
    """Header-only exact census matching `iter_staged_candidates` & URL-group dedup predicates."""
    local_seen: set[bytes] = seen_out if seen_out is not None else set()
    local_seen_groups: set[bytes] = seen_groups_out if seen_groups_out is not None else set()
    total_labels = 0
    total_docs = 0
    for sdir in stage_dirs:
        len_file = sdir / "lengths.u32"
        if not len_file.is_file() or len_file.stat().st_size == 0:
            continue
        lengths = cast("list[int]", np.fromfile(len_file, dtype="<u4").tolist())
        digests = (sdir / "digests.bin").read_bytes()
        group_file = sdir / "group_digests.bin"
        groups = group_file.read_bytes() if group_file.is_file() else digests
        rend_file = sdir / "rendered_digests.bin"
        rendered = rend_file.read_bytes() if (blocked_rendered and rend_file.is_file()) else None
        splits = (sdir / "splits.u8").read_bytes()
        kinds = (sdir / "kinds.u8").read_bytes()
        for idx, doc_len in enumerate(lengths):
            if U8_TO_SPLIT[splits[idx]] != want_split or U8_TO_KIND[kinds[idx]] != want_kind:
                continue
            lbl_len = doc_len + 1
            if lbl_len < min_label_len:
                continue
            if max_label_len is not None and lbl_len > max_label_len:
                continue
            d_digest = digests[idx * 16 : (idx + 1) * 16]
            g_digest = groups[idx * 16 : (idx + 1) * 16]
            r_digest = rendered[idx * 16 : (idx + 1) * 16] if rendered is not None else None
            if (
                d_digest in blocked_content
                or g_digest in blocked_groups
                or (blocked_rendered and r_digest is not None and r_digest in blocked_rendered)
                or d_digest in local_seen
                or (dedup_group and g_digest != d_digest and g_digest in local_seen_groups)
            ):
                continue
            local_seen.add(d_digest)
            if dedup_group and g_digest != d_digest:
                local_seen_groups.add(g_digest)
            total_labels += lbl_len
            total_docs += 1
    return total_labels, total_docs


def write_stage_receipt(
    receipt_path: Path,
    *,
    build_spec_sha256: str,
    output_files: Mapping[str, Path],
    payload: Mapping[str, object],
    upstream_hashes: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Write a build-spec- and upstream-dependency-bound stage receipt with output file sizes."""
    file_sizes = {name: p.stat().st_size for name, p in sorted(output_files.items())}
    full: dict[str, object] = {
        **dict(payload),
        "build_spec_sha256": build_spec_sha256,
        "upstream_hashes": dict(sorted((upstream_hashes or {}).items())),
        "output_sizes": file_sizes,
    }
    _ = atomic_write_json(receipt_path, full)
    return full


def load_valid_stage_receipt(
    receipt_path: Path,
    *,
    expected_build_spec_sha256: str,
    base_dir: Path,
    expected_upstream_hashes: Mapping[str, str] | None = None,
    expected_output_keys: Collection[str] | None = None,
) -> dict[str, object] | None:
    """Return cached receipt if build_spec, upstream hashes, and expected output sizes match."""
    if not receipt_path.is_file():
        return None
    raw = cast("dict[str, object]", json.loads(receipt_path.read_text(encoding="utf-8")))
    if str(raw.get("build_spec_sha256", "")) != expected_build_spec_sha256:
        raise RuntimeError(
            f"Incompatible build_id reuse at {receipt_path}: recorded spec "
            + f"{raw.get('build_spec_sha256')!r} != current {expected_build_spec_sha256!r}. "
            + "Use a fresh --build-id."
        )
    if expected_upstream_hashes is not None:
        recorded_up_obj = raw.get("upstream_hashes")
        if not isinstance(recorded_up_obj, dict):
            return None
        recorded_up = cast("Mapping[str, object]", recorded_up_obj)
        for k, exp_v in expected_upstream_hashes.items():
            if str(recorded_up.get(k, "")) != exp_v:
                return None
    output_sizes_obj = raw.get("output_sizes")
    if not isinstance(output_sizes_obj, dict):
        return None
    output_sizes = cast("Mapping[str, int]", output_sizes_obj)
    if expected_output_keys is not None and any(k not in output_sizes for k in expected_output_keys):
        return None
    for rel_name, expected_sz in output_sizes.items():
        fpath = base_dir / rel_name
        if not fpath.is_file() or fpath.stat().st_size != int(expected_sz):
            return None
    return raw


def iter_staged_uncommitted(  # noqa: PLR0913
    stage_dirs: Sequence[Path],
    source_name: str,
    *,
    blocked_content: set[bytes],
    blocked_groups: set[bytes],
    record_meta_out: dict[int, tuple[bytes, bytes, bool]],
    blocked_rendered: set[bytes] | None = None,
    reserved_content: set[bytes] | None = None,
    reserved_groups: set[bytes] | None = None,
    want_split: str = "train",
    want_kind: str = "raw",
    min_label_len: int = 2,
    max_label_len: int | None = None,
    atomic: bool = False,
    dedup_group_on_commit: bool = False,
) -> Generator[PackableRecord]:
    """Yield staged records WITHOUT blocking until `commit_staged_record` runs on actual write (`P0-3`).

    Uses an optional SHARED `reserved_content`/`reserved_groups` ledger across concurrent source
    iterators so two sources (e.g. FineWeb and DCLM) can NEVER prefetch duplicate content or group
    digests simultaneously before either commits.
    """
    yielded_content: set[bytes] = reserved_content if reserved_content is not None else set()
    yielded_groups: set[bytes] = reserved_groups if reserved_groups is not None else set()
    cands = iter_staged_candidates(
        stage_dirs,
        source_name,
        blocked_content=blocked_content,
        blocked_groups=blocked_groups,
        blocked_rendered=blocked_rendered,
        want_split=want_split,
        want_kind=want_kind,
        min_label_len=min_label_len,
        max_label_len=max_label_len,
        atomic=atomic,
    )
    try:
        for cand in cands:
            if cand.content_digest in yielded_content:
                continue
            if (
                dedup_group_on_commit
                and cand.group_digest != cand.content_digest
                and cand.group_digest in yielded_groups
            ):
                continue
            yielded_content.add(cand.content_digest)
            if dedup_group_on_commit and cand.group_digest != cand.content_digest:
                yielded_groups.add(cand.group_digest)
            record_meta_out[id(cand.record)] = (
                cand.content_digest,
                cand.group_digest,
                dedup_group_on_commit,
            )
            yield cand.record
    finally:
        close_fn = getattr(cands, "close", None)
        if callable(close_fn):
            _ = close_fn()


def release_uncommitted_record(
    rec: PackableRecord,
    record_meta: dict[int, tuple[bytes, bytes, bool]],
    reserved_content: set[bytes] | None = None,
    reserved_groups: set[bytes] | None = None,
) -> None:
    """Release an unconsumed prefetched record from the shared reservation ledger (`P0-3`)."""
    meta = record_meta.pop(id(rec), None)
    if meta is None:
        return
    c_dig, g_dig, dedup_grp = meta
    if reserved_content is not None:
        reserved_content.discard(c_dig)
    if dedup_grp and reserved_groups is not None and g_dig != c_dig:
        reserved_groups.discard(g_dig)


def commit_staged_record(
    rec: PackableRecord,
    record_meta: dict[int, tuple[bytes, bytes, bool]],
    blocked_content: set[bytes],
    blocked_groups: set[bytes],
    *,
    reserved_content: set[bytes] | None = None,
    reserved_groups: set[bytes] | None = None,
) -> None:
    """Commit a staged record's content/group digest into `blocked_*`."""
    meta = record_meta.pop(id(rec), None)
    if meta is None:
        return
    c_dig, g_dig, dedup_grp = meta
    if reserved_content is not None:
        reserved_content.discard(c_dig)
    if dedup_grp and reserved_groups is not None and g_dig != c_dig:
        reserved_groups.discard(g_dig)
    blocked_content.add(c_dig)
    if dedup_grp and g_dig != c_dig:
        blocked_groups.add(g_dig)


def commit_iter_staged(  # noqa: PLR0913
    stage_dirs: Sequence[Path],
    source_name: str,
    *,
    blocked_content: set[bytes],
    blocked_groups: set[bytes],
    blocked_rendered: set[bytes] | None = None,
    want_split: str = "train",
    want_kind: str = "raw",
    min_label_len: int = 2,
    max_label_len: int | None = None,
    atomic: bool = False,
    dedup_group_on_commit: bool = False,
) -> Generator[PackableRecord]:
    """Yield staged records committing each yielded content digest (and optional URL group digest)."""
    for cand in iter_staged_candidates(
        stage_dirs,
        source_name,
        blocked_content=blocked_content,
        blocked_groups=blocked_groups,
        blocked_rendered=blocked_rendered,
        want_split=want_split,
        want_kind=want_kind,
        min_label_len=min_label_len,
        max_label_len=max_label_len,
        atomic=atomic,
    ):
        blocked_content.add(cand.content_digest)
        if dedup_group_on_commit and cand.group_digest != cand.content_digest:
            blocked_groups.add(cand.group_digest)
        yield cand.record


def mix_raw_eval_docs_with_accounting(
    docs_by_src: Mapping[str, Sequence[np.ndarray]],
    ppm: Mapping[str, int],
) -> tuple[Iterator[np.ndarray], dict[str, int]]:
    """Proportional stride-mix raw eval docs while recording exact realized per-source labels."""
    realized: dict[str, int] = dict.fromkeys(docs_by_src, 0)

    def _gen() -> Iterator[np.ndarray]:
        iters = {k: iter(v) for k, v in docs_by_src.items() if v}
        while iters:
            active = list(iters.keys())
            best = min(
                active,
                key=lambda k: (realized[k] / float(max(1, ppm[k])), -ppm[k], k),
            )
            nxt = next(iters[best], None)
            if nxt is None:
                del iters[best]
                continue
            realized[best] += len(nxt) + 1
            yield nxt

    return _gen(), realized


def collect_exact_stratum_prefix(
    texts: Iterable[str],
    max_utf8_bytes: int,
) -> tuple[list[str], int]:
    """Trim one tokenizer-fit stratum independently to at most `max_utf8_bytes` exact UTF-8 bytes."""
    out: list[str] = []
    used = 0
    for text in texts:
        b = text.encode("utf-8")
        if used + len(b) <= max_utf8_bytes:
            out.append(text)
            used += len(b)
            if used == max_utf8_bytes:
                break
        else:
            rem = max_utf8_bytes - used
            if rem > 0:
                clipped = b[:rem].decode("utf-8", errors="ignore")
                if clipped:
                    out.append(clipped)
                    used += len(clipped.encode("utf-8"))
            break
    return out, used
