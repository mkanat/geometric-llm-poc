"""Read assistant-masked records from pinned local ARO SFT releases."""

from __future__ import annotations

import hashlib
import json
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from aro.data.chat_format import EOD_ID, PAD_ID

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator
    from typing import BinaryIO

TOKENIZER_SHA256 = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
ROOT = Path(__file__).resolve().parents[3]
BLOCK_WINDOWS = 512  # A multiple of eight keeps every nonfinal mask block byte-aligned.


@dataclass(frozen=True, slots=True)
class PackedRelease:
    """Identity and audited first-pass limits of an original release."""

    path: Path
    manifest_sha256: str
    scheduled_windows: int
    scheduled_scored_tokens: int
    scheduled_rows: int | None = None


RELEASES = {
    "v5": PackedRelease(
        ROOT / "tmp/sft_v5_data/pt_cd2_v5",
        "dba370e3540f6197db5d2f201b15b9491339d6a48a5ce51431c5e1660ca871df",
        127040, 100675063, 773417,
    ),
    "v8": PackedRelease(
        ROOT / "tmp/sft_v8_data/pt_cd2_v8",
        "035ee825f34a878e9ae4b79d954235749a7133ca89d4d0b5e6233a1bed04f1b0",
        131872, 100700867,
    ),
    "v9": PackedRelease(
        ROOT / "tmp/sft9/release/r06b/posttrain/data/pt_cd2_v9_trial_01",
        "2eaee7c0555bbf11d4fea7dc8b50cf0b787bda9be511086cbd671748f88d57e8",
        25280, 16777414, 176870,
    ),
}


@dataclass(frozen=True, slots=True)
class PackedRecord:
    """Lossless body and positional provenance for one demonstration."""

    row_id: str
    domain: str
    source: str
    build_id: str
    bucket_len: int
    window_index: int
    record_index: int
    token_bytes: bytes
    action_mask: bytes
    scored_tokens: int

    @property
    def body_ids(self) -> tuple[int, ...]:
        """Unpack the L+1 shard's little-endian uint16 record body without EOD."""
        return struct.unpack(f"<{len(self.action_mask)}H", self.token_bytes)

    @property
    def assistant_action_mask(self) -> bytes:
        """Keep the PostTrainRow field spelling available to adapters."""
        return self.action_mask

    def wire_digest(self) -> bytes:
        """Compute the same digest as the historical V9 packed admission reader."""
        return hashlib.sha256(self.token_bytes + self.action_mask).digest()

    def wire_sha256(self) -> str:
        """Return the hexadecimal form used by review receipts."""
        return self.wire_digest().hex()


def _checked_read(file: BinaryIO, count: int) -> bytes:
    data = file.read(count)
    if len(data) != count:
        raise ValueError(f"Truncated packed file {file.name}")
    return data


def iter_packed_records(  # noqa: PLR0912, PLR0914, PLR0915
    release: PackedRelease | str,
    *,
    scheduled_only: bool = True,
    sources: Collection[str] | None = None,
    domains: Collection[str] | None = None,
) -> Iterator[PackedRecord]:
    """Yield original bodies and metadata in shard order.

    The default emits the historical complete-update prefix once. Full shard
    digests and packed statistics are checked when the iterator is exhausted.
    Source/domain selectors affect output only.
    """
    if isinstance(release, str):
        release = RELEASES[release]
    raw_manifest = (release.path / "manifest.json").read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != release.manifest_sha256:
        raise ValueError(f"Unexpected packed manifest in {release.path}")
    manifest = json.loads(raw_manifest)
    if manifest["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError(f"Unexpected tokenizer in {release.path}")
    if set(manifest["buckets"]) != {"2048"}:
        raise ValueError(f"Expected one L2048 shard in {release.path}")

    stats = manifest["buckets"]["2048"]
    bucket_len = stats["bucket_len"]
    if bucket_len != 2048:
        raise ValueError(f"Unexpected bucket length {bucket_len}")
    num_windows = stats["num_windows"]
    emit_windows = release.scheduled_windows if scheduled_only else num_windows
    if not 0 < release.scheduled_windows <= num_windows:
        raise ValueError(f"Invalid packed prefix size {release.scheduled_windows}")
    width = bucket_len + 1
    mask_size = (num_windows * width + 7) // 8
    folder = release.path / f"sft_L{bucket_len}"
    source_filter = frozenset(sources) if sources is not None else None
    domain_filter = frozenset(domains) if domains is not None else None

    source_tokens: Counter[str] = Counter()
    domain_tokens: Counter[str] = Counter()
    total_rows = total_scored = total_used = 0
    prefix_rows = prefix_scored = 0
    ids_hash, mask_hash, meta_hash = (hashlib.sha256() for _ in range(3))
    pad = struct.pack("<H", PAD_ID)
    build_id = manifest["build_id"]

    with (folder / "ids.bin").open("rb") as ids_file, (
        folder / "mask.bin"
    ).open("rb") as mask_file, (folder / "meta.jsonl").open("rb") as meta_file:
        for first_window in range(0, num_windows, BLOCK_WINDOWS):
            windows = min(BLOCK_WINDOWS, num_windows - first_window)
            length = windows * width
            masks = _checked_read(mask_file, (length + 7) // 8)
            raw_ids = _checked_read(ids_file, 2 * length)
            ids_hash.update(raw_ids)
            mask_hash.update(masks)
            if length % 8 and masks[-1] >> (length % 8):
                raise ValueError(f"Nonzero packed mask padding in {folder}")
            raw_mask = np.unpackbits(
                np.frombuffer(masks, dtype=np.uint8), bitorder="little", count=length,
            ).tobytes()
            eods = np.flatnonzero(np.frombuffer(raw_ids, dtype="<u2") == EOD_ID)
            positions = eods.tolist()
            limits = np.searchsorted(eods, np.arange(windows + 1) * width).tolist()

            for window_offset in range(windows):
                window = first_window + window_offset
                lo = window_offset * width
                hi = lo + width
                boundary = positions[limits[window_offset]:limits[window_offset + 1]]
                line = meta_file.readline()
                meta_hash.update(line)
                if not line.endswith(b"\n"):
                    raise ValueError(f"Missing complete metadata for {build_id} window {window}")
                meta = json.loads(line)
                row_ids = meta["record_ids"]
                row_domains = meta["domains"]
                row_sources = meta["sources"]
                scores = meta["record_scored_tokens"]
                num_records = len(row_ids)
                if not (
                    len(row_domains) == len(row_sources) == len(scores) == num_records
                    and num_records > 0
                    and len(boundary) == num_records + 1
                    and boundary[0] == lo
                ):
                    raise ValueError(f"Unaccounted packed records in {build_id} window {window}")
                final_eod = boundary[-1]
                if (
                    raw_mask[lo]
                    or raw_mask.count(1, final_eod, hi)
                    or raw_ids[2 * (final_eod + 1):2 * hi] != pad * (hi - final_eod - 1)
                    or meta["used_positions"] != final_eod - lo
                ):
                    raise ValueError(f"Unexpected EOD or padding in {build_id} window {window}")
                window_total = 0
                for index, (row_id, domain, source, score) in enumerate(
                    zip(row_ids, row_domains, row_sources, scores, strict=True)
                ):
                    begin, end = boundary[index] + 1, boundary[index + 1]
                    has_valid_score = type(score) is int and 0 < score == raw_mask.count(1, begin, end)
                    if raw_mask[end] or not has_valid_score or not all(
                        isinstance(value, str) and value for value in (row_id, domain, source)
                    ):
                        raise ValueError(f"Invalid packed record {index} in {build_id} window {window}")
                    window_total += score
                    source_tokens[source] += score
                    domain_tokens[domain] += score
                    if (
                        window < emit_windows
                        and (source_filter is None or source in source_filter)
                        and (domain_filter is None or domain in domain_filter)
                    ):
                        yield PackedRecord(
                            row_id, domain, source, build_id, bucket_len, window, index,
                            raw_ids[2 * begin:2 * end], raw_mask[begin:end], score,
                        )
                if window_total != meta["scored_tokens"]:
                    raise ValueError(f"Packed score mismatch in {build_id} window {window}")
                total_rows += num_records
                total_scored += window_total
                total_used += final_eod - lo
                if window < release.scheduled_windows:
                    prefix_rows += num_records
                    prefix_scored += window_total

        if (
            ids_file.tell() != num_windows * width * 2 or mask_file.tell() != mask_size
            or ids_file.read(1) or mask_file.read(1) or meta_file.read(1)
        ):
            raise ValueError(f"Extra packed data in {folder}")

    if (ids_hash.hexdigest(), mask_hash.hexdigest(), meta_hash.hexdigest()) != tuple(
        stats[field] for field in ("ids_sha256", "mask_sha256", "meta_sha256")
    ):
        raise ValueError(f"Packed file SHA-256 mismatch in {folder}")
    if (
        (total_rows, total_scored, total_used) != (
            manifest["total_records"], stats["scored_tokens"], stats["used_positions"],
        )
        or source_tokens != manifest["scored_tokens_by_source"]
        or domain_tokens != manifest["domain_scored_tokens"]
    ):
        raise ValueError(f"Packed manifest totals mismatch in {folder}")
    if prefix_scored != release.scheduled_scored_tokens or (
        release.scheduled_rows is not None and prefix_rows != release.scheduled_rows
    ):
        raise ValueError(f"Packed prefix totals mismatch in {folder}")
