"""Window-aware atomic packer, proportional raw mixer, and exact-target shard writer for Corpus v5.

Enforces every v5 shard and packing invariant:
  1. Exact shard arithmetic: `StridedBlockReader` computes
     `usable_updates = (token_count - 1) // (streams * seq_len)`. Each block therefore stores
     `[0]` (one unscored EOD seed, including block 0) followed by exactly
     `updates * streams * seq_len` scored labels (`262,144,001` IDs for a 4,000-update shard),
     yielding zero wasted updates.
  2. Block-boundary-aware atomic scheduling: partial structured examples (`label_len < seq_len`)
     are never scheduled on the last update of ANY block (`(u + 1) % updates_per_block == 0`),
     Pass 1 selects unique parents strictly within `budget_by_source`, and optional Pass 2 replay
     (`max_uses == 2`) fills ONLY the remaining deficit while obeying `>= 25%` phase separation.
  3. Transactional stream reservation & replenishable filler: any adjacent partial gap or forced
     tail gap reserves its exact closing filler records atomically during planning (eliminating
     multi-stream races) with rollback on failure, while raw gaps check exact raw matches before
     touching filler and carry pending raw records across blocks.
  4. Weighted-fair proportional raw mixing (`ProportionalRawMixer`): selects the active source
     with minimum `committed[k] / target[k]` based on labels ACTUALLY committed (including filler),
     guaranteeing bounded mixture deviation at pilot, block, 7B, and full-corpus prefixes.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, final

import numpy as np

from aro.data.chat_format import EOD_ID, NUM_V5_SPECIAL_TOKENS
from aro.data.scaling_corpus import atomic_write_json
from aro.data.sota_corpus import SotaShardRecord

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

V5_UPDATE_TOKENS = 65_536
V5_UPDATES_PER_FULL_BLOCK = 4_000
V5_TARGETS_PER_FULL_BLOCK = V5_UPDATES_PER_FULL_BLOCK * V5_UPDATE_TOKENS  # 262,144,000
V5_STORED_IDS_PER_FULL_BLOCK = V5_TARGETS_PER_FULL_BLOCK + 1  # 262,144,001


@dataclass(frozen=True, slots=True)
class PackableRecord:
    """One document (raw or atomic structured) ready for window-aware packing.

    `body_ids` MUST NOT include the closing EOD (`0`); the packer appends exactly one `0`.
    """

    source: str
    parent_id: str
    body_ids: tuple[int, ...] | NDArray[np.uint16]
    atomic: bool
    kind: Literal["raw", "chat", "reasoning", "tool_loop", "tool_call_only", "fim_psm"] = "raw"

    @property
    def label_len(self) -> int:
        """Exact number of target labels including the single closing EOD (`0`)."""
        return len(self.body_ids) + 1


@dataclass(frozen=True, slots=True)
class AtomicPlacement:
    """Audit record for one atomically placed structured example inside a packed block."""

    block_id: int
    update_idx: int
    stream_idx: int
    global_label_pos: int  # 1-based index inside stored block (`ids[p - 1] == 0`)
    label_len: int
    source: str
    parent_id: str
    kind: str


@dataclass(frozen=True, slots=True)
class PackedBlockResult:
    """Verified block payload and exact accounting ready for disk serialization."""

    record: SotaShardRecord
    stored_ids: int
    scored_targets: int
    seed_ids: int
    control_ids: int
    payload_ids: int
    targets_by_source: dict[str, int]
    placements: tuple[AtomicPlacement, ...]
    replay_targets: int = 0
    replay_labels_by_update: tuple[int, ...] = ()
    targets_by_source_by_update: tuple[dict[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class AtomicScheduleReport:
    """Exact pass-1 unique vs pass-2 replay accounting produced by `schedule_atomic_updates`."""

    unique_labels_by_source: dict[str, int]
    replay_labels_by_source: dict[str, int]
    total_labels_by_source: dict[str, int]
    placed_count_by_source: dict[str, int]
    total_unique_labels: int
    total_replay_labels: int


def allocate_integer_quotas(
    total_targets: int,
    ppm_by_source: Mapping[str, int],
) -> dict[str, int]:
    """Allocate exact integer phase targets from parts-per-million using largest remainder."""
    if total_targets <= 0:
        raise ValueError("total_targets must be positive")
    ppm_sum = sum(ppm_by_source.values())
    if ppm_sum != 1_000_000:
        raise ValueError(f"ppm_by_source must sum to 1_000_000, got {ppm_sum}")
    floors: dict[str, int] = {}
    remainders: list[tuple[int, str]] = []
    allocated = 0
    for src, ppm in sorted(ppm_by_source.items()):
        if ppm < 0:
            raise ValueError(f"Negative ppm for {src}: {ppm}")
        num = total_targets * ppm
        q, rem = divmod(num, 1_000_000)
        floors[src] = q
        allocated += q
        remainders.append((rem, src))
    leftover = total_targets - allocated
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for idx in range(leftover):
        floors[remainders[idx][1]] += 1
    return floors


def verify_atomic_block_invariants(
    block_ids: NDArray[np.uint16],
    *,
    updates: int,
    streams: int,
    seq_len: int,
    placements: Sequence[AtomicPlacement],
    eod_id: int = EOD_ID,
) -> None:
    """Assert every v5 shard and atomic placement invariant on the materialized uint16 array."""
    expected_targets = updates * streams * seq_len
    if len(block_ids) != expected_targets + 1:
        raise ValueError(f"Expected {expected_targets + 1} stored IDs, got {len(block_ids)}")
    view = memoryview(np.ascontiguousarray(block_ids, dtype="<u2")).cast("B").cast("H")
    if view[0] != eod_id:
        raise ValueError(f"Block must start with EOD seed {eod_id}, got {view[0]}")
    if view[-1] != eod_id:
        raise ValueError(f"Block must end on real EOD {eod_id}, got {view[-1]}")
    stride = updates * seq_len
    for s in range(streams):
        stream_end = (s + 1) * stride
        if view[stream_end] != eod_id:
            raise ValueError(f"Stream {s} must end on EOD {eod_id} at index {stream_end}")
    for pl in placements:
        p = pl.global_label_pos
        d = pl.label_len
        if p < 1 or p + d - 1 > expected_targets:
            raise ValueError(f"Placement {pl} out of block bounds")
        if view[p - 1] != eod_id:
            raise ValueError(
                f"Placement {pl} not preceded by EOD at index {p - 1} (got {view[p - 1]})"
            )
        if view[p + d - 1] != eod_id:
            raise ValueError(
                f"Placement {pl} does not end on EOD at index {p + d - 1} "
                + f"(got {view[p + d - 1]})"
            )
        if (p - 1) // seq_len != (p + d - 2) // seq_len:
            raise ValueError(f"Placement {pl} crosses a seq_len={seq_len} training window boundary")


@final
class LengthIndexedFillerPool:
    """Replenishable, transactionally reservable raw filler pool indexed by exact label length."""

    def __init__(
        self,
        records: Iterable[PackableRecord],
        *,
        refill_fn: Callable[[int], Sequence[PackableRecord]] | None = None,
    ) -> None:
        self._by_len: dict[int, deque[PackableRecord]] = {}
        self._refill_fn = refill_fn
        self.total_docs = 0
        self.add_many(records)

    def add(self, rec: PackableRecord) -> None:
        """Add one non-atomic raw record to its exact label-length bucket."""
        if rec.atomic:
            raise ValueError("Filler pool must contain raw non-atomic documents only")
        if rec.label_len <= 1:
            return
        self._by_len.setdefault(rec.label_len, deque()).append(rec)
        self.total_docs += 1

    def add_many(self, records: Iterable[PackableRecord]) -> None:
        """Add multiple non-atomic raw records to the pool."""
        for rec in records:
            self.add(rec)

    def release(self, records: Sequence[PackableRecord]) -> None:
        """Return previously reserved records to the front of their buckets on rollback."""
        for rec in reversed(records):
            self._by_len.setdefault(rec.label_len, deque()).appendleft(rec)
            self.total_docs += 1

    def available_lengths(self) -> list[int]:
        """Return sorted lengths with at least one remaining real raw document."""
        return sorted(k for k, q in self._by_len.items() if q)

    def most_abundant_length(self, max_len: int) -> int | None:
        """Return a length `<= max_len` from the deepest bucket (preferring larger lengths within ties)."""
        best_k: int | None = None
        best_key = (-1, -1)
        for k, q in self._by_len.items():
            cnt = len(q)
            if cnt > 0 and k <= max_len:
                key = (cnt // 4, k)
                if key > best_key:
                    best_key = key
                    best_k = k
        return best_k

    def can_exact_fill(self, gap: int) -> bool:
        """Return whether `gap` can be filled exactly with available filler docs."""
        return self._find_length_plan(gap) is not None

    def drain_unused(self) -> list[PackableRecord]:
        """Remove and return all remaining unused filler records so callers can unblock their digests."""
        unused: list[PackableRecord] = []
        for k in sorted(self._by_len.keys()):
            q = self._by_len[k]
            while q:
                unused.append(q.popleft())
                self.total_docs -= 1
        self._by_len.clear()
        return unused

    def _find_length_plan(self, gap: int) -> list[int] | None:
        if gap == 0:
            return []
        if gap < 0:
            return None
        q_exact = self._by_len.get(gap)
        if q_exact:
            return [gap]
        lens = [k for k in self.available_lengths() if k < gap]
        if not lens:
            return None
        # Fast O(k) 2-sum check before bounded bitset DP.
        len_set = set(lens)
        for k in reversed(lens):
            rem = gap - k
            if rem in len_set and (rem != k or len(self._by_len[k]) >= 2):
                return [k, rem]
        # Exact binary-split bitset subset-sum DP with ZERO artificial copy cap!
        if gap > 32_768:
            return None
        mask = (1 << (gap + 1)) - 1
        reachable = 1
        steps: list[tuple[int, int, int]] = []
        for k in reversed(lens):
            copies = min(len(self._by_len[k]), gap // k)
            mult = 1
            while copies > 0:
                take = min(mult, copies)
                w = k * take
                new_bits = ((reachable << w) & mask) & ~reachable
                if new_bits:
                    steps.append((k, take, new_bits))
                    reachable |= new_bits
                    if (reachable >> gap) & 1:
                        plan: list[int] = []
                        cur = gap
                        for sk, smult, sbits in reversed(steps):
                            if cur == 0:
                                break
                            if (sbits >> cur) & 1:
                                plan.extend([sk] * smult)
                                cur -= sk * smult
                        return plan
                copies -= take
                mult <<= 1
        return None

    def reserve_exact(self, gap: int) -> list[PackableRecord] | None:
        """Atomically pop real raw docs summing to `gap`, replenishing once via `refill_fn` if needed."""
        plan = self._find_length_plan(gap)
        if plan is None and self._refill_fn is not None:
            added = self._refill_fn(gap)
            if added:
                self.add_many(added)
                plan = self._find_length_plan(gap)
        if plan is None:
            return None
        out: list[PackableRecord] = []
        for k in plan:
            rec = self._by_len[k].popleft()
            self.total_docs -= 1
            out.append(rec)
        return out

    def pop_exact(self, gap: int) -> list[PackableRecord]:
        """Pop real raw documents whose exact label lengths sum to `gap`."""
        res = self.reserve_exact(gap)
        if res is None:
            raise RuntimeError(f"No exact filler partition available for gap={gap}")
        return res


@final
class ProportionalRawMixer:
    """Weighted-fair proportional raw document mixer driven by actually committed labels.

    Selects the active source minimizing `(committed[k] + in_flight[k]) / target[k]` (weighted
    stride scheduling), charging BOTH raw stream writes and filler pool writes to the same
    committed accounting via `record_committed`. Guarantees bounded mixture deviation across
    every prefix (pilot, block, 7B, full corpus) and fails loudly on premature source exhaustion.
    """

    def __init__(
        self,
        target_by_source: Mapping[str, int],
        iterators: Mapping[str, Iterator[PackableRecord]],
        *,
        allow_exhaustion_tolerance: float = 0.02,
        filler_source_aliases: Mapping[str, str] | None = None,
        defer_exhaustion_check: bool = True,
    ) -> None:
        self.target_by_source: dict[str, int] = {
            k: int(v) for k, v in target_by_source.items() if int(v) > 0
        }
        if not self.target_by_source:
            raise ValueError("ProportionalRawMixer requires at least one positive source target")
        missing = [k for k in self.target_by_source if k not in iterators]
        if missing:
            raise ValueError(f"ProportionalRawMixer missing iterators for sources: {missing}")
        self._iterators: dict[str, Iterator[PackableRecord]] = dict(iterators)
        self._buf: dict[str, list[PackableRecord]] = {k: [] for k in self.target_by_source}
        self._iter_done: set[str] = set()
        self._lookahead: int = 8
        self.committed_by_source: dict[str, int] = dict.fromkeys(self.target_by_source, 0)
        self.filler_committed_by_source: dict[str, int] = {}
        self._in_flight_by_source: dict[str, int] = dict.fromkeys(self.target_by_source, 0)
        self._in_flight_records: dict[int, tuple[str, int]] = {}
        self._filler_aliases: dict[str, str] = (
            dict(filler_source_aliases) if filler_source_aliases is not None else {}
        )
        self._exhausted: set[str] = set()
        self.committed_total: int = 0
        self.allow_exhaustion_tolerance = allow_exhaustion_tolerance
        self.defer_exhaustion_check = defer_exhaustion_check

    def record_committed(self, rec: PackableRecord) -> None:
        """Charge an actually written raw or filler record by exact document identity."""
        if rec.atomic:
            return
        in_flight = self._in_flight_records.pop(id(rec), None)
        if in_flight is not None:
            orig_src, orig_len = in_flight
            self._in_flight_by_source[orig_src] = max(0, self._in_flight_by_source[orig_src] - orig_len)
            self.committed_by_source[orig_src] += rec.label_len
            self.committed_total += rec.label_len
            return
        # Filler record (not yielded as an in-flight raw doc): track separately without touching in-flight.
        self.filler_committed_by_source[rec.source] = (
            self.filler_committed_by_source.get(rec.source, 0) + rec.label_len
        )
        mapped = rec.source if rec.source in self.committed_by_source else self._filler_aliases.get(rec.source)
        if mapped is not None and mapped in self.committed_by_source:
            self.committed_by_source[mapped] += rec.label_len
            self.committed_total += rec.label_len

    def release_unconsumed(self, rec: PackableRecord) -> None:
        """Release a previously yielded in-flight raw record that was NOT committed to a block."""
        in_flight = self._in_flight_records.pop(id(rec), None)
        if in_flight is not None:
            orig_src, orig_len = in_flight
            self._in_flight_by_source[orig_src] = max(0, self._in_flight_by_source[orig_src] - orig_len)

    def verify_final_exhaustion(self) -> None:
        """Enforce exhaustion tolerance after all in-flight records are committed or released."""
        for src in sorted(self._exhausted):
            achieved = self.committed_by_source[src]
            target = self.target_by_source[src]
            if achieved < int(target * (1.0 - self.allow_exhaustion_tolerance)):
                raise RuntimeError(
                    f"Raw source {src!r} exhausted prematurely: committed {achieved:,} "
                    + f"< target {target:,} (tol={self.allow_exhaustion_tolerance:.1%})"
                )

    def _mark_exhausted(self, src: str) -> None:
        self._exhausted.add(src)
        if not self.defer_exhaustion_check:
            achieved_incl_inflight = (
                self.committed_by_source[src] + self._in_flight_by_source[src]
            )
            target = self.target_by_source[src]
            if achieved_incl_inflight < int(target * (1.0 - self.allow_exhaustion_tolerance)):
                raise RuntimeError(
                    f"Raw source {src!r} exhausted prematurely: committed+in_flight "
                    + f"{achieved_incl_inflight:,} < target {target:,} "
                    + f"(tol={self.allow_exhaustion_tolerance:.1%})"
                )

    def _pull_into_buf(self, src: str) -> PackableRecord | None:
        if src in self._iter_done:
            return None
        nxt = next(self._iterators[src], None)
        if nxt is None:
            self._iter_done.add(src)
            if not self._buf[src]:
                self._mark_exhausted(src)
            return None
        self._buf[src].append(nxt)
        return nxt

    def _take_buffered(self, src: str, idx: int) -> PackableRecord:
        rec = self._buf[src].pop(idx)
        if not self._buf[src] and src in self._iter_done:
            self._mark_exhausted(src)
        self._in_flight_by_source[src] += rec.label_len
        self._in_flight_records[id(rec)] = (src, rec.label_len)
        return rec

    def _priority_key(self, src: str) -> tuple[int, float, int, str]:
        used = self.committed_by_source[src] + self._in_flight_by_source[src]
        target = self.target_by_source[src]
        return (0 if used < target else 1, used / float(target), -target, src)

    def next_fitting(self, max_len: int, *, exact_rem: int | None = None) -> PackableRecord | None:
        """Return the highest-priority active record fitting `<= max_len` (or `== exact_rem`) using bounded per-source lookahead."""
        while True:
            active = [k for k in self.target_by_source if k not in self._exhausted]
            if not active:
                return None
            exhausted_any = False
            for src in sorted(active, key=self._priority_key):
                buf = self._buf[src]
                if not buf and self._pull_into_buf(src) is None:
                    exhausted_any = True
                    continue
                best_i = -1
                best_len = -1
                for i, rec in enumerate(buf):
                    if exact_rem is not None and rec.label_len == exact_rem:
                        best_i = i
                        break
                    if rec.label_len <= max_len and rec.label_len > best_len:
                        best_i = i
                        best_len = rec.label_len
                if best_i >= 0:
                    return self._take_buffered(src, best_i)
                while len(buf) < self._lookahead and src not in self._iter_done:
                    nxt = self._pull_into_buf(src)
                    if nxt is None:
                        break
                    if nxt.label_len <= max_len or (
                        exact_rem is not None and nxt.label_len == exact_rem
                    ):
                        return self._take_buffered(src, len(buf) - 1)
            if not exhausted_any:
                return None

    def __iter__(self) -> Iterator[PackableRecord]:
        return self

    def __next__(self) -> PackableRecord:
        while True:
            active = [k for k in self.target_by_source if k not in self._exhausted]
            if not active:
                raise StopIteration
            best = min(active, key=self._priority_key)
            if not self._buf[best] and self._pull_into_buf(best) is None:
                continue
            return self._take_buffered(best, 0)


def _record_update_source_span(
    update_source_targets: list[dict[str, int]] | None,
    stream_start: int,
    pos: int,
    label_len: int,
    seq_len: int,
    source: str,
) -> None:
    if update_source_targets is None:
        return
    rel_start = pos - stream_start
    rel_end = rel_start + label_len
    u_first = rel_start // seq_len
    u_last = (rel_end - 1) // seq_len
    for u in range(u_first, u_last + 1):
        ov_lo = max(rel_start, u * seq_len)
        ov_hi = min(rel_end, (u + 1) * seq_len)
        cnt = ov_hi - ov_lo
        if cnt > 0:
            u_map = update_source_targets[u]
            u_map[source] = u_map.get(source, 0) + cnt


def _append_record(  # noqa: PLR0913
    buf: NDArray[np.uint16],
    pos: int,
    rec: PackableRecord,
    targets_by_source: dict[str, int],
    *,
    eod_id: int = EOD_ID,
    on_commit: Callable[[PackableRecord], None] | None = None,
    update_source_targets: list[dict[str, int]] | None = None,
    stream_start: int = 1,
    seq_len: int = 1,
) -> int:
    body = rec.body_ids
    n_body = len(body)
    label_len = n_body + 1
    if isinstance(body, np.ndarray):
        buf[pos : pos + n_body] = body
    else:
        buf[pos : pos + n_body] = np.asarray(body, dtype="<u2")
    buf[pos + n_body] = eod_id
    targets_by_source[rec.source] = targets_by_source.get(rec.source, 0) + label_len
    _record_update_source_span(update_source_targets, stream_start, pos, label_len, seq_len, rec.source)
    if on_commit is not None:
        on_commit(rec)
    return pos + label_len


def _find_exact_raw_subset_indices(candidates: Sequence[PackableRecord], target: int) -> list[int] | None:
    """Find indices into `candidates` whose `label_len` sums exactly to `target` via bitset DP."""
    if target <= 0 or not candidates:
        return None
    for idx, rec in enumerate(candidates):
        if rec.label_len == target:
            return [idx]
    if target > 32_768:
        return None
    mask = (1 << (target + 1)) - 1
    reachable = 1
    steps: list[tuple[int, int, int]] = []
    for idx, rec in enumerate(candidates):
        w = rec.label_len
        if w >= target:
            continue
        new_bits = ((reachable << w) & mask) & ~reachable
        if new_bits:
            steps.append((idx, w, new_bits))
            reachable |= new_bits
            if (reachable >> target) & 1:
                chosen: list[int] = []
                cur = target
                for s_idx, sw, sbits in reversed(steps):
                    if cur == 0:
                        break
                    if (sbits >> cur) & 1:
                        chosen.append(s_idx)
                        cur -= sw
                chosen.reverse()
                return chosen
    return None


def _find_hybrid_raw_plus_filler_indices(
    candidates: Sequence[PackableRecord],
    target: int,
    filler_pool: LengthIndexedFillerPool,
) -> list[int] | None:
    """Find a multi-raw subset `S` maximizing `sum(S) < target` whose remainder is filler-closable."""
    if target <= 0 or not candidates or target > 32_768:
        return None
    mask = (1 << target) - 1
    reachable = 1
    steps: list[tuple[int, int, int]] = []
    for idx, rec in enumerate(candidates):
        w = rec.label_len
        if w <= 0 or w >= target:
            continue
        new_bits = ((reachable << w) & mask) & ~reachable
        if new_bits:
            steps.append((idx, w, new_bits))
            reachable |= new_bits
    if reachable == 1:
        return None
    bits = reachable ^ 1
    sums: list[int] = []
    while bits:
        lsb = bits & -bits
        sums.append(lsb.bit_length() - 1)
        bits ^= lsb
    for best_sum in reversed(sums):
        if filler_pool.can_exact_fill(target - best_sum):
            chosen: list[int] = []
            cur = best_sum
            for s_idx, sw, sbits in reversed(steps):
                if cur == 0:
                    break
                if (sbits >> cur) & 1:
                    chosen.append(s_idx)
                    cur -= sw
            chosen.reverse()
            return chosen
    return None


def _fill_raw_gap(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    buf: NDArray[np.uint16],
    pos: int,
    gap: int,
    raw_iter: deque[PackableRecord],
    raw_stream: Iterator[PackableRecord] | None,
    raw_exhausted: list[bool],
    filler_pool: LengthIndexedFillerPool,
    targets_by_source: dict[str, int],
    *,
    seq_len: int,
    eod_id: int = EOD_ID,
    on_commit: Callable[[PackableRecord], None] | None = None,
    update_source_targets: list[dict[str, int]] | None = None,
    stream_start: int = 1,
) -> tuple[int, int]:
    """Fill an exact `gap`-label raw span with zero truncation, returning `(new_pos, docs_written)`.

    Maintains strict separation between deferred pending docs (`raw_iter`, visited at most once
    per pass) and fresh stream docs (`raw_stream`), guarantees forward progress past deferred
    oversized records, and solves exact pure-raw AND multi-raw+filler closures via bitset DP.
    """
    rem = gap
    docs_written = 0
    if rem == 0:
        return pos, 0

    def _write_one(rec: PackableRecord) -> None:
        nonlocal pos, rem, docs_written
        pos = _append_record(
            buf,
            pos,
            rec,
            targets_by_source,
            eod_id=eod_id,
            on_commit=on_commit,
            update_source_targets=update_source_targets,
            stream_start=stream_start,
            seq_len=seq_len,
        )
        rem -= rec.label_len
        docs_written += 1

    def _pull_fresh() -> PackableRecord | None:
        if raw_stream is not None and not raw_exhausted[0]:
            nxt = next(raw_stream, None)
            if nxt is None:
                raw_exhausted[0] = True
                return None
            if nxt.atomic:
                raise ValueError("Raw stream yielded an atomic structured record")
            return nxt
        return None

    close_margin = min(seq_len, 512) if filler_pool.total_docs > 0 else seq_len
    tail_threshold = min(2 * seq_len, 1_024) if filler_pool.total_docs > 0 else 2 * seq_len
    max_oversized = 8 if filler_pool.total_docs > 0 else 32

    # 1a. Drain deferred raw records largest-fitting-first while `rem > tail_threshold` so
    #     deferred long documents (e.g. PG-19) are placed before smaller docs fragment the gap.
    while rem > tail_threshold and raw_iter:
        best_i = -1
        best_len = -1
        for i, rec in enumerate(raw_iter):
            if rec.atomic:
                raise ValueError("Raw stream yielded an atomic structured record")
            if rec.label_len == rem:
                best_i = i
                best_len = rec.label_len
                break
            if rec.label_len <= rem - close_margin and rec.label_len > best_len:
                best_i = i
                best_len = rec.label_len
        if best_i < 0:
            break
        rec = raw_iter[best_i]
        del raw_iter[best_i]
        _write_one(rec)

    # 1b. Pull directly from fresh `raw_stream` (NEVER spinning on deferred oversized records).
    if isinstance(raw_stream, ProportionalRawMixer):
        while rem > tail_threshold:
            rec = raw_stream.next_fitting(rem - close_margin, exact_rem=rem)
            if rec is None:
                break
            _write_one(rec)
    else:
        consecutive_oversized = 0
        while rem > tail_threshold:
            if filler_pool.total_docs > 0 and len(raw_iter) >= 16 and consecutive_oversized >= 4:
                break
            rec = _pull_fresh()
            if rec is None:
                break
            if rec.label_len <= rem - close_margin:
                _write_one(rec)
                consecutive_oversized = 0
            elif rec.label_len == rem:
                _write_one(rec)
                break
            else:
                raw_iter.append(rec)
                consecutive_oversized += 1
                if consecutive_oversized >= max_oversized:
                    break

    # 2. If `rem` is still large (e.g. raw stream exhausted), greedily shrink using filler docs
    #    drawn from the deepest buckets so no length bucket is starved of exact-close candidates.
    while rem > tail_threshold:
        chosen_k = filler_pool.most_abundant_length(rem - close_margin)
        if chosen_k is None:
            break
        for frec in filler_pool.pop_exact(chosen_k):
            _write_one(frec)

    # 3. For `0 < rem <= 2 * seq_len`, check already-deferred records first (wave 0), then pull
    #    fresh records in bounded waves (short-circuiting when filler already closes `rem` so
    #    long-document streams are never drained into `raw_iter` hunting for short docs).
    if rem > 0:
        window_limit = 32
        if filler_pool.can_exact_fill(rem):
            if len(raw_iter) >= 16:
                wave_targets: tuple[int, ...] = (0,)
                max_fresh_pulls = 0
            else:
                wave_targets = (0, 2)
                max_fresh_pulls = 8
        else:
            wave_targets = (0, 32, 64, 128)
            max_fresh_pulls = 256
        fresh_pulled = 0
        for wave_target_fit in wave_targets:
            fitting_count = sum(1 for r in raw_iter if r.label_len <= rem)
            while fitting_count < wave_target_fit and fresh_pulled < max_fresh_pulls:
                nxt = (
                    raw_stream.next_fitting(rem, exact_rem=rem)
                    if isinstance(raw_stream, ProportionalRawMixer)
                    else _pull_fresh()
                )
                if nxt is None:
                    break
                raw_iter.append(nxt)
                fresh_pulled += 1
                if nxt.label_len <= rem:
                    fitting_count += 1
                    if nxt.label_len == rem:
                        break
            all_pending = list(raw_iter)
            # Scan newest-first and oldest-first windows so newly pulled fitting docs are ALWAYS tested!
            all_fit_idxs = [i for i, r in enumerate(all_pending) if r.label_len <= rem]
            if not all_fit_idxs:
                if raw_exhausted[0] or fresh_pulled >= max_fresh_pulls:
                    break
                continue
            # Check direct single-record exact match across ALL fitting candidates first (O(N)).
            exact_single = next((i for i in all_fit_idxs if all_pending[i].label_len == rem), None)
            chosen_orig_idxs: list[int] | None = None
            if exact_single is not None:
                chosen_orig_idxs = [exact_single]
            else:
                # Prioritize up to `window_limit` candidates (first half oldest + second half newest).
                if len(all_fit_idxs) <= window_limit:
                    cand_orig_idxs = all_fit_idxs
                else:
                    half = window_limit // 2
                    cand_orig_idxs = all_fit_idxs[:half] + all_fit_idxs[-(window_limit - half) :]
                fit_recs = [all_pending[i] for i in cand_orig_idxs]
                chosen_local = _find_exact_raw_subset_indices(fit_recs, rem)
                if chosen_local is None:
                    chosen_local = _find_hybrid_raw_plus_filler_indices(fit_recs, rem, filler_pool)
                if chosen_local is not None:
                    chosen_orig_idxs = [cand_orig_idxs[j] for j in chosen_local]
            if chosen_orig_idxs is not None:
                picked_orig = set(chosen_orig_idxs)
                picked = [all_pending[i] for i in chosen_orig_idxs]
                raw_iter.clear()
                for i, r in enumerate(all_pending):
                    if i not in picked_orig:
                        raw_iter.append(r)
                for rec in picked:
                    _write_one(rec)
                break
            if raw_exhausted[0] or fresh_pulled >= max_fresh_pulls:
                break

    # 4. Exact close of the remaining `rem` labels using real filler documents.
    if rem > 0:
        for frec in filler_pool.pop_exact(rem):
            _write_one(frec)
    if rem != 0:
        raise RuntimeError(f"Failed to fill exact raw gap; residual={rem}")
    return pos, docs_written


def pack_v5_block(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    *,
    root_dir: Path,
    subdir: str,
    block_id: int,
    updates: int,
    streams: int,
    seq_len: int,
    atomic_by_update: Mapping[int, Sequence[PackableRecord]],
    raw_stream: Iterable[PackableRecord],
    filler_records: Iterable[PackableRecord] | LengthIndexedFillerPool,
    byte_lengths: NDArray[np.uint16],
    tokenizer_sha256: str,
    byte_table_sha256: str,
    source_revision: str,
    provenance: str,
    deduplication: str,
    previous_manifest_sha256: str | None = None,
    eod_id: int = EOD_ID,
    pending_raw: deque[PackableRecord] | None = None,
    on_commit: Callable[[PackableRecord], None] | None = None,
    seen_atomic_parents: set[tuple[str, str]] | None = None,
) -> PackedBlockResult:
    """Pack one exact v5 `StridedBlockReader` shard with atomic structured placement.

    Plans structured reservations in effective update order `(update, stream)` with transactional
    filler reservation for any forced adjacent or last-update partial gap, transposes into disk
    order `(stream, update, offset)`, fills every inter-reservation gap with exact-length complete
    raw documents, verifies every invariant, and writes `train-{block_id:05d}.bin`.
    """
    if updates <= 0 or streams <= 0 or seq_len <= 0:
        raise ValueError("updates, streams, and seq_len must be positive")
    filler_pool = (
        filler_records
        if isinstance(filler_records, LengthIndexedFillerPool)
        else LengthIndexedFillerPool(filler_records)
    )

    # 1. Bin-pack atomic records per update into `seq_len`-bounded bundles so short structured
    #    records share streams tightly, leaving the remaining streams uninterrupted for long raw docs.
    avail_fill = filler_pool.available_lengths()
    min_fill_gap = (2 * avail_fill[0]) if avail_fill else 0
    bundled_by_update: dict[int, list[list[PackableRecord]]] = {}
    for u_idx in sorted(atomic_by_update.keys()):
        if not 0 <= u_idx < updates:
            raise ValueError(f"Atomic update index {u_idx} outside [0, {updates})")
        recs = atomic_by_update[u_idx]
        if len(recs) > streams:
            raise ValueError(f"Update {u_idx} has {len(recs)} atomic records > {streams} streams")
        for rec in recs:
            if not rec.atomic:
                raise ValueError("atomic_by_update must contain atomic=True records")
            if not 1 < rec.label_len <= seq_len:
                raise ValueError(
                    f"Atomic record {rec.parent_id} has label_len={rec.label_len} outside (1, {seq_len}]"
                )
        # First-Fit Decreasing into `seq_len`-bounded bundles that leave `0` or fillable tail gap.
        bins: list[list[PackableRecord]] = []
        bin_lens: list[int] = []
        for rec in sorted(recs, key=lambda r: -r.label_len):
            placed = False
            for b_i, cur_l in enumerate(bin_lens):
                new_l = cur_l + rec.label_len
                if new_l > seq_len:
                    continue
                rem_tail = seq_len - new_l
                if (
                    rem_tail == 0
                    or filler_pool.total_docs == 0
                    or rem_tail >= min_fill_gap
                    or filler_pool.can_exact_fill(rem_tail)
                ):
                    bins[b_i].append(rec)
                    bin_lens[b_i] = new_l
                    placed = True
                    break
            if not placed:
                bins.append([rec])
                bin_lens.append(rec.label_len)
        bundled_by_update[u_idx] = bins

    stream_reservations: list[dict[int, list[PackableRecord]]] = [{} for _ in range(streams)]
    last_partial_update: list[int] = [-2 for _ in range(streams)]
    reserved_between: dict[tuple[int, int], list[PackableRecord]] = {}
    reserved_tail: dict[int, list[PackableRecord]] = {}
    all_reserved: list[PackableRecord] = []
    # When bundles exceed stream count, pack them into the tight 2x non-adjacent lane bound
    # (`<= streams // 2`) so the remaining streams stay uninterrupted for long raw docs.
    total_bundles = sum(len(b) for b in bundled_by_update.values())
    half_streams = max(1, streams // 2)
    if total_bundles > streams:
        avg_bundles_per_u = total_bundles / float(max(1, updates))
        # Use 2x non-adjacent lanes when density fits within 25% of streams, and tighten to
        # `ceil(avg_bundles_per_u)` when denser so >=75% of streams stay uninterrupted for long raw.
        tight_cap = max(1, streams // 4, round(avg_bundles_per_u))
        pref_streams = min(half_streams, tight_cap, max(1, math.ceil(avg_bundles_per_u * 2.0)))
    else:
        pref_streams = half_streams
    overflow_streams = tuple(range(pref_streams, streams))
    rr_cursor = 0

    try:
        for u_idx in sorted(bundled_by_update.keys()):
            for bundle in bundled_by_update[u_idx]:
                bundle_len = sum(r.label_len for r in bundle)
                is_last_update = u_idx == updates - 1
                tail_gap = seq_len - bundle_len
                tail_closers: list[PackableRecord] | None = None
                if is_last_update and tail_gap > 0:
                    tail_closers = filler_pool.reserve_exact(tail_gap)
                    if tail_closers is None:
                        raise RuntimeError(
                            f"Last-update partial atomic record {bundle[0].parent_id} (tail_gap={tail_gap}) "
                            + "cannot be closed cleanly by filler pool; schedule on an earlier update"
                        )
                    all_reserved.extend(tail_closers)

                pref_order = [
                    (rr_cursor + offset) % pref_streams for offset in range(pref_streams)
                ]
                lane_groups = (
                    (pref_order, list(overflow_streams))
                    if total_bundles > streams
                    else (pref_order + list(overflow_streams),)
                )
                chosen_s: int | None = None
                for lane_group in lane_groups:
                    for s in lane_group:
                        if u_idx in stream_reservations[s]:
                            continue
                        if last_partial_update[s] == u_idx - 1:
                            continue
                        chosen_s = s
                        break
                    if chosen_s is not None:
                        break
                    # Fallback: prefer adjacent slot with smallest filler gap inside this lane group.
                    adj_cands: list[tuple[int, int, int]] = []
                    for order_i, s in enumerate(lane_group):
                        if u_idx in stream_reservations[s]:
                            continue
                        prev_bundle = stream_reservations[s].get(u_idx - 1)
                        adj_g = (
                            (seq_len - sum(r.label_len for r in prev_bundle))
                            if prev_bundle is not None
                            else 0
                        )
                        adj_cands.append((adj_g, order_i, s))
                    adj_cands.sort()
                    for adj_gap, _, s in adj_cands:
                        if 0 < adj_gap <= 1_024:
                            closers = filler_pool.reserve_exact(adj_gap)
                            if closers is None:
                                continue
                            reserved_between[(s, u_idx)] = closers
                            all_reserved.extend(closers)
                        elif adj_gap > 1_024 and not filler_pool.can_exact_fill(adj_gap):
                            continue
                        chosen_s = s
                        break
                    if chosen_s is not None:
                        break
                if chosen_s is None:
                    raise RuntimeError(
                        f"Unable to place atomic record {bundle[0].parent_id} at update {u_idx} without gap conflict"
                    )
                if chosen_s < pref_streams:
                    rr_cursor = (chosen_s + 1) % pref_streams
                stream_reservations[chosen_s][u_idx] = bundle
                if tail_closers is not None:
                    reserved_tail[chosen_s] = tail_closers
                if bundle_len < seq_len:
                    last_partial_update[chosen_s] = u_idx
    except Exception:
        if all_reserved:
            filler_pool.release(all_reserved)
        raise

    # 2. Transpose into disk order `(stream, update, offset)` with unscored seed `0` at index 0.
    scored_targets = updates * streams * seq_len
    stored_ids = scored_targets + 1
    buf: NDArray[np.uint16] = np.empty(stored_ids, dtype="<u2")
    buf[0] = eod_id
    targets_by_source: dict[str, int] = {}
    update_source_targets: list[dict[str, int]] = [{} for _ in range(updates)]
    placements: list[AtomicPlacement] = []
    raw_iter_obj = iter(raw_stream)
    raw_buf: deque[PackableRecord] = pending_raw if pending_raw is not None else deque()
    raw_exhausted = [False]
    stride = updates * seq_len
    total_docs = 0
    replay_targets = 0
    local_seen_parents: set[tuple[str, str]] = (
        seen_atomic_parents if seen_atomic_parents is not None else set()
    )

    for s in range(streams):
        stream_start = 1 + s * stride
        stream_end = stream_start + stride
        pos = stream_start
        for u_idx in sorted(stream_reservations[s].keys()):
            bundle = stream_reservations[s][u_idx]
            target_pos = stream_start + u_idx * seq_len
            gap = target_pos - pos
            if gap > 0:
                pre_reserved = reserved_between.pop((s, u_idx), None)
                if pre_reserved is not None:
                    for frec in pre_reserved:
                        pos = _append_record(
                            buf,
                            pos,
                            frec,
                            targets_by_source,
                            eod_id=eod_id,
                            on_commit=on_commit,
                            update_source_targets=update_source_targets,
                            stream_start=stream_start,
                            seq_len=seq_len,
                        )
                        total_docs += 1
                else:
                    pos, n_docs = _fill_raw_gap(
                        buf,
                        pos,
                        gap,
                        raw_buf,
                        raw_iter_obj,
                        raw_exhausted,
                        filler_pool,
                        targets_by_source,
                        seq_len=seq_len,
                        eod_id=eod_id,
                        on_commit=on_commit,
                        update_source_targets=update_source_targets,
                        stream_start=stream_start,
                    )
                    total_docs += n_docs
            if pos != target_pos:
                raise RuntimeError(f"Internal alignment error: pos={pos} != target_pos={target_pos}")
            for rec in bundle:
                placements.append(
                    AtomicPlacement(
                        block_id=block_id,
                        update_idx=u_idx,
                        stream_idx=s,
                        global_label_pos=pos,
                        label_len=rec.label_len,
                        source=rec.source,
                        parent_id=rec.parent_id,
                        kind=rec.kind,
                    )
                )
                pos = _append_record(
                    buf,
                    pos,
                    rec,
                    targets_by_source,
                    eod_id=eod_id,
                    on_commit=on_commit,
                    update_source_targets=update_source_targets,
                    stream_start=stream_start,
                    seq_len=seq_len,
                )
                total_docs += 1
        # Close stream cleanly on EOD at `stream_end - 1`.
        tail_gap = stream_end - pos
        if tail_gap > 0:
            pre_tail = reserved_tail.pop(s, None)
            if pre_tail is not None:
                for frec in pre_tail:
                    pos = _append_record(
                        buf,
                        pos,
                        frec,
                        targets_by_source,
                        eod_id=eod_id,
                        on_commit=on_commit,
                        update_source_targets=update_source_targets,
                        stream_start=stream_start,
                        seq_len=seq_len,
                    )
                    total_docs += 1
            else:
                pos, n_docs = _fill_raw_gap(
                    buf,
                    pos,
                    tail_gap,
                    raw_buf,
                    raw_iter_obj,
                    raw_exhausted,
                    filler_pool,
                    targets_by_source,
                    seq_len=seq_len,
                    eod_id=eod_id,
                    on_commit=on_commit,
                    update_source_targets=update_source_targets,
                    stream_start=stream_start,
                )
                total_docs += n_docs
        if pos != stream_end:
            raise RuntimeError(f"Stream {s} ended at {pos}, expected {stream_end}")

    # 2b. Compute exact replay counts per update in strict update-major reader order `(u_idx, stream_idx)`.
    replay_by_u = [0] * updates
    for pl in sorted(placements, key=lambda p: (p.update_idx, p.stream_idx)):
        parent_key = (pl.source, pl.parent_id)
        if parent_key in local_seen_parents:
            replay_by_u[pl.update_idx] += pl.label_len
            replay_targets += pl.label_len
        else:
            local_seen_parents.add(parent_key)

    # 3. Verify and materialize binary shard.
    rel = f"{subdir}/train-{block_id:05d}.bin"
    verify_atomic_block_invariants(
        buf,
        updates=updates,
        streams=streams,
        seq_len=seq_len,
        placements=placements,
        eod_id=eod_id,
    )
    (root_dir / subdir).mkdir(parents=True, exist_ok=True)
    out_path = root_dir / rel
    raw_bytes = memoryview(buf).cast("B")
    _ = out_path.write_bytes(raw_bytes)
    binary_sha = hashlib.sha256(raw_bytes).hexdigest()
    labels = buf[1:]
    utf8_bytes = int(np.sum(byte_lengths[labels], dtype=np.int64))
    control_ids = int(np.sum(labels < NUM_V5_SPECIAL_TOKENS, dtype=np.int64))
    payload_ids = scored_targets - control_ids

    rec = SotaShardRecord(
        block_id=block_id,
        filename=rel,
        binary_sha256=binary_sha,
        tokenizer_sha256=tokenizer_sha256,
        byte_table_sha256=byte_table_sha256,
        source_revision=source_revision,
        document_provenance=provenance,
        deduplication=deduplication,
        previous_manifest_sha256=previous_manifest_sha256,
        token_count=stored_ids,
        utf8_bytes=utf8_bytes,
        num_docs=total_docs,
        streams=streams,
        seq_len=seq_len,
    )
    return PackedBlockResult(
        record=rec,
        stored_ids=stored_ids,
        scored_targets=scored_targets,
        seed_ids=1,
        control_ids=control_ids,
        payload_ids=payload_ids,
        targets_by_source=targets_by_source,
        placements=tuple(placements),
        replay_targets=replay_targets,
        replay_labels_by_update=tuple(replay_by_u),
        targets_by_source_by_update=tuple(update_source_targets),
    )


def write_v5_blocks_manifest(
    root_dir: Path,
    subdir: str,
    block_results: Sequence[PackedBlockResult],
) -> str:
    """Write `blocks.json` compatible with `StridedBlockReader` plus v5 target/seed/replay accounting."""
    payload = [
        {
            "block_id": r.record.block_id,
            "filename": r.record.filename,
            "binary_sha256": r.record.binary_sha256,
            "tokenizer_sha256": r.record.tokenizer_sha256,
            "byte_table_sha256": r.record.byte_table_sha256,
            "source_revision": r.record.source_revision,
            "document_provenance": r.record.document_provenance,
            "deduplication": r.record.deduplication,
            "previous_manifest_sha256": r.record.previous_manifest_sha256,
            "token_count": r.record.token_count,
            "stored_ids": r.stored_ids,
            "scored_targets": r.scored_targets,
            "seed_ids": r.seed_ids,
            "control_ids": r.control_ids,
            "payload_ids": r.payload_ids,
            "replay_targets": r.replay_targets,
            "unique_targets": r.scored_targets - r.replay_targets,
            "replay_by_update": {
                str(u): cnt for u, cnt in enumerate(r.replay_labels_by_update) if cnt > 0
            },
            "utf8_bytes": r.record.utf8_bytes,
            "num_docs": r.record.num_docs,
            "streams": r.record.streams,
            "seq_len": r.record.seq_len,
            "reader_version": r.record.reader_version,
            "manifest_sha256": r.record.manifest_sha256(),
            "targets_by_source": r.targets_by_source,
            "atomic_placements": len(r.placements),
        }
        for r in block_results
    ]
    return atomic_write_json(root_dir / subdir / "blocks.json", payload)


@final
class _NextFreeSlot:
    """Disjoint-set next-available-index structure for O(α(U)) amortized free-slot lookup."""

    def __init__(self, n: int) -> None:
        self.n = n
        self._parent = list(range(n + 1))

    def find(self, idx: int) -> int:
        p = self._parent
        cur = idx
        while cur < self.n and p[cur] != cur:
            cur = p[cur]
        while idx != cur:
            nxt = p[idx]
            p[idx] = cur
            idx = nxt
        return cur

    def mark_full(self, idx: int) -> None:
        self._parent[idx] = self.find(idx + 1)


def schedule_atomic_updates_with_report(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    records_by_source: Mapping[str, Sequence[PackableRecord]],
    *,
    total_updates: int,
    streams: int,
    updates_per_block: int | None = None,
    seq_len: int | None = None,
    budget_by_source: Mapping[str, int] | None = None,
    max_uses_by_source: Mapping[str, int] | None = None,
    global_parent_uses: dict[tuple[str, str], int] | None = None,
    seed: int = 42,
    saturate_on_overflow: bool = False,
) -> tuple[dict[int, list[PackableRecord]], AtomicScheduleReport]:
    """Deterministically spread structured records across `total_updates` in O(N log U) time.

    Enforces:
      - Zero-budget or omitted sources when `budget_by_source` is supplied receive ZERO placements.
      - Partial atomic records (`label_len < seq_len`, or all records when `seq_len` is omitted)
        are NEVER scheduled on the final update of any block (`(u + 1) % updates_per_block == 0`)
        or the final update of the phase (`total_updates - 1`).
      - Optional cross-phase `global_parent_uses` ledger enforces `max_uses` globally across
        `main`, `extension`, and `long_extension`.
      - Uses precomputed candidate arrays + `bisect_left` + `_NextFreeSlot` union-find so
        production-scale scheduling (`500k+` FIM records across `288k` updates) completes in <1s.
    """
    if total_updates < 1:
        raise ValueError("total_updates must be >= 1")
    if updates_per_block is not None and updates_per_block < 1:
        raise ValueError("updates_per_block must be >= 1")

    def _is_block_last(u: int) -> bool:
        if u == total_updates - 1:
            return True
        return updates_per_block is not None and (u + 1) % updates_per_block == 0

    safe_partial_updates = [u for u in range(total_updates) if not _is_block_last(u)]
    all_updates = list(range(total_updates))
    safe_idx_of_u: dict[int, int] = {u: i for i, u in enumerate(safe_partial_updates)}
    all_free = _NextFreeSlot(len(all_updates))
    safe_free = _NextFreeSlot(len(safe_partial_updates))

    out: dict[int, list[PackableRecord]] = {}
    occ_count = [0] * total_updates
    unique_labels_by_src: dict[str, int] = {}
    replay_labels_by_src: dict[str, int] = {}
    total_labels_by_src: dict[str, int] = {}
    placed_count_by_src: dict[str, int] = {}
    parent_ledger: dict[tuple[str, str], int] = (
        global_parent_uses if global_parent_uses is not None else {}
    )

    def _place_in_pool(
        rec: PackableRecord,
        src: str,
        ideal_offset: int,
        min_u: int = 0,
    ) -> int | None:
        is_full = seq_len is not None and rec.label_len == seq_len
        cands = all_updates if is_full else safe_partial_updates
        free = all_free if is_full else safe_free
        n_c = len(cands)
        if n_c == 0:
            raise RuntimeError(
                f"No safe non-boundary update available for partial atomic record {rec.parent_id} "
                + f"(total_updates={total_updates}, updates_per_block={updates_per_block})"
            )
        lo = 0 if min_u <= 0 else bisect.bisect_left(cands, min_u)
        if lo >= n_c:
            return None
        avail_span = n_c - lo
        start = lo + max(0, min(avail_span - 1, ideal_offset))
        pos = free.find(start)
        if pos >= n_c:
            pos = free.find(lo)
            if pos >= start or pos >= n_c:
                if min_u > 0 or saturate_on_overflow:
                    return None
                raise RuntimeError(f"Atomic schedule overflow for source {src}")
        u = cands[pos]
        out.setdefault(u, []).append(rec)
        occ_count[u] += 1
        if occ_count[u] >= streams:
            all_free.mark_full(u)
            s_i = safe_idx_of_u.get(u)
            if s_i is not None:
                safe_free.mark_full(s_i)
        return u

    for src in sorted(records_by_source.keys()):
        recs = list(records_by_source[src])
        if not recs:
            continue
        max_uses = 1 if max_uses_by_source is None else max_uses_by_source.get(src, 1)
        if max_uses not in {1, 2}:
            raise ValueError(f"max_uses for {src} must be 1 or 2, got {max_uses}")
        if budget_by_source is not None:
            # Absent or zero budget means ZERO placements (NEVER unrestricted!).
            src_budget: int | None = int(budget_by_source.get(src, 0))
            if src_budget < 0:
                raise ValueError(f"Negative atomic budget {src_budget} for source {src!r}")
            if src_budget == 0:
                continue
        else:
            src_budget = None

        eligible_recs = [r for r in recs if parent_ledger.get((src, r.parent_id), 0) < max_uses]
        if not eligible_recs:
            continue

        pass1 = sorted(
            eligible_recs,
            key=lambda r: hashlib.blake2b(
                f"{seed}:p1:{src}:{r.parent_id}".encode("utf-8"), digest_size=8
            ).digest(),
        )
        selected_p1: list[PackableRecord] = []
        p1_labels = 0
        for rec in pass1:
            if src_budget is not None and p1_labels + rec.label_len > src_budget:
                continue
            selected_p1.append(rec)
            p1_labels += rec.label_len
            if src_budget is not None and p1_labels >= src_budget:
                break

        if not selected_p1:
            continue

        first_update: dict[str, int] = {}
        u_labels = 0
        r_labels = 0
        placed_n = 0
        n1 = len(selected_p1)
        min_sep = max(1, total_updates // 4)
        needs_pass2 = max_uses == 2 and (src_budget is None or p1_labels < src_budget)
        for idx, rec in enumerate(selected_p1):
            is_full = seq_len is not None and rec.label_len == seq_len
            cands_p1 = all_updates if is_full else safe_partial_updates
            # When Pass 2 replay is needed, spread Pass 1 over `[0, total_updates - min_sep)` so
            # every Pass-1 placement retains a valid `>= 25%`-separated Pass-2 slot.
            if needs_pass2:
                p1_end = bisect.bisect_right(cands_p1, max(0, total_updates - 1 - min_sep))
                p1_span = max(1, p1_end)
            else:
                p1_span = max(1, len(cands_p1))
            ideal = int(((idx + 0.5) * p1_span) / n1)
            placed_u = _place_in_pool(rec, src, ideal)
            if placed_u is not None:
                pkey = (src, rec.parent_id)
                prior = parent_ledger.get(pkey, 0)
                parent_ledger[pkey] = prior + 1
                first_update[rec.parent_id] = placed_u
                if prior == 0:
                    u_labels += rec.label_len
                else:
                    r_labels += rec.label_len
                placed_n += 1

        # Pass 2 runs ONLY if `max_uses == 2` and (budget is None OR remaining deficit > 0).
        rem_budget = None if src_budget is None else (src_budget - (u_labels + r_labels))
        if max_uses == 2 and (rem_budget is None or rem_budget > 0):
            pass2 = sorted(
                (r for r in selected_p1 if parent_ledger.get((src, r.parent_id), 0) < max_uses),
                key=lambda r: hashlib.blake2b(
                    f"{seed}:p2:{src}:{r.parent_id}".encode("utf-8"), digest_size=8
                ).digest(),
            )
            n2 = max(1, len(pass2))
            for idx, rec in enumerate(pass2):
                if rem_budget is not None and rec.label_len > rem_budget:
                    continue
                p1_u = first_update.get(rec.parent_id)
                if p1_u is None:
                    continue
                min_u = p1_u + min_sep
                is_full = seq_len is not None and rec.label_len == seq_len
                cands = all_updates if is_full else safe_partial_updates
                lo = bisect.bisect_left(cands, min_u)
                if lo >= len(cands):
                    continue
                ideal = int(((idx + 0.5) * (len(cands) - lo)) / n2)
                placed_u = _place_in_pool(rec, src, ideal, min_u=min_u)
                if placed_u is not None:
                    pkey = (src, rec.parent_id)
                    parent_ledger[pkey] = parent_ledger.get(pkey, 0) + 1
                    r_labels += rec.label_len
                    placed_n += 1
                    if rem_budget is not None:
                        rem_budget -= rec.label_len
                        if rem_budget <= 0:
                            break

        unique_labels_by_src[src] = u_labels
        replay_labels_by_src[src] = r_labels
        total_labels_by_src[src] = u_labels + r_labels
        placed_count_by_src[src] = placed_n

    report = AtomicScheduleReport(
        unique_labels_by_source=unique_labels_by_src,
        replay_labels_by_source=replay_labels_by_src,
        total_labels_by_source=total_labels_by_src,
        placed_count_by_source=placed_count_by_src,
        total_unique_labels=sum(unique_labels_by_src.values()),
        total_replay_labels=sum(replay_labels_by_src.values()),
    )
    return out, report


def compute_schedulable_atomic_capacity(
    records_by_source: Mapping[str, Sequence[PackableRecord]],
    *,
    total_updates: int,
    streams: int,
    updates_per_block: int | None = None,
    seq_len: int | None = None,
    max_uses_by_source: Mapping[str, int] | None = None,
    global_parent_uses: Mapping[tuple[str, str], int] | None = None,
    budget_by_source: Mapping[str, int] | None = None,
    joint: bool = False,
    seed: int = 42,
) -> dict[str, int]:
    """Compute exact schedulable target capacity per atomic source under real separation & exposure caps.

    Runs `schedule_atomic_updates_with_report` on a snapshot of `global_parent_uses` with
    `saturate_on_overflow=True` so surplus inventory saturates cleanly at available update/stream
    slots instead of crashing (`NEW-P0-1`), and NEVER credits theoretical double exposure that
    separation or block-boundary safety cannot actually place (`P1-E`).

    When `joint=True`, all sources compete simultaneously for the phase's shared `(update, stream)`
    slots under `budget_by_source` (if provided).
    """
    if not records_by_source:
        return {}
    if joint:
        ledger_copy = dict(global_parent_uses) if global_parent_uses is not None else None
        _sched, rep = schedule_atomic_updates_with_report(
            records_by_source,
            total_updates=total_updates,
            streams=streams,
            updates_per_block=updates_per_block,
            seq_len=seq_len,
            budget_by_source=budget_by_source,
            max_uses_by_source=max_uses_by_source,
            global_parent_uses=ledger_copy,
            seed=seed,
            saturate_on_overflow=True,
        )
        return {src: rep.total_labels_by_source.get(src, 0) for src in sorted(records_by_source.keys())}

    out: dict[str, int] = {}
    for src in sorted(records_by_source.keys()):
        recs = records_by_source[src]
        if not recs:
            out[src] = 0
            continue
        ledger_copy = dict(global_parent_uses) if global_parent_uses is not None else None
        max_map = (
            {src: max_uses_by_source[src]}
            if max_uses_by_source is not None and src in max_uses_by_source
            else None
        )
        src_bud = (
            {src: budget_by_source[src]}
            if budget_by_source is not None and src in budget_by_source
            else None
        )
        _sched, rep = schedule_atomic_updates_with_report(
            {src: recs},
            total_updates=total_updates,
            streams=streams,
            updates_per_block=updates_per_block,
            seq_len=seq_len,
            budget_by_source=src_bud,
            max_uses_by_source=max_map,
            global_parent_uses=ledger_copy,
            seed=seed,
            saturate_on_overflow=True,
        )
        out[src] = rep.total_labels_by_source.get(src, 0)
    return out


def schedule_atomic_updates(
    records_by_source: Mapping[str, Sequence[PackableRecord]],
    *,
    total_updates: int,
    streams: int,
    updates_per_block: int | None = None,
    seq_len: int | None = None,
    budget_by_source: Mapping[str, int] | None = None,
    max_uses_by_source: Mapping[str, int] | None = None,
    global_parent_uses: dict[tuple[str, str], int] | None = None,
    seed: int = 42,
) -> dict[int, list[PackableRecord]]:
    """Deterministically spread structured records across `total_updates` respecting block boundaries."""
    schedule, _ = schedule_atomic_updates_with_report(
        records_by_source,
        total_updates=total_updates,
        streams=streams,
        updates_per_block=updates_per_block,
        seq_len=seq_len,
        budget_by_source=budget_by_source,
        max_uses_by_source=max_uses_by_source,
        global_parent_uses=global_parent_uses,
        seed=seed,
    )
    return schedule


def stable_pack_digest(obj: object) -> str:
    """Compute a full 64-hex SHA-256 over a canonical JSON manifest payload."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
