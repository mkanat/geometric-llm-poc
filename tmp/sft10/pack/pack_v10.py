"""Pack a frozen V10 SQLite selection into one exact pass of complete updates."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import random
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
from typing import BinaryIO

import numpy as np

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    IM_START_ID,
    NUM_V5_SPECIAL_TOKENS,
    PAD_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    TOOL_RESP_CLOSE_ID,
    TOOL_RESP_OPEN_ID,
    TOOLS_CLOSE_ID,
    TOOLS_OPEN_ID,
    V5_SPECIAL_TOKENS,
    ChatConversation,
    ChatTurn,
    _parse_strict_unique_json,
    encode_literal,
)
from aro.data.posttrain_data import (
    BucketStats,
    PostTrainManifest,
    build_receipt_digest,
    publish_complete_marker,
    verify_build_with_sha,
    verify_exclusion_payload,
)
from aro.data.posttrain_sources import is_concise_code_conversation
from aro.data.scaling_corpus import atomic_write_json, load_verified_tokenizer, sha256_file, token_id_byte_table

BUILD_ID = "pt_cd2_v10"
LENGTH = 2048
ROW_LENGTH = LENGTH + 1
WINDOWS_PER_UPDATE = 32
SEED = 42
TOKENIZER_SHA256 = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
V9_EXCLUSIONS_SHA256 = "423d0e2066c04c083101a9f64c51cd685a96c703b495af9de23394d4530f95bf"
V9_BUILD = Path("tmp/sft9/release/r06b/posttrain/data/pt_cd2_v9_trial_01")
ROOT = Path("tmp/sft10")
EOD_BYTES = pack("<H", EOD_ID)
PAD_BYTES = pack("<H", PAD_ID)
JSON_HASH_RE = re.compile(r"[a-f0-9]{64}")


def json_line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


@dataclass(frozen=True, slots=True)
class Record:
    offset: int
    length: int
    row_id: str
    domain: str
    source: str
    score: int

    @property
    def needed(self) -> int:
        return self.length + 1


@dataclass(slots=True)
class Totals:
    rows_by_domain: Counter[str] = field(default_factory=Counter)
    rows_by_source: Counter[str] = field(default_factory=Counter)
    rows_by_version: Counter[str] = field(default_factory=Counter)
    scored_by_domain: Counter[str] = field(default_factory=Counter)
    scored_by_source: Counter[str] = field(default_factory=Counter)
    scored_by_version: Counter[str] = field(default_factory=Counter)
    local_records: int = 0
    closed_tool_scored: int = 0
    think_scored: int = 0
    concise_python_scored: int = 0
    body_tokens: int = 0


@dataclass(frozen=True, slots=True)
class WireResult:
    think_scored: int
    closed_tool: bool
    concise_python: bool
    first_action: int


class WireValidator:
    """Check chat-v5 roles, control boundaries, token range, and the original action mask."""

    def __init__(self, tokenizer_path: Path, classify_concise: bool):
        tokenizer = load_verified_tokenizer(
            tokenizer_path,
            expected_sha256=TOKENIZER_SHA256,
            expected_eod_id=EOD_ID,
            expected_special_tokens=V5_SPECIAL_TOKENS,
        )
        self.byte_table = token_id_byte_table(tokenizer)
        if not all(self.byte_table[NUM_V5_SPECIAL_TOKENS:]):
            raise ValueError("The pinned tokenizer has a nonliteral ID in its literal range")
        self.classify_concise = classify_concise
        self.headers = {
            role: np.asarray((IM_START_ID, *encode_literal(tokenizer, role + "\n")), dtype="<u2").tobytes()
            for role in ("system", "user", "assistant", "tool")
        }
        self.separator = np.asarray(encode_literal(tokenizer, "\n"), dtype="<u2").tobytes()
        self.assistant_header = tuple(np.frombuffer(self.headers["assistant"], dtype="<u2").tolist())
        self.no_action = bytes(ROW_LENGTH)
        self.action = b"\x01" * ROW_LENGTH

    def validate(self, tokens: bytes, mask: bytes, domain: str) -> WireResult:
        ids = np.frombuffer(tokens, dtype="<u2")
        if int(ids.max()) >= len(self.byte_table):
            raise ValueError("Token ID exceeds the frozen B01 vocabulary")
        positions = np.flatnonzero(ids < NUM_V5_SPECIAL_TOKENS)
        controls = list(zip(positions.tolist(), ids[positions].tolist(), strict=True))
        if not controls or controls[0] != (0, IM_START_ID) or controls[-1] != (len(ids) - 1, IM_END_ID):
            raise ValueError("Missing initial or final chat boundary")

        cursor = 0
        start = 0
        turn_count = 0
        previous_role = ""
        first_user = False
        declared_tools: set[str] = set()
        pending_calls: list[tuple[str, str]] = []
        seen_tool = False
        first_action = -1
        think_scored = 0
        final_has_think = False
        final_start = 0

        while cursor < len(controls):
            if controls[cursor] != (start, IM_START_ID):
                raise ValueError("Unexpected chat boundary")
            role = next((role for role, header in self.headers.items() if tokens.startswith(header, start * 2)), None)
            if role is None:
                raise ValueError("Unrecognized chat role header")
            cursor += 1
            body_start = start + len(self.headers[role]) // 2
            end_cursor = cursor
            while end_cursor < len(controls) and controls[end_cursor][1] not in (IM_START_ID, IM_END_ID):
                end_cursor += 1
            if end_cursor >= len(controls) or controls[end_cursor][1] != IM_END_ID:
                raise ValueError("Unclosed chat turn")
            end = controls[end_cursor][0]
            if end <= body_start:
                raise ValueError("Empty chat turn")
            body_controls = controls[cursor:end_cursor]

            if role == "system":
                if turn_count:
                    raise ValueError("System turn must come first")
                if body_controls:
                    if (
                        [token for _, token in body_controls] != [TOOLS_OPEN_ID, TOOLS_CLOSE_ID]
                        or body_controls[1][0] != end - 1
                        or body_controls[1][0] <= body_controls[0][0] + 1
                    ):
                        raise ValueError("Malformed system tool declarations")
                    declared_tools = self._tool_declarations(ids, body_controls[0][0] + 1, body_controls[1][0])
            elif not first_user:
                if role != "user":
                    raise ValueError("First non-system turn must be user")
                first_user = True
            if role == "user" and body_controls:
                raise ValueError("User turn contains a reserved control token")
            if previous_role == "tool" and role != "assistant":
                raise ValueError("Tool results must be followed by an assistant turn")
            if pending_calls and role != "tool":
                raise ValueError("Tool call must be followed by tool results")
            if role == "tool":
                if not pending_calls:
                    raise ValueError("Unexpected tool turn")
                responses = self._tool_references(
                    ids, body_controls, body_start, end, TOOL_RESP_OPEN_ID, TOOL_RESP_CLOSE_ID,
                )
                if responses != pending_calls:
                    raise ValueError("Tool results do not match the preceding calls in order")
                pending_calls = []
                seen_tool = True

            if role == "assistant":
                if first_action < 0:
                    first_action = body_start
                header_mask = mask[start:body_start]
                payload_mask = mask[body_start:end + 1]
                if header_mask != self.no_action[:len(header_mask)] or payload_mask != self.action[:len(payload_mask)]:
                    raise ValueError("Assistant action mask does not cover exactly payload and assistant IM_END")
                final_start = body_start
                final_has_think = bool(body_controls and body_controls[0][1] == THINK_OPEN_ID)
                if final_has_think:
                    if (
                        len(body_controls) < 2
                        or body_controls[0][0] != body_start
                        or body_controls[1][1] != THINK_CLOSE_ID
                        or body_controls[1][0] <= body_start + 1
                        or body_controls[1][0] >= end - 1
                    ):
                        raise ValueError("Malformed assistant think span")
                    think_scored += body_controls[1][0] - body_start + 1
                    body_start = body_controls[1][0] + 1
                    body_controls = body_controls[2:]
                if body_controls:
                    if not declared_tools:
                        raise ValueError("Assistant call without a system tool declaration")
                    pending_calls = self._tool_references(
                        ids, body_controls, body_start, end, TOOL_CALL_OPEN_ID, TOOL_CALL_CLOSE_ID,
                    )
                    if any(name not in declared_tools for _, name in pending_calls):
                        raise ValueError("Assistant called an undeclared tool")
            elif mask[start:end + 1] != self.no_action[:end + 1 - start]:
                raise ValueError("System, user, or tool turn contains scored positions")

            start = end + 1
            if start < len(ids):
                next_start = start + len(self.separator) // 2
                sep_mask = mask[start:next_start]
                if tokens[start * 2:next_start * 2] != self.separator or sep_mask != self.no_action[:len(sep_mask)]:
                    raise ValueError("Invalid or scored inter-turn separator")
                start = next_start
            previous_role = role
            turn_count += 1
            cursor = end_cursor + 1
        if start != len(ids) or previous_role != "assistant" or first_action < 0:
            raise ValueError("Chat must end after a scored assistant turn")

        concise = False
        if self.classify_concise and domain == "code" and not final_has_think and not pending_calls:
            literal = b"".join(self.byte_table[token] for token in ids[final_start:-1].tolist()).decode("utf-8")
            conversation = ChatConversation((ChatTurn("user", "Code request"), ChatTurn("assistant", literal)))
            concise = is_concise_code_conversation(conversation)
        return WireResult(think_scored, seen_tool and not pending_calls, concise, first_action)

    def _decode_json(self, ids: np.ndarray, start: int, end: int) -> object:
        literal = b"".join(self.byte_table[token] for token in ids[start:end].tolist()).decode("utf-8")
        return _parse_strict_unique_json(literal)

    def _tool_declarations(self, ids: np.ndarray, start: int, end: int) -> set[str]:
        declarations = self._decode_json(ids, start, end)
        if not isinstance(declarations, list) or not declarations:
            raise ValueError("Expected a nonempty system tool declaration list")
        names: set[str] = set()
        for entry in declarations:
            if not isinstance(entry, dict) or entry.get("type") != "function" or not isinstance(entry.get("function"), dict):
                raise ValueError("Malformed system tool declaration")
            name = entry["function"].get("name")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("Missing or duplicate system tool name")
            names.add(name)
        return names

    def _tool_references(
        self,
        ids: np.ndarray,
        controls: list[tuple[int, int]],
        start: int,
        end: int,
        open_id: int,
        close_id: int,
    ) -> list[tuple[str, str]]:
        if not controls or len(controls) % 2:
            raise ValueError("Expected paired tool control tokens")
        references = []
        payload_key = "arguments" if open_id == TOOL_CALL_OPEN_ID else "content"
        for (left, open_token), (right, close_token) in zip(controls[::2], controls[1::2], strict=True):
            if left != start or right <= left + 1 or (open_token, close_token) != (open_id, close_id):
                raise ValueError("Malformed tool payload boundary")
            payload = self._decode_json(ids, left + 1, right)
            if not isinstance(payload, dict) or set(payload) != {"id", "name", payload_key}:
                raise ValueError("Malformed tool payload envelope")
            call_id, name = payload["id"], payload["name"]
            if not isinstance(call_id, str) or not call_id.strip() or not isinstance(name, str) or not name.strip():
                raise ValueError("Missing tool call ID or name")
            if open_id == TOOL_CALL_OPEN_ID and not isinstance(payload[payload_key], dict):
                raise ValueError("Tool arguments must form a JSON object")
            references.append((call_id, name))
            start = right + 1
        if start != end:
            raise ValueError("Unexpected text after structured tool payload")
        return references


@dataclass(frozen=True, slots=True)
class Selection:
    records: list[Record]
    totals: Totals
    digest: str


def scan_selection(database: Path, spool: BinaryIO, validator: WireValidator) -> Selection:
    """Validate the read snapshot and spool the exact wires with one sequential scan."""
    records: list[Record] = []
    seen_row_ids: set[str] = set()
    seen_wires: set[bytes] = set()
    totals = Totals()
    digest = hashlib.sha256()
    byte_offset = 0
    last_idx: int | None = None
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA cache_size=-32768")
        connection.execute("BEGIN")
        rows = connection.execute(
            "SELECT idx, version, row_id, domain, source, score, wire, prompt, tokens, mask FROM selected ORDER BY idx"
        )
        for idx, version, row_id, domain, source, score, wire, prompt, tokens, mask in rows:
            try:
                if not all(isinstance(name, str) and name.strip() for name in (version, row_id, domain, source)):
                    raise ValueError("Missing or invalid version, row identity, domain, or source")
                if type(idx) is not int or (last_idx is not None and idx <= last_idx):
                    raise ValueError("Selection indices must be unique ordered integers")
                if row_id in seen_row_ids:
                    raise ValueError("Duplicate row identity")
                if not all(isinstance(blob, bytes) for blob in (wire, prompt, tokens, mask)):
                    raise ValueError("Selection wire columns must be BLOBs")
                if len(wire) != 32 or len(prompt) != 32:
                    raise ValueError("Selection identity digests must be 32 bytes")
                if wire in seen_wires:
                    raise ValueError("Duplicate complete wire")
                if not 0 < len(mask) < LENGTH or len(tokens) != 2 * len(mask):
                    raise ValueError("Record exceeds L2048 capacity or token and mask lengths disagree")
                if type(score) is not int or score <= 0 or score != mask.count(1):
                    raise ValueError("Selection score differs from the record mask")

                wire_bytes = tokens + mask
                if hashlib.sha256(wire_bytes).digest() != wire:
                    raise ValueError("Selection wire digest does not bind tokens and mask")
                check = validator.validate(tokens, mask, domain)
                if hashlib.sha256(tokens[:check.first_action * 2]).digest() != prompt:
                    raise ValueError("Selection prompt digest does not bind the complete prefix")

                spool.write(wire_bytes)
                domain, source = sys.intern(domain), sys.intern(source)
                records.append(Record(byte_offset, len(mask), row_id, domain, source, score))
                byte_offset += len(wire_bytes)
                digest.update(json_line([idx, version, row_id, domain, source, score, wire.hex(), prompt.hex()]))
                seen_row_ids.add(row_id)
                seen_wires.add(wire)
                last_idx = idx
                totals.rows_by_domain[domain] += 1
                totals.rows_by_source[source] += 1
                totals.rows_by_version[version] += 1
                totals.scored_by_domain[domain] += score
                totals.scored_by_source[source] += score
                totals.scored_by_version[version] += score
                totals.local_records += source == "local" or source.startswith("local_")
                totals.closed_tool_scored += score if domain == "tools" and check.closed_tool else 0
                totals.think_scored += check.think_scored
                totals.concise_python_scored += score if check.concise_python else 0
                totals.body_tokens += len(mask)
            except (ValueError, TypeError, RecursionError) as exc:
                raise ValueError(f"Invalid selected row at idx {idx!r} ({row_id!r}): {exc}") from exc
            if len(records) % 100_000 == 0:
                print(f"Validated {len(records):,} selected rows", flush=True)
    spool.flush()
    if len(records) < WINDOWS_PER_UPDATE:
        raise ValueError(f"At least {WINDOWS_PER_UPDATE} complete rows are needed for one nonempty update")
    return Selection(records, totals, digest.hexdigest())


@dataclass(slots=True)
class Window:
    records: list[Record]
    used: int


def pack_windows(records: list[Record]) -> tuple[list[Window], int]:
    """Best-fit decreasing with exact free-space buckets and uniform seeded window shuffle."""
    by_length: list[list[Record]] = [[] for _ in range(LENGTH + 1)]
    for record in records:
        by_length[record.needed].append(record)

    windows: list[Window] = []
    by_space: list[list[int]] = [[] for _ in range(LENGTH + 1)]
    occupied_spaces = 0
    for needed in range(LENGTH, 0, -1):
        for record in by_length[needed]:
            fits = occupied_spaces >> needed
            if fits:
                smallest = fits & -fits
                remaining = needed + smallest.bit_length() - 1
                bin_index = by_space[remaining].pop()
                if not by_space[remaining]:
                    occupied_spaces &= ~(1 << remaining)
                window = windows[bin_index]
                window.records.append(record)
                window.used += needed
            else:
                bin_index = len(windows)
                window = Window([record], needed)
                windows.append(window)

            remaining = LENGTH - window.used
            if remaining:
                by_space[remaining].append(bin_index)
                occupied_spaces |= 1 << remaining

    additions = -len(windows) % WINDOWS_PER_UPDATE
    if additions:
        if len(records) < len(windows) + additions:
            raise ValueError("Too few whole records to align packing to a nonempty 32-window update")
        split_windows(windows, additions)
    random.Random(SEED).shuffle(windows)
    return windows, additions


def split_windows(windows: list[Window], additions: int) -> None:
    """Make a complete update by dividing whole-record groups near their midpoints."""
    candidates = [(-window.used, i) for i, window in enumerate(windows) if len(window.records) > 1]
    heapq.heapify(candidates)
    for _ in range(additions):
        _, i = heapq.heappop(candidates)
        window = windows[i]
        left = 0
        split_at = 0
        for split_at, record in enumerate(window.records[:-1], start=1):
            old_left = left
            left += record.needed
            if left * 2 >= window.used:
                if split_at > 1 and abs(2 * old_left - window.used) < abs(2 * left - window.used):
                    left = old_left
                    split_at -= 1
                break
        right = window.used - left
        windows[i] = Window(window.records[:split_at], left)
        windows.append(Window(window.records[split_at:], right))
        for index in (i, len(windows) - 1):
            item = windows[index]
            if len(item.records) > 1:
                heapq.heappush(candidates, (-item.used, index))


@dataclass(frozen=True, slots=True)
class Packed:
    bucket: BucketStats
    update_scored: list[int]


def write_windows(directory: Path, windows: list[Window], spool: BinaryIO, selection: Selection) -> Packed:
    """Emit packed IDs, contiguous little-endian mask bits, and standard window metadata."""
    shard = directory / f"sft_L{LENGTH}"
    shard.mkdir()
    if len(windows) % WINDOWS_PER_UPDATE:
        raise ValueError("Windows do not form complete updates")

    ids_hash = hashlib.sha256()
    mask_hash = hashlib.sha256()
    meta_hash = hashlib.sha256()
    update_scored: list[int] = []
    empty_ids = (EOD_BYTES + PAD_BYTES * LENGTH) * WINDOWS_PER_UPDATE
    empty_masks = bytes(ROW_LENGTH * WINDOWS_PER_UPDATE)
    total_used = 0
    total_rows = 0
    emitted = bytearray(len(selection.records))
    input_row_index = {record.offset: i for i, record in enumerate(selection.records)}
    with (
        (shard / "ids.bin").open("wb") as ids_file,
        (shard / "mask.bin").open("wb") as mask_file,
        (shard / "meta.jsonl").open("wb") as meta_file,
    ):
        for update_start in range(0, len(windows), WINDOWS_PER_UPDATE):
            ids = bytearray(empty_ids)
            masks = bytearray(empty_masks)
            metadata = bytearray()
            scored = 0
            for i, window in enumerate(windows[update_start:update_start + WINDOWS_PER_UPDATE]):
                position = i * ROW_LENGTH + 1
                for record in window.records:
                    input_index = input_row_index[record.offset]
                    if emitted[input_index]:
                        raise ValueError(f"Selection row was packed twice: {record.row_id!r}")
                    emitted[input_index] = 1
                    data = os.pread(spool.fileno(), record.length * 3, record.offset)
                    if len(data) != record.length * 3:
                        raise ValueError(f"Short read of spooled selection row {record.row_id!r}")
                    end = position + record.length
                    ids[position * 2:end * 2] = data[:record.length * 2]
                    ids[end * 2:end * 2 + 2] = EOD_BYTES
                    masks[position:end] = data[record.length * 2:]
                    position = end + 1
                if position != i * ROW_LENGTH + 1 + window.used or not window.records:
                    raise ValueError("Inconsistent packed window geometry")

                window_score = sum(record.score for record in window.records)
                scored += window_score
                total_used += window.used
                total_rows += len(window.records)
                metadata.extend(json_line({
                    "record_ids": [record.row_id for record in window.records],
                    "domains": [record.domain for record in window.records],
                    "sources": [record.source for record in window.records],
                    "record_scored_tokens": [record.score for record in window.records],
                    "scored_tokens": window_score,
                    "used_positions": window.used,
                }))
            if masks.count(1) != scored:
                raise ValueError("Written mask differs from scheduled score")
            packed_bits = np.packbits(np.frombuffer(masks, dtype=np.uint8), bitorder="little").tobytes()
            ids_file.write(ids)
            mask_file.write(packed_bits)
            meta_file.write(metadata)
            ids_hash.update(ids)
            mask_hash.update(packed_bits)
            meta_hash.update(metadata)
            update_scored.append(scored)
    total_scored = sum(update_scored)
    if (
        total_rows != len(selection.records)
        or not all(emitted)
        or total_used != selection.totals.body_tokens + total_rows
        or total_scored != selection.totals.scored_by_domain.total()
    ):
        raise ValueError("Packed windows do not reconcile with the frozen selection")
    total_positions = len(windows) * LENGTH
    stats = BucketStats(
        bucket_len=LENGTH,
        num_windows=len(windows),
        used_positions=total_used,
        total_positions=total_positions,
        utilization=total_used / total_positions,
        scored_tokens=total_scored,
        ids_sha256=ids_hash.hexdigest(),
        mask_sha256=mask_hash.hexdigest(),
        meta_sha256=meta_hash.hexdigest(),
    )
    if (shard / "ids.bin").stat().st_size != len(windows) * ROW_LENGTH * 2:
        raise ValueError("Packed ID file length differs from its declared shape")
    if (shard / "mask.bin").stat().st_size != len(windows) * ROW_LENGTH // 8:
        raise ValueError("Packed mask file length differs from its declared shape")
    return Packed(stats, update_scored)


def frozen_database_signature(path: Path) -> tuple[int, ...]:
    """Ensure the report binds a closed SQLite file rather than a live WAL snapshot."""
    for suffix in ("-journal", "-wal"):
        extra = Path(str(path) + suffix)
        if extra.exists() and extra.stat().st_size:
            raise ValueError(f"Checkpoint and close the selection database first: {extra}")
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_selection_report(path: Path, database: Path) -> tuple[bytes, dict[str, object], str]:
    raw = path.read_bytes()
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise ValueError("Selection report must be a JSON object")
    expected = report.get("selection_sqlite_sha256")
    if not isinstance(expected, str) or not JSON_HASH_RE.fullmatch(expected):
        raise ValueError("Selection report is missing selection_sqlite_sha256")
    actual = sha256_file(database)
    if actual != expected:
        raise ValueError("Selection database SHA-256 differs from selection report")
    return raw, report, actual


def load_exclusions(path: Path) -> tuple[bytes, dict[str, object], str]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != V9_EXCLUSIONS_SHA256:
        raise ValueError("Exclusion file differs from the frozen V9 release")
    payload = json.loads(raw)
    fingerprints = payload["fingerprints"]
    unique = set(fingerprints)
    if (
        payload["seed"] != SEED
        or payload["cases_per_domain"] != 128
        or not fingerprints
        or len(unique) != len(fingerprints)
        or payload.get("count") != len(fingerprints)
        or not all(isinstance(fp, str) and JSON_HASH_RE.fullmatch(fp) for fp in fingerprints)
    ):
        raise ValueError("Invalid V9 exclusion inventory")
    digest = hashlib.sha256("\n".join(sorted(unique)).encode()).hexdigest()
    return raw, payload, digest


def create_manifest(
    selection: Selection, packed: Packed, validator: WireValidator, exclusions_digest: str,
) -> PostTrainManifest:
    totals = selection.totals
    code = totals.scored_by_domain["code"]
    return PostTrainManifest(
        build_id=BUILD_ID,
        tokenizer_sha256=TOKENIZER_SHA256,
        buckets={LENGTH: packed.bucket},
        domain_scored_tokens=dict(totals.scored_by_domain),
        unique_groups=len(selection.records),
        dropped_duplicates=0,
        dropped_firewall=0,
        dropped_overlength=0,
        pref_pairs=0,
        pref_slot_len=LENGTH,
        pref_ids_sha256="",
        pref_chosen_mask_sha256="",
        pref_rejected_mask_sha256="",
        assistant_header_ids=validator.assistant_header,
        seed=SEED,
        exclusion_sha256=exclusions_digest,
        exclusion_cases_per_domain=128,
        code_lang_scored_tokens={"python": code} if code else {},
        tools_closed_scored_tokens=totals.closed_tool_scored,
        tools_total_scored_tokens=totals.scored_by_domain["tools"],
        scored_tokens_by_source=dict(totals.scored_by_source),
        local_records=totals.local_records,
        total_records=len(selection.records),
        think_scored_tokens=totals.think_scored,
        concise_python_scored_tokens=totals.concise_python_scored,
    )


def create_receipt(
    manifest: PostTrainManifest,
    selection: Selection,
    packed: Packed,
    split_count: int,
    selection_hash: str,
    report_bytes: bytes,
    exclusions_bytes: bytes,
    classify_concise: bool,
) -> dict[str, object]:
    totals = selection.totals
    score = packed.bucket.scored_tokens
    positions = packed.bucket.total_positions
    recipe = {
        "bucket_len": LENGTH,
        "windows_per_update": WINDOWS_PER_UPDATE,
        "seed": SEED,
        "packing": "best_fit_decreasing",
        "window_order": "python_random_shuffle_seed_42",
        "alignment": "split_whole_records_near_midpoint",
        "tokenizer_sha256": TOKENIZER_SHA256,
        "code_language": "python",
        "concise_python_classification": "production_static_classifier" if classify_concise else "unclassified",
    }
    prefix = {
        "total_steps": len(packed.update_scored),
        "total_packed_positions": positions,
        "total_scored_tokens": score,
        "scored_density": score / float(positions),
        "domain_scored_tokens": dict(totals.scored_by_domain),
        "domain_shares": {key: count / float(score) for key, count in totals.scored_by_domain.items()},
        "source_scored_tokens": dict(totals.scored_by_source),
        "update_scored_tokens": packed.update_scored,
    }
    return {
        "schema": 1,
        "build_id": BUILD_ID,
        "seed": SEED,
        "manifest_digest": build_receipt_digest(manifest),
        "data_config_sha256": hashlib.sha256(json_line(recipe)).hexdigest(),
        "selection_sha256": selection.digest,
        "selection_identity_encoding": "sha256_jsonl_idx_version_row_id_domain_source_score_wire_hex_prompt_hex",
        "selection_sqlite_sha256": selection_hash,
        "selection_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "eval_exclusions_sha256": hashlib.sha256(exclusions_bytes).hexdigest(),
        "tokenizer_sha256": TOKENIZER_SHA256,
        "packer_sha256": sha256_file(Path(__file__)),
        "packing_recipe": recipe,
        "split_windows_added": split_count,
        "selected_records": len(selection.records),
        "selected_body_tokens": totals.body_tokens,
        "records_by_domain": dict(totals.rows_by_domain),
        "records_by_source": dict(totals.rows_by_source),
        "records_by_version": dict(totals.rows_by_version),
        "scored_tokens_by_version": dict(totals.scored_by_version),
        "sft_scored_tokens_actual": score,
        "sft_scored_tokens_target": score,
        "scheduled_prefix": prefix,
    }


def pack_release(args: argparse.Namespace) -> None:
    started = perf_counter()
    if os.path.lexists(args.output):
        raise FileExistsError(f"Output must be new: {args.output}")
    database = args.db.resolve(strict=True)
    initial = frozen_database_signature(database)
    report_bytes, report, selection_hash = read_selection_report(args.selection_report, database)
    exclusion_bytes, exclusion_payload, exclusion_digest = load_exclusions(args.exclusions)
    validator = WireValidator(args.tokenizer, args.classify_concise)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=f".{BUILD_ID}-", dir=args.output.parent) as temporary:
        stage = Path(temporary)
        with TemporaryFile(dir=stage) as spool:
            selection = scan_selection(database, spool, validator)
            if frozen_database_signature(database) != initial:
                raise ValueError("Selection database changed during packing")
            if "selected_records" in report and report["selected_records"] != len(selection.records):
                raise ValueError("Selection report row count differs from the selected table")
            if "selected_scored_tokens" in report and report["selected_scored_tokens"] != selection.totals.scored_by_domain.total():
                raise ValueError("Selection report score differs from the selected table")
            windows, split_count = pack_windows(selection.records)
            packed = write_windows(stage, windows, spool, selection)
        manifest = create_manifest(selection, packed, validator, exclusion_digest)
        verify_exclusion_payload(exclusion_payload, manifest, expected_seed=SEED, min_cases_per_domain=128)
        receipt = create_receipt(
            manifest, selection, packed, split_count, selection_hash,
            report_bytes, exclusion_bytes, args.classify_concise,
        )
        (stage / "eval_exclusions.json").write_bytes(exclusion_bytes)
        (stage / "selection_receipt.json").write_bytes(report_bytes)
        atomic_write_json(stage / "manifest.json", asdict(manifest))
        atomic_write_json(stage / "build_receipt.json", receipt)
        publish_complete_marker(stage)
        checked, manifest_hash = verify_build_with_sha(stage, verify_masks=args.full_verify)
        if checked != manifest:
            raise ValueError("Repository reader reconstructed a different release manifest")
        stage.rename(args.output)

    print(
        f"Published {manifest.total_records:,} records, {packed.bucket.num_windows:,} windows, "
        f"{len(packed.update_scored):,} updates, {packed.bucket.scored_tokens:,} scored tokens, "
        f"{packed.bucket.utilization:.5%} utilization in {perf_counter() - started:.2f} s",
        flush=True,
    )
    print(f"Manifest SHA-256 {manifest_hash}", flush=True)


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "selection.sqlite")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-report", type=Path, default=ROOT / "selection-receipt.json")
    parser.add_argument("--exclusions", type=Path, default=V9_BUILD / "eval_exclusions.json")
    parser.add_argument("--tokenizer", type=Path, default=V9_BUILD / "admission" / "tokenizer.json")
    parser.add_argument("--full-verify", action="store_true", help="Also read and derive every mask using the standard verifier.")
    parser.add_argument("--classify-concise", action=argparse.BooleanOptionalAction, default=True)
    pack_release(parser.parse_args())


if __name__ == "__main__":
    main()
