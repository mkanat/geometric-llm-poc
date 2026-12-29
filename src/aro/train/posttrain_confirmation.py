"""Fixed CD2 confirmation samples and exact one-sided admission tests.

Each population gets a single reproducible draw after its order is frozen.
Keep draw multiplicity separate from the one decision per distinct wire.
See configs/posttrain/SFT_V9_RESIDUAL.md for the design and its assumptions.
"""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from itertools import accumulate
from math import comb
from typing import TYPE_CHECKING, NamedTuple, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

DIALOGUE = frozenset({"no_robots", "helpsteer2", "tulu3_wildchat", "smoltalk2_openhermes", "tulu3_oasst1"})
EDITS = frozenset({"smoltalk2_rewrite", "smoltalk2_summarize"})
_GROUPS = ("all", "generated", "dialogue", "edits", "python")
# Keep this module importable with the system Python for offline audits.
_Record = tuple[(str, str, int)]
_Frame = list[_Record]


def json_digest(obj: object) -> str:
    """Use the same canonical JSON as the independent reader forms."""
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def digest(value: object) -> str:
    """Require a full lowercase SHA-256."""
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Missing CD2 review digest")
    return value


def vote_label(src: str, marks: object) -> str:
    """Require the original pair, any needed blind third reading, and a ruling."""
    if not isinstance(marks, str) or not re.fullmatch(r"[pfu]{2}(?:--|[pfu]{2})", marks):
        raise ValueError("Both blind judgments are required")
    if marks[2:] == "--" and (marks[0] != marks[1] or (_generated(src) and marks[0] != "p")):
        raise ValueError("Missing independent dispute review and ruling")
    return marks[0] if marks[-1] == "-" else marks[-1]


def _generated(src: str) -> bool:
    return src == "local" or src.startswith("local_")


def _belongs(group: str, src: str) -> bool:
    if group == "all":
        return True
    if group == "generated":
        return _generated(src)
    if group == "dialogue":
        return src in DIALOGUE
    if group == "edits":
        return src in EDITS
    return src == "opencodeinstruct"


def _positions(seed: str, size: int, draws: int) -> list[int]:
    # Rejection before the modulus gives each position the same probability.
    if not 0 < size < 2**256:
        raise ValueError("Empty or invalid CD2 confirmation group")
    cutoff = 2**256 - 2**256 % size
    chosen: list[int] = []
    i = 0
    while len(chosen) < draws:
        number = int.from_bytes(hashlib.sha256(f"{seed}/{i}".encode()).digest(), "big")
        if number < cutoff:
            chosen.append(number % size)
        i += 1
    return chosen


def _records(raw: object) -> _Frame:
    if not isinstance(raw, list) or not raw:
        raise ValueError("Missing CD2 confirmation frame")
    wires: set[str] = set()
    for wire, src, scored in cast("list[tuple[object, object, object]]", raw):
        if digest(wire) in wires or not isinstance(src, str) or not src or type(scored) is not int or scored <= 0:
            raise ValueError("Repeated or invalid CD2 confirmation record")
        wires.add(digest(wire))
    return cast("_Frame", raw)


def confirmation_draws(frame: _Frame, phase: str) -> dict[str, list[int]]:
    """Return ten fixed sequences of one-based original record numbers."""
    if phase not in {"preview", "scheduled"}:
        raise ValueError("Unknown CD2 confirmation phase")
    frozen = json_digest(_records(frame))
    draws: dict[str, list[int]] = {}
    for group in _GROUPS:
        rows = [i for i, (_, src, _) in enumerate(frame) if _belongs(group, src)]
        size = 800 if group in {"all", "generated"} else 400
        for unit in ("rows", "tokens"):
            key = f"{group}/{unit}"
            seed = f"cd2-confirmation-v1/{phase}/{frozen}/{key}"
            ends = list(accumulate(1 if unit == "rows" else frame[i][2] for i in rows))
            positions = _positions(seed, ends[-1] if ends else 0, size)
            draws[key] = [rows[bisect_right(ends, i)] + 1 for i in positions]
    return draws


class _Exposure(NamedTuple):
    original: int
    final: int
    added: int


def _accept(size: int, bad: int, exposure: _Exposure) -> bool:
    # Require U <= limit both before and after changes, where U is the
    # one-sided exact binomial upper endpoint. Compare the lower tail at the
    # tighter threshold directly, avoiding any floating-point inversion.
    limit = Fraction(1, 100 if size == 800 else 50)
    threshold = min(limit, (limit * exposure.final - exposure.added) / exposure.original)
    if threshold <= 0 or bad >= 3:
        return False
    a, b = threshold.numerator, threshold.denominator
    tail = sum(comb(size, i) * a**i * (b - a) ** (size - i) for i in range(bad + 1))
    return 40 * tail <= cast("int", b**size)


def _edited(frame: _Frame, report: Mapping[str, object]) -> tuple[_Frame, _Frame]:
    original = {wire: (src, n) for wire, src, n in frame}
    remaining = original.copy()
    added: _Frame = []
    for wire, _, src, n, _ in cast("list[tuple[str, str, str, int, str]]", report["ballots"]):
        if original.get(wire) != (src, n):
            raise ValueError("CD2 audit ballot outside confirmation frame")
    for wire, kind, src, n, marks in cast("list[tuple[str, str, str, int, str]]", report["changes"]):
        if kind == "removed" and marks == "-" and remaining.pop(wire, None) == (src, n):
            continue
        if kind != "added" or marks != "pp" or wire in original:
            raise ValueError("CD2 change outside original frame or reused replacement")
        added.append((wire, src, n))

    # Preserve survivor order. Supply insertions as [one-based final position,
    # wire] in ascending order. An arbitrary reshuffle needs a fresh audit.
    inserts = report.get("insertions", [])
    if not isinstance(inserts, list) or len(cast("list[object]", inserts)) != len(added):
        raise ValueError("Missing CD2 replacement positions")
    by_wire = {r[0]: r for r in added}
    survivors = iter((wire, src, n) for wire, (src, n) in remaining.items())
    final: _Frame = []
    for pos, wire in cast("list[tuple[int, str]]", inserts):
        if type(pos) is not int or not len(final) < pos <= len(remaining) + len(added) or wire not in by_wire:
            raise ValueError("Invalid CD2 insertion")
        while len(final) + 1 < pos:
            record = next(survivors, None)
            if record is None:
                raise ValueError("Invalid CD2 replacement position")
            final.append(record)
        final.append(by_wire.pop(wire))
    final.extend(survivors)
    return final, added


def _check_final(frame: _Frame, report: Mapping[str, object], population: Mapping[str, object]) -> None:
    if not isinstance(report.get("held_wires"), list) or not report["held_wires"]:
        raise ValueError("Missing CD2 historical exclusions")
    held = {digest(k) for k in cast("list[str]", report["held_wires"])}
    rows: Counter[str] = Counter()
    scores: Counter[str] = Counter()
    for wire, src, score in frame:
        if wire in held:
            raise ValueError("Held demonstration in CD2 confirmation population")
        rows[src] += 1
        scores[src] += score
    expected = json_digest(frame)
    if (
        rows != population.get("sources")
        or scores != population.get("scores")
        or report.get("final_frame_sha256") != expected
        or (report["phase"] == "preview" and population.get("frame_sha256") != expected)
    ):
        raise ValueError("Different final CD2 confirmation population or order")


def _check_templates(frame: _Frame, report: Mapping[str, object]) -> None:
    # The inert test constructs probes. Bind that coverage to this exact
    # mixture, leaving the isolated execution receipts for a separate check.
    if not report.get("template_census") or not isinstance(report["template_census"], dict):
        raise ValueError("Missing generated CD2 template census")
    census = cast("dict[str, object]", report["template_census"])
    _ = digest(census.get("input_sha256"))
    _ = digest(census.get("tokenizer_sha256"))
    order = digest(census.get("order_sha256"))
    if order != report.get("final_order_sha256", report["order_sha256"]):
        raise ValueError("Different CD2 template census order")
    if bool(report["changes"]) == (order == report["order_sha256"]):
        raise ValueError("Inconsistent CD2 template census order and changes")
    rows: Counter[str] = Counter()
    scores: Counter[str] = Counter()
    wires = hashlib.sha256()
    all_wires = hashlib.sha256()
    for wire, src, n in frame:
        all_wires.update(bytes.fromhex(wire))
        if _generated(src):
            rows[src] += 1
            scores[src] += n
            wires.update(wire.encode())
    if (
        census.get("wire_sha256") != all_wires.hexdigest()
        or census.get("ordered_generated_wires_sha256") != wires.hexdigest()
        or json_digest(census.get("sources")) != json_digest(rows)
        or json_digest(census.get("scores")) != json_digest(scores)
        or census.get("imports_skipped") != len(frame) - rows.total()
    ):
        raise ValueError("Generated CD2 template census differs from final exposure")
    families = cast("dict[str, dict[str, int]]", census.get("families", {}))
    if families.keys() != rows.keys():
        raise ValueError("Missing CD2 template family")
    for src, counts in families.items():
        if any(type(v) is not int or v <= 0 for v in counts.values()) or sum(counts.values()) != rows[src]:
            raise ValueError("Incomplete CD2 template family")
    probes = census.get("python_probes")
    code = sum(n for src, n in rows.items() if src.startswith("local_code"))
    if type(probes) is not int or probes < code or census.get("executed") is not False:
        raise ValueError("Incomplete CD2 static Python checks")


def _failed(
    evidence: Mapping[str, object], draws: dict[str, list[int]], frame: _Frame, final: _Frame,
) -> set[str]:
    required = {frame[i - 1][0]: frame[i - 1][1] for test in draws.values() for i in test}
    failed: set[str] = set()
    retained = {r[0] for r in final}
    if not evidence.get("ballots") or not isinstance(evidence["ballots"], list):
        raise ValueError("Missing CD2 confirmation ballots")
    for wire, marks in cast("list[tuple[str, str]]", evidence["ballots"]):
        src = required.pop(wire, None)
        if src is None:
            raise ValueError("Unexpected or repeated CD2 confirmation vote")
        if vote_label(src, marks) != "p":
            failed.add(wire)
        if wire in retained and set(marks) - {"p", "-"}:
            raise ValueError("Adverse CD2 confirmation vote remains in the candidate")
    if required:
        raise ValueError("Missing CD2 confirmation vote")
    return failed


def _units(frame: _Frame, group: str, unit: str) -> int:
    return sum(n if unit == "tokens" else 1 for _, src, n in frame if _belongs(group, src))


def review_hashes(section: Mapping[str, object]) -> set[str]:
    """Require two distinct original ballot files."""
    raw = section.get("review_sha256")
    if not isinstance(raw, list) or len(cast("list[object]", raw)) != 2:
        raise ValueError("Missing CD2 audit ballot digests")
    hashes = {digest(k) for k in cast("list[object]", raw)}
    if len(hashes) != 2:
        raise ValueError("Repeated CD2 ballot digest")
    return hashes


def verify_trial_frames(report: Mapping[str, object], population: Mapping[str, object]) -> tuple[_Frame, _Frame]:
    """Bind the trial sample, exact edits and template checks even when repacking changes order."""
    original = _records(report.get("original_frame"))
    final = _records(report.get("final_frame"))
    if digest(report.get("original_frame_sha256")) != json_digest(original):
        raise ValueError("Wrong CD2 trial audit frame")
    before = {wire: (src, score) for wire, src, score in original}
    for wire, _, src, score, _ in cast("list[tuple[str, str, str, int, str]]", report["ballots"]):
        if before.get(wire) != (src, score):
            raise ValueError("CD2 trial ballot outside original frame")
    remaining = before.copy()
    for wire, kind, src, score, marks in cast("list[tuple[str, str, str, int, str]]", report["changes"]):
        if kind == "removed" and marks == "-" and remaining.pop(wire, None) == (src, score):
            continue
        if kind != "added" or marks != "pp" or wire in before:
            raise ValueError("Invalid CD2 trial substitution")
        remaining[wire] = (src, score)
    if remaining != {wire: (src, score) for wire, src, score in final}:
        raise ValueError("Unreviewed CD2 trial membership change")
    _check_final(final, report, population)
    _check_templates(final, report)
    return original, final


def verify_confirmation(report: Mapping[str, object], population: Mapping[str, object]) -> None:
    """Check a complete confirmation after validating the main audit and its changes."""
    if not report.get("confirmation") or not isinstance(report["confirmation"], dict):
        raise ValueError("Missing independent CD2 confirmation")
    evidence = cast("dict[str, object]", report["confirmation"])
    frame = cast("_Frame", evidence.get("frame"))
    draws = confirmation_draws(frame, str(report["phase"]))
    if (
        evidence.get("phase") != report["phase"]
        or evidence.get("order_sha256") != digest(report.get("order_sha256"))
        or evidence.get("frame_sha256") != json_digest(frame)
        or evidence.get("draws_sha256") != json_digest(draws)
    ):
        raise ValueError("Wrong CD2 confirmation frame or sample")
    summary = review_hashes(cast("dict[str, object]", report["summary"]))
    if review_hashes(evidence) & (summary | review_hashes(report)):
        raise ValueError("Reused CD2 audit ballot for confirmation")
    final, added = _edited(frame, report)
    _check_final(final, report, population)
    _check_templates(final, report)
    failed = _failed(evidence, draws, frame, final)
    for key, positions in draws.items():
        group, unit = key.split("/")
        bad = sum(frame[pos - 1][0] in failed for pos in positions)
        exposure = _Exposure(_units(frame, group, unit), _units(final, group, unit), _units(added, group, unit))
        if not _accept(len(positions), bad, exposure):
            raise ValueError(f"CD2 confirmation exceeds {key} limit including uncertainty or replacements")
