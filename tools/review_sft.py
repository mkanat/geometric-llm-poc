"""Trace the blind CD2 preview audit back to the approvals that let each example in.

Diagnosis needs only recovery metadata. A private reader export can prepare
blind rechecks. A finished audit and verified order can export the original
decisions for admission without copying examples or free-text evidence.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypedDict, cast

from aro.train.posttrain_confirmation import (
    DIALOGUE,
    EDITS,
    confirmation_draws,
    json_digest,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


class _Audit(TypedDict):
    case: str
    stage: str
    rows: int
    assessed: int
    held: int
    audit_id: str
    train_sha256: str
    ordered_sha256: str
    review_sha256: list[str]
    results: dict[str, dict[str, int]]


class _Bundle(TypedDict):
    case: str
    stage: str
    screened: int
    preview_rows: int
    preview_scored: int
    preview_sha256: str
    config_sha256: str
    order_sha256: str
    screen_sha256: str
    audit_sha256: str
    audits: list[_Audit]


class _Decision(NamedTuple):
    kind: str
    source: str
    label: str
    held: bool
    wire: str
    votes: str


class _Options(argparse.Namespace):
    second_look: bool = False
    freeze_confirmation: str | None = None
    bundle: Path = Path("configs/posttrain/sft_v9")
    previous_order: Path | None = None
    preview: Path | None = None
    out: Path | None = None
    phase: str = "pilot"
    votes: list[Path] | None = None
    export_audit: list[Path] | None = None
    wire_order: Path | None = None


_LABELS = {"p": "pass", "f": "fail", "u": "uncertain"}
_SUPPLEMENT = frozenset({"opencodeinstruct", "squad_evidence", "smoltalk2_hermes"})


def _check(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path.name}")


def _rows(path: Path, digest: str) -> Iterator[list[str]]:
    _check(path, digest)
    with gzip.open(path, "rt", encoding="ascii") as stream:
        for line in stream:
            yield line.rstrip("\n").split("\t")


def _depth(bundle: Path, manifest: _Bundle) -> dict[tuple[str, int], str]:
    depth: dict[tuple[str, int], str] = {}
    count = 0
    for src, _, _, votes, status, slot, _ in _rows(bundle / "screen.tsv.gz", manifest["screen_sha256"]):
        count += 1
        if status != "accepted":
            if slot != "-1":
                raise ValueError("Withheld row has a slot")
            continue
        key = src, int(slot)
        if key in depth or key[1] < 0 or votes not in {"p---", "pp--", "pp-p"}:
            raise ValueError("Invalid or repeated approval")
        # A diagnostic spot check is not a planned second screening decision.
        depth[key] = "single" if votes[1] == "-" else "paired"
    if count != manifest["screened"]:
        raise ValueError("Incomplete screen")
    return depth


def _decisions(bundle: Path, manifest: _Bundle, review: _Audit, population: int) -> dict[int, _Decision]:
    entries: dict[int, _Decision] = {}
    counts: dict[str, Counter[str]] = {"sample": Counter(), "targeted": Counter()}
    for case, phase, pos, kind, src, votes, label, _, hold, wire, _ in _rows(
        bundle / "audit.tsv.gz",
        manifest["audit_sha256"],
    ):
        if (case, phase) != (review["case"], review["stage"]):
            continue
        number = int(pos)
        if number in entries or not 1 <= number <= population:
            raise ValueError("Repeated or invalid audit occurrence")
        if hold == "-" and (set(votes) - {"p", "-"} or label != "p"):
            raise ValueError("Unprotected adverse review")
        if kind in counts:
            if (
                label not in _LABELS
                or len(votes) != 4
                or label != (votes[3] if votes[3] != "-" else votes[0])
            ):
                raise ValueError("Unresolved or inconsistent ruling")
            counts[kind][_LABELS[label]] += 1
        elif kind != "control" or hold == "-":
            raise ValueError("Unexpected review queue")
        entries[number] = _Decision(kind, src, label, hold != "-", wire, votes)
    for queue, observed in counts.items():
        saved = review["results"]["sample" if queue == "sample" else "targeted_only"]
        if observed.total() != saved["selected"] or any(observed[k] != saved[k] for k in _LABELS.values()):
            raise ValueError(f"Incomplete {queue} ledger")
    if (
        len(entries) != review["rows"]
        or sum(c.total() for c in counts.values()) != review["assessed"]
        or sum(item.held for item in entries.values()) != review["held"]
    ):
        raise ValueError("Incomplete audit or defensive holds")
    return entries


def _previous(path: Path, history: list[_Audit], entries: dict[int, _Decision]) -> dict[str, int]:
    """Measure recurrence on exact rendered token and mask hashes independently of IDs."""
    if len(history) < 2:
        raise ValueError("No preceding preview")
    _check(path, history[-2]["ordered_sha256"])
    failed = Counter(e.wire for e in entries.values() if e.kind == "sample" and e.label == "f")
    total = failed.total()
    with path.open("rb") as stream:
        for raw in stream:
            wire = cast("list[str]", json.loads(raw))[3]
            if failed[wire]:
                failed[wire] -= 1
    return {
        "retained_failures": total - failed.total(),
        "added_failures": failed.total(),
    }


class _Target(NamedTuple):
    source: str
    uid: str
    tokens: int
    slot: int


class _Review(NamedTuple):
    manifest: _Bundle
    audit: _Audit
    groups: dict[str, Counter[str]]
    targets: dict[int, _Target]
    previous: dict[str, int]


def _bucket(src: str, depth: str) -> str:
    if src in DIALOGUE:
        return "dialogue"
    if src in EDITS:
        return "edits"
    if depth == "generated":
        return "templates"
    return "other_imports"


def _tally(
    counts: Counter[str],
    tokens: int,
    decision: _Decision | None,
    *,
    recheck: bool,
) -> None:
    counts.update(rows=1, scored=tokens)
    if decision:
        if decision.held:
            counts.update(held=1, held_scored=tokens)
        if decision.kind in {"sample", "targeted"}:
            prefix = decision.kind
            counts[prefix] += 1
            counts[f"{prefix}_{_LABELS[decision.label]}"] += 1
    if recheck:
        counts.update(recheck=1, recheck_scored=tokens)


def _review(bundle: Path, previous_order: Path | None, *, supplemental: bool = False) -> _Review:
    manifest = cast("_Bundle", json.loads((bundle / "manifest.json").read_bytes()))
    history = [a for a in manifest["audits"] if a["stage"] == "pre"]
    if not history or manifest["stage"] != "preview" or history[-1]["case"] != manifest["case"]:
        raise ValueError("Expected a reviewed preview")
    audit = history[-1]
    if audit["train_sha256"] != manifest["preview_sha256"]:
        raise ValueError("Audit does not cover this preview")
    depth = _depth(bundle, manifest)
    entries = _decisions(bundle, manifest, audit, manifest["preview_rows"])
    previous = _previous(previous_order, history, entries) if previous_order else {}
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    targets: dict[int, _Target] = {}
    order = _rows(bundle / "order.tsv.gz", manifest["order_sha256"])
    for n, (src, slot, _, uid, score, _, _) in enumerate(order, 1):
        level = "generated" if src.startswith("local_") else depth.pop((src, int(slot)), "")
        decision = entries.get(n)
        if not level or int(score) <= 0 or (decision and decision.source != src):
            raise ValueError("Missing or reused approval, invalid exposure or source mismatch")
        group = _bucket(src, level)
        recheck = group in {"dialogue", "edits"} and not (decision and decision.held)
        if recheck or (supplemental and src in _SUPPLEMENT and not (decision and decision.held)):
            targets[n] = _Target(src, uid, int(score), int(slot))
        for key in ("all", level, group, src, f"{src}/{level}"):
            _tally(groups[key], int(score), decision, recheck=recheck)
    if (groups["all"]["rows"], groups["all"]["scored"]) != (
        manifest["preview_rows"],
        manifest["preview_scored"],
    ):
        raise ValueError("Incomplete preview population")
    return _Review(manifest, audit, groups, targets, previous)


def diagnose(bundle: Path, previous_order: Path | None = None) -> dict[str, Counter[str]]:
    """Return overlapping diagnostic slices with separate sample and targeted counts."""
    result = _review(bundle, previous_order)
    if result.previous:
        result.groups["all"].update(result.previous)
    return result.groups


def _rank(role: str, position: int) -> bytes:
    return hashlib.sha256(f"cd2-check-451237/{role}/{position}".encode()).digest()


def _roster(review: _Review, phase: str) -> list[int]:
    if phase not in {"pilot", "remainder"}:
        raise ValueError("Expected pilot or remainder")
    counts: Counter[str] = Counter()
    selected: list[int] = []
    for n in sorted(review.targets, key=lambda i: _rank("draw", i)):
        src = review.targets[n].source
        counts[src] += 1
        if (counts[src] <= 100) == (phase == "pilot"):
            selected.append(n)
    return selected


def _material(preview: Path, review: _Review, selected: list[int]) -> dict[int, object]:
    wanted = set(selected)
    out: dict[int, object] = {}
    digest = hashlib.sha256()
    with preview.open("rb") as stream:
        for i, raw in enumerate(stream, 1):
            digest.update(raw)
            if i not in wanted:
                continue
            example = cast("dict[str, object]", json.loads(raw))
            target = review.targets[i]
            if (
                (example["source"], example["id"], example["scored_tokens"]) != target[:3]
                or set(example) != {"source", "id", "domain", "scored_tokens", "messages"}
                or not example["messages"]
            ):
                raise ValueError("Different reader output or missing context")
            out[i] = {"messages": example["messages"]}
    if out.keys() != wanted or digest.hexdigest() != review.manifest["preview_sha256"]:
        raise ValueError("Wrong or incomplete private preview")
    return out


def _blind(review: _Review, phase: str, role: str, selected: list[int]) -> tuple[str, dict[str, int]]:
    refs = {f"1:{i}": n for i, n in enumerate(sorted(selected, key=lambda j: _rank(role, j)), 1)}
    meta = review.manifest
    key = (
        phase,
        role,
        review.audit["audit_id"],
        meta["preview_sha256"],
        meta["screen_sha256"],
        meta["order_sha256"],
        meta["audit_sha256"],
        refs,
    )
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return digest, refs


def _unique(fields: list[tuple[str, object]]) -> dict[str, object]:
    row = dict(fields)
    if len(row) != len(fields):
        raise ValueError("Duplicate ballot field")
    return row


def export_audit(bundle: Path, report: Path, order: Path) -> dict[str, object]:
    """Recover compact original ballots, including failures. The result is not an approval."""
    manifest = cast("_Bundle", json.loads((bundle / "manifest.json").read_bytes()))
    summary = cast("dict[str, object]", json.loads(report.read_bytes(), object_pairs_hook=_unique))
    audits = [a for a in manifest["audits"] if a["audit_id"] == summary.get("audit_id")]
    if len(audits) != 1 or audits[0]["stage"] not in {"pre", "packed"}:
        raise ValueError("Missing or ambiguous audit identity")
    audit = audits[0]
    if (
        summary.get("review_sha256") != audit["review_sha256"]
        or summary.get("excluded_invalid_train_lines") != 0
        or any(summary.get(k) != v for k, v in audit["results"].items())
    ):
        raise ValueError("Audit summary differs from the archived decisions")
    _check(order, audit["ordered_sha256"])
    count = audit["results"]["estimate_for_readable_train_rows"]["population_rows"]
    selected = _decisions(bundle, manifest, audit, count)
    ballots: list[list[object]] = []
    n = 0
    with order.open("rb") as stream:
        for n, raw in enumerate(stream, 1):
            item = selected.get(n)
            if not item:
                continue
            row = cast("list[object]", json.loads(raw))
            if (row[0], row[3]) != (item.source, item.wire):
                raise ValueError("Different exposure at audited position")
            if item.kind != "control":
                ballots.append([item.wire, item.kind, item.source, row[2], item.votes])
    if n != count or len(ballots) != audit["assessed"]:
        raise ValueError("Incomplete audit population")
    return {
        "audit_id": audit["audit_id"],
        "phase": "preview" if audit["stage"] == "pre" else "scheduled",
        "order_sha256": audit["ordered_sha256"],
        "summary": summary,
        "ballots": ballots,
        "held_wires": sorted(
            {row[9] for row in _rows(bundle / "audit.tsv.gz", manifest["audit_sha256"]) if row[8] != "-"}
        ),
    }


def _votes(path: Path, digest: str, refs: dict[str, int], data: dict[int, object]) -> dict[int, str]:
    votes: dict[int, str] = {}
    with path.open("rb") as f:
        for raw in f:
            row = cast("dict[str, object]", json.loads(raw, object_pairs_hook=_unique))
            n = refs.get(str(row["ref"]))
            vote, note, category = row["verdict"], row["evidence"], row.get("category")
            if row.get("audit_id") != digest or n is None or n in votes or row.get("row", data[n]) != data[n]:
                raise ValueError("Repeated, altered or foreign ballot")
            if (
                not isinstance(vote, str)
                or vote not in _LABELS.values()
                or not isinstance(note, str)
                or not note.strip()
            ):
                raise ValueError("Missing verdict or evidence")
            if vote == "pass" and category is not None and category != "-":
                raise ValueError("Issue category on passing ballot")
            if vote != "pass" and (
                not isinstance(category, str)
                or category == "-"
                or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", category)
            ):
                raise ValueError("Missing issue category")
            votes[n] = str(vote)[0]
    if set(votes) != set(data):
        raise ValueError("Missing decisions")
    return votes


def _write(path: Path, rows: Iterator[dict[str, object]]) -> None:
    # Keep material and private membership separate, with no source names in the forms.
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            _ = f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _wires(order: Path, review: _Review, selected: list[int]) -> dict[int, str]:
    """Join to the sealed order only after receiving both private ballots."""
    _check(order, review.audit["ordered_sha256"])
    wanted = set(selected)
    wires: dict[int, str] = {}
    with order.open("rb") as f:
        for n, line in enumerate(f, 1):
            if n in wanted:
                item = cast("list[object]", json.loads(line))
                if tuple(item[:3]) != review.targets[n][:3]:
                    raise ValueError("Different record in reviewed wire order")
                wires[n] = str(item[3])
    if wires.keys() != wanted or len(set(wires.values())) != len(wanted):
        raise ValueError("Missing or repeated wire in selected approvals")
    return wires


def recheck(  # noqa: PLR0913
    bundle: Path,
    preview: Path,
    out: Path,
    *,
    phase: str,
    votes: list[Path] | None = None,
    wire_order: Path | None = None,
) -> None:
    """Prepare disjoint queues or reconcile two complete ballots. Never launch workers."""
    review = _review(bundle, None)
    if phase == "remainder" and votes is None and (bundle / "second_look.json").is_file():
        prior = cast("_Diagnosis", json.loads((bundle / "second_look.json").read_bytes()))
        if prior["status"] == "diagnostic_stop" and prior["preview_sha256"] == review.manifest["preview_sha256"]:
            raise ValueError("Diagnostic stop for this preview. Requalify reviewers and replace lost supply first.")
    selected = _roster(review, phase)
    if not selected:
        raise ValueError("Empty recheck queue")
    data = _material(preview, review, selected)
    if votes is not None and (len(votes) != 2 or votes[0].samefile(votes[1])):
        raise ValueError("Expected two independent review files")
    readers = [_blind(review, phase, role, selected) for role in ("match", "challenge")]
    if votes is None:
        out.mkdir(mode=0o700)
        for name, (digest, refs) in zip(("match", "challenge"), readers, strict=True):
            _write(
                out / f"{name}.jsonl",
                (
                    {
                        "ref": ref,
                        "audit_id": digest,
                        "row": data[n],
                        "verdict": None,
                        "category": None,
                        "evidence": None,
                    }
                    for ref, n in refs.items()
                ),
            )
        return
    a, b = [_votes(path, digest, refs, data) for path, (digest, refs) in zip(votes, readers, strict=True)]
    wires = _wires(wire_order, review, selected) if wire_order else {}
    out.mkdir(mode=0o700)
    _write(
        out / "screen.jsonl",
        (
            {
                "source": review.targets[i].source,
                "slot": review.targets[i].slot,
                "position": i,
                "scored_tokens": review.targets[i].tokens,
                "wire": wires.get(i),
                "preview_sha256": review.manifest["preview_sha256"],
                "screen_sha256": review.manifest["screen_sha256"],
                "row_sha256": hashlib.sha256(
                    json.dumps(
                        data[i],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
                "votes": a[i] + b[i],
                "held": (a[i], b[i]) != ("p", "p"),
            }
            for i in selected
        ),
    )


class _Reader(TypedDict):
    assigned: int
    worker_sha256: str
    model: str
    effort: str
    delivery_sha256: str
    votes_sha256: str
    coverage_sha256: str
    controls: list[tuple[str, str, int]]


class _Panel(TypedDict):
    cases: list[tuple[str, str, str, int, str, int, str, str]]
    reference_by_vote: dict[str, dict[str, dict[str, int]]]
    reference_counts: dict[str, int]
    clean_withheld: int
    clean_unanimously_failed: int
    defects_accepted: int
    ambiguous_accepted: int


class _Diagnosis(TypedDict):
    status: str
    manifest_sha256: str
    preview_sha256: str
    ledger_sha256: str
    calibration: list[_Panel]
    development: dict[str, list[str]]
    unused_defects: list[tuple[str, int, str]]
    review_history_sha256: str
    hold_sha256: str
    known_wires_sha256: str
    sources: dict[str, dict[str, int]]
    workers: dict[str, _Reader]
    unresolved_link_holds: list[tuple[int, str, str, int]]


class _Check(NamedTuple):
    marks: str
    workers: list[str]
    tokens: int
    wire: str
    prompt: str
    row: str


def _second_rank(role: str, n: int) -> bytes:
    return hashlib.sha256(f"aro-second-look/611237/{role}/{n}".encode()).digest()


def _second_sample(review: _Review) -> set[int]:
    chosen: set[int] = set()
    for source in DIALOGUE | EDITS | _SUPPLEMENT:
        population = (i for i, target in review.targets.items() if target.source == source)
        rank = _rank if source not in _SUPPLEMENT else _second_rank
        label = "supplement" if source in _SUPPLEMENT else "draw"
        chosen.update(sorted(population, key=lambda n: rank(label, n))[:100])
    if len(chosen) != 1000:
        raise ValueError("Incomplete diagnostic population")
    return chosen


def _verify_workers(workers: dict[str, _Reader], checks: dict[int, _Check]) -> set[str]:
    assigned: Counter[str] = Counter()
    bad: set[str] = set()
    if len({r["worker_sha256"] for r in workers.values()}) != len(workers):
        raise ValueError("Reused diagnostic reader")
    for item in checks.values():
        names = [name for name in item.workers if name != "-"]
        if len(names) != len(set(names)) or not set(names) <= workers.keys():
            raise ValueError("Missing or repeated diagnostic reader")
        for i, (mark, name) in enumerate(zip(item.marks[:6], item.workers, strict=True)):
            if (mark == "-") != (name == "-"):
                raise ValueError("Missing diagnostic vote or worker")
            if name != "-":
                model = "gpt-6.3-astra" if i in {3, 5} else "gpt-6.2-sol"
                if workers[name]["model"] != model:
                    raise ValueError("Unexpected diagnostic reader model")
                assigned[name] += 1
    for name, reader in workers.items():
        hashes = (reader["delivery_sha256"], reader["votes_sha256"], reader["worker_sha256"], reader["coverage_sha256"])
        if reader["effort"] != "medium" or any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
            raise ValueError("Missing diagnostic reader settings or receipts")
        # Qualification workers have their own panels, outside prevalence and supply.
        if name.startswith(("wck", "vjack")):
            continue
        controls = reader["controls"]
        ordinary = [pair for _, pair, adjudication in controls if not adjudication]
        if (
            not assigned[name]
            or len(controls) + assigned[name] != reader["assigned"]
            or sorted(v[0] for v in ordinary) != ["f", "f", "p"]
        ):
            raise ValueError("Unreconciled diagnostic workload")
        if any(truth != vote for truth, vote in ordinary):
            bad.add(name)
    return bad


def _verify_sampling(checks: dict[int, _Check], review: _Review, bad: set[str]) -> None:
    if set(checks) != _second_sample(review):
        raise ValueError("Wrong second-look sample")
    for source in DIALOGUE | EDITS | _SUPPLEMENT:
        clean = sorted(
            (n for n, r in checks.items() if review.targets[n].source == source and r.marks[:2] == "pp"),
            key=lambda n: _second_rank("agree", n),
        )
        expected = set(clean[:math.ceil(len(clean) / 10)])
        actual = {n for n, r in checks.items() if review.targets[n].source == source and r.marks[2] != "-"}
        if actual != expected:
            raise ValueError("Wrong independent agreement check")
    for r in checks.values():
        a, b, spot, judge, extra, second, evidence, ruling = r.marks
        dispute = a != b
        dissent = not dispute and ({spot, extra} - {a, "-"})
        if (
            dispute != (judge != "-")
            or bool(dissent or r.workers[3] in bad) != (second != "-")
            or bool(bad.intersection(r.workers[:3])) != (extra != "-")
            or (judge != "-" or second != "-") != (evidence != "-" and ruling != "-")
            or (evidence == "-") != (ruling == "-")
        ):
            raise ValueError("Missing or unexpected independent review")


def _check_panel(panel: _Panel) -> None:
    pairs = [r[1] for r in panel["cases"]]
    counts = Counter(_LABELS[p[0]] for p in pairs)
    matrix = {
        role: {
            label: Counter(_LABELS[p[i]] for p in pairs if p[0] == key)
            for key, label in _LABELS.items()
        }
        for i, role in enumerate(("match", "challenge"), 1)
    }
    if counts != {"pass": 24, "fail": 48, "uncertain": 4} or counts != panel["reference_counts"]:
        raise ValueError("Incomplete challenge panel")
    if (
        matrix != panel["reference_by_vote"]
        or sum(p.startswith("fpp") for p in pairs) != panel["defects_accepted"]
        or sum(p.startswith("upp") for p in pairs) != panel["ambiguous_accepted"]
        or sum(p.startswith("pff") for p in pairs) != panel["clean_unanimously_failed"]
        or sum(p[0] == "p" and p[1:3] != "pp" for p in pairs) != panel["clean_withheld"]
    ):
        raise ValueError("Challenge panel results differ from the archived votes")


def _challenges(
    record: _Diagnosis, history: dict[tuple[str, int], str], checks: dict[int, _Check],
) -> set[str]:
    previous = {row for cohort in record["development"].values() for row in cohort}
    prompts = {c.prompt for c in checks.values()}
    keys: dict[str, str] = {}
    if len(record["calibration"]) != 2:
        raise ValueError("Missing a calibration attempt")
    for panel in record["calibration"]:
        _check_panel(panel)
        for name, marks, case, original, _, n, row, prompt in panel["cases"]:
            earlier = history.get((f"r0{case}", n))
            intact = original and earlier == marks[0]
            if earlier is None or name in keys or row in previous or prompt in prompts:
                raise ValueError("Missing prior error or reused challenge")
            if marks[0] != "p" and not intact:
                raise ValueError("Unverified prior error or reused challenge")
            previous.add(row)
            prompts.add(prompt)
            keys[name] = marks[0]
    for worker in record["workers"].values():
        for key, pair, _ in worker["controls"]:
            if keys.get(key) != pair[0]:
                raise ValueError("Hidden control reference differs from frozen challenge")
    return previous


def _holds(
    bundle: Path, report: _Diagnosis, checks: dict[int, _Check], bad: set[str],
) -> set[str]:
    reasons: dict[int, list[str]] = defaultdict(list)
    for n, row in checks.items():
        if row.marks[:2] != "pp":
            reasons[n].append("pair")
        if set(row.marks[2:]) - {"p", "-"}:
            reasons[n].append("later")
        if bad.intersection(row.workers):
            reasons[n].append("batch")
    linked = {n: wire for n, wire, _, _ in report["unresolved_link_holds"]}
    for n in linked:
        reasons[n].append("link")
    held: set[str] = set()
    for pos, _, _, _, wire, _, _, why, _ in _rows(bundle / "second_look_holds.tsv.gz", report["hold_sha256"]):
        n = int(pos)
        if n not in reasons or why != "+".join(reasons.pop(n)) or wire in held:
            raise ValueError("Mismatched diagnostic hold or reason")
        if (n in checks and wire != checks[n].wire) or (n in linked and wire != linked[n]):
            raise ValueError("Mismatched diagnostic hold or reason")
        held.add(wire)
    if reasons:
        raise ValueError("Missing diagnostic holds")
    return held


def _history(
    bundle: Path, review: _Review, record: _Diagnosis, checks: dict[int, _Check], bad: set[str],
) -> dict[str, list[str]]:
    decisions: dict[tuple[str, int], str] = {}
    held = _holds(bundle, record, checks, bad)
    for case, stage, pos, _, _, _, verdict, _, why, wire, _ in _rows(
        bundle / "audit.tsv.gz", review.manifest["audit_sha256"],
    ):
        if why != "-":
            held.add(wire)
            if stage == "pre":
                decisions[(case, int(pos))] = verdict
    prior = _challenges(record, decisions, checks)
    unused = {row for k, n, row in record["unused_defects"] if decisions.get((k, n)) == "f"}
    result = {"known_wires": sorted(held), "prior_controls": sorted(prior), "unused_defects": sorted(unused)}
    if (
        json_digest(result) != record["review_history_sha256"]
        or json_digest(result["known_wires"]) != record["known_wires_sha256"]
        or prior.intersection(unused)
    ):
        raise ValueError("Inconsistent review history")
    return result


def _stock(
    values: list[_Check],
    report: Counter[str],
    excess: int,
    bad: set[str],
    links: set[str],
) -> dict[str, int | float]:
    # Sampled units are rows. Estimate a total, not the ratio of sampled
    # token lengths. Include zeros and the finite population correction.
    n = len(values)
    population = report["rows"] - report["held"]
    spare = excess - report["held_scored"]
    losses = [v.tokens if v.marks[:2] != "pp" else 0 for v in values]
    estimated = population * sum(losses) / n
    se = population * math.sqrt((1 - n / population) * statistics.variance(losses) / n)
    ff = sum(v.tokens for v in values if v.marks[:2] == "ff")
    reliable = [r for r in values if not bad.intersection(r.workers[:2])]
    return {
        "survivors": population,
        "sampled": n,
        "screened_out": sum(bool(x) for x in losses),
        "joint_fail": sum(r.marks[:2] == "ff" for r in values),
        "joint_uncertain": sum(r.marks[:2] == "uu" for r in values),
        "disputes": sum(r.marks[3] != "-" for r in values),
        "agreement_checks": sum(r.marks[2] != "-" for r in values),
        "control_flagged": n - len(reliable),
        "screened_out_unflagged": sum(r.marks[:2] != "pp" for r in reliable),
        "held_in_sample": sum(
            bool(set(r.marks) - {"p", "-"} or bad.intersection(r.workers) or r.wire in links)
            for r in values
        ),
        "observed_loss": sum(losses),
        "spare": spare,
        "projected_loss": estimated,
        "standard_error": se,
        "optimistic_net": spare - estimated,
        "net_joint_fail_only": spare - population * ff / n,
    }


def _private_check(
    review: _Review, checks: dict[int, _Check], preview: Path, order: Path, links: dict[int, tuple[str, int]],
) -> None:
    selected = sorted(checks)
    data = _material(preview, review, selected)
    wires = _wires(order, review, sorted(set(selected) | links.keys()))
    for n, r in checks.items():
        row = cast("dict[str, list[object]]", data[n])
        body = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        prompt = json.dumps(row["messages"][:-1], sort_keys=True)
        if (
            hashlib.sha256(body.encode()).hexdigest() != r.row
            or hashlib.sha256(prompt.encode()).hexdigest() != r.prompt
            or wires[n] != r.wire
        ):
            raise ValueError("Changed diagnostic record")
    if any((wires[i], review.targets[i].tokens) != hold for i, hold in links.items()):
        raise ValueError("Changed tool link hold")


def second_look(
    bundle: Path, preview: Path | None = None, order: Path | None = None, *, out: Path | None = None,
) -> dict[str, dict[str, int | float]]:
    """Replay the bounded, failed screen. No reader text or executable input required."""
    record = cast("_Diagnosis", json.loads((bundle / "second_look.json").read_bytes()))
    _check(bundle / "manifest.json", record["manifest_sha256"])
    review = _review(bundle, None, supplemental=True)
    if record["status"] != "diagnostic_stop" or record["preview_sha256"] != review.manifest["preview_sha256"]:
        raise ValueError("Wrong diagnostic preview")
    _check(bundle / "data.json", review.manifest["config_sha256"])
    config = cast("dict[str, object]", json.loads((bundle / "data.json").read_bytes()))
    quotas = cast("dict[str, dict[str, float]]", config["hf_source_shares"])
    shares = {k: v for cell in quotas.values() for k, v in cell.items()}
    target = int(str(config["sft_scored_tokens"])) + round(0.55 * 65_536)
    checks: dict[int, _Check] = {}
    by_source: dict[str, list[_Check]] = defaultdict(list)
    for pos, src, slot, tokens, wire, prompt, row, marks, workers in _rows(
        bundle / "second_look.tsv.gz", record["ledger_sha256"],
    ):
        n = int(pos)
        expected = review.targets.get(n)
        if (
            expected is None or n in checks
            or (src, int(slot), int(tokens)) != (expected.source, expected.slot, expected.tokens)
            or not all(re.fullmatch(r"[0-9a-f]{64}", v) for v in (wire, prompt, row))
            or not re.fullmatch(r"[pfu]{2}[pfu-]{6}", marks)
        ):
            raise ValueError("Diagnostic membership or ballot mismatch")
        checks[n] = _Check(marks, workers.split(","), int(tokens), wire, prompt, row)
        by_source[src].append(checks[n])
    if len({v.wire for v in checks.values()}) != len(checks):
        raise ValueError("Duplicate diagnostic wire")
    bad = _verify_workers(record["workers"], checks)
    _verify_sampling(checks, review, bad)
    links = {n: (wire, score) for n, wire, _, score in record["unresolved_link_holds"]}
    if (preview is None) != (order is None):
        raise ValueError("Use both preview and order to verify private content")
    if preview and order:
        _private_check(review, checks, preview, order, links)
    history = _history(bundle, review, record, checks, bad)
    if out is not None:
        out.mkdir(mode=0o700)
        _ = (out / "review_history.json").write_text(json.dumps({"review_history": history}) + "\n", encoding="utf-8")
    held_links = {wire for wire, _ in links.values()}
    return {
        s: _stock(v, review.groups[s], record["sources"][s]["available"] - round(target * shares[s]), bad, held_links)
        for s, v in by_source.items()
    }


def _historical_exclusions(bundle: Path) -> set[str]:
    """Stop before drawing if a known withheld example survived the rebuild."""
    record = cast("_Diagnosis", json.loads((bundle / "second_look.json").read_bytes()))
    _check(bundle / "manifest.json", record["manifest_sha256"])
    meta = cast("_Bundle", json.loads((bundle / "manifest.json").read_bytes()))
    held = {
        row[9] for row in _rows(bundle / "audit.tsv.gz", meta["audit_sha256"])
        if row[8] != "-"
    }
    held.update(row[4] for row in _rows(bundle / "second_look_holds.tsv.gz", record["hold_sha256"]))
    if not held or json_digest(sorted(held)) != record["known_wires_sha256"]:
        raise ValueError("Inconsistent SFT exclusion history")
    return held


def freeze_confirmation(order: Path, phase: str, out: Path, *, history: Path = _Options.bundle) -> None:
    """Commit the complete frame and fixed draw sequences without labels or example content."""
    held = _historical_exclusions(history)
    frame: list[tuple[str, str, int]] = []
    fingerprint = hashlib.sha256()
    with order.open("rb") as stream:
        for line in stream:
            fingerprint.update(line)
            src, _, score, wire, *_ = cast("tuple[str, str, int, str, *tuple[str, ...]]", json.loads(line))
            if wire in held:
                raise ValueError("Historical hold in proposed confirmation order")
            frame.append((wire, src, score))
    draws = confirmation_draws(frame, phase)
    receipt = {
        "phase": phase,
        "order_sha256": fingerprint.hexdigest(),
        "frame": frame,
        "frame_sha256": json_digest(frame),
        "draws_sha256": json_digest(draws),
    }
    out.mkdir(mode=0o700)
    for name, value in (("confirmation", receipt), ("draws", draws)):
        _ = (out / f"{name}.json").write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")


def main() -> None:
    """Print descriptive counts or prepare or reconcile private review files."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--bundle", type=Path, default=_Options.bundle)
    _ = parser.add_argument("--second-look", action="store_true", help="Verify the bounded diagnostic and estimate supply")
    _ = parser.add_argument("--freeze-confirmation", choices=("preview", "scheduled"))
    _ = parser.add_argument("--previous-order", type=Path)
    _ = parser.add_argument("--preview", type=Path, help="Private train.jsonl matching the audit")
    _ = parser.add_argument("--phase", choices=("pilot", "remainder"), default="pilot")
    _ = parser.add_argument("--out", type=Path, help="New private directory")
    _ = parser.add_argument("--votes", type=Path, nargs=2, metavar=("MATCH", "CHALLENGE"))
    _ = parser.add_argument("--export-audit", type=Path, nargs=2, metavar=("SUMMARY", "ORDER"))
    _ = parser.add_argument("--wire-order", type=Path, help="Attach wire hashes when joining two ballots")
    args = parser.parse_args(namespace=_Options())
    if args.freeze_confirmation:
        other = (args.second_look, args.votes, args.export_audit, args.previous_order, args.preview)
        if not args.wire_order or not args.out or any(other) or args.phase != "pilot":
            parser.error("Use --freeze-confirmation with --wire-order and --out")
        freeze_confirmation(args.wire_order, args.freeze_confirmation, args.out, history=args.bundle)
        return
    if args.second_look:
        if args.previous_order or args.export_audit or args.votes or args.phase != "pilot":
            parser.error("Use --second-look with --bundle, optionally --out and a pair of --preview and --wire-order")
        _ = sys.stdout.write(json.dumps(second_look(args.bundle, args.preview, args.wire_order, out=args.out), indent=2, sort_keys=True) + "\n")
        return
    if args.wire_order and not args.votes:
        parser.error("Use --wire-order only with --votes")
    if args.export_audit:
        if args.preview or args.previous_order or args.votes or not args.out:
            parser.error("Use --export-audit SUMMARY ORDER with only --out and --bundle")
        result = export_audit(args.bundle, args.export_audit[0], args.export_audit[1])
        args.out.mkdir(mode=0o700)
        _ = (args.out / "audit.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
    elif args.preview is None and args.out is None and args.votes is None:
        _ = sys.stdout.write(
            json.dumps(diagnose(args.bundle, args.previous_order), indent=2, sort_keys=True) + "\n"
        )
    elif args.preview and args.out and not args.previous_order:
        recheck(
            args.bundle,
            args.preview,
            args.out,
            phase=args.phase,
            votes=args.votes,
            wire_order=args.wire_order,
        )
    else:
        parser.error("Use --preview and --out together, without --previous-order")


if __name__ == "__main__":
    main()
