"""Independent admission checks for CD2's blind preview and scheduled SFT reviews.

Recompute conservative exposure directly from the decisions.
One source has one sampling cell in this recipe. Targeted findings are holds but
do not contribute to prevalence. Keep the original sample after substitutions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING, cast

from aro.train.posttrain_confirmation import (
    DIALOGUE,
    EDITS,
    json_digest,
    review_hashes,
    verify_confirmation,
    vote_label,
)
from aro.train.posttrain_confirmation import digest as _digest

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


_MAJOR = {
    "no_robots",
    "helpsteer2",
    "tulu3_wildchat",
    "squad_evidence",
    "hotpotqa",
    "opencodeinstruct",
    "openmathinstruct2",
    "local_if",
    *EDITS,
}
_SOURCE_LIMITS = {"local": 1, "opencodeinstruct": 10, "openmathinstruct2": 12}
_LIMITS = {"rows": 10, "tokens": 12, **_SOURCE_LIMITS}
_VERDICTS = {"p": "pass", "f": "fail", "u": "uncertain"}
# Frozen historical holds, previously used controls and still-unused earlier
# failures. Recreate from the public ledgers with tools.review_sft --second-look.
REVIEW_HISTORY_SHA256 = "f3c5593235606ea31c2127d413632bf5e21353bb7f89cc26aa502743c1cc8ef3"


def _object(value: object) -> dict[str, object]:
    if value is None or not isinstance(value, dict):
        raise ValueError("Missing CD2 audit summary or invalid section")
    return cast("dict[str, object]", value)


def _group(source: str) -> str:
    return "local" if source.startswith("local_") else source


def _counts(raw: object) -> dict[str, int]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Missing CD2 source coverage")
    entries = cast("dict[str,int]", raw)
    if any(not key or type(n) is not int or n < 1 for key, n in entries.items()):
        raise ValueError("Invalid CD2 source count")
    return entries


def _control_panel(report: Mapping[str, object]) -> dict[str, tuple[str, str, str]]:
    records = _object(report.get("case_votes"))
    seen: set[str] = set()
    panel: dict[str, tuple[str, str, str]] = {}
    for key, result in records.items():
        item = _object(result)
        row = _digest(item.get("row_sha256"))
        votes = _object(item.get("votes"))
        values = item.get("reference"), votes.get("match"), votes.get("challenge")
        if (
            row in seen or not key or votes.keys() != {"match", "challenge"}
            or any(v not in _VERDICTS.values() for v in values)
        ):
            raise ValueError("Repeated or incomplete CD2 control decisions")
        seen.add(row)
        panel[key] = cast("tuple[str, str, str]", values)
    return panel


def _verify_control_reader(
    report: Mapping[str, object], panel: dict[str, tuple[str, str, str]], slot: str, pos: int,
) -> None:
    receipt = _object(_object(report["readers"])[slot])
    form = json_digest(["calibration-v1", report["key_sha256"], report.get("seed"), slot])
    if type(report.get("seed")) is not int or receipt.get("audit_id") != form:
        raise ValueError("Incorrect CD2 control form or seed")
    order = sorted(panel, key=lambda case: json_digest([form, case]))
    differences = [
        {"case": k, "ref": f"1:{i}", "expected": panel[k][0], "actual": panel[k][pos]}
        for i, k in enumerate(order, 1)
        if panel[k][0] != panel[k][pos]
    ]
    matrix = {v: Counter(row[pos] for row in panel.values() if row[0] == v) for v in _VERDICTS.values()}
    actual = _object(_object(report["overall"])["reference_by_vote"])
    if receipt.get("differences") != differences or json_digest(actual.get(slot)) != json_digest(matrix):
        raise ValueError("Incomplete CD2 control decisions or different reader matrix")


def verify_reader_validation(report: Mapping[str, object]) -> None:
    """Replay the frozen calibration rule. Establish worker independence and reference quality separately."""
    for key in ("key_sha256", "rubric_sha256", "delivery_sha256", "disposition_sha256"):
        _ = _digest(report.get(key))
    readers = _object(report.get("readers"))
    if readers.keys() != {"match", "challenge"}:
        raise ValueError("Missing CD2 independent control readers")
    for key in ("audit_id", "votes_sha256"):
        if len({_digest(_object(r).get(key)) for r in readers.values()}) != 2:
            raise ValueError("Repeated CD2 control form or ballot")
    overall = _object(report.get("overall"))
    panel = _control_panel(report)
    counts = Counter(v[0] for v in panel.values())
    if (
        counts != _counts(overall.get("reference_counts"))
        or counts["fail"] < 48 or counts["pass"] < 24 or counts["uncertain"] < 4
        or _object(overall.get("reference_by_vote")).keys() != readers.keys()
    ):
        raise ValueError("Insufficient or inconsistent CD2 control decisions")
    for i, slot in enumerate(("match", "challenge"), 1):
        _verify_control_reader(report, panel, slot, i)
    for key in ("defects_accepted", "ambiguous_accepted", "clean_unanimously_failed"):
        if overall.get(key) != []:
            raise ValueError(f"Unresolved CD2 shared control error in {key}")
    withheld: list[str] = []
    for case, (truth, a, b) in panel.items():
        if (truth != "pass" and a == b == "pass") or (truth == "pass" and a == b == "fail"):
            raise ValueError("Unresolved CD2 shared control error")
        if truth == "pass" and (a != "pass" or b != "pass"):
            withheld.append(case)
    lost = overall.get("clean_withheld")
    if not isinstance(lost, list) or sorted(cast("list[str]", lost)) != sorted(withheld) or len(withheld) > 2:
        raise ValueError("Excessive or inconsistent CD2 clean control losses")


def verify_fresh_ballots(
    controls: Mapping[str, object], preview: Mapping[str, object], scheduled: Mapping[str, object],
) -> None:
    """Reject file reuse across qualification, diagnosis, confirmation and both populations."""
    readers = _object(controls["readers"])
    used = {_digest(_object(x)["votes_sha256"]) for x in readers.values()}
    for report in (preview, scheduled):
        for section in (report, _object(report["confirmation"])):
            receipts = review_hashes(section)
            if not used.isdisjoint(receipts):
                raise ValueError("Reused CD2 ballot across review stages")
            used.update(receipts)


def verify_review_history(
    historical: Mapping[str, object],
    validation: Mapping[str, object],
    preview: Mapping[str, object],
    scheduled: Mapping[str, object],
) -> None:
    """Tie both release populations and the qualification challenge to prior decisions."""
    history = _object(historical.get("review_history"))
    if json_digest(history) != REVIEW_HISTORY_SHA256:
        raise ValueError("Different CD2 review history")
    known = set(cast("list[str]", history["known_wires"]))
    for report in (preview, scheduled):
        if not known.issubset(cast("list[str]", report["held_wires"])):
            raise ValueError("Missing CD2 historical hold")
    labels = {
        _digest(_object(item)["row_sha256"]): _object(item)["reference"]
        for item in _object(validation["case_votes"]).values()
    }
    if not labels.keys().isdisjoint(cast("list[str]", history["prior_controls"])):
        raise ValueError("Reused CD2 calibration example")
    misses = cast("list[str]", history["unused_defects"])
    if sum(labels.get(key) == "fail" for key in misses) < 48:
        raise ValueError("Missing actual prior CD2 failures in reader qualification")


@dataclass
class _Exposure:
    rows: Counter[str] = field(default_factory=Counter)
    scored: Counter[str] = field(default_factory=Counter)

    def add(self, source: str, score: int) -> None:
        self.rows[source] += 1
        self.scored[source] += score

    def total(self, group: str) -> int:
        return sum(n for src, n in self.rows.items() if _group(src) == group)

    def check_verdicts(self, raw: object) -> None:
        """Compare one queue or sample cell with the skill's original summary.json."""
        group = _object(raw)
        if group.get("pending") != 0 or group.get("selected") != self.rows.total():
            raise ValueError("Incomplete CD2 audit queue")
        by_verdict = _object(group.get("exposure_by_verdict"))
        for name in _VERDICTS.values():
            if group.get(name) != self.rows[name]:
                raise ValueError("CD2 audit verdict counts differ")
            if self.rows[name] or name in by_verdict:
                expected = {
                    "known_rows": self.rows[name],
                    "known_sum": self.scored[name],
                }
                if _object(by_verdict.get(name)).get("scored_tokens") != expected:
                    raise ValueError("CD2 audit exposure differs by verdict")


@dataclass
class _Audit:
    sources: set[str]
    sample: _Exposure = field(default_factory=_Exposure)
    adverse: _Exposure = field(default_factory=_Exposure)
    added: _Exposure = field(default_factory=_Exposure)
    removed: _Exposure = field(default_factory=_Exposure)
    seen: dict[str, tuple[str, int, str]] = field(default_factory=dict)
    random: _Exposure = field(default_factory=_Exposure)
    targeted: _Exposure = field(default_factory=_Exposure)
    by_source: dict[str, _Exposure] = field(default_factory=dict)

    def read(self, entries: object) -> None:
        if not isinstance(entries, list) or not entries:
            raise ValueError("Missing CD2 review decisions")
        for key, kind, src, score, votes in cast("list[tuple[str,str,str,int,str]]", entries):
            if _digest(key) in self.seen or src not in self.sources or type(score) is not int or score <= 0:
                raise ValueError("Repeated or invalid CD2 review decision")
            if kind not in {"sample", "targeted"}:
                raise ValueError("Unexpected CD2 review queue")
            label = _VERDICTS[vote_label(src, votes)]
            if kind == "sample":
                self.random.add(label, score)
                self.by_source.setdefault(src, _Exposure()).add(label, score)
                self.sample.add(src, score)
                if label != "pass":
                    self.adverse.add(src, score)
            else:
                self.targeted.add(label, score)
            self.seen[key] = (src, score, votes)

    def reconcile(self, changes: object) -> None:
        if changes is None or not isinstance(changes, list):
            raise ValueError("Missing CD2 review change set")
        changed: set[str] = set()
        for key, kind, src, score, votes in cast("list[tuple[str,str,str,int,str]]", changes):
            if _digest(key) in changed or src not in self.sources or type(score) is not int or score <= 0:
                raise ValueError("Repeated or invalid CD2 change")
            changed.add(key)
            if kind == "removed" and votes == "-":
                if key in self.seen and self.seen[key][:2] != (src, score):
                    raise ValueError("Different source or exposure on removal")
                self.removed.add(src, score)
            elif kind == "added" and votes == "pp" and key not in self.seen:
                self.added.add(src, score)
            else:
                raise ValueError("Unexpected change or unreviewed replacement")
        if any(key not in changed and set(votes) - {"p", "-"} for key, (_, _, votes) in self.seen.items()):
            raise ValueError("An adverse vote remains in the candidate")

    def check_summary(self, raw: object, audit_id: str, original: _Exposure) -> None:
        summary = _object(raw)
        if summary.get("audit_id") != audit_id or summary.get("excluded_invalid_train_lines") != 0:
            raise ValueError("CD2 audit summary identity or population mismatch")
        _ = review_hashes(summary)
        self.random.check_verdicts(summary.get("sample"))
        self.targeted.check_verdicts(summary.get("targeted_only"))
        cells = summary.get("strata")
        if not isinstance(cells, list) or len(cast("list[object]", cells)) != len(self.sources):
            raise ValueError("Missing CD2 audit strata")
        remaining = self.sources.copy()
        for item in cast("list[object]", cells):
            cell = _object(item)
            src = cell.get("source")
            if not isinstance(src, str) or src not in remaining:
                raise ValueError("Unexpected or duplicate CD2 audit stratum")
            remaining.remove(src)
            exposure = {
                "known_rows": original.rows[src],
                "known_sum": original.scored[src],
            }
            if cell.get("rows") != original.rows[src] or cell.get("scored_tokens") != exposure:
                raise ValueError("CD2 review changes do not reconcile to the original population")
            self.by_source[src].check_verdicts(cell)

    def limits(self, final: _Exposure) -> _Exposure:
        original = _Exposure()
        bad_rows = Fraction(0)
        bad_scored = Fraction(0)
        for src in self.sources:
            rows = final.rows[src] + self.removed.rows[src] - self.added.rows[src]
            tokens = final.scored[src] + self.removed.scored[src] - self.added.scored[src]
            original.rows[src], original.scored[src] = rows, tokens
            sample_size, sample_score = self.sample.rows[src], self.sample.scored[src]
            if (
                sample_size < min(100 if src in _MAJOR else 20, rows)
                or not 0 < sample_size <= rows
                or not 0 < sample_score <= tokens - (rows - sample_size)
                or not 0
                <= final.rows[src] - self.added.rows[src]
                <= final.scored[src] - self.added.scored[src]
            ):
                raise ValueError(f"Insufficient or inconsistent review coverage for {src}")
            bad_rows += Fraction(rows * self.adverse.rows[src], sample_size)
            bad_scored += Fraction(tokens * self.adverse.scored[src], sample_score)
        if self.sample.total("local") < min(300, original.total("local")):
            raise ValueError("Insufficient pooled local review")
        _limit(
            "rows",
            bad_rows,
            original.rows.total(),
            self.added.rows.total(),
            final.rows.total(),
        )
        _limit(
            "tokens",
            bad_scored,
            original.scored.total(),
            self.added.scored.total(),
            final.scored.total(),
        )
        for group in _SOURCE_LIMITS:
            if not self.sample.total(group):
                raise ValueError(f"Missing CD2 review source {group}")
            rate = Fraction(self.adverse.total(group), self.sample.total(group))
            old = original.total(group)
            _limit(group, old * rate, old, self.added.total(group), final.total(group))
        return original


def _limit(name: str, bad: Fraction, old: int, added: int, final: int) -> None:
    # Give no credit for dropping known errors. Treat all additions as defective.
    percent = _LIMITS[name]
    if 100 * bad > percent * old or 100 * (bad + added) > percent * final:
        raise ValueError(f"CD2 review exceeds {name} limit including uncertainty or replacements")


def verify_review(
    document: Mapping[str, object],
    phase: str,
    digest: str,
    population: Mapping[str, object],
) -> str:
    """Check a compact vote ledger against the effective population. Return its independent audit ID."""
    if document.get("phase") != phase or document.get("population_sha256") != _digest(digest):
        raise ValueError("Review covers a different CD2 population")
    if document.get("open_families") != []:
        raise ValueError("Unresolved CD2 review families")
    rows = _counts(population.get("sources"))
    tokens = _counts(population.get("scores"))
    if rows.keys() != tokens.keys() or not (DIALOGUE & rows.keys()):
        raise ValueError("Incomplete CD2 review source coverage")
    paired = {src: rows[src] for src in (DIALOGUE | EDITS) & rows.keys()}
    if _counts(document.get("paired_screen")) != paired:
        raise ValueError("Missing independent screening of dialogue or edits")
    _ = _digest(document.get("screen_sha256"))
    _ = _digest(document.get("generator_review_sha256"))
    review = _Audit(set(rows))
    review.read(document.get("ballots"))
    review.reconcile(document.get("changes"))
    original = review.limits(_Exposure(Counter(rows), Counter(tokens)))
    audit_id = _digest(document.get("audit_id"))
    review.check_summary(document.get("summary"), audit_id, original)
    verify_confirmation(document, population)
    return audit_id


def _membership_requirements(
    preview: Mapping[str, object],
    scheduled: Mapping[str, object],
) -> tuple[set[str], dict[str, tuple[str, int]]]:
    held: set[str] = set()
    required: dict[str, tuple[str, int]] = {}
    removed: set[str] = set()
    for report in (preview, scheduled):
        history = report.get("held_wires")
        if not isinstance(history, list) or not history:
            raise ValueError("Missing CD2 historical exclusions")
        held.update(_digest(key) for key in cast("list[str]", history))
        for key, kind, src, score, _ in cast("list[tuple[str,str,str,int,str]]", report["changes"]):
            if kind == "removed":
                held.add(key)
                if report is scheduled:
                    removed.add(key)
            elif report is scheduled:
                required[key] = src, score
    for wire, _, src, score, _ in cast("list[tuple[str,str,str,int,str]]", scheduled["ballots"]):
        if wire not in removed:
            required[wire] = src, score
    return held, required


def verify_membership(
    records: Iterable[tuple[str, str, int]],
    preview: Mapping[str, object],
    scheduled: Mapping[str, object],
    eligibility: Mapping[str, object],
) -> None:
    """Match decisions to the actual scheduled body IDs and masks, even under renamed examples."""
    held, required = _membership_requirements(preview, scheduled)
    approvals = _object(eligibility.get("paired_wires"))
    paired: set[str] = set()
    seen: set[str] = set()
    actual = list(records)
    for wire, src, score in actual:
        if wire in held or wire in seen:
            raise ValueError("Held or repeated CD2 demonstration in schedule")
        seen.add(wire)
        if wire in required and required.pop(wire) != (src, score):
            raise ValueError("CD2 scheduled review source or exposure changed")
        if src in DIALOGUE or src in EDITS:
            if approvals.get(wire) != [src, score, "pp"]:
                raise ValueError("No paired approval for scheduled CD2 record")
            paired.add(wire)
    if required or approvals.keys() != paired:
        raise ValueError("Missing scheduled CD2 review record or stale approval")
    if json_digest(actual) != scheduled.get("final_frame_sha256"):
        raise ValueError("CD2 confirmation does not match actual scheduled order or exposure")
