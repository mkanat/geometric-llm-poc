"""Check the visible contracts of v9's three generated chat sources."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


_FACT_NAMES = ["Subject", "Owner", "Zone", "Units", "Latency", "Status"]
_KV_FIELDS = {
    key: field
    for field, aliases in zip(
        _FACT_NAMES,
        (
            "Item Entity Target Asset",
            "Lead Assignee Custodian Steward",
            "Region Sector Site District",
            "Count Quantity Volume Load",
            "Delay Response Timing Metric",
            "State Condition Status",
        ),
        strict=True,
    )
    for key in aliases.split()
}
_FACT_CLAUSES = (
    (r"Subject (.+) has status (.+)", ("Subject", "Status")),
    (r"Owner is (.+)", ("Owner",)),
    (r"Zone is (.+)", ("Zone",)),
    (r"Units? count is (\d+)|(\d+) units", ("Units",)),
    (r"Latency is (\d+ (?:ms|milliseconds))", ("Latency",)),
    (
        r"Unit count is (\d+) and latency is (\d+ (?:ms|milliseconds))",
        ("Units", "Latency"),
    ),
    (r"(.+) owns (.+) in zone (.+)", ("Owner", "Subject", "Zone")),
    (
        r"(.+) in zone (.+) is owned by (.+) and has status (.+)",
        ("Subject", "Zone", "Owner", "Status"),
    ),
)


@dataclass(frozen=True, slots=True)
class _FactResponse:
    family: str
    header: str | None
    forbidden: list[str]
    marker: str | None = None
    clauses: Sequence[str] = ()


def quoted_labels(text: str) -> list[str]:
    return re.findall(r"\x60([^\x60]+)\x60", text)


def _capture(pattern: str, text: str) -> str:
    match = re.search(pattern, text)
    assert match, f"Missing required pattern {pattern}"
    return match[1]


def _word(text: str, word: str) -> bool:
    return (
        re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) is not None
    )


def _fields(lines: Sequence[str], separator: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in lines:
        key, value = line.split(separator, 1)
        assert key
        assert value
        assert key not in fields, "Repeated field"
        fields[key] = value
    return fields


def _list_items(directions: str, rows: list[str]) -> tuple[str, list[str]]:
    labels = quoted_labels(directions)
    if "numbered" in directions:
        indices = [
            int(label[:-2]) for label in labels if re.fullmatch(r"\d+\. ", label)
        ]
        assert indices == ([1] if len(rows) == 1 else [1, len(rows)])
        if match := re.search(r"(\d+) numbered", directions):
            assert len(rows) == int(match[1])
        marker = "numbered"
        prefixes = [f"{idx}. " for idx in range(1, len(rows) + 1)]
    else:
        (marker,) = (label for label in labels if label in {"- ", "* ", "+ ", "• "})
        if match := re.search(r"(\d+) (?:bullet|items)", directions):
            count = int(match[1])
        else:
            assert "single bullet" in directions
            count = 1
        assert len(rows) == count
        prefixes = [marker] * count
    assert rows
    assert all(
        row.startswith(prefix) and row[len(prefix) :]
        for row, prefix in zip(rows, prefixes, strict=True)
    )
    return marker, [
        row[len(prefix) :] for row, prefix in zip(rows, prefixes, strict=True)
    ]


def _check_fact_clauses(facts: Mapping[str, str], clauses: Sequence[str]) -> None:
    seen: set[str] = set()
    for clause in clauses:
        for pattern, names in _FACT_CLAUSES:
            if match := re.fullmatch(pattern, clause):
                values = [
                    value.replace(" milliseconds", " ms")
                    for value in match.groups()
                    if value is not None
                ]
                assert all(
                    facts[name] == value
                    for name, value in zip(names, values, strict=True)
                ), "Incorrect fact relation"
                seen.update(names)
                break
        else:
            raise AssertionError("Unsupported or ungrounded fact clause")
    assert seen == facts.keys(), "Facts omitted"


def _check_fact_response(
    directions: str,
    answer: str,
    facts: Mapping[str, str],
) -> _FactResponse:
    labels = quoted_labels(directions)
    status = facts["Status"]
    assert status in labels
    assert _word(answer, status)
    forbidden = labels[labels.index(status) + 1 :]
    assert 1 <= len(forbidden) <= 2
    assert not any(_word(answer, word) for word in forbidden)
    header = (
        labels[0]
        if directions.startswith(("Rewrite ", "Start with ", "Begin with ", "Write "))
        else None
    )
    rows = answer.split("\n")
    if header:
        assert rows.pop(0) == header, "Wrong header"
    if "key-value" in directions:
        keys = [label[:-2] for label in labels if label.endswith(": ")]
        requested = _fields(rows, ": ")
        assert keys == list(requested)
        assert len(keys) == int(_capture(r"(\d+) key-value", directions))
        status_is_field = any(_KV_FIELDS[key] == "Status" for key in keys)
        for key, value in requested.items():
            name = _KV_FIELDS[key]
            suffix = f" ({status})" if name == "Subject" and not status_is_field else ""
            assert value == facts[name] + suffix, "Incorrect key-value relation"
        return _FactResponse("kv", header, forbidden)
    if "single paragraph" in directions:
        assert len(rows) == 1
        assert answer.endswith(".")
        clauses = answer[:-1].split(". ")
        assert len(clauses) == int(_capture(r"(\d+) sentences", directions))
        _check_fact_clauses(facts, clauses)
        return _FactResponse("paragraph", header, forbidden)
    marker, clauses = _list_items(directions, rows)
    _check_fact_clauses(facts, clauses)
    family = (
        "bare_bullets"
        if header is None
        else "headed_numbered"
        if marker == "numbered"
        else "headed_bullets"
    )
    return _FactResponse(family, header, forbidden, marker, clauses)


def _check_fact_chat(texts: list[str]) -> str:
    prompt, answer, *tail = texts
    notes, directions = prompt.split("\n\n")
    title, *lines = notes.splitlines()
    assert title == "Facts:"
    assert all(line.startswith("- ") for line in lines)
    facts = _fields([line[2:] for line in lines], ": ")
    assert list(facts) == _FACT_NAMES
    assert re.fullmatch(r"[1-9]\d*", facts["Units"])
    assert re.fullmatch(r"[1-9]\d* ms", facts["Latency"])
    initial = _check_fact_response(directions, answer, facts)
    if not tail:
        return initial.family
    revision, revised = tail
    assert initial.marker
    assert revision.startswith("Revise that output:")
    assert len(initial.clauses) == int(_capture(r"(\d+) items", revision))
    rows = revised.split("\n")
    labels = quoted_labels(revision)
    if initial.header:
        assert labels[0] == initial.header
        assert rows.pop(0) == initial.header
    else:
        assert "no header line" in revision
    assert labels[-1] not in initial.forbidden
    assert not any(_word(revised, word) for word in [*initial.forbidden, labels[-1]])
    revised_marker, revised_clauses = _list_items(revision, rows)
    assert revised_marker != initial.marker, "Revision kept the old marker"
    assert revised_clauses == initial.clauses, "Revision changed facts"
    return "revision"


def _check_notes(prompt: str, answer: str) -> str:
    directions, notes_blob = prompt.split("\n\n")
    assert directions.endswith(
        "Use one line per note in the order given. Capitalize the first letter and add a period to each note. Keep the wording."
    )
    notes = notes_blob.split(" / ")
    assert 1 <= len(notes) <= 5
    assert all(note and note[0].islower() for note in notes)
    report_count = None
    for note in notes:
        if match := re.fullmatch(r"the .+ reviewed (\d+) reports about the .+", note):
            report_count = match[1]
        elif match := re.fullmatch(r"all (\d+) reports are now logged", note):
            assert match[1] == report_count, (
                "Reports mentioned before they are introduced"
            )
        elif note.startswith("the review took "):
            assert report_count is not None, "Review mentioned before it is introduced"
    rows = answer.split("\n")
    if not directions.startswith(
        ("Output ONLY", "Provide ", "Give ", "List ", "Respond ")
    ):
        assert rows.pop(0) == quoted_labels(directions)[0]
    _, items = _list_items(directions, rows)
    assert items == [note[0].upper() + note[1:] + "." for note in notes], (
        "Note wording or order changed"
    )
    assert not _word(answer, quoted_labels(directions)[-1])
    return "notes"


def _clock_end(start: str, duration: str) -> str:
    match = re.fullmatch(r"(1[0-2]|[1-9]):([0-5]\d) ([ap]m)", start)
    assert match
    assert int(duration) > 0
    hour = int(match[1]) % 12 + (12 if match[3] == "pm" else 0)
    end = (hour * 60 + int(match[2]) + int(duration)) % (24 * 60)
    hour, minute = divmod(end, 60)
    return f"{hour % 12 or 12}:{minute:02d} {'am' if hour < 12 else 'pm'}"


def _brief_layout(  # noqa: PLR0911
    directions: str,
    answer: str,
    facts: Mapping[str, str],
) -> tuple[str, list[str]]:
    lines = answer.split("\n")
    if "Markdown bullets" in directions:
        count = int(_capture(r"exactly (\d+) Markdown bullets", directions))
        assert len(lines) == count
        assert all(line.startswith("- ") for line in lines)
        return "checklist", [" ".join(line[2:] for line in lines)]
    if "exactly two paragraphs" in directions:
        first, separator, second = lines
        assert first
        assert second
        assert separator == "***"
        return "newsletter", [f"{first} {second}"]
    if "double angle brackets" in directions:
        title = _capture(
            r'Put the title "([^"]+)" inside double angle brackets', directions
        )
        assert title == facts["Event"].title()
        assert lines[:2] == [f"<<{title}>>", ""]
        return "bulletin", ["\n".join(lines[2:])]
    if "Markdown bold" in directions:
        day = facts["When"].split(" at ")[0]
        room = facts["Venue"].split(", ")[1]
        assert sorted(re.findall(r"\*\*([^*]+)\*\*", answer)) == sorted([day, room])
        return "group_chat", [answer.replace("**", "")]
    if "Dear [Name]" in directions:
        assert lines[:2] == ["Dear [Name]", ""]
        assert answer.count("[Name]") == 1
        return "email", ["\n".join(lines[2:])]
    if "quotation marks" in directions:
        assert len(answer) > 2
        assert answer[0] == answer[-1] == '"'
        return "spoken", [answer[1:-1]]
    if "Use the headings" in directions:
        headings = ["When and where?", "What should I bring?", "What will we do?"]
        if "Capacity" in facts:
            assert "Add a final heading How do I register?" in directions
            headings.append("How do I register?")
        sections = answer.split("\n\n")
        assert len(sections) == len(headings)
        assert all(
            section.startswith(heading + "\n")
            for heading, section in zip(headings, sections, strict=True)
        )
        return "faq", [section.split("\n", 1)[1] for section in sections]
    if "lowercase" in directions:
        assert len(lines) == 1
        assert answer.islower()
        return "alert_lower", [answer]
    assert "uppercase" in directions
    assert len(lines) == 1
    assert answer.isupper()
    return "alert_upper", [answer]


def _brief_relations(  # noqa: PLR0914
    facts: Mapping[str, str],
    item: str,
    host: str | None,
) -> list[str]:
    match = re.fullmatch(r"(\w+) at (\d+:\d\d [ap]m) for (\d+) minutes", facts["When"])
    assert match, "Missing time, day or duration"
    day, start, duration = match.groups()
    end = _clock_end(start, duration)
    event, audience = (re.escape(facts[name]) for name in ("Event", "Audience"))
    day, start, end, item = (re.escape(value) for value in (day, start, end, item))
    venue, room = (re.escape(value) for value in facts["Venue"].split(", "))
    first, last = (
        re.escape(facts[name]) for name in ("First activity", "Final activity")
    )
    opening = (
        rf"(?:Our {day} {event} for {audience} runs from {start} to {end}"
        rf"|Join us on {day} from {start} to {end} for a {event} for {audience}"
        rf"|The {event} for {audience} starts at {start} on {day} and ends at {end})\."
    )
    if "Room change" in facts:
        old, reason = (
            facts["Room change"]
            .removeprefix("previously the ")
            .split(", moved because ")
        )
        place = (
            rf"The meeting place has changed because {re.escape(reason)}\. "
            rf"Meet in the {room} at {venue} instead of the {re.escape(old)}\."
        )
    else:
        place = rf"(?:Meet in the {room} at {venue}|We will meet at {venue} in the {room})\."
    supplies = rf"(?:Please bring {item}|Bring {item} with you|You will need to bring {item})\."
    agenda = (
        rf"(?:First you will {first}\. To finish you will {last}"
        rf"|We will {first} and then {last}|You will {first} before you {last})\."
    )
    parts = [f"{opening} {place}", supplies, agenda]
    if host is not None:
        seats = _capture(r"^(\d+) people$", facts["Capacity"])
        email = re.escape(host)
        parts.append(
            rf"There are {seats} places\. (?:Email {email} to reserve a place|To book a seat please email {email})\."
        )
    return parts


def _check_brief(prompt: str, answer: str) -> str:
    request, notes, directions = prompt.split("\n\n")
    assert request.endswith(
        "Include all the information and address the participants directly."
    )
    lines = notes.splitlines()
    facts = _fields([line for line in lines if " — " in line], " — ")
    required = {
        "When",
        "Venue",
        "Event",
        "Audience",
        "First activity",
        "Final activity",
    }
    assert required <= facts.keys() <= required | {"Capacity", "Room change"}
    extras = "\n".join(line for line in lines if " — " not in line)
    item = _capture(r"(?m)^Participants bring ([^\n]+)$", extras)
    host = (
        _capture(r"(?m)^Reserve a place by emailing ([^\n]+)$", extras)
        if "Capacity" in facts
        else None
    )
    assert len(extras.splitlines()) == (1 if host is None else 2)
    assert (
        "Give the start and calculated end times instead of the duration." in directions
    )
    assert "Keep the activities in order." in directions
    genre, sections = _brief_layout(directions, answer, facts)
    patterns = _brief_relations(facts, item, host)
    if genre != "faq":
        patterns = [" ".join(patterns)]
    flags = re.IGNORECASE if genre.startswith("alert_") else 0
    assert all(
        re.fullmatch(pattern, section, flags)
        for pattern, section in zip(patterns, sections, strict=True)
    ), "Brief changed, contradicted or omitted a source relation"
    if "Do not use any commas." in directions:
        assert "," not in answer
    if match := re.search(r'End with the exact sentence "([^"]+)"', directions):
        assert answer.endswith(match[1]), "Wrong exact ending"
    if match := re.search(r"Use fewer than (\d+) words\.", directions):
        assert len(answer.split()) < int(match[1]), "Brief exceeds the word limit"
    keyword = _capture(r'Use the word "([^"]+)" at least once\.', directions)
    assert _word(answer, keyword), "Required word is missing"
    if genre.startswith("alert_"):
        assert keyword == (
            keyword.lower() if genre == "alert_lower" else keyword.upper()
        ), "Keyword conflicts with alert case"
    return f"brief_{genre}"


def check_chat_conversation(messages: Sequence[Mapping[str, object]]) -> str:
    """Check generated role/content messages and return their visible family.

    The checker recognizes the v9 generators' renderings and verifies them
    against facts and constraints in the user turns. It is a corpus check for
    those templates and raises AssertionError on a contract violation.
    """
    roles = [message.get("role") for message in messages]
    assert roles in (["user", "assistant"], ["user", "assistant"] * 2)
    texts: list[str] = []
    for message in messages:
        assert message.keys() == {"role", "content"}, "Unexpected generated chat channel"
        value = message.get("content")
        assert isinstance(value, str)
        assert value
        assert value.strip() == value
        texts.append(value)
    try:
        if texts[0].startswith("Facts:\n"):
            return _check_fact_chat(texts)
        assert len(texts) == 2
        prompt, answer = texts
        if "Use one line per note in the order given." in prompt:
            return _check_notes(prompt, answer)
        return _check_brief(prompt, answer)
    except (IndexError, KeyError, ValueError) as error:
        raise AssertionError("Malformed generated chat") from error
