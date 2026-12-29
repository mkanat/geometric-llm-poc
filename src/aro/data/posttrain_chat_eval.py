"""Held-out instruction following. Drafts test lexical constraints, not prose quality."""

from __future__ import annotations

import hashlib
import json
import random
import re
from itertools import permutations
from typing import Literal, cast

from aro.data.chat_format import ChatConversation, ChatTurn, JsonValue
from aro.data.posttrain_tasks import Task

# Separate subjects, objects, names and drafting vocabulary across splits.
_TOPICS = {
    "dev": (
        ("Museum", "vase coin mask statue crown scroll"),
        ("Bakery", "cake muffin pie roll tart cookie"),
        ("Garden", "rose lily fern tulip daisy mint"),
        ("Workshop", "saw drill hammer file wrench clamp"),
        ("Orchestra", "harp flute drum violin horn cello"),
        ("Campsite", "tent stove lantern blanket compass map"),
        ("Studio", "brush canvas easel sketch palette pen"),
        ("Library", "novel atlas journal magazine dictionary comic"),
    ),
    "locked": (
        ("Theater", "wig cape script curtain prop costume"),
        ("Market", "apple lemon pear melon peach plum"),
        ("Harbor", "anchor sail rope bell net paddle"),
        ("Kitchen", "spoon pot knife whisk plate cup"),
        ("School", "pencil chalk ruler notebook eraser folder"),
        ("Station", "ticket bag trunk cart parcel stamp"),
        ("Boutique", "scarf shoe skirt shirt belt jacket"),
        ("Foundry", "gear pipe bolt chain spring wheel"),
    ),
}
_NAMES = {
    "dev": "Ada Finn Jo Kai Mona Ravi Tess Will",
    "locked": "Bea Gus Ira Lou Omar Pia Sam Vera",
}
_VERBS = {
    "dev": "Find Bring Check Show Move",
    "locked": "Locate Fetch Inspect Hide Return",
}
_ADJECTIVES = {
    "dev": "Lost Golden Tiny Secret Wild",
    "locked": "Hidden Silver Strange Ancient Quiet",
}
_NARROW = ("errands", "titles", "shortlist", "sequence")
_BROAD = ("correction", "swap", "dispatch", "index")


def _status(
    rng: random.Random, subject: str, items: list[str]
) -> tuple[str, list[str], str]:
    """Ask for invented updates without feeding the model sentences to copy."""
    place = ("an " if subject[0] in "AEIOU" else "a ") + subject.lower()
    lead = rng.choice(
        (
            f"Write a fictional status note for {place}.",
            f"I need a made-up progress report from {place}.",
            f"Imagine you work at {place}. Send me a brief project update.",
            f"Draft a sample staff bulletin about an imaginary {subject.lower()}.",
        )
    )
    avoid = rng.choice(("pending", "delayed", "urgent", "ready"))
    topics = ", ".join(items)
    request = (
        f"{lead} Invent a different update for each item in this order ({topics}). "
        "Include the item's name as a word, ignoring case, and no other listed name in that update. "
        "Vary the wording beyond the names. "
        f"Use 4 to 14 words per update. Avoid the word '{avoid}'."
    )
    phrases = (
        "The {} is on display.",
        "We just found the {}.",
        "A new {} arrived today.",
    )
    example = [
        phrase.format(item) for phrase, item in zip(phrases, items, strict=False)
    ]
    return request, example, avoid


def _draft(
    rng: random.Random, split: str, family: str, subject: str, objects: list[str]
) -> tuple[str, list[str], list[str], str]:
    errands = family == "errands"
    starts = rng.sample(
        (_VERBS if errands else _ADJECTIVES)[split].split(), len(objects)
    )
    pairs = [f"{start} {item}" for start, item in zip(starts, objects, strict=True)]
    if errands:
        lead = rng.choice(
            ("Invent errands for a fictional", "Write instructions for an imaginary")
        )
        prompt = f"{lead} {subject.lower()} helper."
        middle = ("the missing", "our spare", "the old")
        avoid = rng.choice(("now", "please", "quickly"))
    else:
        lead = rng.choice(
            (
                "Invent story titles about the",
                "Draft chapter names for a tale about the",
            )
        )
        prompt = f"{lead} {subject.lower()}."
        middle = ("Dreams of the", "Tales of the", "Days with the")
        avoid = rng.choice(("new", "last", "first"))
    example = [
        f"{start} {bridge} {item}"
        for start, bridge, item in zip(starts, middle, objects, strict=False)
    ]
    ends = ", ".join(
        f"{start} ... {item}" for start, item in zip(starts, objects, strict=True)
    )
    rules = (
        f"Use these first and last word pairs in order ({ends}). "
        f"Add 2 to 5 words between each pair. Use different middle phrases (ignoring case and spacing) and never use the word '{avoid}'. "
        "Use only English letters and spaces inside each item, with any capitalization."
    )
    return f"{prompt} {rules}", pairs, example, avoid


def _extract(
    rng: random.Random, family: str, subject: str, objects: list[str], count: int
) -> tuple[str, list[str]]:
    items = objects[:count]
    if family == "shortlist":
        items = objects[: count + 1]
        records = [f"{item} (ready)" for item in items]
        for item in objects[len(items) :]:
            records.insert(rng.randrange(len(records) + 1), f"{item} (pending)")
        lead = rng.choice(("Pick any", "I need a shortlist of"))
        request = (
            f"{lead} {count} distinct ready items in source order. Skip pending items."
        )
    else:
        if rng.choice((True, False)):
            objects.reverse()
            request = f"Give me the items with the {count} highest numbers, largest number first."
        else:
            request = f"List the items with the {count} lowest numbers in ascending number order."
        records = [f"{i}. {item}" for i, item in enumerate(objects, 1)]
        rng.shuffle(records)
    prompt = f"{subject} inventory — {' / '.join(records)}. {request} Write just the corresponding item names, in any case, with no punctuation inside each name."
    return prompt, items


def _change_roster(  # noqa: PLR0913
    rng: random.Random,
    family: str,
    owners: dict[str, str],
    keep: list[str],
    new_owner: str,
    *,
    alternate: bool,
) -> str:
    first, second = rng.sample(keep, 2)
    if family == "correction":
        target = second if alternate else first
        owners[target] = new_owner
        return rng.choice(
            (
                f"{new_owner} now owns the {target}.",
                f"Reassign the {target} to {new_owner}.",
            )
        )
    by_item = rng.choice((True, False))
    if alternate:
        return f"Keep the owners of {first} and {second} as they are."
    owners[first], owners[second] = owners[second], owners[first]
    if by_item:
        return f"Swap the owners of {first} and {second}."
    return f"Have {owners[first]} and {owners[second]} trade items."


def _assign(  # noqa: PLR0913, PLR0917
    rng: random.Random,
    split: str,
    family: str,
    subject: str,
    objects: list[str],
    count: int,
    *,
    alternate: bool,
) -> tuple[tuple[ChatTurn, ...], str, list[str], str]:
    names = rng.sample(_NAMES[split].split(), len(objects) + 1)
    owners = dict(zip(objects, names[:-1], strict=True))
    keep = objects[:count]
    rows = objects.copy()
    rng.shuffle(rows)
    history: tuple[ChatTurn, ...] = ()
    layout = "item: owner"
    if family in {"correction", "swap"}:
        records = ", ".join(f"{item} ({owners[item]})" for item in keep)
        history = (
            ChatTurn(
                "user",
                f"Repeat this {subject.lower()} roster exactly, including the parentheses.\n{records}",
            ),
            ChatTurn("assistant", records),
        )
        request = _change_roster(
            rng, family, owners, keep, names[-1], alternate=alternate
        )
        request += " Show the full roster in the original item order."
    elif family == "dispatch":
        active, inactive = rng.sample(("north", "south", "east", "west"), 2)
        entries = [
            f"{owners[item]} has the {item} ({active if item in keep else inactive})"
            for item in rows
            if item in objects[: 2 * count]
        ]
        lead = rng.choice(("Keep only entries for", "Send me the roster for just"))
        region = inactive if alternate else active
        request = f"{subject} assignments — {' / '.join(entries)}. {lead} {region}, in source order."
        if alternate:
            keep = objects[count : 2 * count]
        keep = [item for item in rows if item in keep]
    else:
        records = ", ".join(f"{item} belongs to {owners[item]}" for item in keep)
        lead = rng.choice(("Index these by owner", "Make an owner directory"))
        order = "Z to A" if alternate else "A to Z"
        request = f"{subject} — {records}. {lead}, sorted by owner from {order}."
        layout = "owner: item"
        keep.sort(key=owners.__getitem__, reverse=alternate)
    pairs = [
        f"{item}: {owners[item]}" if family != "index" else f"{owners[item]}: {item}"
        for item in keep
    ]
    return (
        history,
        f"{request} Use only '{layout}' pairs with a colon, in any case.",
        pairs,
        json.dumps([objects, names, rows]),
    )


def _alternate_format(title: str, count: int, marker: str, *, status: bool) -> str:
    heading = (
        f"The first line must say exactly '{title}'." if title else "Skip the heading."
    )
    if marker == "numbered":
        bullet = "Number them 1., 2. and so on."
    elif marker == "-" and status:
        bullet = "Each bullet must start with '- '."
    else:
        bullet = f"Begin each item with '{marker}'."
    number = "two" if count == 2 else "three"
    return f"{heading} Give me {number} items on separate lines. {bullet} Include nothing else."


def _list_format(
    rng: random.Random, title: str, count: int, marker: str, *, status: bool
) -> str:
    style = {
        "numbered": "numbered from 1 with a period",
        "": "without bullets or numbers",
    }.get(marker, f"marked with '{marker}'")
    heading = (
        f"Start with the exact heading '{title}' on its own line. "
        if title
        else "No heading. "
    )
    form = f"{heading}Write exactly {count} item lines {style}. No extra lines."
    if status and marker == "-":
        bullets = "two" if count == 2 else "three"
        form = rng.choice(
            (
                f"{heading}Write exactly {count} bullet lines starting with '- '. No extra text.",
                f"Use '{title}' alone as the first line, followed by exactly {bullets} bullet points. Start each with '- '.",
                f"{heading}I want {bullets} separate lines below it, each beginning with '- '. Nothing else.",
                f"Put '{title}' on a line by itself above {count} dash bullets ('- '). Write only the heading and the list.",
            )
        )
    return form


def _objects(  # noqa: PLR0913, PLR0917
    rng: random.Random,
    nouns: str,
    subject_index: int,
    family: str,
    cycle: int,
    slot: int,
) -> list[str]:
    # Walk ordered object pairs without replacement before varying the rest.
    pairs = list(permutations(nouns.split(), 2))
    position = 7 * cycle + 2 * slot
    if family == "status":
        # Two slots per row can host notes. Allocate separate pairs in each four-cycle block.
        ordinal = 4 * (cycle // 4) + 2 * (cycle % 2) + slot
        position = 7 * ordinal
    first = pairs[(position + subject_index) % len(pairs)]
    other = [word for word in nouns.split() if word not in first]
    return [*first, *rng.sample(other, len(other))]


def make_chat_eval(  # noqa: PLR0914
    seed: int, index: int, *, split: Literal["dev", "locked"], broad: bool
) -> Task:
    """Interleave families and subjects independently of the requested panel size."""
    if split not in _TOPICS or index < 0:
        raise ValueError("Expected development or locked split and nonnegative index")
    families = _BROAD if broad else _NARROW
    # A block of sixteen different problems is followed by their matched variants.
    block, offset = divmod(index, 32)
    alternate = offset >= 16
    row, slot = divmod(16 * block + offset % 16, len(families))
    family = families[slot]
    cycle, topic = divmod(row, len(_TOPICS[split]))
    subject, nouns = _TOPICS[split][(topic + slot + seed) % len(_TOPICS[split])]
    rng = random.Random(f"chat-v2:{seed}:{split}:{family}:{row}")  # noqa: S311
    if family in {"errands", "titles"} and (cycle // 2 + topic // 2) % 2:
        family = "status"
    objects = _objects(
        rng, nouns, seed + (topic + slot) % len(_TOPICS[split]), family, cycle, slot
    )
    count = 2 + (cycle + topic + slot) % 2
    history: tuple[ChatTurn, ...] = ()
    avoid = ""
    source = ""
    if broad:
        history, request, items, source = _assign(
            rng, split, family, subject, objects, count, alternate=alternate
        )
        example = items
    elif family == "status":
        items = objects[:count]
        request, example, avoid = _status(rng, subject, items)
    elif family in {"errands", "titles"}:
        request, items, example, avoid = _draft(
            rng, split, family, subject, objects[:count]
        )
    else:
        request, items = _extract(rng, family, subject, objects, count)
        example = items[:count]

    marker = rng.choice(("-", "*", "numbered", "" if broad else "+"))
    title = rng.choice(("", f"{subject} {rng.choice(('List', 'Notes', 'Brief'))}"))
    if family == "status":
        # Retain the headed, source-free dash-list task, in multiple phrasings.
        marker = "-" if (cycle + slot) % 2 else rng.choice(("-", "*", "numbered"))
        title = (
            f"{subject} Update" if topic % 2 else f"REPORT-{rng.randrange(1000, 10000)}"
        )
    form = _list_format(rng, title, count, marker, status=family == "status")
    style_first = rng.choice((True, False))
    if alternate and not broad:
        form = _alternate_format(title, count, marker, status=family == "status")
        style_first = not style_first
    prompt = f"{form}\n{request}" if style_first else f"{request}\n{form}"
    turns = (*history, ChatTurn("user", prompt))
    lines = [title] if title else []
    for i, item in enumerate(example, 1):
        prefix = f"{i}." if marker == "numbered" else marker
        lines.append(f"{prefix} {item}".strip())
    canonical = json.dumps(
        [family, source or items, count, avoid], separators=(",", ":")
    )
    panel = "comp_chat" if broad else "chat"
    return Task(
        task_id=f"{panel}_v2_{split}_{seed}_{index}",
        group_id=f"{panel}_v2_{hashlib.sha256(canonical.encode()).hexdigest()}",
        domain="chat",
        prompt_turns=turns,
        private_key={
            "family": family,
            "canonical_key": canonical,
            "chat_eval_version": 2,
            "variant": ("changed" if broad else "rephrased")
            if alternate
            else "original",
            "items": list[JsonValue](items),
            "count": count,
            "avoid": avoid,
            "marker": marker,
            "title": title,
        },
        max_new_tokens=128,
        reference_conversation=ChatConversation(
            (*turns, ChatTurn("assistant", "\n".join(lines)))
        ),
    )


def verify_chat_eval(task: Task, text: str) -> tuple[bool, str | None]:  # noqa: PLR0911
    """Check explicit constraints without matching drafts against the reference."""
    key = task.private_key
    lines = text.splitlines()
    if key["title"] and (not lines or lines.pop(0).strip() != key["title"]):
        return False, "heading"
    if len(lines) != key["count"]:
        return False, "line_count"
    actual: list[str] = []
    for i, line in enumerate(lines, 1):
        prefix = f"{i}." if key["marker"] == "numbered" else str(key["marker"])
        if key["family"] == "status" and prefix == "-":
            prefix = "- "
        if not line.strip().startswith(prefix):
            return False, "marker"
        body = line.strip().removeprefix(prefix).strip().lower()
        actual.append(re.sub(r"\s*:\s*", ": ", body))
    expected = [item.lower() for item in cast("list[str]", key["items"])]
    if key["family"] in {"errands", "titles", "status"}:
        return _verify_draft(
            actual, expected, str(key["avoid"]), status=key["family"] == "status"
        )
    if key["family"] == "shortlist":
        if actual != [item for item in expected if item in actual]:
            return False, "selection"
    elif actual != expected:
        return False, "content_or_order"
    return True, None


def _verify_draft(
    actual: list[str], expected: list[str], avoid: str, *, status: bool
) -> tuple[bool, str | None]:
    phrases: set[tuple[str, ...]] = set()
    if status:
        for line, topic in zip(actual, expected, strict=True):
            words = [match[0] for match in re.finditer(r"\w+", line)]
            count = sum(bool(re.search(r"\w", token)) for token in line.split())
            if not 4 <= count <= 14 or avoid in words:
                return False, "status_words"
            if set(expected).intersection(words) != {topic}:
                return False, "status_subject"
            phrases.add(tuple(word for word in words if word != topic))
    else:
        for draft, pair in zip(actual, expected, strict=True):
            words = draft.split()
            if (
                not re.fullmatch(r"[a-z ]+", draft)
                or not 4 <= len(words) <= 7
                or avoid in words
            ):
                return False, "draft_words"
            if [words[0], words[-1]] != pair.split():
                return False, "word_pair"
            phrases.add(tuple(words[1:-1]))
    if len(phrases) != len(actual):
        return False, "repeated_phrase"
    return True, None
