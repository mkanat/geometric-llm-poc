"""Construct public retrieval probes and length-matched counterfactuals for B01."""

from __future__ import annotations

import hashlib
import json
import random
import string
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast
from urllib.request import urlopen

from aro.data.scaling_corpus import load_verified_tokenizer
from tools.build_context_panel import TOKENIZERS

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

    from tokenizers import Tokenizer

WINDOW = 2048
QA = "https://huggingface.co/datasets/RMT-team/babilong/resolve/ee0d588794c7ac098062ee0d247c733d62e94fe2/data/qa1"
LANDMARK = "https://raw.githubusercontent.com/epfml/landmark-attention/d963e504fa2424687c6cbd412b54f1626e832292/llama/run_test.py"
SHA = {
    "0k.json": "1101607845951d2b2a0e0f01ddc0fe2a3096ea8436f6bc7d7879dc5730993cd3",
    "1k.json": "5fc232c522cc6ffbd9389c5c87b74b906e93fb07919b3ad3822ac897ab0aff4d",
    "2k.json": "18cadfd7e93eeda8173290e0fd4eb5728103bce32bad77d34c1f8851795bbf26",
    "4k.json": "95dc878018194d3ff9f3d576f36768d302a48e1e7e012bdc13c163bc31ee3a30",
    "8k.json": "60e1b1fede3bfc0b2ff72f5fa013b0dcaec50eed96afeef4ef5e1ffb996df8ed",
    "landmark.txt": "80d1c8b50e27bd35e5f183d23d2dde2aeabbcf995600e89d040c2a53a355bee6",
}
ROOMS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
GARBAGE = (0, 1000, 5000, 10000, 14000, 20000, 38000)
SEED = 718


@dataclass(frozen=True)
class Probe:
    """One original/edited pair, indexed by distance to the closest decisive token."""

    group: int
    distance: int
    prompt: list[int]
    changed: list[int]
    answer: list[int]
    other: list[int]
    edit: str
    last_room: int = -1

    def __post_init__(self) -> None:
        """Check label alignment and that the short-context control cannot see the edit."""
        if not self.answer or not self.other or 0 in self.prompt or 0 in self.changed:
            raise ValueError("Invalid retrieval tokens")
        if (
            not 0 < self.distance <= len(self.prompt)
            or len(self.prompt) != len(self.changed)
            or len(self.answer) != len(self.other)
            or self.answer[0] == self.other[0]
            or self.prompt == self.changed
        ):
            raise ValueError("Invalid retrieval pair")
        if self.distance > WINDOW and self.prompt[-WINDOW:] != self.changed[-WINDOW:]:
            raise ValueError("Counterfactual leaks into the rolling window")


@dataclass(frozen=True)
class Panel:
    """The candidate set is used only at scoring time. The model sees a bare completion."""

    options: tuple[int, ...]
    probes: list[Probe]
    digits: tuple[int, ...] = ()


def _verified(root: Path, file: str) -> bytes:
    path = root / file
    if path.exists():
        raw = path.read_bytes()
    else:
        url = LANDMARK if file == "landmark.txt" else f"{QA}/{file}"
        with cast("BinaryIO", urlopen(url, timeout=60)) as response:  # noqa: S310
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA[file]:
        raise ValueError(f"Unexpected source digest for {file}")
    if not path.exists():
        partial = path.with_suffix(".partial")
        _ = partial.write_bytes(raw)
        _ = partial.replace(path)
    return raw


def _tokens(tok: Tokenizer, words: tuple[str, ...], prefix: str = " ") -> tuple[int, ...]:
    result: list[int] = []
    for word in words:
        (token,) = tok.encode(prefix + word, add_special_tokens=False).ids
        result.append(token)
    return tuple(result)


def qa_probe(  # noqa: PLR0914
    tok: Tokenizer, base: dict[str, str], item: dict[str, str], rooms: tuple[int, ...], group: int,
) -> Probe:
    """Identify the final update for the requested person in the published text."""
    if any(item[k] != base[k] for k in ("question", "target")):
        raise ValueError("Misaligned BABILong splits")
    question = item["question"].strip()
    name = question.removeprefix("Where is ").removesuffix("?")
    text = f"Context: {item['input']}\n\nQuestion: {question}\nAnswer: {name} is in the"
    enc = tok.encode(text, add_special_tokens=False)
    ids = enc.ids
    marks: list[tuple[int, str, int]] = []
    end = 0
    # Align *every* original bAbI sentence in order. A mention in the book is not a fact.
    for sentence in base["input"].removesuffix(".").split(". "):
        end = text.index(sentence + ".", end) + len(sentence) + 1
        person, *_, room = sentence.split()
        pos = enc.char_to_token(end - 2)
        if pos is None or ids[pos] != rooms[ROOMS.index(room)]:
            raise ValueError("Unaligned room token")
        marks.append((pos, person, ids[pos]))
    target, _, gold = next(m for m in reversed(marks) if m[1] == name)
    if gold != rooms[ROOMS.index(item["target"])]:
        raise ValueError("The most recent fact must match the published answer")
    distance = len(ids) - target
    # Prefer a frequency-preserving swap with a different person's nearest eligible room.
    eligible = [
        p for p, who, value in marks
        if who != name and value != gold and (distance <= WINDOW or len(ids) - p > WINDOW)
    ]
    changed = ids.copy()
    if eligible:
        p = min(eligible, key=lambda p: abs(target - p))
        changed[target], changed[p] = ids[p], gold
    else:
        changed[target] = rooms[(rooms.index(gold) + 1 + group % (len(rooms) - 1)) % len(rooms)]
    return Probe(group, distance, ids, changed, [gold], [changed[target]], "swap" if eligible else "replace", marks[-1][2])


def _passkey(  # noqa: PLR0914
    tok: Tokenizer, lines: list[str], size: int, rng: random.Random, edits: random.Random,
) -> Panel:
    # Only read four string literals from the digest-pinned file. Never import or execute upstream code.
    intro, noise, fact, query = (lines[i - 1].split('"')[1] for i in (101, 102, 108, 109))
    filler = " ".join([noise] * 2000)
    probes: list[Probe] = []
    for group in range(50):
        split = rng.randint(0, size)
        key = str(rng.randint(1, 50000))
        other = key
        lower = (1, 10, 100, 1000, 10000)[len(key) - 1]
        while other[0] == key[0]:
            other = str(edits.randint(lower, min(50000, lower * 10 - 1)))
        parts = [intro, filler[:split], fact.format(pass_key=key), filler[:size - split], query]
        text = "\n".join(parts)
        enc = tok.encode(text, add_special_tokens=False)
        last = enc.char_to_token(text.rindex(key) + len(key) - 1)
        answer = tok.encode(" " + key, add_special_tokens=False).ids
        alt = tok.encode(" " + other, add_special_tokens=False).ids
        if last is None or len(answer) != len(key) or text.count(key) != 2 or enc.ids[last] != answer[-1]:
            raise ValueError("Unaligned passkey")
        changed = tok.encode(text.replace(key, other), add_special_tokens=False).ids
        probes.append(Probe(group, len(enc.ids) - last, enc.ids, changed, answer, alt, "key"))
    options = _tokens(tok, tuple("123456789"))
    return Panel(options, probes, _tokens(tok, tuple(string.digits), ""))


def insert_book(probe: Probe, book: list[int], index: int, breaks: set[int]) -> Probe:
    """Replace both filler spans while preserving every key, separator and query position."""
    a, b, c, d = (i for i, t in enumerate(probe.prompt) if t in breaks)
    n = b - a - 1
    end = n + d - c - 1
    if len(book) < end:
        raise ValueError("Insufficient book text")

    def splice(x: list[int]) -> list[int]:
        return x[:a + 1] + book[:n] + x[b:c + 1] + book[n:end] + x[d:]

    return replace(probe, prompt=splice(probe.prompt), changed=splice(probe.changed), group=index, edit="book")


def prepare(
    root: Path, tokenizer: Path, books: list[tuple[int, list[int], int]] | None = None,
) -> dict[str, Panel]:
    """Reconstruct the two tests without inspecting either model's predictions."""
    root.mkdir(parents=True, exist_ok=True)
    tok = load_verified_tokenizer(tokenizer, expected_sha256=TOKENIZERS["aro"])
    result: dict[str, Panel] = {}
    rooms = _tokens(tok, ROOMS)
    groups: dict[str, int] = {}
    base = cast("list[dict[str, str]]", json.loads(_verified(root, "0k.json")))
    for size in (0, 1, 2, 4, 8):
        items = cast("list[dict[str, str]]", json.loads(_verified(root, f"{size}k.json")))
        probes: list[Probe] = []
        for story, item in zip(base, items, strict=True):
            start = ". ".join(story["input"].split(". ")[:2]).removesuffix(".")
            probes.append(qa_probe(tok, story, item, rooms, groups.setdefault(start, len(groups))))
        result[f"qa1-{size}k"] = Panel(rooms, probes)
    lines = _verified(root, "landmark.txt").decode().splitlines()
    rng, edits = random.Random(SEED), random.Random(SEED + 1)  # noqa: S311
    for size in GARBAGE:
        result[f"passkey-{size}"] = _passkey(tok, lines, size, rng, edits)
    if books:
        _add_book_control(result, books, tok)
    return result


def _add_book_control(result: dict[str, Panel], books: list[tuple[int, list[int], int]], tok: Tokenizer) -> None:
    # Distinct 29-book windows for every repeat. These are diagnostic variants.
    breaks = set(_tokens(tok, ("\n", " \n", ".\n"), ""))
    offset = 0
    for size in (1000, 10000, 14000, 20000):
        original = result[f"passkey-{size}"]
        width = max(len(p.prompt) for p in original.probes)
        variants: list[Probe] = []
        for i, probe in enumerate(original.probes):
            cycle, j = divmod(i, len(books))
            index, ids, k = books[j]
            start = offset + cycle * width
            if start + width > len(ids) - k:
                raise ValueError("Book overlaps a held-out continuation")
            variant = insert_book(probe, ids[start:start + width], index, breaks)
            for prompt, answer in ((variant.prompt, variant.answer), (variant.changed, variant.other)):
                if tok.decode(prompt).count(tok.decode(answer).strip()) != 2:
                    raise ValueError("Unexpected passkey occurrence in the book")
            variants.append(variant)
        result[f"book-{size}"] = replace(original, probes=variants)
        offset += width * ((len(original.probes) + len(books) - 1) // len(books))
