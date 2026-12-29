"""Held-out instruction-conditioned ranking for SFT. This does not test free generation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

_FAMILIES = ("format", "correction", "arithmetic", "evidence")
_STOPS = (
    "Hill Park",
    "City Hall",
    "West Pier",
    "Pine Lake",
    "Oak Square",
    "Main Street",
)


@dataclass(frozen=True)
class RankingItem:
    """One comparison. Both prompts in a group must stay together when resampling."""

    prompt: str
    chosen: str
    rejected: str
    family: str
    group_id: str


def _numbers(seed: int, split: str, family: str, row: int) -> tuple[int, int]:
    # Sample without replacement in blocks. Split parity keeps even the answers
    # disjoint and gives integer operands for the sum/difference contrasts.
    block, offset = divmod(row, 200)
    rng = random.Random(f"{seed}-{split}-{family}-{block}")  # noqa: S311
    start = 100 + 800 * block + int(split == "locked")
    numbers = list(range(start, start + 800, 2))
    rng.shuffle(numbers)
    a, b = numbers[2 * offset : 2 * offset + 2]
    return a, b


def make_ranking_eval(
    seed: int, index: int, *, split: Literal["dev", "locked"]
) -> RankingItem:
    """Reverse the same two choices under adjacent prompts with different requirements."""
    if index < 0 or split not in {"dev", "locked"}:
        raise ValueError(
            "Ranking requires a nonnegative index and a dev or locked split"
        )
    row, family_index = divmod(index // 2, len(_FAMILIES))
    family = _FAMILIES[family_index]
    group_id = f"ranking-{split}-{seed}-{family}-{row}"

    a, b = _numbers(seed, split, family, row)
    rng = random.Random(group_id)  # noqa: S311
    side = index % 2 ^ rng.randrange(2)

    if family == "format":
        separator = ("hyphen", "slash")[side]
        prompt = f"Join {a} and {b} in that order with one {separator}. Return only the result without spaces."
        answers = (f"{a}-{b}", f"{a}/{b}")
    elif family == "correction":
        draft = f"The flight boards at gate {a}."
        action = ("Copy the draft exactly", "Correct the draft using the update")[side]
        prompt = f'Draft sentence: "{draft}"\nDispatch update: Boarding has moved to gate {b}.\n{action}. Return only the sentence without quotes.'
        answers = (draft, f"The flight boards at gate {b}.")
    elif family == "arithmetic":
        operation = ("+", "-")[side]
        prompt = f"What is {(a + b) // 2} {operation} {abs(a - b) // 2}? Return only the integer."
        answers = (str(max(a, b)), str(min(a, b)))
    else:
        stops = rng.sample(_STOPS, 2)
        prompt = (
            f"Route {a} ends at {stops[0]}. Route {b} ends at {stops[1]}. "
            f"Which route ends at {stops[side]}? Reply with Route followed by a space and the number."
        )
        answers = (f"Route {a}", f"Route {b}")
    return RankingItem(prompt, answers[side], answers[1 - side], family, group_id)
