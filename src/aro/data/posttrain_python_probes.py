"""Derive independent checks from the public basic and broad Python training prompts."""

from __future__ import annotations

import math
import re
from collections import Counter
from itertools import combinations, groupby, product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


type _Cases = list[tuple[list[object], object]]


def _required(pattern: str, text: str) -> re.Match[str]:
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f"Unsupported generated Python prompt, expected {pattern!r}")
    return match


def _number(pattern: str, text: str, default: int | None = None) -> int:
    match = re.search(pattern, text)
    if match is not None:
        return int(match[1])
    if default is not None:
        return default
    raise ValueError(f"Unsupported generated Python prompt, expected {pattern!r}")


def _unary[T](inputs: Iterable[T], expected: Callable[[T], object]) -> _Cases:
    return [([value], expected(value)) for value in inputs]


def _bounds(text: str) -> tuple[int, int]:
    match = _required(r"`\[(-?\d+), (-?\d+)\]`", text)
    return int(match[1]), int(match[2])


def _scale(text: str) -> int:
    return _number(r"multiplied by `(\d+)`", text, 1)


def _basic(text: str) -> _Cases:
    interval = re.search(r"`(-?\d+) (<|<=) x (<|<=) (-?\d+)`", text)
    if interval:
        low = int(interval[1]) + (interval[2] == "<")
        high = int(interval[4]) - (interval[3] == "<")
        count_only = "the count of elements" in text

        def expected(values: list[int]) -> int:
            accepted = Counter(value for value in values if low <= value <= high)
            return (
                sum(accepted.values())
                if count_only
                else sum(value * n for value, n in accepted.items())
            )

        return _unary(
            [
                [],
                [low - 1],
                [low],
                [high],
                [high + 1],
                [high + 1, high, low, high, low - 1, low],
            ],
            expected,
        )

    lower = _required(
        r"(?:`x (>=|>) (-?\d+)`|(greater than or equal to|strictly greater than) (-?\d+))",
        text,
    )
    if lower[1]:
        low = int(lower[2]) + (lower[1] == ">")
    else:
        low = int(lower[4]) + (lower[3] == "strictly greater than")
    scale = _number(r"`(\d+)` times the sum", text, 1)
    offset = _number(r"\(x \+ (\d+)\)", text, 0) - _number(r"\(x - (\d+)\)", text, 0)
    divisor = _number(r"not divisible by (\d+)", text, 0)

    def expected_lower(values: list[int]) -> int:
        accepted = [
            value
            for value in values
            if value >= low and (not divisor or value % divisor)
        ]
        return scale * sum(accepted) + offset * len(accepted)

    above = ((low + 10) // (divisor or 1) + 1) * (divisor or 1)
    return _unary(
        [
            [],
            [low - 1],
            [low],
            [above],
            [above + 1],
            [low, low - 1, low, above, -above, above + 1, 10**20],
        ],
        expected_lower,
    )


def _filter_words(text: str) -> _Cases:
    match = _required(
        r"(starting with|ending with|containing) `([a-z])` whose length is between (\d+) and (\d+)",
        text,
    )
    mode, letter, low, high = match[1], match[2], int(match[3]), int(match[4])
    sort_words, unique = (
        "sorted alphabetically" in text,
        "a list of unique words" in text,
    )

    def expected(value: str) -> list[str]:
        words = [part[0].strip(".,;:!?").lower() for part in re.finditer(r"\S+", value)]
        words = [word for word in words if low <= len(word) <= high]
        if mode == "starting with":
            words = [word for word in words if word[:1] == letter]
        elif mode == "ending with":
            words = [word for word in words if word[-1:] == letter]
        else:
            words = [word for word in words if letter in word]
        if unique:
            words = list(dict.fromkeys(words))
        return sorted(words) if sort_words else words

    def word(length: int, fill: str) -> str:
        if mode == "starting with":
            return letter + fill * (length - 1)
        if mode == "ending with":
            return fill * (length - 1) + letter
        return fill + letter + fill * (length - 2) if length >= 2 else letter

    small, large = word(low, "z"), word(high, "a")
    wrong_side = (
        "q" * (low - 1) + letter
        if mode == "starting with"
        else letter + "q" * (low - 1)
    )
    return _unary(
        [
            "",
            f"{small.upper()}!?\u2003{large},\t{small} {small.upper()} {large}",
            f"{word(low - 1, 'q')} {word(high + 1, 'q')} {wrong_side} {'z' * low}",
            f"{small}.;:{large} {large}{small}",
        ],
        expected,
    )


def _run_groups(text: str, *, lower: bool) -> Iterable[tuple[str, int]]:
    value = text.lower() if lower else text
    return [(letter, sum(1 for _ in run)) for letter, run in groupby(value)]


def _compress_runs(text: str) -> _Cases:
    match = _required(r"maximal run of length >= (\d+) as `([^`]+)`", text)
    low, template = int(match[1]), match[2]
    lower = "lowercasing first" in text
    sep_match = re.search(r"joined by `([^`]*)`", text)
    sep = sep_match[1] if sep_match else ""

    def expected(value: str) -> str:
        return sep.join(
            template.replace("<count>", str(n)).replace("<char>", letter)
            if n >= low
            else letter * n
            for letter, n in _run_groups(value, lower=lower)
        )

    return _unary(
        [
            "",
            "A" * (low - 1) + "a" + "?" * low + "9" * (low + 1),
            "b" * low + "c" * (low - 1) + "b" * low,
            "İ" * low + "{" * 11,
            " " * low,
        ],
        expected,
    )


def _dict_totals(text: str) -> _Cases:
    low, high = _bounds(text)
    scale = _number(r"`value \* (\d+)`", text)

    def expected(rows: list[list[object]]) -> dict[str, int]:
        keyed = [
            (key, value)
            for key, value in rows
            if isinstance(key, str) and type(value) is int and low <= value <= high
        ]
        return {
            key: scale * sum(value for k, value in keyed if k == key)
            for key in dict.fromkeys(k for k, _ in keyed)
        }

    rows: list[list[list[object]]] = [
        [],
        [
            ["z", high],
            ["a", low],
            ["z", low],
            ["zero?", low],
            ["lost", high + 1],
            ["a", low - 1],
        ],
        [["same", high], ["same", high], ["", low + 1]],
    ]
    if "bool" in text.lower():
        rows.append(
            [
                ["float", float(low)],
                ["bool", True],
                ["bool", False],
                [7, low],
                ["str", str(low)],
                ["int", low],
            ]
        )
    if low <= 0 <= high:
        amount = min(-low, high)
        rows.append([["zero", 0], ["cancel", amount], ["cancel", -amount]])
    return _unary(rows, expected)


def _top_words(text: str) -> _Cases:
    limits = re.search(r"words of length `\[(\d+), (\d+)\]`", text)
    low = int(limits[1]) if limits else _number(r"shorter than (\d+)", text)
    high = int(limits[2]) if limits else None
    excluded = _required(r"(?:not containing|or containing) `([a-z])`", text)[1]
    cutoff = _number(r"at least (\d+) times", text)
    cap = _number(r"returns up to (\d+) words", text)

    def expected(words: list[str]) -> list[str]:
        counts = Counter(map(str.lower, words))
        eligible = [
            word
            for word in counts
            if len(word) >= low
            and (high is None or len(word) <= high)
            and excluded not in word
            and counts[word] >= cutoff
        ]
        return sorted(eligible, key=lambda word: (-counts[word], word))[:cap]

    words = [
        letter * low for letter in "zyxwvutsrqponmlkjihgfedcba" if letter != excluded
    ][: cap + 2]
    same_frequency = [word for word in words for _ in range(cutoff)]
    outside = words[0][0] * (high + 1 if high is not None else low + 12)
    inputs = [
        [],
        same_frequency,
        [words[0].upper()] * (cutoff - 1) + [words[0]] + [words[1]] * (cutoff + 1),
        [outside] * (cutoff + 5)
        + [excluded + words[0]] * cutoff
        + [words[-1][:-1]] * cutoff
        + same_frequency,
    ]
    if high is not None:
        inputs.append([words[-1][0] * high] * cutoff + [outside] * cutoff)
    return _unary(inputs, expected)


def _window_extreme(text: str) -> _Cases:
    match = _required(
        r"(minimum|maximum) sum(?: multiplied by `\d+`)? of any contiguous subarray of length (\d+), or `?(-?\d+)",
        text,
    )
    operation = min if match[1] == "minimum" else max
    size, default = int(match[2]), int(match[3])
    scale = _scale(text)

    def expected(values: list[int]) -> int:
        totals = [
            sum(values[start : start + size]) for start in range(len(values) - size + 1)
        ]
        return scale * operation(totals) if totals else default

    return _unary(
        [
            [],
            [-7] * (size - 1),
            [2, *([-7] * (size - 1))],
            [10] * (size + 2) + [-31],
            [10] * (size + 2) + [57],
            [60] + [-3] * size + [1],
            [-40] + [-5] * size + [-1],
        ],
        expected,
    )


def _count_pairs(text: str) -> _Cases:
    match = _required(
        r"both elements `(>|>=) (-?\d+)`.*`\w+\[i\] \+ \w+\[j\] <= (-?\d+)`", text
    )
    low = int(match[2]) + (match[1] == ">")
    limit = int(match[3])

    def expected(values: list[int]) -> int:
        return sum(
            1
            for left, right in combinations(values, 2)
            if min(left, right) >= low and left + right <= limit
        )

    return _unary(
        [
            [],
            [low] * 4,
            [low - 1, low, low, limit - low + 1, limit - low],
            [limit - low, low, limit - low],
            [low + 1] * 3 + [limit - low - 1, low - 2],
        ],
        expected,
    )


def _dedupe(text: str) -> _Cases:
    low, high = _bounds(text)
    scale = _scale(text)

    def expected(values: list[int]) -> list[int]:
        selected = {value for value in values if low <= value <= high}
        return [scale * value for value in sorted(selected, key=values.index)]

    return _unary(
        [
            [],
            [high, low, high, low, high + 1, low + 1, low - 1],
            [low, low, high - 1, high - 1],
            [low - 1, high + 1, high + 2],
        ],
        expected,
    )


def _merge_spans(text: str) -> _Cases:
    gap = _number(r"(?:prev\[1\]|current_end) \+ (\d+)", text)
    minimum = _number(r"(\d+) <= end - start", text, 0)
    minimum = _number(r"end - start >= (\d+)", text, minimum)
    upper = re.search(r"end - start <= (\d+)", text)
    maximum = int(upper[1]) if upper else None
    descending = "descending" in text

    def expected(intervals: list[list[int]]) -> list[list[int]]:
        # Identify connected components under the gap rule without merging in input order.
        remaining = {tuple(span) for span in intervals}
        out: list[list[int]] = []
        while remaining:
            component = {remaining.pop()}
            while adjacent := {
                (left, right)
                for left, right in remaining
                if any(
                    max(left, start) <= min(right, end) + gap
                    for start, end in component
                )
            }:
                remaining -= adjacent
                component.update(adjacent)
            start = min(span[0] for span in component)
            end = max(span[1] for span in component)
            if end - start >= minimum and (maximum is None or end - start <= maximum):
                out.append([start, end])
        return sorted(out, reverse=descending)

    # A separate boundary pair can still qualify when the merged pair exceeds the width cap.
    width = minimum + 3
    threshold = -12 + width + gap
    inputs = [
        [],
        [[5, 5 + minimum]],
        [[5, 4 + minimum]] if minimum else [[5, 5]],
        [[threshold, threshold + width], [-12, -12 + width]],
        [[threshold + 1, threshold + 1 + width], [-12, -12 + width]],
        [
            [width // 2, width // 2 + 1],
            [gap + width, gap + 2 * width],
            [0, width],
            [0, width],
        ],
        [[50 + gap, 50 + gap + width], [-12, -12 + width], [0, 0]],
    ]
    if maximum is not None:
        inputs.append([[5, 5 + maximum], [6 + maximum + gap, 7 + 2 * maximum + gap]])
    return _unary(inputs, expected)


def _longest_run(text: str) -> _Cases:
    low, high = _bounds(text)

    def expected(values: list[int]) -> int:
        runs = groupby(values, lambda value: low <= value <= high)
        return max((sum(1 for _ in group) for valid, group in runs if valid), default=0)

    return _unary(
        [
            [],
            [low - 1, high + 1],
            [high, low, high],
            [high, high + 1, low, high, low, high],
            [low, low, high, low - 1, high],
        ],
        expected,
    )


def _clamp(text: str) -> _Cases:
    low, high = _bounds(text)
    scale = _number(r"multiplies the clamped value by `?(\d+)", text)
    offset = _number(r"adds `(\d+)`", text, 0) - _number(r"subtracts `(\d+)`", text, 0)

    def expected(values: list[int]) -> list[int]:
        return [offset + scale * max(low, min(value, high)) for value in values]

    return _unary(
        [
            [],
            [high + 1, low - 1, low, high, high + 1, low + 1],
            [10**20, -(10**20), (low + high) // 2],
        ],
        expected,
    )


def _search(text: str) -> _Cases:
    offset = _number(r"index \+ (\d+)", text, 0)
    default = _number(r"or `?(-?\d+)`? if not present", text)
    inputs: list[tuple[list[int], int]] = [
        ([], -5),
        ([-12], -12),
        ([-12], -14),
        ([-101, -14, 0, 6], 6),
        ([-101, -14, 0, 6], -101),
        ([-101, -14, 0, 6], -15),
        ([-101, -14, 0, 6], 99),
    ]
    if "first matching index" in text:
        inputs.extend([([-20, -20, -20, -16, 8], -20), ([-4, -2, 0, 0, 0, 0, 6], 0)])
    return [
        ([values, key], values.index(key) + offset if key in values else default)
        for values, key in inputs
    ]


def _gain_or_drop(text: str) -> _Cases:
    match = _required(
        r"max\((\d+), max_\{i < j\} \(\w+\[([ij])\] - \w+\[[ij]\]\) \* (\d+)\)", text
    )
    floor, gain, scale = int(match[1]), match[2] == "j", int(match[3])

    def expected(values: list[int]) -> int:
        deltas = [
            (right - left if gain else left - right) * scale
            for left, right in combinations(values, 2)
        ]
        return max([floor, *deltas])

    spread = floor // scale + 2
    return _unary(
        [
            [],
            [spread],
            [-spread],
            [spread, spread],
            [spread + 9, spread, 2 * spread + 9],
            [-spread, -2 * spread, -3 * spread],
            [spread, 0, -spread, 2 * spread],
            [-6 * spread, -2 * spread, -spread, -2 * spread],
        ],
        expected,
    )


def _run_pairs(text: str) -> _Cases:
    lower = "after lowercasing" in text
    layout = _required(r"as `\[(char|count)[^`]*\]` pairs", text)[1]
    scale = _number(r"count \* (\d+)", text, 1)
    limits = re.search(r"`(\d+) <= count <= (\d+)`", text)
    low = int(limits[1]) if limits else _number(r"count >= (\d+)", text)
    high = int(limits[2]) if limits else 1000

    def expected(value: str) -> list[list[int | str]]:
        runs = [
            (letter, count * scale)
            for letter, count in _run_groups(value, lower=lower)
            if low <= count <= high
        ]
        return [
            [count, letter] if layout == "count" else [letter, count]
            for letter, count in runs
        ]

    inputs = [
        "",
        "B" + "b" * (low - 1) + "é" * low,
        "!" * (low - 1) + "z" * low + "!" * low,
        "g" * low + "g" + "İ" * low,
        " " * low + "z" * low + " " * low,
    ]
    if limits:
        inputs.append("A" * high + "c" * (high + 1) + "a" * low)
    return _unary(inputs, expected)


def _sorted_totals(text: str) -> _Cases:
    limits = re.search(r"`(-?\d+) <= value <= (-?\d+)`", text)
    low = int(limits[1]) if limits else _number(r"value >= (-?\d+)", text)
    high = int(limits[2]) if limits else 10**20
    scale = _number(r"multiplying each qualifying value by `(\d+)`", text, 1)

    def expected(rows: list[tuple[str, int]]) -> list[list[str | int]]:
        keys = {key for key, value in rows if low <= value <= high}
        return [
            [
                key,
                scale
                * sum(
                    value
                    for item, value in rows
                    if item == key and low <= value <= high
                ),
            ]
            for key in sorted(
                keys, reverse="reverse alphabetical" in text or "descending" in text
            )
        ]

    top_probe = high if limits else low + 40
    inputs = [
        [],
        [
            ("w", top_probe),
            ("ga", low),
            ("ga", top_probe),
            ("w", low),
            ("ab", low - 1),
            ("neg", low),
            ("end", top_probe + 1),
        ],
        [("z", low), ("aa", low), ("z", low), ("az", low)],
    ]
    if "Python string" in text or "lexicographic" in text:
        inputs.append(
            [
                ("a", low),
                ("Z", low),
                ("é", top_probe),
                ("", low),
                ("AA", low),
                ("Z", top_probe),
            ]
        )
    return [([[list(row) for row in rows]], expected(rows)) for rows in inputs]


def _step_count(text: str) -> _Cases:
    m = _required(
        r"taking `(\d+)`, `(\d+)`, or `(\d+)` steps at a time \(`(-?\d+)`", text
    )
    first, second, third, negative = (int(m[i]) for i in range(1, 5))
    modulo = _number(r"modulo `(\d+)`", text, 0)

    def expected(target: int) -> int:
        if target < 0:
            return negative
        ways = 0
        # Count all permutations for every feasible multiset of step sizes.
        for a, b in product(range(target // first + 1), range(target // second + 1)):
            rem = target - first * a - second * b
            if rem >= 0 and rem % third == 0:
                c = rem // third
                ways += math.comb(a + b + c, a) * math.comb(b + c, b)
        return ways % modulo if modulo else ways

    return _unary(
        [-7, 0, third - 1, third + second, 2 * third + 2 * first, 120], expected
    )


def _digit_aggregate(text: str) -> _Cases:
    octal = "octal (base 8)" in text
    base = 8 if octal else 10
    mod = _number(r"(?:divisible by|modulo) `(\d+)`", text)
    residue = _number(r"congruent to `(\d+)`", text, 0)
    operation = _required(r"the (maximum|count|sum) of all", text)[1]

    def expected(values: list[int]) -> int:
        picks: list[int] = []
        for value in values:
            if (value < 0 and "non-negative" in text) or (
                value <= 0 and "strictly positive" in text
            ):
                continue
            if value == 0 and "nonzero" in text:
                continue
            digits = format(abs(value), "o") if octal else str(abs(value))
            if sum(map(int, digits)) % mod == residue:
                picks.append(value)
        if operation == "maximum":
            return max(picks, default=0)
        return len(picks) if operation == "count" else sum(picks)

    # Both witnesses have the same digit sum but differ modulo the divisor.
    # Reserve the two low places so a 1 can move from units to the next place.
    desired_sum = (residue or mod) - 1
    full_digits, lead = divmod(desired_sum, base - 1)
    high_digits = (lead + 1) * math.prod([base] * full_digits) - 1
    a, b = high_digits * base**2 + 1, high_digits * base**2 + base
    return _unary(
        [
            [],
            [0],
            [a],
            [b],
            [-a, -b],
            [a, a, 0, -b, b + 1],
            [base + 1, base * (base - 1), mod, mod - 1, base**4 - 1, -(base**4) + 1],
        ],
        expected,
    )


def _distinct_rank(text: str) -> _Cases:
    rank, direction = _required(
        r"(second|third)-(smallest|largest) distinct integer", text
    ).groups()
    n = 2 if rank == "second" else 3
    floor = _number(r"or `(-?\d+)` if", text)
    scale = _scale(text)
    limit = re.search(r"among elements `>= (-?\d+)`", text)
    low = int(limit[1]) if limit else -10

    def expected(values: list[int]) -> int:
        unique = {value for value in values if limit is None or value >= low}
        if len(unique) < n:
            return floor
        return sorted(unique, reverse=direction == "largest")[n - 1] * scale

    return _unary(
        [
            [],
            [low] * 7,
            [low + 2, low] * 4,
            [low - 1, low + 2, low, low + 1, low + 2],
            [low + 9, low - 2, low, low + 5, low, low + 2, low + 5, low + 9],
        ],
        expected,
    )


_BROAD_PROBES: tuple[Callable[[str], _Cases], ...] = (
    _filter_words,
    _compress_runs,
    _dict_totals,
    _top_words,
    _window_extreme,
    _count_pairs,
    _dedupe,
    _merge_spans,
    _longest_run,
    _clamp,
    _search,
    _gain_or_drop,
    _run_pairs,
    _sorted_totals,
    _merge_spans,
    _step_count,
    _digit_aggregate,
    _distinct_rank,
)


def probes(prompt: str, family: int | None) -> list[tuple[list[object], object]]:
    """Return hidden positional arguments and expected results from a public training prompt.

    ``None`` selects the six basic arithmetic variants. An integer selects a
    broad family. Debugging prompts contribute only the prose above the stub.
    """
    text = prompt.split("\n\n```", 1)[0]
    if family is None:
        return _basic(text)
    if not 0 <= family < len(_BROAD_PROBES):
        raise ValueError(f"Unknown broad Python family: {family}")
    return _BROAD_PROBES[family](text)
