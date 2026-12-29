"""Generate independent Python checks from the public training contract text."""

from __future__ import annotations

import math
import operator
import re
from collections import Counter
from contextlib import suppress
from itertools import accumulate, combinations, pairwise
from string import digits as ascii_digits
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

type _Cases = list[tuple[list[object], object]]
type _Builder = Callable[[str, tuple[str, ...]], _Cases]
_INT = r"-?[0-9]+"
_NAT = r"[0-9]+"
_WORD = r"[a-z_][a-z0-9_]*"
_WEIGHT = rf"(?: multiplied by (?P<scale>{_NAT}))?"
_PYTHON_SORT = r" Use Python string order for all string comparisons\."
_OP = {
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    ">": operator.gt,
    ">=": operator.ge,
}
_DOC_START = (
    "Complete the following Python function. Return only valid Python code inside a single "
    + "```python``` block.\n\n```python\n"
)
_PROSE_END = "Return only the Python solution inside a single ```python``` block."


def _match(pattern: str, text: str) -> re.Match[str]:
    match = re.fullmatch(pattern, text)
    if match is None:
        raise ValueError(f"Unsupported generated Python contract: {text!r}")
    return match


def _integer(match: re.Match[str], key: str, default: int = 0) -> int:
    value = match[key]
    return default if value is None else int(value)


def _unary[T](values: Iterable[T], expected: Callable[[T], object]) -> _Cases:
    return [([value], expected(value)) for value in values]


def _binary[T, U](
    values: Iterable[tuple[T, U]], expected: Callable[[T, U], object]
) -> _Cases:
    return [([first, second], expected(first, second)) for first, second in values]


def _multiples(text: str, params: tuple[str, ...]) -> _Cases:
    lo, hi = params
    match = _match(
        rf"(?:returning (?:how many integers x|the sum of (?:x \* (?P<scale>{_NAT}) over )?integers x) with "
        + rf"|Count integers satisfying |Sum(?: x \* (?P<doc_scale>{_NAT}) for)? integers satisfying )"
        + rf"{lo} <= x (?P<upper><=?) {hi} (?:that are )?divisible by (?P<a>{_NAT}) or (?P<b>{_NAT})"
        + rf"(?:, excluding multiples of (?P<exclude>{_NAT}))?(?: \(return 0 if the range is empty\))?\.",
        text,
    )
    a, b, exclude = (
        _integer(match, "a"),
        _integer(match, "b"),
        _integer(match, "exclude"),
    )
    scale = _integer(match, "scale", 1) * _integer(match, "doc_scale", 1)
    inclusive = match["upper"] == "<="
    count = text.startswith(("Count", "returning how many"))

    def expected(low: int, high: int) -> int:
        chosen = {
            *range(-(-low // a) * a, high + inclusive, a),
            *range(-(-low // b) * b, high + inclusive, b),
        }
        chosen = {x for x in chosen if not exclude or x % exclude}
        return len(chosen) if count else scale * sum(chosen)

    common = math.lcm(a, b)
    ranges = [(a, a), (b - 1, b), (-a, -a + 1), (-5 * common, -2), (0, 1), (a, -a)]
    ranges += [(common, 2 * common), (1, 3 * math.lcm(common, exclude or 1) + 1)]
    return _binary(ranges, expected)


def _gcd_lcm(text: str, params: tuple[str, ...]) -> _Cases:
    (param,) = params
    match = re.fullmatch(
        rf"using math\.(?P<method>gcd|lcm) to return the (?P<op>GCD|LCM) of all integers x in {param}"
        + rf" with (?P<lo>{_INT}) <= x <= (?P<hi>{_INT}){_WEIGHT}, or (?P<fallback>{_INT}) if none qualify\.",
        text,
    ) or _match(
        rf"Return (?P<op>GCD|LCM) of ints in \[(?P<lo>{_INT}), (?P<hi>{_INT})\]{_WEIGHT}, "
        + rf"or (?P<fallback>{_INT}) if none\.",
        text,
    )
    if match.groupdict().get("method", match["op"].lower()) != match["op"].lower():
        raise ValueError("Inconsistent math operation in generated Python contract")
    lo, hi = _integer(match, "lo"), _integer(match, "hi")
    scale, fallback = _integer(match, "scale", 1), _integer(match, "fallback")
    aggregate = math.gcd if match["op"] == "GCD" else math.lcm

    def expected(values: list[int]) -> int:
        chosen = {value for value in values if lo <= value <= hi}
        return aggregate(*chosen) * scale if chosen else fallback

    even = lo + lo % 2
    return _unary(
        [
            [],
            [0, -hi, lo - 1, hi + 1],
            [lo],
            [hi],
            [even, even, even + 2, even + 4],
            [hi + 1, hi, lo, lo - 1, lo, lo + 1],
        ],
        expected,
    )


def _kv(text: str, params: tuple[str, ...]) -> _Cases:
    (param,) = params
    common = (
        rf"value (?P<op>>=|>|<=) (?P<threshold>{_INT})"
        + rf"(?:, and |\. The function )returns (?P<agg>the sum of (?:values|value \* (?P<scale>{_NAT}))|"
        + r"the count of qualifying pairs|the maximum qualifying value \(or 0 if none qualify\))\. "
        + r"Split each token at the first (?P=sep)\. The key may be empty\."
    )
    match = re.fullmatch(
        rf"that splits {param} on (?P<item>[;,|/&]), parses each key(?P<sep>=|:|->)value token "
        + r"\(strip spaces and skip missing separators or values rejected by int\), keeps integer values satisfying "
        + common,
        text,
    ) or _match(
        rf"Split {param} by '(?P<item>[;,|/&])', skipping missing '(?P<sep>=|:|->)' separators and values rejected by int\. "
        + r"Keep key(?P=sep)int pairs with "
        + common,
        text,
    )
    item, sep, op = match["item"], match["sep"], _OP[match["op"]]
    limit, scale = _integer(match, "threshold"), _integer(match, "scale", 1)
    agg = match["agg"]

    def expected(raw: str) -> int:
        chosen: list[int] = []
        for piece in raw.split(item):
            _, marker, value = piece.partition(sep)
            if marker:
                with suppress(ValueError):
                    number = int(value)
                    if op(number, limit):
                        chosen.append(number)
        if agg.startswith("the count"):
            return len(chosen)
        if agg.startswith("the maximum"):
            return max(chosen, default=0)
        return sum(chosen) * scale

    good = limit - 1 if match["op"] == "<=" else max(1, limit + 1)
    negative_or_positive = -1 if match["op"] == "<=" else 1
    unicode_digits = str(abs(good)).translate(str.maketrans(ascii_digits, "٠١٢٣٤٥٦٧٨٩"))
    return _unary(
        [
            "",
            item.join(
                ["lost", f"key{sep}", f"π{sep}²", f"key{sep}2.5", f"bad{sep}0xff"]
            ),
            item.join(
                f"π{sep} {value} " for value in (limit - 1, limit, limit + 1, limit)
            ),
            item.join(
                [
                    f"{sep}\u2003{'-' if good < 0 else '+'}{unicode_digits}\t",
                    f"a{sep}bad{sep}{good}",
                    f"a{sep}{good}",
                    f"a{sep}{good}",
                    f"bad{sep}{good}{sep}x",
                ]
            ),
            item.join(
                [f"x{sep}{negative_or_positive * 1_002:_}", f"z{sep}-0", f"b{sep}+0"]
            ),
        ],
        expected,
    )


def _extract(text: str, params: tuple[str, ...]) -> _Cases:
    (param,) = params
    match = _match(
        rf"(?:using re to extract|Extract) all (?P<kind>signed|unsigned) integers from {param} and return "
        + r"(?P<agg>the sum of extracted integers in|how many extracted integers lie in|"
        + rf"the sorted distinct extracted integers in) \[(?P<lo>{_INT}), (?P<hi>{_INT})\]\. "
        + r"Match maximal runs of Unicode decimal digits even inside words or decimal numbers\. "
        + r"(?P<sign>Include an immediately preceding ASCII minus sign|Ignore all signs)\.",
        text,
    )
    signed = match["kind"] == "signed"
    if signed != match["sign"].startswith("Include"):
        raise ValueError("Inconsistent sign handling in generated Python contract")
    lo, hi = _integer(match, "lo"), _integer(match, "hi")
    sample = max(lo, 1)
    digits = str(sample).translate(
        str.maketrans(
            ascii_digits,
            "".join(chr(ord("\N{FULLWIDTH DIGIT ZERO}") + i) for i in range(10)),
        )
    )

    def expected(raw: str) -> object:
        runs = re.finditer(r"\d+", raw)
        values = [
            -int(m[0])
            if signed and m.start() and raw[m.start() - 1] == "-"
            else int(m[0])
            for m in runs
        ]
        chosen = [n for n in values if lo <= n <= hi]
        if match["agg"].startswith("how many"):
            return len(chosen)
        if match["agg"].startswith("the sum"):
            return sum(chosen)
        return sorted(set(chosen))

    samples = [
        "",
        "letters ²Ⅸ④",
        f"a{hi}z|b{lo}X|{hi + 1}|{lo - 1}",
        f"x{digits}y.{digits} -{sample} - {sample} +{sample} --{sample}",
        f"{hi} {lo} {hi} 000{sample} -0 +0 a00{hi + 1}b",
    ]
    if signed:
        samples.append(f"\N{MINUS SIGN}{digits}")
    return _unary(samples, expected)


def _balance(text: str, params: tuple[str, ...]) -> _Cases:
    start, changes, limit = params
    match = _match(
        rf"Starting at {start}, apply each change in {changes}(?: plus a fixed per-step adjustment of (?P<bias>[+-]{_NAT}))?\. "
        + r"Test the balance after each update, using zero-based indices\. "
        + rf"Return (?:the index|index \+ (?P<offset>{_NAT})) for the first update with balance (?P<op><=?|>=?) {limit}, "
        + rf"or (?P<fallback>{_INT}) if none\.",
        text,
    )
    bias, offset = _integer(match, "bias"), _integer(match, "offset")
    fallback, op = _integer(match, "fallback"), _OP[match["op"]]
    direction = -1 if match["op"].startswith("<") else 1
    boundary = 17
    samples: list[tuple[int, list[int], int]] = [
        (boundary + direction, [], boundary),
        (boundary + direction, [-3 * direction - bias, 3 * direction - bias], boundary),
        (
            boundary - 9 * direction,
            [3 * direction - bias, 6 * direction - bias, direction - bias],
            boundary,
        ),
        (boundary - direction, [0, -bias, -2 * direction - bias], boundary),
        (boundary, [direction - bias, -3 * direction - bias], boundary),
    ]
    return [
        (
            [first, steps, bound],
            next(
                (
                    i
                    for i, balance in enumerate(
                        accumulate(step + bias for step in steps), offset
                    )
                    if op(first + balance, bound)
                ),
                fallback,
            ),
        )
        for first, steps, bound in samples
    ]


def _rolling(text: str, params: tuple[str, ...]) -> _Cases:
    arr, k = params
    common = (
        rf"(?P<stat>max|min|sum|spread \(max - min\)|integer floor average \(sum // {k}\))"
        + rf"(?: (?P<sign>plus|minus) (?P<bias>{_NAT}))?"
    )
    floor = rf"(?:, keeping only results >= (?P<minimum>{_INT}))?"
    match = re.fullmatch(
        rf"returning the {common} for each contiguous window of length {k}(?: stepping by stride (?P<stride>{_NAT}))?"
        + rf"{floor} \(return \[\] if {k} <= 0 or {k} > len\({arr}\)\)\.",
        text,
    ) or _match(
        rf"Compute the {common} over length-{k} windows \(stride (?P<stride>{_NAT})\)"
        + rf"{floor}\. Return \[\] for {k} <= 0 or {k} > len\({arr}\)\.",
        text,
    )
    stat = match["stat"]
    stride = _integer(match, "stride", 1)
    bias = _integer(match, "bias") * (-1 if match["sign"] == "minus" else 1)
    minimum = int(match["minimum"]) if match["minimum"] is not None else None

    def expected(values: list[int], width: int) -> list[int]:
        if width <= 0:
            return []
        chunks = [
            values[i : i + width]
            for i in range(len(values) - width + 1)
            if i % stride == 0
        ]
        statistics: dict[str, Callable[[list[int]], int]] = {
            "max": max,
            "min": min,
            "sum": sum,
            "spread (max - min)": lambda w: max(w) - min(w),
            f"integer floor average (sum // {k})": lambda w: sum(w) // width,
        }
        result = [statistics[stat](chunk) + bias for chunk in chunks]
        return [v for v in result if minimum is None or v >= minimum]

    edge = (minimum if minimum is not None else 0) - bias
    lift = max(0, edge) + 37
    if stat.startswith("spread"):
        boundary = [([0, v], 2) for v in (edge - 1, edge, edge + 1) if v >= 0]
        varied = [0, 1, lift, lift + 2, 0, lift * 2, -1, -lift, 0, lift, 5, -lift]
    else:
        boundary = [([v], 1) for v in (edge - 1, edge, edge + 1)]
        varied = [lift + v for v in (4, -1, -5, -9, 6, -5, 2, -4, 5, -3, -8, 0)]
    return _binary(
        [
            ([], 3),
            ([5], 0),
            ([9], -1),
            ([3, 4], 3),
            (varied[: 2 * stride + 2], 2),
            (varied, 3),
            ([-1, -2, -4, -4, -7, -8, -2], 2),
            *boundary,
        ],
        expected,
    )


def _matrix(text: str, params: tuple[str, ...]) -> _Cases:
    (param,) = params
    affine = (
        rf"(?:(?:transformed as val \* (?P<scale>{_NAT}) (?P<sign>[+-]) (?P<offset>{_NAT}))"
        + rf"|multiplied by (?P<mult>{_NAT})|unchanged)"
    )
    rectangle = (
        rf" Assume {param} is rectangular\. Return \[\] for no rows or columns\."
    )
    match = (
        re.fullmatch(
            rf"returning, for each column of rectangular matrix {param}, the sum of entries >= (?P<low>{_INT}) "
            + rf"in that column, {affine} \(return \[\] if {param} or its first row is empty\)\.",
            text,
        )
        or re.fullmatch(
            rf"For each column, sum cells >= (?P<low>{_INT}) and return each total {affine}\.{rectangle}",
            text,
        )
        or re.fullmatch(
            rf"that filters each row of {param} to entries >= (?P<low>{_INT}), skips rows with no qualifying entries, "
            + rf"and returns (?P<op>max|min|sum) of each qualifying row {affine}\.",
            text,
        )
        or re.fullmatch(
            rf"Keep cells >= (?P<low>{_INT}) per row, skip empty results, and return (?P<op>max|min|sum) {affine}\.",
            text,
        )
        or re.fullmatch(
            rf"returning the transpose of rectangular matrix {param} with every cell clamped below at (?P<low>{_INT}) "
            + rf"\(max\(x, (?P=low)\)\) and {affine} \(return \[\] for empty input\)\.",
            text,
        )
        or _match(
            rf"Return transposed {param} with cells clamped to >= (?P<low>{_INT}) and {affine}\.{rectangle}",
            text,
        )
    )
    low = _integer(match, "low")
    scale = _integer(match, "scale", 1) * _integer(match, "mult", 1)
    offset = _integer(match, "offset") * (-1 if match["sign"] == "-" else 1)
    row_op = match.groupdict().get("op")

    def expected(grid: list[list[int]]) -> object:
        if row_op is not None:
            operation = {"max": max, "min": min, "sum": sum}[row_op]
            selected = [[x for x in row if x >= low] for row in grid]
            return [operation(row) * scale + offset for row in selected if row]
        columns = (
            [tuple(row[i] for row in grid) for i in range(len(grid[0]))] if grid else []
        )
        if text.startswith(("returning the transpose", "Return transposed")):
            return [[max(x, low) * scale + offset for x in col] for col in columns]
        return [sum(x for x in col if x >= low) * scale + offset for col in columns]

    rectangular: list[list[list[int]]] = [
        [],
        [[], []],
        [[low - 1]],
        [[low]],
        [
            [low - 1, low + 3, low - 5],
            [low, low + 3, low - 4],
            [low + 7, low - 2, low - 9],
        ],
    ]
    return _unary(
        rectangular
        if row_op is None
        else [*rectangular, [[low], [], [low - 1, low - 2], [low, low, low + 7]]],
        expected,
    )


def _frequency(text: str, params: tuple[str, ...]) -> _Cases:
    items, minimum = params
    match = _match(
        r"(?:using collections\.Counter\. )?(?P<norm>Strip leading and trailing \.,!\?(?: then lowercase each string)?"
        + r"|Lowercase each string|Use each string unchanged, including case and punctuation)\. "
        + rf"Count strings of length >= (?P<length>{_NAT}) in {items}\. Return distinct strings with "
        + rf"count >= {minimum}, sorted by (?P<order>ascending|descending) count then alphabetically, "
        + rf"limited to the first (?P<cap>{_NAT})\."
        + _PYTHON_SORT,
        text,
    )
    norm = match["norm"]
    strip, lower = norm.startswith("Strip"), "lowercase" in norm.lower()
    length, cap = _integer(match, "length"), _integer(match, "cap")

    def expected(values: list[str], min_count: int) -> list[str]:
        trimmed = [s.strip(".,!?") if strip else s for s in values]
        normalized = [s.lower() if lower else s for s in trimmed]
        counts = Counter(s for s in normalized if len(s) >= length)
        direction = 1 if match["order"] == "ascending" else -1
        ranked = sorted(
            (s for s in counts if counts[s] >= min_count),
            key=lambda s: (direction * counts[s], s),
        )
        return ranked[:cap]

    words = [ch + "x" * (length - 1) for ch in "qponmlkjihgfedcba"]
    rankings = [word for i, word in enumerate(words) for _ in range(i % 3 + 1)]
    base = "É" + "x" * (length - 1)
    variant = [
        base,
        base.lower(),
        f"!{base}?",
        f" {base} ",
        f"{base}:",
        "." * (length + 2),
        base[:-1],
        "x" * (length - 1) + "İ",
    ]
    suffix = "x" * (length - 1)
    return _binary(
        [
            ([], 0),
            (rankings, 2),
            (list(reversed(rankings)), 1),
            (variant, 1),
            (variant, 2),
            ([*variant, *words[:3]], -2),
            ([base] * 3, 4),
            ([f"é{suffix}", f"z{suffix}"] * 2, 2),
            ([f"ß{suffix}"] * 2, 2),
        ],
        expected,
    )


def _group(text: str, params: tuple[str, ...]) -> _Cases:
    (param,) = params
    rule = (
        r"and group (?P<unique>unique )?words by (?P<edge>first|last) character\. "
        + r"Sort each list (?P<order>reverse-alphabetically|alphabetically) and return the keys in ascending order\."
        + _PYTHON_SORT
    )
    match = re.fullmatch(
        rf"using collections\.defaultdict that (?P<case>upper|lower)cases strings in {param}, keeps those with "
        + rf"length in \[(?P<lo>{_NAT}), (?P<hi>{_NAT})\], groups (?P<unique>unique )?words by their "
        + r"(?P<edge>first|last) character, and sorts each group's list "
        + r"(?P<order>reverse-alphabetically|alphabetically) \(keys sorted ascending\)\."
        + _PYTHON_SORT,
        text,
    ) or _match(
        rf"Convert each word to (?P<case>upper|lower)case\. Keep lengths in \[(?P<lo>{_NAT}), (?P<hi>{_NAT})\] "
        + rule,
        text,
    )
    lo, hi = _integer(match, "lo"), _integer(match, "hi")
    norm = str.upper if match["case"] == "upper" else str.lower
    edge = 0 if match["edge"] == "first" else -1

    def expected(values: list[str]) -> dict[str, list[str]]:
        words = [s for s in map(norm, values) if lo <= len(s) <= hi]
        if match["unique"]:
            words = list(dict.fromkeys(words))
        reverse = match["order"] == "reverse-alphabetically"
        return {
            key: sorted((s for s in words if s[edge] == key), reverse=reverse)
            for key in sorted({s[edge] for s in words})
        }

    pad = "x" * (max(lo, 2) - 2)
    expanding = "ß" if match["case"] == "upper" else "İ"
    return _unary(
        [
            [],
            ["", " a "],
            [f"a{pad}z", f"A{pad}Z", f"a{pad}q", f"c{pad}z", f"ö{pad}q", f"a{pad}z"],
            ["b" * n for n in (hi + 1, hi, lo, lo - 1)],
            [f"a{pad}é", f"a{pad}z", f"é{pad}a", f"z{pad}a"],
            [
                expanding + "z" * (lo - 1),
                "z" * (hi - 1) + expanding,
                f"x{pad}é",
                f"x{pad}É",
            ],
        ],
        expected,
    )


def _bisect(text: str, params: tuple[str, ...]) -> _Cases:
    arr, left, right = params
    span = (
        rf"\({left}(?: (?P<left_sign>[+-]) (?P<left_shift>{_NAT}))?\) (?P<left_op><=?) x "
        + rf"(?P<right_op><=?) \({right}(?: (?P<right_sign>[+-]) (?P<right_shift>{_NAT}))?\)"
    )
    match = re.fullmatch(
        rf"using bisect to count how many elements x in ascending sorted {arr} satisfy {span}, returning that count{_WEIGHT}\.",
        text,
    ) or _match(
        rf"Use bisect to count elements in ascending {arr} satisfying {span}\. Return the count{_WEIGHT}\.",
        text,
    )
    shift_left = _integer(match, "left_shift") * (
        -1 if match["left_sign"] == "-" else 1
    )
    shift_right = _integer(match, "right_shift") * (
        -1 if match["right_sign"] == "-" else 1
    )
    op_left, op_right = _OP[match["left_op"]], _OP[match["right_op"]]
    scale = _integer(match, "scale", 1)
    values = [-8, -7, -7, -1, 0, 0, 0, 3, 5, 5, 6]
    samples: list[tuple[list[int], int, int]] = [
        ([], -2, -2),
        (values, -7, 5),
        (values, -7, -7),
        (values, 0, 0),
        (values, 5, -7),
        (values, -20, 20),
        (values, 1, 2),
    ]
    return [
        (
            [xs, lo - shift_left, hi - shift_right],
            scale * sum(op_left(lo, v) and op_right(v, hi) for v in xs),
        )
        for xs, lo, hi in samples
    ]


def _combinations(text: str, params: tuple[str, ...]) -> _Cases:
    arr, target = params
    modulus = rf"(?: and divisible by (?P<mod>{_NAT}))?"
    relation = rf"(?P<op>==|<=|>=|<|>) {target}{modulus}\."
    match = re.fullmatch(
        rf"using itertools\.combinations that first keeps elements >= (?P<minimum>{_INT}) from {arr} "
        + rf"and returns the number of index (?P<kind>pairs|triples) whose sum s satisfies s {relation}",
        text,
    )
    if match:
        size = 2 if match["kind"] == "pairs" else 3
    else:
        match = _match(
            rf"Filter {arr} to >= (?P<minimum>{_INT}) and count (?P<size>[23])-combinations with sum {relation} "
            + r"Count combinations of positions, even when values repeat\.",
            text,
        )
        size = _integer(match, "size")
    minimum, mod = _integer(match, "minimum"), _integer(match, "mod", 1)
    op = _OP[match["op"]]

    def expected(values: list[int], bound: int) -> int:
        totals = map(sum, combinations([x for x in values if x >= minimum], size))
        return sum(total % mod == 0 and op(total, bound) for total in totals)

    last = minimum + (-minimum * size) % mod
    threshold = (size - 1) * minimum + last
    values = [minimum - 1, last, minimum, last + 1, minimum, minimum, last, last + mod]
    return _binary(
        [
            ([], threshold),
            ([minimum] * (size - 1), threshold),
            (values, threshold - 1),
            (values, threshold),
            (values, threshold + 1),
            (values, threshold + mod),
            ([minimum - 3, *(minimum,) * (size - 1), last], threshold),
        ],
        expected,
    )


def _intervals(text: str, _params: tuple[str, ...]) -> _Cases:
    match = _match(
        r"The input contains nonempty (?P<kind>closed \[start, end\] integer intervals \(size end - start \+ 1\)"
        + r"|half-open \[start, end\) intervals \(size end - start\))\. Merge overlapping or adjacent spans"
        + rf"(?: and fill gaps of at most (?P<gap>{_NAT}) missing integers?\. Include filled gaps in the length)?\. "
        + rf"Sum the lengths of the resulting spans(?: of size at least (?P<min>{_NAT}))?\."
        + rf"(?: Multiply the total by (?P<scale>{_NAT})\.)? Return 0 for an empty list\.",
        text,
    )
    closed = match["kind"].startswith("closed")
    gap, minimum, scale = (
        _integer(match, "gap"),
        _integer(match, "min"),
        _integer(match, "scale", 1),
    )

    def expected(intervals: list[list[int]]) -> int:
        points = sorted(
            {x for start, end in intervals for x in range(start, end + closed)}
        )
        if not points:
            return 0
        filled = set(points)
        for first, second in pairwise(points):
            if second - first - 1 <= gap:
                filled.update(range(first + 1, second))
        counts = Counter(x - i for i, x in enumerate(sorted(filled)))
        return scale * sum(length for length in counts.values() if length >= minimum)

    width = max(minimum, 1)
    start = -13
    follow = start + width
    return _unary(
        [
            [],
            [[start, start + 1 - closed]],
            [[start, start + width - closed]],
            [[start, start + width - 1 - closed]] if width > 1 else [[0, 2 - closed]],
            [[follow, follow + width - closed], [start, start + width - closed]],
            [
                [follow + gap, follow + gap + width - closed],
                [start, start + width - closed],
            ],
            [
                [start, start + width - closed],
                [follow + gap + 1, follow + gap + 1 + width - closed],
            ],
            [
                [follow + gap, follow + gap + 4 - closed],
                [start, follow - closed],
                [start, follow - closed],
                [start, start + 1 - closed],
                [follow + gap + 4, follow + gap + 8 - closed],
            ],
        ],
        expected,
    )


def _brackets(text: str, params: tuple[str, ...]) -> _Cases:
    (param,) = params
    pairs = r"(?P<pairs>\(\)(?: and \[\]|, \[\], and \{\}|, \[\], \{\}, and <>)?)"
    tail = rf"(?: \((?P<empty>{_NAT}) if no brackets appear\))?, or (?P<invalid>{_INT}) if unbalanced\."
    match = re.fullmatch(
        rf"returning the maximum nesting depth{_WEIGHT} of balanced {pairs} in {param} \(ignoring other characters\){tail}",
        text,
    ) or _match(
        rf"Return max balanced nesting depth{_WEIGHT} for {pairs}{tail} Ignore all other characters\.",
        text,
    )
    valid = [pair for pair in ("()", "[]", "{}", "<>") if pair in match["pairs"]]
    openers, closers = [p[0] for p in valid], [p[1] for p in valid]
    alphabet = set("".join(valid))
    invalid, empty, scale = (
        _integer(match, "invalid"),
        _integer(match, "empty"),
        _integer(match, "scale", 1),
    )
    reductions = re.compile("|".join(map(re.escape, valid)))

    def expected(value: str) -> int:
        remaining = "".join(ch for ch in value if ch in alphabet)
        if not remaining:
            return empty
        depth = 0
        while remaining:
            remaining, removed = reductions.subn("", remaining)
            if not removed:
                return invalid
            depth += 1
        return depth * scale

    mixed = openers + openers
    crossed = "".join(openers + closers) if len(valid) > 1 else ")()("
    ignored = "".join(
        ch
        for ch in "\N{FULLWIDTH LEFT PARENTHESIS}\N{FULLWIDTH RIGHT PARENTHESIS}{<>}"
        if ch not in alphabet
    )
    return _unary(
        [
            "",
            ignored,
            "π" + openers[0] + ignored + closers[0],
            "".join(valid) * 3,
            "🤖".join([*mixed, *reversed(closers + closers)]),
            crossed,
            closers[-1] + openers[-1],
            "".join(mixed) + "".join(reversed((closers + closers)[1:])),
            "(())()((()))",
        ],
        expected,
    )


def _base(text: str, params: tuple[str, ...]) -> _Cases:
    (param,) = params
    numerals = rf"(?P<case>lowercase|uppercase) base-(?P<base>{_NAT})"
    extras = rf"(?:, left-padded with '0' to at least (?P<width>{_NAT}) digits)?(?: prefixed with (?P<prefix>0x|b:|#|v_))?"
    negative = rf"(?P<sign>with a leading - for negative inputs|using abs\({param}\) for negative inputs)"
    match = re.fullmatch(
        rf"converting an integer {param} to its {numerals} string representation{extras}, {negative}\.",
        text,
    ) or _match(
        rf"Convert integer {param} to {numerals}{extras} \({negative}\)\.", text
    )
    base, width = _integer(match, "base"), _integer(match, "width", 1)
    if not 2 <= base <= 16 or not 1 <= width <= 8:
        raise ValueError("Unsupported base or width in generated Python contract")
    prefix = match["prefix"] or ""
    alphabet = (
        "0123456789ABCDEF" if match["case"] == "uppercase" else "0123456789abcdef"
    )

    def expected(number: int) -> str:
        magnitude = abs(number)
        places = [1]
        while places[-1] * base <= magnitude:
            places.append(places[-1] * base)
        digits = "".join(
            alphabet[magnitude // place % base] for place in reversed(places)
        )
        sign = "-" if number < 0 and match["sign"].startswith("with a leading") else ""
        return sign + prefix + digits.zfill(width)

    power = math.prod([base] * width)
    return _unary(
        [
            0,
            -1,
            -base,
            base - 1,
            base,
            -(power - 1),
            power * base * base,
            -(power * base * base + base * base - 1),
        ],
        expected,
    )


def _intersperse(text: str, params: tuple[str, ...]) -> _Cases:
    arr, sep = params
    keep = rf"elements >= (?P<minimum>{_INT})"
    scale = rf"(?: \(multiplying each kept element by (?P<scale>{_NAT})\))?"
    copies = rf"(?:(?P<copies>{_NAT}) copies of )?{sep}"
    match = re.fullmatch(
        rf"that keeps {keep} from {arr}{scale}, inserts {copies} between every two consecutive kept elements"
        + rf"(?P<wrap> and wraps the start and end with {sep} when non-empty)?, and returns \[\] if no elements qualify\.",
        text,
    ) or _match(
        rf"Keep {keep}{scale}\. Insert {copies} between adjacent kept items\. "
        + rf"(?P<wrap>Put one {sep} at each end of a nonempty result\. )?Return \[\] if none qualify\.",
        text,
    )
    minimum, repeat, scaling = (
        _integer(match, "minimum"),
        _integer(match, "copies", 1),
        _integer(match, "scale", 1),
    )

    def expected(values: list[int], separator: int) -> list[int]:
        kept = [v * scaling for v in values if v >= minimum]
        if not kept:
            return []
        out = [separator] * (1 + (repeat + 1) * (len(kept) - 1))
        out[:: repeat + 1] = kept
        return [separator, *out, separator] if match["wrap"] else out

    return _binary(
        [
            ([], 0),
            ([minimum - 2, minimum - 1], -8),
            ([minimum], -11),
            ([minimum + 2, minimum - 1, minimum, minimum, minimum - 9, minimum + 5], 0),
            ([max(minimum, 0), 0, 10**24], -(10**24)),
            ([minimum, minimum + 2], minimum * scaling),
        ],
        expected,
    )


_BUILDERS: dict[str, tuple[_Builder, tuple[str, ...], tuple[str, ...]]] = {
    "base_convert": (_base, ("int",), ("str",)),
    "bisect_range_count": (_bisect, ("list[int]", "int", "int"), ("int",)),
    "counter_freq_filter": (_frequency, ("list[str]", "int"), ("list[str]",)),
    "defaultdict_group": (_group, ("list[str]",), ("dict[str, list[str]]",)),
    "interval_covered_len": (_intervals, ("list[list[int]]",), ("int",)),
    "itertools_pair_target": (_combinations, ("list[int]", "int"), ("int",)),
    "kv_string_parse": (_kv, ("str",), ("int",)),
    "math_gcd_lcm": (_gcd_lcm, ("list[int]",), ("int",)),
    "matrix_transform": (
        _matrix,
        ("list[list[int]]",),
        ("list[int]", "list[list[int]]"),
    ),
    "multi_arg_div_count": (_multiples, ("int", "int"), ("int",)),
    "regex_int_extract": (_extract, ("str",), ("int", "list[int]")),
    "rolling_window_stat": (_rolling, ("list[int]", "int"), ("list[int]",)),
    "running_balance_cross": (_balance, ("int", "list[int]", "int"), ("int",)),
    "stack_bracket_depth": (_brackets, ("str",), ("int",)),
    "two_seq_intersperse": (_intersperse, ("list[int]", "int"), ("list[int]",)),
}


def _public_contract(prompt: str) -> tuple[str, str, str]:
    if prompt.startswith(_DOC_START):
        stub = prompt.removeprefix(_DOC_START)
        match = _match(
            r"(?:(?:import (?:math|re|bisect)|from collections import (?:Counter|defaultdict)"
            + rf"|from itertools import combinations)\n\n)?def {_WORD}\(([^\n]*)\) -> ([^\n]+):\n"
            + r'    """([^\n]+)\n\n    >>> [\s\S]+\n    """\n```',
            stub,
        )
    else:
        statement, tests, examples = prompt.partition(
            "\n\nYour code should pass these tests:\n"
        )
        if tests:
            _ = _match(
                r"```python\nassert [\s\S]+\n```\n\n" + re.escape(_PROSE_END), examples
            )
        elif statement.endswith(" " + _PROSE_END):
            statement = statement.removesuffix(" " + _PROSE_END)
        else:
            raise ValueError("Unsupported generated Python prompt wrapper")
        match = _match(
            rf"Write a Python function `{_WORD}\(([^\n]*)\) -> ([^`]+)`(?:\. )?\s*(.+)",
            statement,
        )
    return match[1], match[2], match[3].replace("`", "")


def probes(prompt: str, family: str) -> list[tuple[list[object], object]]:
    """Return held-out argument lists paired with expected results."""
    if family not in _BUILDERS:
        raise ValueError(f"Unsupported generated Python contract family: {family!r}")
    builder, types, returns = _BUILDERS[family]
    signature, return_type, contract = _public_contract(prompt)
    params = tuple(
        _match(rf"({_WORD}): {re.escape(kind)}", p)[1]
        for p, kind in zip(signature.split(", "), types, strict=True)
    )
    if return_type not in returns or len(set(params)) != len(params):
        raise ValueError(
            f"Unsupported generated Python signature: {signature!r} -> {return_type!r}"
        )
    return builder(contract, params)
