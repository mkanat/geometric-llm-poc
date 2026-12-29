"""Independent semantic checks for the generated CD2 math demonstration formats."""

from __future__ import annotations

import ast
import math
import operator
import re
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


_INT = r"-?\d+"
_ARITH: dict[str, Callable[[Fraction, Fraction], Fraction]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": Fraction.__truediv__,
}
_AST_OP: dict[type[ast.operator], str] = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_REL: dict[str, Callable[[int, int], bool]] = {
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    "==": operator.eq,
}
_BOX = re.compile(r"\\boxed\{([^{}]+)\}")
_ITEM = re.compile(r"\b(?:pencils|markers|stickers|bolts|tiles|folders)\b")
_PERSON = re.compile(r"\b(?:Maya|Liam|Nora|Owen|Priya|Toby|Elena|Sam)\b")
_STAGE = re.compile(r"(.+) \(([^()]+)\):")
type Stage = tuple[str, str, int | Fraction]


def _value(node: ast.AST) -> Fraction:
    """Interpret only the arithmetic grammar used in traces. Do not execute the input."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _value(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_OP:
        return _ARITH[_AST_OP[type(node.op)]](_value(node.left), _value(node.right))
    raise AssertionError("unsupported arithmetic expression")


def _equalities(text: str) -> None:
    try:
        terms = [_value(ast.parse(part.strip(), mode="eval").body) for part in text.rstrip(".").split("=")]
    except (SyntaxError, ZeroDivisionError) as exc:
        raise AssertionError("malformed arithmetic equality") from exc
    assert len(terms) >= 2, "missing arithmetic equality"
    assert len(set(terms)) == 1, "false arithmetic equality"


def _columns(a: int, op: str, b: int, body: str, result: int) -> None:
    columns = body.split("; " if op == "-" else ", ")
    width = len(str(a)) if op in {"*", "-"} else max(len(str(a)), len(str(b)))
    assert len(columns) == width, "missing arithmetic column"
    assert result == _ARITH[op](Fraction(a), Fraction(b)), "false column result"
    carry = 0
    place = 1
    for index, statement in enumerate(columns):
        x = a // place % 10
        y = b if op == "*" else b // place % 10
        place *= 10
        if op == "-":
            diff = x - carry - y
            next_borrow = int(diff < 0)
            effective = x - carry + 10 * next_borrow
            # A comma can separate the incoming borrow from the subtraction in the same column.
            work = f"{effective} - {y} = {diff % 10}"
            if next_borrow:
                borrow = f" ({x} + 10 - 1 = {effective})" if carry else ""
                work = f"borrow 1{borrow}: {work}"
            elif carry:
                adjustment = f"{x} - 1 = {effective}"
                work = adjustment if index == width - 1 and effective == y == 0 else f"{adjustment}, {work}"
            assert statement == work, "false subtraction or borrow column"
            carry = next_borrow
        else:
            total = (x * y if op == "*" else x + y) + carry
            incoming = f" + {carry}" if carry else ""
            carry = total // 10 if index < width - 1 else 0
            outgoing = f" carry {carry}" if carry else ""
            assert statement == f"{x} {op} {y}{incoming} = {total}{outgoing}", "false arithmetic or carry column"


def _remainder_chain(a: int, b: int, trace: str, *, euclidean: bool) -> None:
    expected: list[str] = []
    if euclidean:
        a, b = max(a, b), min(a, b)
        while b:
            quotient, remainder = divmod(a, b)
            expected.append(f"{a} = {b} * {quotient} + {remainder}")
            a, b = b, remainder
    else:
        remainder = 0
        for digit in str(a):
            value = remainder * 10 + int(digit)
            quotient, remainder = divmod(value, b)
            if quotient or expected:
                expected.append(f"{value} = {b} * {quotient} + {remainder}")
    assert trace.split("; ") == expected, "false remainder chain"


def _division_check(line: str) -> None:
    summary, check = line.removesuffix(")").split(" (check: ", 1)
    _equalities(check)
    operands = re.fullmatch(rf"({_INT}) \* \(?({_INT})\)? \+ \(?({_INT})\)? = ({_INT})", check)
    assert operands, "malformed division check"
    divisor, quotient, remainder, dividend = (int(value) for value in operands.groups())
    assert quotient == math.trunc(Fraction(dividend, divisor)), "wrong signed quotient"
    assert remainder == dividend - divisor * quotient, "wrong signed remainder"
    if summary.startswith("Quotient "):
        assert summary == f"Quotient {quotient}, remainder {remainder}", "wrong quotient/remainder summary"
    elif summary.startswith("0 / ") or " / " in summary:
        _equalities(summary)
    else:
        assert summary == (f"{abs(dividend)} < {abs(divisor)}: quotient {quotient}, remainder {remainder}"), (
            "wrong zero-quotient summary"
        )


def _arithmetic_lines(trace: str) -> None:
    """Check complete digit chains and all numeric equalities, including signed chains."""
    for step in trace.splitlines():
        line = re.sub(r"^Isolate \d+x: ", "", step)
        column = re.fullmatch(r"(\d+) ([+*-]) (\d+): (.+) -> (\d+)", line)
        division = re.fullmatch(r"(\d+) / (\d+): (.+)", line)
        gcd = re.fullmatch(r"Euclidean: (.+) -> gcd\((\d+), (\d+)\) = (\d+)", line)
        if column:
            a, op, b, body, result = column.groups()
            _columns(int(a), op, int(b), body, int(result))
        elif division:
            a, b, body = division.groups()
            _remainder_chain(int(a), int(b), body, euclidean=False)
        elif gcd:
            body, a, b, result = gcd.groups()
            _remainder_chain(int(a), int(b), body, euclidean=True)
            assert math.gcd(int(a), int(b)) == int(result), "false GCD"
        elif "(check: " in line:
            _division_check(line)
        elif line.startswith("Compare ") or (line.startswith("Therefore ") and " is " in line):
            relations = list(re.finditer(rf"({_INT})\s*(<=|==|<|>)\s*({_INT})(?: is (true|false))?", line))
            assert relations, "missing comparison"
            for relation in relations:
                assert _REL[relation[2]](int(relation[1]), int(relation[3])) == (relation[4] != "false"), (
                    "false comparison"
                )
        elif line.endswith(" is already reduced."):
            numerator, denominator = (int(value) for value in (match[0] for match in re.finditer(r"\d+", line)))
            assert math.gcd(numerator, denominator) == 1, "fraction is not reduced"
        elif "=" in line and not line.startswith("Verify ") and "x =" not in line:
            _equalities(line.removeprefix("Product: "))


def _stages(completion: str) -> list[Stage]:
    """Read one terminal value per labeled stage, excluding comparisons and the final box."""
    stages: list[tuple[str, str, str]] = []
    for line in completion.splitlines():
        if header := _STAGE.fullmatch(line):
            stages.append((header[1], header[2], ""))
        elif stages and not line.startswith(("Compare ", "The answer is ")):
            label, unit, _ = stages[-1]
            stages[-1] = (label, unit, line)
    result: list[Stage] = []
    for label, unit, last_line in stages:
        main = last_line.split(" (check: ", 1)[0]
        terminal = re.search(rf"(?:->|=) ({_INT})$", main) or re.match(rf"Quotient ({_INT}), remainder", main)
        assert terminal, "missing word stage result"
        result.append((label, unit, int(terminal[1])))
    return result


def _count_stages(unit: str, *entries: tuple[str, int | Fraction]) -> list[Stage]:
    return [(label, unit, value) for label, value in entries]


def _word_core(  # noqa: PLR0911, PLR0912, PLR0914
    prompt: str, numbers: list[int], item: str
) -> tuple[str, list[Stage]] | None:
    if prompt.startswith(("A shop sells", "After selling", "A store ")):
        sold_query = prompt.startswith(("After selling", "A store started"))
        if prompt.startswith(("A shop sells", "After selling")):
            remaining_or_sold, boxes, each = numbers
        else:
            boxes, each, remaining_or_sold = numbers
        initial = boxes * each
        labels = ("Initial", "Sold") if sold_query else ("Total", "Remaining")
        return "inventory_sales", _count_stages(
            item,
            (f"{labels[0]} {item}", initial),
            (f"{labels[1]} {item}", initial - remaining_or_sold),
        )
    if "notebooks at" in prompt:
        if "cashier" in prompt:
            paid, pens, pen_price, notebooks, notebook_price = numbers
        else:
            notebooks, notebook_price, pens, pen_price, paid = numbers
        nc, pc = notebooks * notebook_price, pens * pen_price
        return "shopping_change", _count_stages(
            "dollars",
            ("Notebooks cost", nc),
            ("Pens cost", pc),
            ("Total spent", nc + pc),
            ("Change received", paid - nc - pc),
        )
    if "parts per hour" in prompt:
        if prompt.startswith("During "):
            rate2, hours2, hours1, rate1 = numbers
        else:
            rate1, hours1, rate2, hours2 = numbers
        first, second = rate1 * hours1, rate2 * hours2
        return "two_phase_rate", _count_stages(
            "parts",
            ("Phase 1 output", first),
            ("Phase 2 output", second),
            ("Total output", first + second),
        )
    if "bakery" in prompt:
        if prompt.startswith("Each gift"):
            box_size, trays, per_tray, kept = numbers
        else:
            trays, per_tray, kept, box_size = numbers
        baked = trays * per_tray
        return "pack_boxes", [
            ("Total baked", "muffins", baked),
            ("Left to pack", "muffins", baked - kept),
            ("Full boxes", "boxes", (baked - kept) // box_size),
        ]
    if "bicycle" in prompt:
        if prompt.startswith("A bicycle"):
            price, gift, weekly, weeks = numbers
        else:
            weekly, weeks, gift, price = numbers
        saved = weekly * weeks + gift
        return "savings_goal", _count_stages(
            "dollars",
            (f"Savings over {weeks} weeks", weekly * weeks),
            ("Total saved", saved),
            ("Still needed", price - saved),
        )
    if "marbles" in prompt:
        if prompt.startswith("A jar"):
            red, multiplier, fewer = numbers
        else:
            fewer, multiplier, red = numbers
        blue = red * multiplier
        green = blue - fewer
        assert green >= 0, "negative marble count"
        return "marble_ratios", _count_stages(
            "marbles",
            ("Blue marbles", blue),
            ("Green marbles", green),
            ("Red plus blue", red + blue),
            ("Total marbles", red + blue + green),
        )
    return None


def _word_extended(  # noqa: PLR0911, PLR0914
    prompt: str, numbers: list[int], item: str
) -> tuple[str, list[Stage]]:
    if "unit rate" in prompt or "per-item price" in prompt:
        pack, cost, want = numbers if "unit rate" in prompt else (numbers[1], numbers[2], numbers[0])
        return "unit_rate", [
            ("Unit price", "dollars per item", Fraction(cost, pack)),
            (f"Cost of {want} {item}", "dollars", Fraction(cost * want, pack)),
        ]
    if re.search(r"\b(?:collected|owns|who has)\b", prompt):
        named = list(dict.fromkeys(match[0] for match in _PERSON.finditer(prompt)))
        changes = [
            int(match[1]) * (1 if match[2] == "more" else -1)
            for match in re.finditer(r"(\d+) (more|fewer)", prompt)
        ]
        if "who has" in prompt:
            named.reverse()
            changes.reverse()
        first, second, third = named
        base = numbers[-1] if "who has" in prompt else numbers[0]
        b = base + changes[0]
        c = b + changes[1]
        assert min(base, b, c) >= 0, "negative count in comparison"
        entries = [(f"{second}'s {item}", b), (f"{third}'s {item}", c)]
        if "all three" in prompt:
            entries += [
                (f"{first} and {second}", base + b),
                ("Combined total", base + b + c),
            ]
        return "nested_difference", _count_stages(item, *entries)
    if "%" in prompt:
        pct, current = numbers
        decrease = "discount" in prompt or "reduction" in prompt
        factor = 100 - pct if decrease else 100 + pct
        assert factor > 0, "invalid percentage factor"
        return "reverse_percentage", [
            (
                "Remaining percentage of original" if decrease else "New percentage of original",
                "percent",
                factor,
            ),
            ("Scale by 100", "percent-units", current * 100),
            ("Original value", "units", Fraction(current * 100, factor)),
        ]
    if "1/" in prompt:
        total, one, d1, other_one, d2 = numbers
        assert one == other_one == 1, "unexpected fraction numerator"
        used1 = Fraction(total, d1)
        left = total - used1
        used2 = left / d2
        return "fraction_of_remainder", _count_stages(
            item,
            (f"First fraction (1/{d1})", used1),
            ("Remainder after first step", left),
            (f"Second fraction (1/{d2} of remainder)", used2),
            ("Final remaining", left - used2),
        )
    if "cents" in prompt:
        q1, p1, q2, p2, *paid = (Fraction(match[0]) for match in re.finditer(r"\d+(?:\.\d+)?", prompt))
        cost1, cost2 = q1 * p1 * 100, q2 * p2 * 100
        total_cost = cost1 + cost2
        if paid:
            return "money_in_cents", _count_stages(
                "cents",
                ("Snacks cost", cost1),
                ("Drinks cost", cost2),
                ("Total cost", total_cost),
                ("Amount paid", paid[0] * 100),
                ("Change", paid[0] * 100 - total_cost),
            )
        return "money_in_cents", _count_stages(
            "cents",
            ("Muffins cost", cost1),
            ("Apples cost", cost2),
            ("Total cost", total_cost),
        )
    if "break" in prompt:
        h1, m1, h2, m2, pause = numbers
        assert "twenty-four-hour clock" in prompt, "ambiguous clock"
        assert 0 <= h1 <= h2 < 24, "invalid clock hour"
        assert 0 <= m1 < 60, "invalid start minute"
        assert 0 <= m2 < 60, "invalid end minute"
        start, end = h1 * 60 + m1, h2 * 60 + m2
        return "elapsed_time", _count_stages(
            "minutes",
            ("Start hours in minutes", h1 * 60),
            ("Start time from midnight", start),
            ("End hours in minutes", h2 * 60),
            ("End time from midnight", end),
            ("Total span", end - start),
            ("Active time after break", end - start - pause),
        )
    if "in the ratio" in prompt or prompt.startswith("A prize"):
        total, left_ratio, right_ratio = numbers
        first, second, target = (match[0] for match in _PERSON.finditer(prompt))
        unit = Fraction(total, left_ratio + right_ratio)
        share = {first: left_ratio, second: right_ratio}[target] * unit
        return "unequal_groups", [
            ("Total ratio parts", "parts", left_ratio + right_ratio),
            ("Value of one part", item, unit),
            (f"{target}'s share", item, share),
        ]
    if "shipment" in prompt or "positive difference" in prompt:
        count1, each1, count2, each2 = numbers
        first_total, second_total = count1 * each1, count2 * each2
        assert first_total != second_total, "comparison requires distinct totals"
        return "comparison_gap", _count_stages(
            item,
            ("First total", first_total),
            ("Second total", second_total),
            ("Difference", abs(first_total - second_total)),
        )
    assert prompt.startswith("In room") or "For a project" in prompt, "unrecognized word problem"
    rows, each, extra = numbers[2:5]
    return "distractor_numbers", _count_stages(
        item, (f"Grouped {item}", rows * each), (f"Total {item}", rows * each + extra)
    )


def _linear(prompt: str, trace: str) -> tuple[str, Fraction]:  # noqa: PLR0914
    equation = re.match(rf"Solve for x: (\d+)x ([+-]) (\d+) = ({_INT})\.", prompt)
    assert equation, "unrecognized linear equation"
    coefficient, sign, offset, rhs = equation.groups()
    a, b, c = int(coefficient), int(sign + offset), int(rhs)
    solution = Fraction(c - b, a)
    assert f"{a}x = {c - b}" in trace.splitlines(), "wrong isolated term"
    verification = re.search(
        rf"^Verify x = ({_INT}): (\d+) \* \(?({_INT})\)? = ({_INT}), ({_INT}) ([+-]) (\d+) = ({_INT})\.?$",
        trace,
        flags=re.MULTILINE,
    )
    assert verification, "missing or malformed linear substitution"
    stated, factor, sub, product, lhs, sub_sign, sub_offset, result = verification.groups()
    assert (
        int(stated),
        int(factor),
        int(sub),
        int(product),
        int(lhs),
        int(sub_sign + sub_offset),
        int(result),
    ) == (solution, a, solution, a * solution, a * solution, b, c), "false linear substitution"
    return "linear", solution


def _not_word(  # noqa: PLR0911, PLR0914
    prompt: str, trace: str, *, requested: bool
) -> tuple[str, Fraction | str]:
    nums = [int(match[0]) for match in re.finditer(_INT, prompt)]
    if prompt.startswith("Solve for x:"):
        return _linear(prompt, trace)
    if prompt.startswith("Express "):
        a, b, c, d = nums
        answer = Fraction(a, b) + Fraction(c, d)
        if requested:
            check = re.search(
                r"^Verify by multiplying both sides by (\d+)\. (.+)\.$",
                trace,
                flags=re.MULTILINE,
            )
            assert check, "missing fraction verification"
            assert int(check[1]) == b * d, "wrong fraction verification common denominator"
            left, cross_sum, right = check[2].split(" = ")
            assert left == f"{a} * {d} + {c} * {b}", "wrong fraction verification operands"
            assert cross_sum == str(a * d + c * b), "wrong fraction verification numerator"
            assert right == f"({answer}) * {b * d}", "fraction verification does not use the answer"
            _equalities(check[2])
        return "add-rationals", answer
    if prompt.startswith("Compute gcd("):
        a, b = nums
        return "gcd", Fraction(math.gcd(a, b))
    if prompt.startswith("Compute "):
        first, op, second = prompt.split()[1:4]
        a, b = int(first), int(second.rstrip(".").strip("()"))
        if len(nums) == 3:
            _, _, subtract = nums
            product = a * b
            answer = product - subtract
            if requested:
                check = re.search(
                    r"^Verify by reversing both operations\. (.+) and (.+)\.$",
                    trace,
                    flags=re.MULTILINE,
                )
                assert check, "missing verification of both product/subtraction operations"
                assert (check[1], check[2]) == (
                    f"{answer} + {subtract} = {product}",
                    f"{product} / {a} = {b}",
                ), "verification does not reverse the stated operations"
                _equalities(check[1])
                _equalities(check[2])
            return "product-subtract", Fraction(answer)
        return {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}[op], _ARITH[op](
            Fraction(a), Fraction(b)
        )
    if prompt.startswith("What is the "):
        a, b = nums
        quotient, remainder = divmod(a, b)
        summary = f"Quotient {quotient}, remainder {remainder}"
        assert any(line.startswith(f"{summary} (check: ") for line in trace.splitlines()), (
            "division trace does not show the prompt's quotient and remainder"
        )
        return ("remainder", Fraction(remainder)) if "remainder" in prompt else ("quotient", Fraction(quotient))
    if prompt.startswith("Reduce the fraction "):
        a, b = nums
        return "reduce", Fraction(a, b)
    assert prompt.startswith("Is "), "unrecognized calculation"
    a, b = nums
    op = prompt.split()[2]
    truth = str(_REL[op](a, b)).lower()
    assert f"Therefore {a} {op} {b} is {truth}." in trace.splitlines(), (
        "trace does not answer the requested relation"
    )
    return "compare", truth


def check_math_conversation(messages: Sequence[Mapping[str, object]]) -> str:
    """Raise AssertionError on a faulty generated math row and return its problem family.

    Accepts two inert JSON-style messages with role and content. An optional assistant
    reasoning field holds a requested think block, separate from visible content.
    """
    assert len(messages) == 2, "expected one prompt and one response"
    user, assistant = messages
    assert user.keys() == {"role", "content"}, "unexpected generated math prompt channel"
    assert assistant.keys() <= {"role", "content", "reasoning"}, "unexpected generated math reply channel"
    assert user.get("role") == "user", "first math message is not a user prompt"
    assert assistant.get("role") == "assistant", "second math message is not an answer"
    prompt, completion = user.get("content"), assistant.get("content")
    reasoning = assistant.get("reasoning")
    assert isinstance(prompt, str), "expected math prompt text"
    assert isinstance(completion, str), "expected math answer text"
    assert reasoning is None or isinstance(reasoning, str), "expected reasoning text"
    requested = "think block" in prompt
    assert requested == bool(reasoning and reasoning.strip()), "missing or unexpected think block"
    assert not requested or ("\n" not in completion and "Verify " not in completion), (
        "verification leaked into the visible answer"
    )
    trace = reasoning or completion
    _arithmetic_lines(trace)
    if prompt.startswith(
        (
            "Compute ",
            "Express ",
            "Solve for x:",
            "What is the remainder when",
            "What is the integer quotient when",
            "Reduce the fraction ",
            "Is ",
        )
    ):
        family, value = _not_word(prompt, trace, requested=requested)
    else:
        ints = [int(match[0]) for match in re.finditer(r"\d+", prompt)]
        item_match = _ITEM.search(prompt)
        item = item_match[0] if item_match else ""
        family, expected = _word_core(prompt, ints, item) or _word_extended(prompt, ints, item)
        # Check names, units and results together so a correct calculation cannot
        # justify a mislabeled quantity or a stage with a swapped person.
        assert _stages(completion) == expected, f"wrong {family} stage label, unit or value"
        value = Fraction(expected[-1][2])
        assert value >= 0, "negative word-problem answer"
        assert value.denominator == 1, "noninteger word-problem answer"
    assert _BOX.findall(completion) == [str(value)], "wrong boxed answer"
    assert completion.endswith(r"\boxed{" + str(value) + "}."), "answer is not terminal"
    return family
