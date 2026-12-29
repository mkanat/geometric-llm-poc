"""Check generated math split membership using the questions visible to the model."""

from __future__ import annotations

import math
import random
import re
from fractions import Fraction
from typing import TYPE_CHECKING, override

import pytest

from aro.data import posttrain_tasks

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from aro.data.posttrain_tasks import (
        ArithmeticDifficulty,
        PrimitiveMathOp,
        Task,
        TaskSplit,
    )

type Identity = tuple[str, tuple[int | Fraction, ...]]

_SPLITS: tuple[TaskSplit, ...] = ("train", "dev", "locked")
_DIFFICULTIES: tuple[ArithmeticDifficulty, ...] = ("c0", "c1", "c2", "c3")
_FRACTION_SUM = re.compile(
    r"Express (\d+)/(\d+) \+ (\d+)/(\d+) as a reduced fraction or integer"
)
_PATTERNS = {
    "product-minus": r"Compute (\d+) \* (\d+) - (\d+)",
    "linear": r"Solve for x: (\d+)x ([+-]) (\d+) = (-?\d+)",
    "arithmetic": r"Compute (-?\d+) ([+*/-]) (\(?-?\d+\)?)",
    "gcd": r"Compute gcd\((\d+), (\d+)\)",
    "reduce": r"Reduce the fraction (\d+)/(\d+) to lowest terms",
    "divide-with-remainder": r"What is the (?:integer quotient|remainder) when (\d+) is divided by (\d+)\?",
    "compare": r"Is (-?\d+) (?:<=|>|==) (-?\d+)\?",
}


def _math_identity(prompt: str) -> Identity:
    question = (
        prompt.split(" Write the final answer", 1)[0]
        .split(" Check your work", 1)[0]
        .removesuffix(".")
    )
    if match := _FRACTION_SUM.fullmatch(question):
        n1, d1, n2, d2 = map(int, match.groups())
        return "fraction-sum", tuple(sorted((Fraction(n1, d1), Fraction(n2, d2))))
    if match := re.fullmatch(_PATTERNS["linear"], question):
        a = int(match[1])
        b = int(match[2] + match[3])
        return "linear", (Fraction(b, a), Fraction(int(match[4]), a))
    if match := re.fullmatch(_PATTERNS["arithmetic"], question):
        a, op, b = int(match[1]), match[2], int(match[3].strip("()"))
        return op, tuple(sorted((a, b))) if op in {"+", "*"} else (a, b)
    if match := re.match(_PATTERNS["compare"], question):
        return "compare", tuple(sorted(map(int, match.groups())))
    for kind in ("product-minus", "gcd", "reduce", "divide-with-remainder"):
        if match := re.fullmatch(_PATTERNS[kind], question):
            a, b, *rest = map(int, match.groups())
            operands = (
                tuple(sorted((a, b))) if kind in {"product-minus", "gcd"} else (a, b)
            )
            return kind, (*operands, *rest)
    raise AssertionError(f"Unrecognized generated math prompt: {prompt!r}")


def _product_pair(a: int, b: int, c: int, d: int) -> tuple[int, ...]:
    first, second = sorted((tuple(sorted((a, b))), tuple(sorted((c, d)))))
    return (*first, *second)


def _word_product_identity(prompt: str, numbers: tuple[int, ...]) -> Identity | None:
    if (
        "larger shipment" in prompt
        or "positive difference between their total counts" in prompt
    ):
        return "shipment-gap", _product_pair(*numbers)
    if "A workshop makes" in prompt or "following a morning run" in prompt:
        return "two-phase-rate", _product_pair(*numbers)
    if "cost in cents" in prompt or "cents in change" in prompt:
        q1, dollars1, cents1, q2, dollars2, cents2, *payment = numbers
        return "cost-in-cents", (
            *_product_pair(q1, dollars1 * 100 + cents1, q2, dollars2 * 100 + cents2),
            *payment,
        )
    if "back in change" in prompt:
        paid, a, b, c, d = numbers
        return "shopping-change", (*_product_pair(a, b, c, d), paid)
    if "dollars in change" in prompt:
        a, b, c, d, paid = numbers
        return "shopping-change", (*_product_pair(a, b, c, d), paid)
    return None


def _word_identity(prompt: str) -> Identity | None:
    numbers = tuple(map(int, re.findall(r"\d+", prompt)))
    if "in the ratio" in prompt or "is divided between" in prompt:
        total, a, b = numbers
        return "shares", (total, Fraction(min(a, b), a + b))
    if "gives away 1/" in prompt or "of what remains are damaged" in prompt:
        total, _, first, _, second = numbers
        return "fraction-remainder", (total, *sorted((first, second)))
    if prompt.startswith(("A store ", "After selling some", "A shop sells ")):
        a, b, known = (
            numbers if prompt.startswith("A store ") else (*numbers[1:], numbers[0])
        )
        return "inventory", (*sorted((a, b)), min(known, a * b - known))
    return _word_product_identity(prompt, numbers) or _word_grouped_identity(
        prompt, numbers
    )


def _word_grouped_identity(prompt: str, numbers: tuple[int, ...]) -> Identity | None:
    if "bicycle costs" in prompt or "A bicycle is priced" in prompt:
        if "receives" in prompt:
            weekly, weeks, bonus, goal = numbers
        else:
            goal, bonus, weekly, weeks = numbers
        return "savings", (*sorted((weekly, weeks)), bonus, goal)
    if (
        "full boxes can it pack" in prompt
        or "complete gift boxes can be filled" in prompt
    ):
        if prompt.startswith("A bakery"):
            trays, per_tray, kept, box_size = numbers
        else:
            box_size, trays, per_tray, kept = numbers
        return "pack-boxes", (*sorted((trays, per_tray)), kept, box_size)
    if match := re.search(
        r"(\d+) shelves with (\d+) \w+ on each shelf and adds (\d+) extra", prompt
    ):
        groups, per_group, extra = map(int, match.groups())
        return "grouped-with-distractors", (*sorted((groups, per_group)), extra)
    if match := re.search(r"(\d+) kits of (\d+) \w+ each plus (\d+) loose", prompt):
        groups, per_group, extra = map(int, match.groups())
        return "grouped-with-distractors", (*sorted((groups, per_group)), extra)
    return None


def _assert_disjoint(
    sample: Callable[[TaskSplit], Iterable[Task]],
    identify: Callable[[str], Identity | None],
    expected_families: set[str],
) -> None:
    seen: dict[Identity, tuple[TaskSplit, str, str]] = {}
    for split in _SPLITS:
        families: set[str] = set()
        for task in sample(split):
            prompt = task.prompt_turns[0].content
            identity = identify(prompt)
            if identity is None:
                continue
            families.add(identity[0])
            prior_split, prior_id, prior_prompt = seen.setdefault(
                identity, (split, task.task_id, prompt)
            )
            assert prior_split == split, (
                identity,
                prior_id,
                prior_prompt,
                task.task_id,
                prompt,
            )
        assert families == expected_families, (split, families)


@pytest.mark.parametrize(
    ("level", "family"), [(1, "product-minus"), (2, "fraction-sum"), (3, "linear")]
)
def test_curriculum_math_does_not_repeat_normalized_problems_across_splits(
    level: int, family: str
) -> None:
    def sample(split: TaskSplit) -> Iterable[Task]:
        difficulties = _DIFFICULTIES if split == "train" else ("c3",)
        for difficulty in difficulties:
            for seed in range(800):
                yield posttrain_tasks.make_math(
                    seed, level=level, split=split, difficulty=difficulty
                )

    _assert_disjoint(sample, _math_identity, {family})


@pytest.mark.parametrize(
    ("op", "families"),
    [
        ("mul", {"*"}),
        ("add_sub", {"+", "-"}),
        ("div_reduce", {"/", "divide-with-remainder", "gcd", "reduce"}),
        ("compare", {"compare"}),
    ],
)
def test_primitive_traces_stay_in_one_split(
    op: PrimitiveMathOp, families: set[str]
) -> None:
    def sample(split: TaskSplit) -> Iterable[Task]:
        return (
            posttrain_tasks.make_primitive_math(seed, op=op, split=split)
            for seed in range(3000)
        )

    _assert_disjoint(sample, _math_identity, families)


def test_word_problem_variants_stay_in_one_split() -> None:
    def sample(split: TaskSplit) -> Iterable[Task]:
        for seed in range(6000):
            yield posttrain_tasks.make_word_problem(seed, split=split)
        if split == "train":
            for difficulty in ("c1", "c3"):
                for seed in range(3000):
                    yield posttrain_tasks.make_word_problem(
                        seed, split=split, difficulty=difficulty
                    )

    _assert_disjoint(
        sample,
        _word_identity,
        {
            "shipment-gap",
            "shares",
            "cost-in-cents",
            "fraction-remainder",
            "two-phase-rate",
            "inventory",
            "shopping-change",
            "savings",
            "pack-boxes",
            "grouped-with-distractors",
        },
    )


@pytest.mark.parametrize("reducible", [True, False])
def test_fraction_curriculum_balances_the_fraction_written_in_the_trace(
    monkeypatch: pytest.MonkeyPatch, *, reducible: bool
) -> None:
    class ReductionChoice(random.Random):  # noqa: S311
        @override
        def getrandbits(self, k: int) -> int:
            if k == 1:
                return int(reducible)
            return super().getrandbits(k)

    def controlled_choice(_tag: str, seed: int) -> random.Random:
        return ReductionChoice(seed)

    # Control the desired reduction class and leave operand selection to the generator.
    monkeypatch.setattr(posttrain_tasks, "_rng_for", controlled_choice)
    for difficulty in _DIFFICULTIES:
        denominator_cases: set[bool] = set()
        for seed in range(160):
            task = posttrain_tasks.make_math(
                seed, level=2, difficulty=difficulty, request_think=bool(seed % 2)
            )
            match = _FRACTION_SUM.match(task.prompt_turns[0].content)
            assert match is not None
            n1, d1, n2, d2 = map(int, match.groups())
            denominator_cases.add(d1 == d2)
            assert task.reference_conversation is not None
            answer = task.reference_conversation.turns[-1]
            trace = answer.think if answer.think is not None else answer.content
            written = re.search(r"^Fraction: (\d+)/(\d+)$", trace, flags=re.MULTILINE)
            assert written is not None, trace
            num, den = map(int, written.groups())
            assert Fraction(num, den) == Fraction(n1, d1) + Fraction(n2, d2), trace
            if d1 == d2:
                assert (num, den) == (n1 + n2, d1), trace
            assert (math.gcd(num, den) > 1) == reducible, (task.task_id, trace)
        assert denominator_cases == {False, True}, difficulty


@pytest.mark.parametrize("level", [1, 2, 3])
def test_math_exhaustion_never_returns_another_splits_candidate(
    monkeypatch: pytest.MonkeyPatch, level: int
) -> None:
    def train_bucket(_key: str) -> TaskSplit:
        return "train"

    monkeypatch.setattr(posttrain_tasks, "_split_bucket", train_bucket)
    with pytest.raises(RuntimeError, match="routed to dev"):
        _ = posttrain_tasks.make_math(0, level=level, split="dev")
