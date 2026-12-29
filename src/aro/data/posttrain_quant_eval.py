"""Evaluation-only math and multi-document tasks for the second SFT panel."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from aro.data.chat_format import ChatConversation, ChatTurn, encode_literal
from aro.data.posttrain_tasks import (
    Task,
    _make_unique_panel,  # pyright: ignore[reportPrivateUsage]
    _rng_for,  # pyright: ignore[reportPrivateUsage]
    _split_bucket,  # pyright: ignore[reportPrivateUsage]
    make_math,
)

if TYPE_CHECKING:
    from random import Random

    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue
    from aro.data.posttrain_tasks import GroundedVariant

type _Split = Literal["dev", "locked"]

# Interleave levels. The first row retains a quarter of the old tasks as anchors.
_MATH = (
    "multiply_subtract",
    "fraction_sum",
    "linear",
    "parentheses",
    "fraction_difference",
    "both_sides",
    "remainder",
    "fraction_product",
    "missing_score",
    "net_change",
    "portion_left",
    "reverse_steps",
)


def _problem(  # noqa: PLR0911
    family: str,
    rng: Random,
    *,
    alternate: bool,
) -> tuple[str, str, int | Fraction]:
    """Return the semantic operands, question and exact answer."""
    a, b, c = rng.sample(range(3, 40), 3)
    if family == "parentheses":
        question = (
            f"Multiply {a} by the result of subtracting {c} from {b}."
            if alternate
            else f"Evaluate {a} * ({b} - {c})."
        )
        return f"{a}:{b}:{c}", question, a * (b - c)
    if family == "remainder":
        total = rng.randint(101, 999)
        return (
            f"{total}:{b}",
            f"If {total} people form teams of {b}, how many are left after forming as many full teams as possible?"
            if alternate
            else f"A baker packs {total} rolls into as many full bags of {b} as possible. How many rolls are left over?",
            total % b,
        )
    if family == "net_change":
        return (
            f"{a}:{b}:{c}",
            f"Starting at -{a} on a number line, move {b} steps right and {c} steps left. Where do you land?"
            if alternate
            else f"The temperature was -{a} degrees at dawn. It rose by {b} degrees and then dropped by {c}. What is it now?",
            -a + b - c,
        )
    if family in {"fraction_difference", "fraction_product"}:
        x, y = Fraction(a, b), Fraction(c, rng.randint(2, 30))
        if family == "fraction_difference":
            question = (
                f"Calculate ({x}) minus ({y})."
                if alternate
                else f"Subtract {y} from {x}."
            )
            return f"{x}:{y}", question, x - y
        question = (
            f"A rectangle measures {x} m by {y} m. What is its area in square meters?"
            if alternate
            else f"What is ({x}) times ({y})?"
        )
        return f"{min(x, y)}:{max(x, y)}", question, x * y
    if family == "portion_left":
        part = Fraction(rng.randint(1, b - 1), b)
        total = a * b
        return (
            f"{total}:{part}",
            f"A shop had {total} mugs and sold {part} of them. How many mugs are left?"
            if alternate
            else f"A tank holds {total} liters of water. After {part} of the water is drained, how many liters remain?",
            total * (1 - part),
        )
    if family == "both_sides":
        root = rng.randint(-25, 25)
        rhs = (a - b) * root + c
        question = (
            f"Which x makes {b}x {rhs:+d} equal to {a}x + {c}?"
            if alternate
            else f"Solve for x: {a}x + {c} = {b}x {rhs:+d}."
        )
        return f"{a}:{b}:{c}:{root}", question, root
    if family == "missing_score":
        mean = rng.randint(30, 60)
        last = 3 * mean - a - b
        return (
            f"{min(a, b)}:{max(a, b)}:{mean}",
            f"Visits to a museum over three days averaged {mean} per day. The first days had {a} and {b} visits. How many on the last day?"
            if alternate
            else f"The mean of three scores is {mean}. Two scores are {a} and {b}. Find the third.",
            last,
        )
    return (
        f"{a}:{b}:{c}",
        f"Find the starting value x if the final balance is {c} after adding {a}, doubling and then deducting {b}."
        if alternate
        else f"I added {a} to a number, doubled the result, then subtracted {b} and got {c}. What number did I start with?",
        Fraction(c + b, 2) - a,
    )


def _math_task(seed: int, index: int, split: _Split) -> Task:
    level = index % 3 + 1
    family = _MATH[index % len(_MATH)]
    if index % len(_MATH) < 3:
        anchor = make_math(seed, level, split=split)
        return replace(
            anchor,
            group_id=str(anchor.private_key["canonical_key"]),
            private_key={**anchor.private_key, "family": family},
        )

    rng = _rng_for(f"eval_{family}", seed)
    for _ in range(512):
        operands, question, answer = _problem(
            family, rng, alternate=bool(index // len(_MATH) % 2)
        )
        key = f"quant:{family}:{operands}"
        if _split_bucket(key) == split:
            break
    else:  # pragma: no cover
        raise RuntimeError(f"No {family} problem routed to {split}")
    rational = family in {"fraction_difference", "fraction_product", "reverse_steps"}
    form = "a reduced fraction or integer" if rational else "an integer"
    user = ChatTurn(
        role="user",
        content=question + f" Write the answer as {form} inside \\boxed{{...}}.",
    )
    assistant = ChatTurn(role="assistant", content=f"\\boxed{{{answer}}}")
    return Task(
        task_id=f"math_l{level}_{split}_{seed}",
        group_id=key,
        domain="math",
        prompt_turns=(user,),
        private_key={
            "expected_answer": str(answer),
            "answer_format": "reduced_rational" if rational else "integer",
            "canonical_key": key,
            "level": level,
            "family": family,
            "require_think": False,
        },
        max_new_tokens=640 if level == 2 else 384,
        reference_conversation=ChatConversation(turns=(user, assistant)),
    )


def make_math_eval(ns_base: int, seed: int, count: int, *, split: _Split) -> list[Task]:
    """Generate a prefix-stable, split-partitioned sequence of independent problems."""
    return _make_unique_panel(
        ns_base,
        seed,
        count,
        lambda s, i: _math_task(s, i, split),
        split=split,
        max_attempts=256,
        label="math",
    )


# Five families cycle independently of the intervention and context budget schedule.
# The first fact links a named customer to a job. Only the job appears on its two records.
_GROUND = (
    (
        "invoice",
        "units",
        "credits per unit",
        "How many credits does {} owe for the units?",
    ),
    (
        "attendance",
        "adults",
        "children",
        "How many adults and children in total are in {}'s group?",
    ),
    ("vacancies", "seats", "seats booked", "How many unbooked seats remain for {}?"),
    (
        "transport",
        "passengers",
        "seats per van",
        "What is the minimum number of vans needed to carry all {}'s passengers in one trip?",
    ),
    (
        "margin",
        "red votes",
        "blue votes",
        "By how many votes did the winner beat the loser in {}'s two-color poll?",
    ),
)
_ALT_QUESTIONS = (
    "What is the total price in credits of {}'s order?",
    "Counting children and adults together, how many people are with {}'s party?",
    "For {}, how many seats are still available to book?",
    "All passengers for {} must leave together. How few vans can take them?",
    "What is the absolute difference between the blue and red vote counts for {}?",
)
_NAMES = (
    "Iris",
    "Mina",
    "Robin",
    "Asha",
    "Leo",
    "Jon",
    "Oscar",
    "Sam",
    "Luis",
    "Maya",
    "Elena",
    "Rosa",
)


def _result(family: str, a: int, b: int) -> int:
    if family == "invoice":
        return a * b
    if family == "attendance":
        return a + b
    if family == "vacancies":
        return a - b
    if family == "transport":
        return (a + b - 1) // b
    return abs(a - b)


def _values(family: str, rng: Random) -> tuple[int, int]:
    if family == "transport":
        return rng.randint(50, 200), rng.randint(4, 16)
    a, b = rng.sample(range(10, 100), 2)
    if family == "vacancies":
        return max(a, b), min(a, b)
    return a, b


def _records(  # noqa: PLR0914
    seed: int, split: _Split, variant: GroundedVariant
) -> tuple[str, str, list[str], int, set[int]]:
    family, first, second, query = _GROUND[seed % len(_GROUND)]
    if seed // len(_GROUND) % 2:
        query = _ALT_QUESTIONS[seed % len(_GROUND)]
    rng = _rng_for("jobs", seed)
    for _ in range(512):
        name, other, third = rng.sample(_NAMES, 3)
        job, foil, partial = rng.sample(range(100, 1000), 3)
        a, b = _values(family, rng)
        key = f"jobs:{family}:{name}:{job}:{a}:{b}"
        if _split_bucket(key) == split:
            break
    else:  # pragma: no cover
        raise RuntimeError(f"No {family} record routed to {split}")
    answer = _result(family, a, b)
    # Change exactly one field. Draw in both directions and reject unchanged rounded results.
    while True:
        x, y = _values(family, rng)
        x, y = (x, b) if rng.choice((True, False)) else (a, y)
        if (
            (x > y or family != "vacancies")
            and x != y
            and _result(family, x, y) != answer
        ):
            break
    # Transfer a field to the third job on missing trials. Every ledger then has
    # two complete jobs and one partial job, including on answerable trials.
    c, d = _values(family, rng)
    transfer_first = rng.choice((True, False))
    u, v = _values(family, rng)
    if family == "vacancies":
        u, v = rng.randint(b + 1, 99), rng.randint(10, a - 1)
    if variant == "swapped":
        a, b = x, y
    destination = partial if variant == "missing" else job
    docs = [
        f"{name}: job {job}",
        f"{destination if transfer_first else job}: {a} {first}",
        f"{job if transfer_first else destination}: {b} {second}",
        f"{other}: job {foil}",
        f"{foil}: {c} {first}",
        f"{foil}: {d} {second}",
        f"{third}: job {partial}",
        f"{partial}: {v} {second}" if transfer_first else f"{partial}: {u} {first}",
    ]
    return key, query.format(name), docs, _result(family, a, b), {job, foil, partial}


def _pad(  # noqa: PLR0913, PLR0917
    seed: int,
    tok: Tokenizer,
    budget: int,
    docs: list[str],
    question: str,
    reserved: set[int],
) -> None:
    """Fill longer contexts with other jobs, independent of the variant."""
    if budget == 256:
        return
    family, first, second, _ = _GROUND[seed % len(_GROUND)]
    rng = _rng_for("extra_jobs", seed)
    # Estimate using a fixed pair so all counterfactuals get identical padding.

    def cost(lines: list[str]) -> int:
        return len(
            encode_literal(tok, "".join(f"[DOC-123] {line}\n" for line in lines))
        )

    used = len(encode_literal(tok, question)) + 4 * cost(
        [f"123: 50 {first}", f"123: 12 {second}"]
    )
    jobs = [n for n in range(100, 1000) if n not in reserved]
    rng.shuffle(jobs)
    for job in jobs[: (900 - len(docs)) // 2]:
        if used >= budget * 0.72:
            break
        a, b = _values(family, rng)
        pair = [f"{job}: {a} {first}", f"{job}: {b} {second}"]
        docs.extend(pair)
        used += cost(pair)


def make_grounded_eval(
    seed: int,
    tok: Tokenizer,
    budget: int,
    *,
    variant: GroundedVariant,
    split: _Split,
) -> Task:
    """Render a matched factual, changed, incomplete or permuted job ledger."""
    if budget < 256:
        raise ValueError("Grounding budget must be >= 256 tokens")
    key, query, docs, answer, reserved = _records(seed, split, variant)
    question = query + (
        ' Use only these records. Reply with JSON: {"answer": <int>, "evidence_ids": [<required DOC IDs>]}.'
        ' If evidence is missing, use "INSUFFICIENT_EVIDENCE" and [].'
    )
    _pad(seed, tok, budget, docs, question, reserved)
    rng = _rng_for("job_order", seed)
    ids = rng.sample(range(100, 1000), len(docs))
    order = list(range(len(docs)))
    rng.shuffle(order)
    if variant == "reordered":
        order.reverse()
    body = "\n".join(f"[DOC-{ids[i]}] {docs[i]}" for i in order)
    user = ChatTurn(role="user", content=f"{body}\n\n{question}")
    missing = variant == "missing"
    expected: dict[str, JsonValue] = {
        "answer": "INSUFFICIENT_EVIDENCE" if missing else answer,
        "evidence_ids": [] if missing else [f"DOC-{ids[i]}" for i in order if i < 3],
    }
    assistant = ChatTurn(
        role="assistant", content=json.dumps(expected, separators=(",", ":"))
    )
    return Task(
        task_id=f"grounded_{split}_{seed}_{budget}_{variant}",
        group_id=key,
        domain="grounded",
        prompt_turns=(user,),
        private_key={
            **expected,
            "insufficient": missing,
            "variant": variant,
            "canonical_key": key,
            "family": _GROUND[seed % len(_GROUND)][0],
        },
        max_new_tokens=384,
        reference_conversation=ChatConversation(turns=(user, assistant)),
    )
