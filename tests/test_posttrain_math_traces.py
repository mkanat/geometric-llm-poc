"""Test the independent rendered math checks with valid and deliberately corrupted traces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.sft_math import check_math_conversation

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _messages(prompt: str, answer: str, reasoning: str | None = None) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer, "reasoning": reasoning},
    ]


def _reject(messages: Sequence[Mapping[str, object]], cause: str) -> None:
    try:
        _ = check_math_conversation(messages)
    except AssertionError as exc:
        if cause not in str(exc):
            raise AssertionError(f"checker failed for the wrong reason: {exc}") from exc
    else:
        raise AssertionError("checker accepted a known bad trace")


def test_checker_rejects_wrong_carry_and_borrow_with_correct_box() -> None:
    good = r"Compute 3450 - 67. Write the final answer inside \boxed{...}."
    trace = "3450 - 67: borrow 1: 10 - 7 = 3; borrow 1 (5 + 10 - 1 = 14): 14 - 6 = 8; 4 - 1 = 3, 3 - 0 = 3; 3 - 0 = 3 -> 3383"
    answer = "\n" + r"The result is \boxed{3383}."
    assert check_math_conversation(_messages(good, trace + answer)) == "subtract"
    _reject(_messages(good, trace.replace("5 + 10 - 1", "6 + 10 - 2") + answer), "borrow column")
    _reject(
        _messages(
            r"Compute 49 + 26. Write the final answer inside \boxed{...}.",
            "49 + 26: 9 + 6 = 15 carry 2, 4 + 2 + 1 = 7 -> 75\n" + r"The result is \boxed{75}.",
        ),
        "carry column",
    )


def test_checker_rejects_mislabeled_savings_and_stage_values() -> None:
    prompt = r"Maya saves $7 per week for 9 weeks and receives a $20 gift. If the bicycle costs $90, how many more dollars does Maya need? Write the final answer inside \boxed{...}."
    response = (
        "Savings over 9 weeks (dollars):\n7 * 9 = 63\nTotal saved (dollars):\n63 + 20 = 83\n"
        + "Still needed (dollars):\n90 - 83 = 7\n"
        + r"The answer is \boxed{7}."
    )
    assert check_math_conversation(_messages(prompt, response)) == "savings_goal"
    for bad in (
        response.replace("Savings over 9 weeks", "Weekly savings"),
        response.replace("Total saved (dollars)", "Total saved (cents)"),
        response.replace("63 + 20 = 83", "62 + 20 = 82"),
    ):
        _reject(_messages(prompt, bad), "wrong savings_goal stage")


def test_checker_rejects_missing_or_false_requested_verification() -> None:
    instruction = r" Check your work inside a think block, then write the final answer inside \boxed{...}."
    product = "Compute 3 * 4 - 2." + instruction
    _reject(
        _messages(product, r"The result is \boxed{10}.", "3 * 4 = 12\n12 - 2 = 10"), "missing verification of both"
    )
    fraction = "Express 1/3 + 1/3 as a reduced fraction or integer." + instruction
    _reject(
        _messages(fraction, r"The reduced value is \boxed{2/3}.", "1 + 1 = 2"), "missing fraction verification"
    )
    linear = "Solve for x: 3x - 1 = -7." + instruction
    valid = "Isolate 3x: -7 + 1 = -6\n3x = -6\n-6 / 3 = -2\nVerify x = -2: 3 * (-2) = -6, -6 - 1 = -7"
    assert check_math_conversation(_messages(linear, r"Therefore x = \boxed{-2}.", valid)) == "linear"
    _reject(
        _messages(
            linear,
            r"Therefore x = \boxed{-2}.",
            valid.replace("-6 - 1 = -7", "-6 - 2 = -8"),
        ),
        "false linear substitution",
    )


def test_generated_math_families_and_verification_splits() -> None:
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_math,
        make_primitive_math,
        make_word_problem,
    )

    word_families: set[str] = set()
    primitive_families: set[str] = set()
    for seed in range(300):
        for difficulty in ("c1", "c2", "c3"):
            word = make_word_problem(seed, difficulty=difficulty)
            assert word.reference_conversation
            prompt, answer = word.reference_conversation.turns
            word_families.add(check_math_conversation(_messages(prompt.content, answer.content, answer.think)))
        for op in ("mul", "add_sub", "div_reduce", "compare"):
            primitive = make_primitive_math(seed, op=op)
            assert primitive.reference_conversation
            prompt, answer = primitive.reference_conversation.turns
            primitive_families.add(
                check_math_conversation(_messages(prompt.content, answer.content, answer.think))
            )
    assert word_families == {
        "inventory_sales",
        "shopping_change",
        "two_phase_rate",
        "pack_boxes",
        "savings_goal",
        "marble_ratios",
        "unit_rate",
        "nested_difference",
        "reverse_percentage",
        "fraction_of_remainder",
        "money_in_cents",
        "elapsed_time",
        "unequal_groups",
        "comparison_gap",
        "distractor_numbers",
    }
    assert primitive_families == {
        "add",
        "subtract",
        "multiply",
        "divide",
        "quotient",
        "remainder",
        "gcd",
        "reduce",
        "compare",
    }

    for level, family in ((1, "product-subtract"), (2, "add-rationals"), (3, "linear")):
        for split in ("train", "dev", "locked"):
            for requested in (False, True):
                for seed in range(16):
                    task = make_math(seed, level=level, split=split, request_think=requested)
                    assert task.reference_conversation
                    prompt, answer = task.reference_conversation.turns
                    assert (
                        check_math_conversation(_messages(prompt.content, answer.content, answer.think)) == family
                    )
