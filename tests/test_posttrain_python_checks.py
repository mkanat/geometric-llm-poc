"""Audit prompt-derived examples and boundary checks without running candidate code."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest

from aro.data.posttrain_contract_probes import probes as contract_probes
from aro.data.posttrain_python_checks import checks
from aro.data.posttrain_python_probes import probes as broad_probes
from aro.data.posttrain_tasks import make_broad_code, make_code, make_contract_code

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import ContractCodeStyle, Task


def _public(task: Task) -> tuple[str, str]:
    assert task.reference_conversation is not None
    answer = task.reference_conversation.turns[-1].content
    assert answer.startswith("```python\n")
    assert answer.endswith("\n```")
    return task.prompt_turns[0].content, answer.removeprefix(
        "```python\n"
    ).removesuffix("```")


def _test_program(task: Task, family: int | str | None) -> None:
    prompt, program = _public(task)
    suite = checks(prompt, program, family)
    assert suite.function == task.private_key["function_name"]
    assert suite.probes >= 2
    assert suite.examples == prompt.count(">>> ") + prompt.count("assert ")
    assert len(suite.tests) == 1 + suite.examples + suite.probes
    for test in suite.tests:
        _ = ast.parse(test)


def test_basic_and_broad_prompts() -> None:
    variants: set[str] = set()
    for seed in range(50):
        task = make_code(seed)
        variants.add(str(task.private_key["canonical_key"]).split(":")[1])
        _test_program(task, None)
    assert variants == {f"v{i}" for i in range(6)}
    for family in range(18):
        for seed in range(12):
            _test_program(make_broad_code(seed, family=family), family)


@pytest.mark.parametrize("style", ["prose", "docstring", "examples"])
def test_contract_families(style: ContractCodeStyle) -> None:
    families: set[str] = set()
    for seed in range(160):
        task = make_contract_code(seed, style=style)
        family = str(task.private_key["family"])
        families.add(family)
        _test_program(task, family)
    assert len(families) == 15


def test_function_interface_and_inert_examples() -> None:
    prompt, program = _public(make_contract_code(1, style="examples"))
    fn = checks(
        prompt,
        program,
        str(make_contract_code(1, style="examples").private_key["family"]),
    ).function
    with pytest.raises(ValueError, match="requested signature"):
        _ = checks(prompt, program.replace(f"def {fn}(", "def different("), None)
    with pytest.raises(ValueError, match="Duplicate"):
        _ = checks(prompt, program + f"\ndef {fn}(): pass\n", None)
    with pytest.raises(ValueError, match="top-level"):
        _ = checks(prompt, program + "\nprint(1)", None)
    with pytest.raises(ValueError, match="Unsupported example"):
        _ = checks(prompt.replace(f"assert {fn}(", "assert incorrect("), program, None)
    with pytest.raises(ValueError, match="malformed"):
        _ = checks(
            prompt.replace(f"assert {fn}(", f"assert {fn}(other(), "), program, None
        )


def test_unknown_or_changed_contract_is_not_accepted() -> None:
    task = make_contract_code(9, style="docstring")
    prompt, program = _public(task)
    family = str(task.private_key["family"])
    with pytest.raises(ValueError, match="Unsupported generated"):
        _ = checks(prompt.replace('"""', '"""Return a constant. ', 1), program, family)
    with pytest.raises(ValueError, match="Unsupported generated"):
        _ = checks(prompt, program, "unrecognized")
    with pytest.raises(ValueError, match="Unknown broad"):
        _ = checks(prompt, program, 18)


def test_lower_and_upper_inclusion_with_repeated_values() -> None:
    text = "Write a Python function `solve(nums: list[int]) -> int` returning the sum of elements `x` with `-3 < x <= 4`."
    cases = broad_probes(text, None)
    assert ([[-3]], 0) in cases
    assert ([[-2]], -2) in cases
    assert ([[4]], 4) in cases
    assert ([[5]], 0) in cases
    assert ([[5, 4, -2, 4, -3, -2]], 4) in cases


def test_fallback_is_not_scaled_or_returned_for_a_single_hit() -> None:
    task = make_contract_code(3300042, style="docstring")
    prompt, program = _public(task)
    family = "math_gcd_lcm"
    cases = contract_probes(prompt, family)
    assert ([[]], 10) in cases
    assert ([[109]], 109) in cases
    assert ([[10, 10, 12, 14]], 420) in cases
    with pytest.raises(ValueError, match="Conflicting"):
        _ = checks(
            prompt.replace(
                "    >>> bounded_lcm([])\n    10\n", "    >>> bounded_lcm([])\n    0\n"
            ),
            program,
            family,
        )


def test_output_type_and_order_are_checked() -> None:
    # Use only the fixed assertion helper and synthetic data here, no reference
    # program, corpus-supplied examples or downloaded test sources.
    prompt, program = _public(make_code(42))
    helper = checks(prompt, program, None).tests[0]
    namespace: dict[str, object] = {}
    exec(helper, namespace)  # noqa: S102
    same = namespace["_same_result"]
    assert callable(same)
    assert same([1, [2]], [1, [2]], ordered=False)
    assert not same([1, [True]], [1, [1]], ordered=False)
    assert not same((1,), [1], ordered=False)
    unsorted = {"z": ["zoe"], "a": ["ada"]}
    ordered = {"a": ["ada"], "z": ["zoe"]}
    assert same(unsorted, ordered, ordered=False)
    assert not same(unsorted, ordered, ordered=True)
    assert same(ordered, ordered, ordered=True)
