"""Build inert, prompt-derived checks for the generated Python training families.

Only the trusted local generator's interface and examples are in scope. No
program, assertion, doctest or expression from the corpus is run here. Run
the returned source only with the existing isolated test worker.
"""

from __future__ import annotations

import ast
import re
from typing import NamedTuple

from aro.data import posttrain_contract_probes, posttrain_python_probes


class PythonChecks(NamedTuple):
    """Tests for one reference function, including all visible examples."""

    function: str
    arguments: tuple[str, ...]
    examples: int
    probes: int
    tests: list[str]


# Compare nested types. Python equality alone accepts True in place of 1.
# Only the grouping task requires an insertion order for dictionaries.
_COMPARE = """def _same_result(actual, expected, ordered):
    if type(actual) is not type(expected) or actual != expected:
        return False
    if isinstance(expected, (list, tuple)):
        return all(_same_result(a, b, ordered) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        if ordered and list(actual) != list(expected):
            return False
        return all(_same_result(actual[k], v, ordered) for k, v in expected.items())
    return True"""


def _signature(prompt: str, program: str) -> ast.FunctionDef:
    nodes = ast.parse(program).body
    if not all(
        isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        for node in nodes
    ):
        raise ValueError("Unexpected top-level code in a function demonstration")
    # A debugging prompt can also show a broken implementation. Match only
    # the requested declaration, independently of the signature on the stub.
    text = prompt.split("\n\n```python", 1)[0]
    if prompt.startswith("Complete the following Python function."):
        text = prompt.split('"""', 1)[0]
    lines = program.splitlines()
    declared = [
        f
        for f in nodes
        if isinstance(f, ast.FunctionDef)
        and lines[f.lineno - 1].removeprefix("def ").removesuffix(":") in text
    ]
    if len(declared) != 1:
        raise ValueError("Expected one displayed function with the requested signature")
    fn = declared[0]
    if (
        sum(
            isinstance(node, ast.FunctionDef) and node.name == fn.name for node in nodes
        )
        != 1
    ):
        raise ValueError("Duplicate definition of requested function")
    return fn


def _examples(prompt: str, fn: str) -> list[tuple[list[object], object]]:
    examples: list[tuple[list[object], object]] = []
    lines = prompt.splitlines()
    for i, line in enumerate(lines):
        call = line.strip()
        if call.startswith(">>> "):
            if i + 1 == len(lines):
                raise ValueError("Missing doctest result")
            test = call[4:] + " == " + lines[i + 1].strip()
        elif call.startswith("assert "):
            test = call[7:]
        else:
            continue
        comparison = ast.parse(test, mode="eval").body
        if (
            not isinstance(comparison, ast.Compare)
            or len(comparison.ops) != 1
            or not isinstance(comparison.ops[0], ast.Eq)
        ):
            raise ValueError("Expected equality in a displayed example")
        if (
            not isinstance(comparison.left, ast.Call)
            or not isinstance(comparison.left.func, ast.Name)
            or comparison.left.func.id != fn
            or comparison.left.keywords
        ):
            raise ValueError("Unsupported example in generated Python prompt")
        values: list[object] = [ast.literal_eval(arg) for arg in comparison.left.args]
        examples.append((values, ast.literal_eval(comparison.comparators[0])))
    if (
        "Your code should pass these tests:" in prompt
        or prompt.startswith("Complete the following")
    ) and not examples:
        raise ValueError("Missing displayed examples")
    return examples


def _digit_limits(prompt: str, fn: str) -> list[str]:
    """Exercise the integer digit limit without embedding long literal strings."""
    bounds = re.search(r"\[(-?\d+), (-?\d+)\]", prompt)
    if bounds is None:
        raise ValueError("Missing digit filter bounds")
    low, high = int(bounds[1]), int(bounds[2])
    signed = "all signed integers" in prompt
    last = -abs(high) if signed else abs(high)
    # The first run is out of range. The last run is small after leading zeros.
    values = [v for v in (low, high, 0, last) if low <= v <= high]
    if "how many" in prompt:
        expected: object = len(values)
    elif "the sum" in prompt:
        expected = sum(values)
    else:
        expected = sorted(set(values))
    expr = f"'9' * 5000 + ' {low} {high} 0 -' + '0' * 5000 + '{abs(high)}'"
    return [f"assert _same_result({fn}({expr}), {expected!r}, False)"]


def checks(prompt: str, program: str, family: int | str | None) -> PythonChecks:
    """Use None for basic, a broad family number, or a named contract family."""
    fn = _signature(prompt, program)
    params = tuple(a.arg for a in fn.args.args)
    examples = _examples(prompt, fn.name)
    probes = (
        posttrain_contract_probes.probes(prompt, family)
        if isinstance(family, str)
        else posttrain_python_probes.probes(prompt, family)
    )
    ordered = family == "defaultdict_group"
    tests = [_COMPARE]
    seen: dict[str, str] = {}
    for args, expected in [*examples, *probes]:
        if len(args) != len(params):
            raise ValueError("Positional argument count differs from the signature")
        call = f"{fn.name}({', '.join(map(repr, args))})"
        if call in seen:
            if seen[call] != repr(expected):
                raise ValueError("Conflicting probe or example answers")
            continue
        seen[call] = repr(expected)
        tests.append(f"assert _same_result({call}, {expected!r}, {ordered})")
    new_inputs = len(seen) - len({repr(args) for args, _ in examples})
    if not new_inputs:
        raise ValueError("No independent probe beyond the visible examples")
    if family == "regex_int_extract":
        tests.extend(_digit_limits(prompt, fn.name))
        new_inputs += 1
    return PythonChecks(fn.name, params, len(examples), new_inputs, tests)
