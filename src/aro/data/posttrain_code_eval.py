"""Balanced, held-out Python panels with independent prompt-derived tests."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

from aro.data import posttrain_contract_probes, posttrain_python_probes
from aro.data.chat_format import ChatConversation
from aro.data.posttrain_tasks import make_broad_code, make_code, make_contract_code

if TYPE_CHECKING:
    from aro.data.chat_format import JsonValue
    from aro.data.posttrain_tasks import Task

type _Split = Literal["dev", "locked"]

# Cycle through categories first, then through their implementations. The small
# archived step and digit families have expanded, split-routed versions in v2.
_BROAD = (
    (0, 1, 12),
    (2, 3, 13),
    (4, 5),
    (6, 7, 14),
    (8, 9, 17),
    (10, 11),
    (15,),
    (16,),
)
_BASIC = (
    "numeric_filter",
    "math_gcd_lcm",
    "rolling_window_stat",
    "matrix_transform",
    "bisect_range_count",
    "itertools_pair_target",
    "stack_bracket_depth",
    "two_seq_intersperse",
)
_CLARIFY = {
    0: "Keep duplicate words.",
    1: "Each run makes one piece. Concatenate pieces if no separator is specified.",
    3: "Return each selected lowercase word once. Break ties in ascending Python string order.",
    8: "Return 0 if no element qualifies.",
    10: "Indices start at zero. The input is in nondecreasing order.",
    "math_gcd_lcm": "Scale only the final aggregate. Return the fallback unchanged.",
    "rolling_window_stat": "Start at index zero. Include only full windows.",
    "itertools_pair_target": "Count distinct combinations of indices even when values repeat.",
    "stack_bracket_depth": "Do not scale special return values. If no empty-input value is given, use 0.",
    "two_seq_intersperse": "Preserve input order and leave separators unscaled.",
}


def _contract_mutation(source: str, family: str) -> str:
    """Drop an inclusive endpoint or skip the first item in the input sequence."""
    if family in {"itertools_pair_target", "two_seq_intersperse"}:
        return source.replace("if x >= ", "if x > ")
    signature, body = source.split(":\n", 1)
    first_arg = signature.split("(", 1)[1].split(":", 1)[0]
    return f"{signature}:\n    {first_arg} = {first_arg}[1:]\n{body}"


def _augment(task: Task, family: int | str) -> Task:
    key = task.private_key.copy()
    prompt = task.prompt_turns[0].content
    if isinstance(family, int):
        key["family"] = f"broad_{family}"
        probes = posttrain_python_probes.probes(prompt, family)
    elif family == "numeric_filter":
        key["family"] = family
        probes = posttrain_python_probes.probes(prompt, None)
    else:
        probes = posttrain_contract_probes.probes(prompt, family)
        key["wrong_mutation"] = _contract_mutation(str(key["golden_solution"]), family)

    cases = cast("list[JsonValue]", key["cases"]).copy()
    for args, expected in probes:
        case: JsonValue = {
            "args": cast("JsonValue", args),
            "expected": cast("JsonValue", expected),
        }
        if case not in cases:
            cases.append(case)
    key["cases"] = cases
    key["require_python_block"] = True

    question, fence, stub = prompt.partition("\n\n```python")
    instruction = " Return only the Python solution inside a single ```python``` block."
    question = question.removesuffix(instruction)
    if note := _CLARIFY.get(family):
        question += f" {note}"
    question += instruction
    user = replace(task.prompt_turns[0], content=question + fence + stub)
    if task.reference_conversation is None:
        raise ValueError("Missing Python reference")
    return replace(
        task,
        task_id=task.task_id.replace("contract_code_", "code_contract_"),
        group_id=str(key["canonical_key"]),
        private_key=key,
        prompt_turns=(user,),
        reference_conversation=ChatConversation(
            turns=(user, task.reference_conversation.turns[-1])
        ),
    )


def make_code_eval(
    ns_base: int, seed: int, count: int, *, split: _Split, broad: bool
) -> list[Task]:
    """Draw unique split-routed Python tasks in a prefix-stable round robin."""
    tasks: list[Task] = []
    seen: set[str] = set()
    for index in range(count):
        family: int | str
        if broad:
            cycle, category = divmod(index, len(_BROAD))
            members = _BROAD[category]
            family = members[cycle % len(members)]
        else:
            family = _BASIC[index % len(_BASIC)]
        for attempt in range(512):
            candidate = ns_base + seed * 10_000 + index + attempt * 10_000_000
            if isinstance(family, int):
                task = make_broad_code(
                    candidate, split=split, family=family, eval_v2=True
                )
            elif family == "numeric_filter":
                task = make_code(candidate, split=split)
            else:
                task = make_contract_code(candidate, style="prose", split=split)
                if task.private_key["family"] != family:
                    continue
            canonical = str(task.private_key["canonical_key"])
            if canonical not in seen:
                tasks.append(_augment(task, family))
                seen.add(canonical)
                break
        else:
            raise ValueError(f"Exhausted {family} candidates for {split} at {index}")
    return tasks
