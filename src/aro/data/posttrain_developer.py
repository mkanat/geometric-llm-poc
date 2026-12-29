"""Seeded software maintenance exercises. Only synthetic fixtures enter the conversation.

A prior assistant turn supplies code or a draft plan. The learner gets credit only for
its response to the follow-up. Python repairs use the existing isolated code grader.
All other answers are data, never code or shell commands.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, NamedTuple, cast

from aro.data.chat_format import ChatConversation, ChatTurn
from aro.data.posttrain_tasks import (
    Task,
    _rng_for,  # pyright: ignore[reportPrivateUsage]
    _split_bucket,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from random import Random

    from aro.data.chat_format import JsonValue

# The frozen pilot visits every family. Repeat the mix with new inputs for training.
DEBUG_CYCLE = ("setting", "boundary", "window", "pages", "field", "quota", "history", "threshold")
WORKFLOW_CYCLE = ("restore", "checks", "timing", "rename", "checks", "move", "timing", "checks")
_CHECKS = ("lint", "format", "types", "docs", "smoke", "unit", "build", "style", "links", "audit", "syntax", "imports")
_LIST_REQUEST = "Give only the step names in order, separated by spaces."


class _Exercise(NamedTuple):
    request: str
    draft: str
    followup: str
    answer: str
    key: dict[str, JsonValue]
    alternative: str = ""


def _case(arg: JsonValue, expected: JsonValue) -> JsonValue:
    return {"args": [arg], "expected": expected}


def _repair(  # noqa: PLR0913, PLR0917
    rng: Random, signature: str, request: str, broken: str, fixed: str, cases: list[JsonValue],
) -> _Exercise:
    """Show a failing assertion. Keep the other calls private, including regressions."""
    name = signature.partition("(")[0]
    code = f"def {signature}:\n    "
    visible = cast("dict[str, JsonValue]", cases[0])
    arg = cast("list[JsonValue]", visible["args"])[0]
    assertion = f"assert {name}({arg!r}) == {visible['expected']!r}"
    report = rng.choice((
        f"This still fails on my machine.\n{assertion}\nFix it and keep the working cases intact.",
        f"I added a regression test and it failed.\n{assertion}\nCan you fix the function?",
        f"The last change broke this check.\n{assertion}\nPlease correct the implementation.",
    ))
    return _Exercise(
        f"Write the Python function {signature}. {request}",
        f"```python\n{code}{broken}\n```",
        f"{report} Return only the complete function in one ```python``` block.",
        f"```python\n{code}{fixed}\n```",
        {
            "developer_kind": "repair", "function_name": name, "cases": cases, "require_python_block": True,
            "golden_solution": code + fixed, "wrong_mutation": code + broken,
        },
    )


def _setting(rng: Random) -> _Exercise:
    key, other = rng.sample(("retries", "delay", "timeout", "padding", "offset", "priority", "workers", "limit"), 2)
    default = rng.randint(2, 99)
    return _repair(
        rng, f"read_{key}(options)",
        f"Read the integer '{key}' from a dictionary. Use {default} only if that entry is absent. Zero is valid.",
        f"return options.get('{key}') or {default}", f"return options.get('{key}', {default})",
        [
            _case({key: 0}, 0), _case({}, default), _case({other: 5}, default), _case({key: 1}, 1),
            _case({key: 0, other: default}, 0), _case({other: 0, key: default + 7}, default + 7),
            _case({key: -3}, -3),
        ],
    )


def _window(rng: Random) -> _Exercise:
    lo = rng.randrange(1, 80)
    hi = lo + rng.randrange(3, 25)
    lower, upper = rng.choices(("<", "<="), k=2)
    end = rng.choice((lo, hi))

    def implementation(left: str, right: str) -> str:
        return f"return [x for x in values if {lo} {left} x {right} {hi}]"

    flip = {"<": "<=", "<=": "<"}
    broken = implementation(flip[lower], upper) if end == lo else implementation(lower, flip[upper])
    inside = range(lo + int(lower == "<"), hi + int(upper == "<="))
    inputs = [
        [end], [], [lo, hi], [hi + 1, lo - 1], [hi, lo + 1, lo, hi - 1, lo + 1, hi, lo],
        [hi + 5, (lo + hi) // 2, -1, end, lo - 1],
    ]
    return _repair(
        rng, "filter_values(values)",
        f"Keep the integers x for which {lo} {lower} x {upper} {hi}. Preserve order and duplicates in the returned list.",
        broken, implementation(lower, upper),
        [_case(list(xs), [x for x in xs if x in inside]) for xs in inputs],
    )


def _field(rng: Random) -> _Exercise:
    sep = rng.choice(("=", ":", "/", "|", "-", "."))
    left, middle, right = rng.sample(_CHECKS, 3)
    tail = rng.choice((False, True))
    part, index = ("after the first", -1) if tail else ("before the last", 0)
    key = "suffix" if tail else "prefix"
    split = "partition" if tail else "rpartition"
    return _repair(
        rng, f"read_{key}(line)",
        f"Return the text {part} '{sep}' in a string. Trim outer whitespace from the result. Return '' if '{sep}' is absent.",
        f"return line.split({sep!r})[{index}].strip() if {sep!r} in line else ''",
        f"return line.{split}({sep!r})[{index}].strip()",
        [
            _case(sep.join((left, middle, right)), sep.join((middle, right) if tail else (left, middle))),
            _case(f"  {middle}  {sep} {left}  ", left if tail else middle),
            _case(right, ""), _case("", ""), _case(sep, ""),
            _case(f"{left}{sep}{sep}{right}", sep + right if tail else left + sep),
            _case(f"{sep}two words{sep}", f"two words{sep}" if tail else f"{sep}two words"),
        ],
    )


def _history(rng: Random) -> _Exercise:
    check, other, extra = rng.sample(_CHECKS, 3)
    first, last = rng.sample(("pass", "fail"), 2)
    which = rng.choice(("first", "last"))
    a, b = ("return dict(events)", "return dict(reversed(events))")
    broken, fixed = (a, b) if which == "first" else (b, a)
    result, opposite = (first, last) if which == "first" else (last, first)
    return _repair(
        rng, f"{which}_results(events)",
        f"Given a list of [check, status] string pairs in time order, return a dictionary mapping each check to its {which} status.",
        broken, fixed,
        [
            _case([[check, first], [check, last]], {check: result}), _case([], {}),
            _case([[extra, first]], {extra: first}),
            _case([[other, last], [check, first], [other, first], [extra, last], [check, last]],
                  {check: result, other: opposite, extra: last}),
            _case([[extra, last], [extra, first], [extra, last]], {extra: last}),
            _case([["check", "skip"], ["check", "pending"]], {"check": "skip" if which == "first" else "pending"}),
        ],
    )


_REPAIRS = {"setting": _setting, "window": _window, "field": _field, "history": _history}


def _reproducer(rng: Random, family: str) -> _Exercise:
    """Ask for a new regression case. Accept every input that distinguishes the two behaviors."""
    n = rng.randint(3, 24)
    size = rng.randint(2, 9)
    limit = n + rng.randint(4, 18)
    # Exercise different page sizes. A fixed one-record example would always work.
    low = n - 1 if family == "pages" else 0
    if family == "boundary":
        rule = f"Return {size} for counts of at least {n}, otherwise 0."
        expression = f"{size} if count > {n} else 0"
        correct = [size * int(x >= n) for x in range(limit + 1)]
        actual = [size * int(x > n) for x in range(limit + 1)]
    elif family == "threshold":
        rule = f"Charge {size} below {n} items. Orders of {n} or more ship free."
        expression = f"{size} if count <= {n} else 0"
        correct = [size * int(x < n) for x in range(limit + 1)]
        actual = [size * int(x <= n) for x in range(limit + 1)]
    elif family == "pages":
        rule = f"Return the number of pages for count records with {n} records per page. Include partial pages. Zero records need zero pages."
        expression = f"count // {n}"
        correct = [len(range(0, x, n)) for x in range(limit + 1)]
        actual = [x // n for x in range(limit + 1)]
    else:
        rule = f"The quota is {n}. Return the quota left after count uses. Once exhausted, return 0."
        expression = f"{n} - count"
        correct = [max(0, n - x) for x in range(limit + 1)]
        actual = [n - x for x in range(limit + 1)]
    witness = next(x for x in range(low, limit + 1) if correct[x] != actual[x])
    other = rng.choice([x for x in (witness - 1, witness + 1) if correct[x] == actual[x]])
    return _Exercise(
        f"Can you implement calculate(count) in Python? The input is an integer from {low} through {limit}. {rule}",
        f"```python\ndef calculate(count):\n    return {expression}\n```",
        rng.choice((
            "Before fixing it, give me one regression test that fails on your version.",
            "I think there's a bug. Show me one valid input where this implementation gives the wrong answer.",
        )) + " Reply with just two integers separated by a space, the input and the correct output.",
        f"{witness} {correct[witness]}",
        {"developer_kind": "reproduce", "minimum": low, "actual": list(actual), "expected": list(correct)},
        f"{other} {correct[other]}",
    )


def _revision(rng: Random, family: str) -> _Exercise:
    """Corrections change the scope of an edit to a previously ordered list."""
    steps = rng.sample(_CHECKS, rng.randint(4, 6))
    x, y, z = rng.sample(steps, 3)
    if family == "restore":
        change = f"Remove {x} and {y}."
        draft = [step for step in steps if step not in {x, y}]
        feedback = f"Wait, keep {x} in its original place. Drop {z} instead. The removal of {y} still stands."
        target = [step for step in steps if step not in {y, z}]
        other = [step for step in steps if step not in {x, z}]
    elif family == "rename":
        a, b = rng.sample(("verify", "render", "preview", "scan", "inspect", "report"), 2)
        change = f"Rename {x} to {a} and {y} to {b}."
        draft = [{x: a, y: b}.get(step, step) for step in steps]
        feedback = f"Actually leave {y} alone. Apply the name {b} to {z} instead. Keep your other change."
        target = [{x: a, z: b}.get(step, step) for step in steps]
        other = [{x: b, z: a}.get(step, step) for step in steps]
    else:
        change = f"Remove {x} and put {y} last."
        draft = [step for step in steps if step not in {x, y}] + [y]
        feedback = f"I meant put {y} right before {z}. Still omit {x}."
        target = [step for step in steps if step not in {x, y}]
        other = target.copy()
        other.insert(other.index(z) + 1, y)
        target.insert(target.index(z), y)
    return _Exercise(
        f"Our check list is {' '.join(steps)}. {change} Preserve the order of the other steps. {_LIST_REQUEST}",
        " ".join(draft), f"{feedback} {_LIST_REQUEST}", " ".join(target),
        {"developer_kind": "revision", "steps": list(target)}, " ".join(other),
    )


def _checks(rng: Random) -> _Exercise:
    """Replay unfinished work after a failed check. Independent checks can be interleaved."""
    build = rng.choice(("build", "compile", "generate"))
    test = rng.choice(("test", "unit", "smoke"))
    lint = rng.choice(("lint", "style", "format"))
    end = rng.choice(("bundle", "package", "release"))
    requires: dict[str, JsonValue] = {build: [], test: [build], lint: [], end: [test, lint]}
    # A previously successful prerequisite survives a failure of its dependent.
    if rng.choice((True, False)):
        old = f"{build} passed, then {test} failed"
        passed = [build]
    else:
        old = f"{build} failed, so {test} never ran"
        passed = []
    if not passed or rng.choice((True, False)):
        old += f". {lint} passed"
        passed.append(lint)
    else:
        old += f". {lint} hasn't run"
    draft = [build, test, end]
    draft.insert(rng.randrange(3), lint)
    remaining = [step for step in draft if step not in passed]
    other = remaining.copy()
    other[rng.randrange(len(other) - 1)] = rng.choice(passed)
    return _Exercise(
        f"Plan a release. {test} needs {build}. {lint} is independent. {end} needs both {test} and {lint}. Give me the shortest sequence through {end}. {_LIST_REQUEST}",
        " ".join(draft),
        f"Update from the runner. {old}. I fixed the failure. The passing results are still valid. What's the shortest remaining sequence through {end}? Assume the next runs pass. {_LIST_REQUEST}",
        " ".join(remaining),
        {"developer_kind": "checks", "requires": requires, "passed": list(passed)},
        " ".join(other),
    )


def _timing(rng: Random) -> _Exercise:
    """Re-evaluate the comparison after learning that the fast run was cached."""
    labels = rng.sample(("red", "blue", "green", "silver", "gold", "black", "white", "gray"), 4)
    times = sorted(rng.sample(range(10, 99), 4))
    failed = rng.choice((0, 1, 2))
    times.insert(0, times.pop(failed))
    runs: dict[str, JsonValue] = dict(zip(labels, times, strict=True))
    bad, cached, best, slower = labels
    rng.shuffle(labels)
    other = rng.choice((bad, slower))
    table = "\n".join(f"{name} {runs[name]} ms {'failed' if name == bad else 'passed'}" for name in labels)
    return _Exercise(
        f"Which passing build was fastest? Ignore failed checks. Give the build name and time in ms.\n{table}",
        f"{cached} {runs[cached]}",
        f"Correction, {cached} used the cache. All others were clean builds. Compare only clean builds that passed. Reply with just the winning name and integer time, separated by a space.",
        f"{best} {runs[best]}",
        {"developer_kind": "timing", "runs": runs, "failed": bad, "cached": cached},
        f"{other} {runs[other]}",
    )


def _exercise(rng: Random, family: str) -> _Exercise:
    if family in _REPAIRS:
        return _REPAIRS[family](rng)
    if family in DEBUG_CYCLE:
        return _reproducer(rng, family)
    if family in {"restore", "rename", "move"}:
        return _revision(rng, family)
    if family == "checks":
        return _checks(rng)
    if family == "timing":
        return _timing(rng)
    raise ValueError(f"Unknown developer exercise {family!r}")


def _training_problem(seed: int, family: str) -> tuple[_Exercise, str]:
    """Partition the underlying request before adding any review hints."""
    rng = _rng_for(f"developer_{family}", seed)
    for _ in range(128):
        item = _exercise(rng, family)
        digest = hashlib.sha256(f"{item.request}\n{item.draft}\n{item.followup}".encode()).hexdigest()
        group = f"developer:{family}:{digest}"
        if _split_bucket(group) == "train":
            return item, group
    raise RuntimeError(f"No training variant for {family}, seed {seed}")  # pragma: no cover


def _turns(item: _Exercise, *, reverse: bool | None) -> tuple[ChatTurn, ...]:
    message = item.followup
    if reverse is not None:
        a, b = (item.alternative, item.answer) if reverse else (item.answer, item.alternative)
        message += f"\n\nConsider these two suggestions.\n{a}\n{b}\nReturn just a correct line."
    return (ChatTurn("user", item.request), ChatTurn("assistant", item.draft), ChatTurn("user", message))


def _demonstration(seed: int, family: str, item: _Exercise, layout: int) -> tuple[ChatTurn, ...]:
    rng = _rng_for("developer_demo", seed)
    for _ in range(128):
        demo, _ = _training_problem(rng.getrandbits(64), family)
        if demo.request == item.request or item.alternative in {demo.answer, demo.alternative}:
            continue
        # Even the unsuccessful suggestion could expose a valid counterexample for the next problem.
        if all(_check_answer(item.key, text) is not None for text in (demo.draft, demo.answer, demo.alternative)):
            return (*_turns(demo, reverse=bool(layout & 2)), ChatTurn("assistant", demo.answer))
    raise RuntimeError("Could not generate a distinct worked example")  # pragma: no cover


def make_developer_task(seed: int, *, family: str, layout: int | None = None) -> Task:
    """Build the unassisted problem or cross the two suggestion orders in its review form.

    The low bit sets the target order and the high bit sets the worked example's order.
    Python repairs always require a complete function without suggestions.
    """
    if layout is not None and layout not in range(4):
        raise ValueError("Review layout must be in 0..3")
    item, group = _training_problem(seed, family)
    code = item.key["developer_kind"] == "repair"
    if code or layout is None:
        prompt = _turns(item, reverse=None)
    else:
        prompt = (*_demonstration(seed, family, item, layout), *_turns(item, reverse=bool(layout & 1)))
    variant = hashlib.sha256("\n".join(turn.content for turn in prompt).encode()).hexdigest()[:12]
    return Task(
        task_id=f"developer_train_{family}_{seed}_{variant}", group_id=group, domain="code" if code else "chat",
        prompt_turns=prompt, private_key={**item.key, "family": family, "canonical_key": group},
        max_new_tokens=256 if code else 64,
        reference_conversation=ChatConversation((*prompt, ChatTurn("assistant", item.answer))),
    )


def _check_order(key: dict[str, JsonValue], steps: list[str]) -> str | None:
    requires = cast("dict[str, list[str]]", key["requires"])
    done = set(cast("list[str]", key["passed"]))
    for step in steps:
        if step not in requires:
            return "unknown_step"
        if step in done:
            return "redundant_step"
        if not done.issuperset(requires[step]):
            return "unmet_dependency"
        done.add(step)
    return None if len(done) == len(requires) else "incomplete_plan"


def _check_answer(key: dict[str, JsonValue], text: str) -> str | None:
    """Verify a follow-up by its effects, without running anything supplied in the answer."""
    kind = key["developer_kind"]
    fields = text.strip().split()
    reason = None
    if kind == "reproduce":
        if len(fields) != 2 or not all(re.fullmatch(r"-?[0-9]{1,6}", v) for v in fields):
            return "expected_integer_pair"
        x, result = map(int, fields)
        expected = cast("list[int]", key["expected"])
        actual = cast("list[int]", key["actual"])
        if not cast("int", key["minimum"]) <= x < len(expected):
            reason = "input_out_of_range"
        elif expected[x] != result:
            reason = "wrong_expected_output"
        elif actual[x] == result:
            reason = "test_does_not_fail"
    elif kind == "checks":
        reason = _check_order(key, fields)
    elif kind == "revision":
        if fields != key["steps"]:
            reason = "wrong_revision"
    elif kind == "timing":
        runs = cast("dict[str, int]", key["runs"])
        valid = [name for name in runs if name not in {str(key["failed"]), str(key["cached"])}]
        winner = min(valid, key=runs.__getitem__)
        if fields != [winner, str(runs[winner])]:
            reason = "wrong_build_or_time"
    else:
        raise ValueError(f"Unsupported developer verifier {kind!r}")
    return reason


def verify_developer_answer(task: Task, text: str) -> tuple[bool, str | None]:
    """Accept any working test case or valid plan, regardless of the suggested answers."""
    reason = _check_answer(task.private_key, text)
    return reason is None, reason
