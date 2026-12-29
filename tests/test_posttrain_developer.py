"""Exercise the maintenance graders against the displayed contracts and plausible mistakes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import pytest

from aro.data import posttrain_tasks
from aro.data.posttrain_developer import (
    DEBUG_CYCLE,
    WORKFLOW_CYCLE,
    developer_diagnostics,
    developer_practice,
    make_developer_task,
    verify_developer_answer,
)
from aro.train.posttrain_sandbox import SandboxJob, SubprocessSandboxBackend, verify_one
from tools.build_developer_sft import check_fixture
from tools.eval_developer_sft import summarize

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import Task


def _answer(task: Task) -> str:
    assert task.reference_conversation is not None
    assert task.reference_conversation.turns[:-1] == task.prompt_turns
    return task.reference_conversation.turns[-1].content


def test_diagnostic_summary_separates_pairs_samples_and_missing_python_checks() -> None:
    tasks = developer_diagnostics()
    greedy = {i: [i in {1, 64, 65, 66}] for i, task in enumerate(tasks) if task.domain == "chat"}
    samples = {i: [False] * 4 for i in greedy if i < 64}
    samples[1] = [True] * 4
    samples[2][1] = True
    result = summarize(tasks, greedy, samples)
    assert result["review_48"] == 1
    assert result["sampled_192"] == 5
    assert result["mixed_48"] == 1
    assert result["transfer_64"] == 3
    assert result["both_32"] == 1
    assert result["repairs_16"] is result["transfer_repairs_24"] is None
    greedy[0] = [False]
    with pytest.raises(ValueError, match="roster"):
        _ = summarize(tasks, greedy, samples)
    greedy.update({i: [i == 128] for i, task in enumerate(tasks) if task.domain == "code"})
    result = summarize(tasks, greedy, samples)
    assert result["repairs_16"] == 0
    assert result["transfer_repairs_24"] == 1
    samples[2] = [True]
    with pytest.raises(ValueError, match="draw count"):
        _ = summarize(tasks, greedy, samples)


def test_both_proposal_orders_keep_the_same_problem_and_grade() -> None:
    """A copied draft, a demo answer and a dump of both suggestions must all fail."""
    for family in sorted(set(DEBUG_CYCLE[1::2] + WORKFLOW_CYCLE)):
        for seed in range(32):
            layout = seed % 4
            task = make_developer_task(seed, family=family, layout=layout)
            flipped = make_developer_task(seed, family=family, layout=layout ^ 1)
            solo = make_developer_task(seed, family=family)
            assert task.group_id == flipped.group_id == solo.group_id
            assert len({task.task_id, flipped.task_id, solo.task_id}) == 3
            assert posttrain_tasks._split_bucket(task.group_id) == "train"  # pyright: ignore[reportPrivateUsage]
            assert task.private_key == flipped.private_key == solo.private_key
            assert _answer(task) == _answer(flipped) == _answer(solo)
            turns = task.prompt_turns
            assert len(turns) == 7
            assert turns[:-1] == flipped.prompt_turns[:-1]
            assert turns[-3:-1] == solo.prompt_turns[:2]
            assert turns[-1].content.partition("\n\nConsider these two suggestions.")[0] == solo.prompt_turns[-1].content
            assert turns[0].content != turns[4].content
            demo = turns[2].content.splitlines()[-3:-1]
            choices = turns[-1].content.splitlines()[-3:-1]
            assert demo[layout >> 1] == turns[3].content
            assert choices[layout & 1] == _answer(task)
            assert set(choices).isdisjoint(demo)
            assert choices == flipped.prompt_turns[-1].content.splitlines()[-3:-1][::-1]
            assert verify_developer_answer(task, _answer(task)) == (True, None)
            for bad in (*demo, turns[1].content, turns[5].content, choices[1 - (layout & 1)], "\n".join(choices), ""):
                assert not verify_developer_answer(task, bad)[0]


@pytest.mark.parametrize("family", ["boundary", "pages", "quota", "threshold"])
def test_regression_case_must_distinguish_the_displayed_python_from_its_contract(family: str) -> None:
    task = make_developer_task(47, family=family, layout=0)
    spec, old, _ = task.prompt_turns[-3:]
    low, high, *constants = map(int, re.findall(r"\d+", spec.content))
    actual = cast("list[int]", task.private_key["actual"])
    # This source is a fixed repository fixture. The model's proposed test is always inert data.
    job = SandboxJob(
        code="\n".join(old.content.splitlines()[1:-1]), function_name="calculate",
        case_args=tuple((i,) for i in range(low, high + 1)), expected_outputs=tuple(actual[low:]),
    )
    assert verify_one(job, SubprocessSandboxBackend()).passed
    failing = set[int]()
    for x in range(low, high + 1):
        if family == "pages":
            answer = (x + constants[0] - 1) // constants[0]
        elif family == "quota":
            answer = max(constants[0] - x, 0)
        elif family == "boundary":
            answer = constants[0] if x >= constants[1] else 0
        else:
            answer = constants[0] if x < constants[1] else 0
        if actual[x] != answer:
            failing.add(x)
        assert verify_developer_answer(task, f"{x} {answer}")[0] == (x in failing)
        assert not verify_developer_answer(task, f"{x} {answer + 1}")[0]
    if family in {"boundary", "threshold"}:
        assert len(failing) == 1
    else:
        assert len(failing) > 1
    for bad in ("1", "0 0 0", "-1 0", f"{high + 1} 0", "True 0", "1.0 0", "9" * 5000 + " 0", "print(1)"):
        assert not verify_developer_answer(task, bad)[0]


def test_valid_check_orders_and_invalid_shortcuts() -> None:
    # Compile already passed. Unit failed. Lint is independent of the unit tests.
    task = make_developer_task(340, family="checks", layout=0)
    assert "compile passed, then unit failed. lint hasn't run" in task.prompt_turns[-1].content
    assert verify_developer_answer(task, "unit lint release") == (True, None)
    assert verify_developer_answer(task, "lint unit release") == (True, None)
    for steps, reason in (
        ("unit release lint", "unmet_dependency"), ("unit lint", "incomplete_plan"),
        ("compile unit lint release", "redundant_step"), ("lint unit unit release", "redundant_step"),
        ("unit lint release push", "unknown_step"),
    ):
        assert verify_developer_answer(task, steps) == (False, reason)


@pytest.mark.parametrize(
    ("seed", "family", "wanted", "wrong"),
    [
        (5200015, "restore", "syntax types lint", "syntax lint types"),
        (5200063, "rename", "lint report preview syntax links", "lint report docs syntax links"),
        (5200095, "move", "style unit syntax imports", "style unit syntax build imports"),
        (5200047, "timing", "red 61", "black 29"),
        (5200111, "timing", "black 77", "black 23"),
    ],
)
def test_followup_preserves_order_scope_and_evidence(seed: int, family: str, wanted: str, wrong: str) -> None:
    task = make_developer_task(seed, family=family, layout=1)
    assert _answer(task) == wanted
    assert verify_developer_answer(task, wanted.replace(" ", "   ")) == (True, None)
    assert not verify_developer_answer(task, wrong)[0]
    assert not verify_developer_answer(task, wanted + " extra")[0]


def test_unknown_exercises_and_inappropriate_grades_fail_closed() -> None:
    with pytest.raises(ValueError, match="layout"):
        _ = make_developer_task(0, family="move", layout=4)
    with pytest.raises(ValueError, match="Unknown developer"):
        _ = make_developer_task(0, family="unknown", layout=0)
    task = make_developer_task(5, family="window", layout=0)
    with pytest.raises(ValueError, match="Unsupported developer"):
        _ = verify_developer_answer(task, _answer(task))


def test_transfer_pairs_change_the_answer_while_preserving_the_initial_request() -> None:
    tasks = developer_diagnostics()
    assert len({task.task_id for task in tasks}) == 152
    assert len({tuple(t.content for t in task.prompt_turns) for task in tasks}) == 152
    for a, b in zip(tasks[64:128:2], tasks[65:128:2], strict=True):
        assert a.group_id == b.group_id
        assert a.prompt_turns[:2] == b.prompt_turns[:2]
        assert a.prompt_turns[-1] != b.prompt_turns[-1]
        for task, other in ((a, b), (b, a)):
            assert verify_developer_answer(task, _answer(task))[0]
            assert not verify_developer_answer(task, _answer(other))[0]
            assert not verify_developer_answer(task, task.prompt_turns[1].content)[0]
    for family in ("checks", "timing", "restore", "rename", "move", *DEBUG_CYCLE[1::2]):
        for seed in range(24):
            practice = developer_practice(seed, family)
            assert len(practice.prompt_turns) == 3
            assert verify_developer_answer(practice, _answer(practice))[0]


def test_changed_repair_contracts_detect_mutations() -> None:
    for task in (*developer_diagnostics()[128:], developer_practice(51, "rerun")):
        check_fixture(task)


def test_contract_practice_checks_both_the_reference_and_a_negative_control() -> None:
    task = posttrain_tasks.make_contract_code(14, style="docstring")
    assert "wrong_mutation" not in task.private_key
    check_fixture(task)
    task.private_key["golden_solution"] = f"def {task.private_key['function_name']}(*args): return None"
    with pytest.raises(ValueError, match="golden_solution"):
        check_fixture(task)
