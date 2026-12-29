"""Check the held-out Python panels using only repository-generated programs."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, cast

from aro.data.posttrain_code_eval import make_code_eval
from aro.data.posttrain_tasks import make_broad_code, task_prompt_fingerprint

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import Task


def test_code_eval_coverage_and_split_routing() -> None:
    """Each cycle covers all categories before sampling any category twice."""
    prompts: set[str] = set()
    groups: set[str] = set()
    identifiers: set[str] = set()
    for split in ("dev", "locked"):
        for base, broad in ((100_000, False), (500_000, True)):
            panel = make_code_eval(base, 42, 128, split=split, broad=broad)
            assert len(panel) == 128
            assert panel[:11] == make_code_eval(base, 42, 11, split=split, broad=broad)
            key = "category" if broad else "family"
            counts = Counter(str(t.private_key[key]) for t in panel)
            assert len(counts) == 8
            assert set(counts.values()) == {16}
            assert len({str(t.private_key["family"]) for t in panel}) == (
                18 if broad else 8
            )
            for task in panel:
                assert task.domain == "code"
                assert task.task_id.startswith("broad_code_" if broad else "code_")
                assert task.group_id == task.private_key["canonical_key"]
                assert task.group_id not in groups
                assert task.task_id not in identifiers
                fingerprint = task_prompt_fingerprint(task)
                assert fingerprint not in prompts
                prompts.add(fingerprint)
                groups.add(task.group_id)
                identifiers.add(task.task_id)


def _check_generated_solutions(task: Task) -> None:
    key = task.private_key
    assert task.reference_conversation is not None
    assert task.reference_conversation.turns[:-1] == task.prompt_turns
    assert (
        task.reference_conversation.turns[-1].content
        == f"```python\n{key['golden_solution']}```"
    )
    cases = cast("list[dict[str, object]]", key["cases"])
    assert len(cases) >= 5
    assert len({repr(case["args"]) for case in cases}) == len(cases)
    for field in ("golden_solution", "wrong_mutation"):
        namespace: dict[str, object] = {}
        # Only trusted fixtures from the local generator. Never evaluate model answers here.
        exec(str(key[field]), namespace)  # noqa: S102
        function = namespace[str(key["function_name"])]
        assert callable(function)
        correct = all(
            function(*cast("list[object]", case["args"])) == case["expected"]
            for case in cases
        )
        assert correct == (field == "golden_solution"), (task.task_id, field)


def test_code_eval_references_and_mutations() -> None:
    """Independent checks agree with reference code and reject plausible mistakes."""
    for base, broad in ((100_000, False), (500_000, True)):
        for task in make_code_eval(base, 42, 128, split="dev", broad=broad):
            _check_generated_solutions(task)


def test_code_eval_first_duplicate_and_invalid_pairs() -> None:
    """Regression cases cover requirements that used to be absent from the prompts."""
    panel = make_code_eval(500_000, 42, 16, split="dev", broad=True)
    search = next(t for t in panel if t.private_key["function_name"] == "find_sorted")
    assert "first matching index" in search.prompt_turns[0].content
    archived = make_broad_code(
        int(search.task_id.split("_")[-1]), split="dev", family=10
    )
    assert archived.group_id == search.group_id
    assert "first matching index" not in archived.prompt_turns[0].content
    namespace: dict[str, object] = {}
    exec(str(archived.private_key["golden_solution"]), namespace)  # noqa: S102
    arbitrary_match = namespace["find_sorted"]
    assert callable(arbitrary_match)
    assert any(
        arbitrary_match(*cast("list[object]", case["args"])) != case["expected"]
        for case in cast("list[dict[str, object]]", search.private_key["cases"])
    )
    totals = next(t for t in panel if t.private_key["family"] == "broad_2")
    assert "Booleans do not count" in totals.prompt_turns[0].content
    assert any(
        type(value) is bool
        for case in cast(
            "list[dict[str, list[list[list[object]]]]]", totals.private_key["cases"]
        )
        for _, value in case["args"][0]
    )
