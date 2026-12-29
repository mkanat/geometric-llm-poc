"""Independent replies for each v2 family, plus panel-level generation invariants."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import pytest

from aro.data.posttrain_chat_eval import make_chat_eval, verify_chat_eval


@pytest.mark.parametrize(
    ("broad", "index", "good", "bad"),
    [
        (
            False,
            0,
            "+ Show her the tall FERN\n+ bring me a yellow tulip",
            (
                "+ Show her the fern\n+ Bring HER   THE tulip",
                "+ Show her the fern\n+ Bring please a tulip",
                "+ Show her the tulip\n+ Bring me a fern",
            ),
        ),
        (
            False,
            1,
            "+ Golden Age of the File\n+ Wild Ride of a Saw\n+ Tiny Teeth of the Drill",
            (
                "+ Golden Age of the File\n+ Wild Ride of a Saw\n+ Tiny First Look at the Drill",
                "+ Golden Age of the File\n+ Wild Ride of a Saw\n+ Tiny Red Drill",
            ),
        ),
        (
            False,
            2,
            "Orchestra Brief\n- HORN\n- drum",
            (
                "Orchestra Brief\n- drum\n- horn",
                "Orchestra Brief\n- flute\n- drum",
            ),
        ),
        (
            False,
            3,
            "* Compass\n* Stove\n* Blanket",
            (
                "* Stove\n* Compass\n* Blanket",
                "* Compass\n* Stove\n* Lantern",
            ),
        ),
        (
            False,
            8,
            "REPORT-1081\n1. I repaired the drum last week.\n2. The cello needs new strings.",
            (
                "REPORT-1081\n1. I repaired the drum last week.",
                "REPORT-1081\n1. We repaired the drum.\n2. We repaired the cello!",
                "REPORT-1081\n1. The drum is READY.\n2. The cello needs new strings.",
                "REPORT-1081\n1. I repaired the drum and cello.\n2. The cello needs new strings.",
                "REPORT-1081\n1. I repaired the sign.\n2. The cello needs new strings.",
            ),
        ),
        (
            True,
            0,
            "Fern:MONA\ntulip : Tess",
            (
                "fern: Jo\ntulip: Tess",
                "fern: not Mona\ntulip: Tess",
                "fern: Tess\ntulip: Mona",
            ),
        ),
        (
            True,
            1,
            "Workshop Notes\n- File: JO\n- Saw:Tess\n- Drill: Finn",
            (
                "Workshop Notes\n- file: Jo\n- saw: Finn\n- drill: Tess",
                "Workshop Notes\n- saw: Tess\n- file: Jo\n- drill: Finn",
            ),
        ),
        (
            True,
            2,
            "- Horn:Mona\n- Violin:jo",
            (
                "- horn: Jo\n- violin: Mona",
                "- horn: Mona\n- harp: Kai",
            ),
        ),
        (
            True,
            3,
            "Campsite Brief\n* ada:Stove\n* FINN: Compass\n* Ravi: blanket",
            (
                "Campsite Brief\n* Finn: compass\n* Ada: stove\n* Ravi: blanket",
                "Campsite Brief\n* Ada: compass\n* Finn: stove\n* Ravi: blanket",
            ),
        ),
    ],
)
def test_independent_replies(
    *, broad: bool, index: int, good: str, bad: tuple[str, ...]
) -> None:
    task = make_chat_eval(42, index, split="dev", broad=broad)
    assert verify_chat_eval(task, good) == (True, None)
    for reply in bad:
        ok, reason = verify_chat_eval(task, reply)
        assert not ok
        assert reason


@pytest.mark.parametrize("broad", [True, False])
def test_development_controls(*, broad: bool) -> None:
    for index in range(128):
        task = make_chat_eval(42, index, split="dev", broad=broad)
        assert task.reference_conversation is not None
        assert task.reference_conversation.turns[:-1] == task.prompt_turns
        reply = task.reference_conversation.turns[-1].content
        for ending in ("", "\n", "\r\n"):
            assert verify_chat_eval(task, reply + ending) == (True, None)
        lines = reply.splitlines()
        for wrong in (
            reply + "\n\n",
            "Sure!\n" + reply,
            "\n".join(lines[:-1]),
            "\n".join([*lines[:-1], lines[-2]]),
            "\n".join([*lines[:-2], lines[-1], lines[-2]]),
            "\n".join([*lines[:-1], "# " + lines[-1]]),
        ):
            assert not verify_chat_eval(task, wrong)[0]


@pytest.mark.parametrize("broad", [True, False])
def test_distinct_problems_and_coverage(*, broad: bool) -> None:
    groups: set[str] = set()
    prompts: set[tuple[str, ...]] = set()
    splits: tuple[Literal["dev", "locked"], ...] = ("dev", "locked")
    for split in splits:
        tasks = [
            make_chat_eval(42, index, split=split, broad=broad) for index in range(512)
        ]
        assert tasks[13] == make_chat_eval(42, 13, split=split, broad=broad)
        panel = [task.private_key for task in tasks[:128]]
        sizes = sorted(Counter(str(key["family"]) for key in panel).values())
        assert sizes == ([32] * 4 if broad else [16, 16, 32, 32, 32])
        assert Counter(str(key["count"]) for key in panel) == {"2": 64, "3": 64}
        assert len({str(key["marker"]) for key in panel}) == 4
        assert {bool(key["title"]) for key in panel} == {True, False}
        counts = Counter(task.group_id for task in tasks)
        assert set(counts.values()) == {2}
        assert groups.isdisjoint(counts)
        groups.update(counts)
        for i, task in enumerate(tasks):
            turns = tuple(turn.content for turn in task.prompt_turns)
            assert turns not in prompts
            prompts.add(turns)
            twin = tasks[i ^ 16]
            assert twin.group_id == task.group_id
            assert twin.prompt_turns[:-1] == task.prompt_turns[:-1]
            assert task.reference_conversation is not None
            reply = task.reference_conversation.turns[-1].content
            assert verify_chat_eval(task, reply)[0]
            assert verify_chat_eval(twin, reply)[0] != broad


def test_narrow_panel_still_tests_two_dash_status_notes() -> None:
    phrasings: set[str] = set()
    headings: set[bool] = set()
    cases = 0
    for index in range(128):
        task = make_chat_eval(42, index, split="dev", broad=False)
        key = task.private_key
        if (key["family"], key["count"], key["marker"]) != ("status", 2, "-"):
            continue
        assert task.reference_conversation is not None
        title, first, second = task.reference_conversation.turns[
            -1
        ].content.splitlines()
        assert title
        assert first != second
        cases += 1
        headings.add(title.startswith("REPORT-"))
        form = next(
            line for line in task.prompt_turns[0].content.splitlines() if title in line
        )
        phrasings.add(form.replace(title, "TITLE"))
        for reply in (
            f"{title}\n{first}",
            f"{title}\n{first}\n{first}",
            f"{title}\n{first}\n{second.replace('- ', '-')}",
            f"{title}\n- Same.\n- Same.",
        ):
            assert not verify_chat_eval(task, reply)[0]
    assert cases >= 8
    assert headings == {True, False}
    assert len(phrasings) >= 3
