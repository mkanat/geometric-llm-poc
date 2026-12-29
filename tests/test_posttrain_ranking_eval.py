"""Audit instruction-conditioned comparisons independently of model scoring."""

from __future__ import annotations

import re
from collections import Counter
from itertools import batched
from typing import TYPE_CHECKING

import pytest

from aro.data.posttrain_ranking_eval import make_ranking_eval

if TYPE_CHECKING:
    from aro.data.posttrain_ranking_eval import RankingItem


def _solve(item: RankingItem) -> str:
    prompt = item.prompt
    first, second = (match[0] for match in re.finditer(r"\d+", prompt))
    if item.family == "format":
        assert ("hyphen" in prompt) != ("slash" in prompt)
        return ("-" if "hyphen" in prompt else "/").join((first, second))
    if item.family == "correction":
        assert ("Copy the draft" in prompt) != ("Correct the draft" in prompt)
        draft = prompt.split('"')[1]
        return draft if "Copy the draft" in prompt else draft.replace(first, second)
    if item.family == "arithmetic":
        assert ("+" in prompt) != ("-" in prompt)
        return str(
            int(first) + int(second) if "+" in prompt else int(first) - int(second)
        )
    assert item.family == "evidence"
    routes = {
        match[2]: match[1]
        for match in re.finditer(r"(Route \d+) ends at ([^.]+)\.", prompt)
    }
    assert len(routes) == 2
    return routes[prompt.rsplit("ends at ", 1)[1].split("?")[0]]


@pytest.mark.parametrize("seed", [42, 7])
def test_paired_ranking(seed: int) -> None:
    prompts: set[str] = set()
    answers: set[str] = set()
    groups: set[str] = set()
    for split in ("dev", "locked"):
        rows = [make_ranking_eval(seed, i, split=split) for i in range(512)]
        assert Counter(row.family for row in rows[:128]) == dict.fromkeys(
            ("format", "correction", "arithmetic", "evidence"), 32
        )
        for left, right in batched(rows, 2, strict=True):
            assert left.group_id == right.group_id
            assert left.group_id not in groups
            groups.add(left.group_id)
            assert left.family == right.family
            assert (left.chosen, left.rejected) == (right.rejected, right.chosen)
            for row in (left, right):
                assert row.prompt not in prompts
                prompts.add(row.prompt)
                assert row.chosen not in answers
                answers.add(row.chosen)
                assert _solve(row) == row.chosen != row.rejected
                assert len(row.chosen) == len(row.rejected)
        assert rows[:128] == [
            make_ranking_eval(seed, i, split=split) for i in range(128)
        ]


def test_ranking_rejects_training_and_negative_indices() -> None:
    with pytest.raises(ValueError, match="split"):
        _ = make_ranking_eval(42, 0, split="train")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="nonnegative"):
        _ = make_ranking_eval(42, -1, split="dev")
