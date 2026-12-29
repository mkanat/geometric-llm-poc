"""Adversarial fixtures for anonymization, exact coverage and paired transfer selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from aro.train import posttrain_judgments as review
from aro.train import posttrain_transfer as transfer

if TYPE_CHECKING:
    from pathlib import Path


def _label(verdict: str) -> review.Record:
    return {"verdict": verdict, "evidence": "Fixture evidence for the response"}


def test_judgments_require_independent_definitive_agreement() -> None:
    first = {"a": _label("pass"), "b": _label("fail"), "c": _label("uncertain")}
    second = {"a": _label("pass"), "b": _label("pass"), "c": _label("fail")}
    keys = set(first)
    assert review.conflicts(keys, first, second) == {"b", "c"}
    third = {"b": _label("fail"), "c": _label("fail")}
    votes = {"first": first, "second": second, "third": third}
    assert review.adjudicate(keys, votes) == {"a": True, "b": False, "c": False}
    with pytest.raises(ValueError, match="Unresolved"):
        _ = review.adjudicate(keys, {**votes, "third": {**third, "c": _label("pass")}})
    with pytest.raises(ValueError, match="adjudication"):
        _ = review.adjudicate(keys, {**votes, "third": {**third, "a": _label("pass")}})
    with pytest.raises(ValueError, match="extraneous"):
        _ = review.conflicts(keys, first, {**second, "d": _label("fail")})
    with pytest.raises(ValueError, match="evidence"):
        _ = review.conflicts(keys, first, {**second, "b": {"verdict": "pass"}})
    with pytest.raises(ValueError, match="ballots"):
        _ = review.adjudicate(keys, {"first": first})
    with pytest.raises(ValueError, match="Unresolved"):
        _ = review.adjudicate({"c"}, {name: {"c": _label("uncertain")} for name in votes})


def test_anonymization_hides_metadata_and_disallows_unearned_observations() -> None:
    task: review.Record = {
        "messages": [{"role": "user", "content": "Find the total."}], "rubric": "Use the actual amount.",
        "target": "Secret reference", "case_id": "case", "checks": ["hidden"],
        "steps": [{"name": "bill", "arguments": {"id": 123}, "observation": "seven"}],
    }
    transcript: review.Record = {
        "case_id": "case", "state": "blind", "checkpoint": "private", "sample": 2,
        "turns": [
            {"content": "", "think": "private reasoning"},
            {"think": "private reasoning", "content": "The total is seven.", "tool_calls": [], "stop_reason": "im_end"},
        ],
    }
    result = review.blind_item(task, transcript)
    assert result == {
        "prompt": task["messages"], "response": "The total is seven.", "rubric": task["rubric"],
        "history": [{"visible": "", "name": "bill", "arguments": {"id": 123}, "observation": "seven"}],
    }
    with pytest.raises(ValueError, match="observation"):
        _ = review.blind_item({**task, "steps": []}, transcript)
    with pytest.raises(ValueError, match="Unverified"):
        _ = review.blind_item(task, {**transcript, "state": "fail"})


def _pair() -> review.Matched:
    bodies: dict[str, review.Record] = {
        k: {"panel": "transfer", "checkpoint_sha256": sha * 64} for k, sha in (("v5", "a"), ("candidate", "b"))
    }
    return review.Matched(
        "c" * 64, {}, bodies, {
            k: {case + "/0": k == "candidate" for case in transfer.transfer_ids()} for k in bodies
        }, {k: {} for k in bodies}, {},
    )


def test_presentation_order_and_approval_of_the_smaller_arm(tmp_path: Path) -> None:
    pair = _pair()
    pair.items = {str(i): {"body": i} for i in range(32)}
    assert set(pair.order("first")) == set(pair.order("second")) == set(pair.items)
    assert pair.order("first") == pair.order("first")
    assert pair.order("first") != pair.order("second")
    assert pair.order("third", {"5"}) == ["5"]
    with pytest.raises(ValueError, match="Unknown"):
        _ = pair.order("third", {"99"})
    with pytest.raises(ValueError, match="queue"):
        _ = pair.order("third")
    pair.items = {}
    files = {
        "v5": review.Archive("first", "a" * 64, tmp_path / "a", "8" * 64),
        "candidate": review.Archive("second", "b" * 64, tmp_path / "b", "9" * 64),
    }
    votes: review.Votes = {"first": {}, "second": {}, "third": {}}
    approved = pair.selection(votes, approval="d" * 64, dev="development", archives=files)
    assert approved["attempts"] == {"v5": "first", "candidate": "second"}
    assert approved["uncertain"] is False
    assert approved["transfer"] is True
    pair.decisions["v5"] = dict(pair.decisions["candidate"])
    with pytest.raises(ValueError, match="not qualified"):
        _ = pair.selection(votes, approval="d" * 64, dev="development", archives=files)
    pair.decisions["v5"]["transfer-math-003a/0"] = False
    with pytest.raises(ValueError, match="not qualified"):
        _ = pair.selection(votes, approval="d" * 64, dev="development", archives=files)
    pair.bodies["candidate"]["panel"] = "readiness"
    with pytest.raises(ValueError, match="Readiness"):
        _ = pair.comparison({})
