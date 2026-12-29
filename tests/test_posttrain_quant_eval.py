"""Check quant evaluation labels independently against the displayed problems."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, cast

import pytest

from aro.data.chat_format import EOD_ID, render_generation_prefix
from aro.data.posttrain_quant_eval import make_grounded_eval, make_math_eval
from aro.train.posttrain_rewards import verify_grounded, verify_math
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import Task


def _reference(task: Task) -> str:
    assert task.reference_conversation
    return task.reference_conversation.turns[-1].content


def _check_math(task: Task) -> None:
    key = task.private_key
    family = str(key["family"])
    gold = str(key["expected_answer"])
    form = cast('Literal["integer", "reduced_rational"]', key["answer_format"])
    assert verify_math(_reference(task), gold, answer_format=form).passed
    answer = Fraction(gold)
    assert not verify_math(f"\\boxed{{{answer + 1}}}", gold, answer_format=form).passed
    question = task.prompt_turns[0].content
    a, b, *rest = [Fraction(v[0]) for v in re.finditer(r"-?\d+(?:/\d+)?", question)]
    if family == "multiply_subtract":
        assert answer + rest[0] == a * b
    elif family == "fraction_sum":
        assert answer - b == a
    elif family == "linear":
        offset = -b if "x - " in question else b
        assert a * answer + offset == rest[0]
    elif family == "parentheses":
        left, right = (rest[0], b) if question.startswith("Multiply") else (b, rest[0])
        assert answer == a * left - a * right
    elif family == "remainder":
        assert 0 <= answer < b
        assert (a - answer) % b == 0
    elif family == "net_change":
        assert answer + rest[0] == a + b
    elif family == "fraction_difference":
        left, right = (a, b) if question.startswith("Calculate") else (b, a)
        assert answer + right == left
    elif family == "fraction_product":
        assert answer / b == a
    elif family == "portion_left":
        assert answer + a * b == a
    elif family == "both_sides":
        assert a * answer + b == rest[0] * answer + rest[1]
    elif family == "missing_score":
        assert (answer + b + rest[0]) / 3 == a
    else:
        assert family == "reverse_steps"
        inc, debit, balance = (
            (b, rest[0], a) if question.startswith("Find") else (a, b, rest[0])
        )
        assert 2 * (answer + inc) - debit == balance


def test_math_balance_prefix_and_exact_answers() -> None:
    tasks = make_math_eval(5_000_000, 42, 128, split="dev")
    assert tasks[:17] == make_math_eval(5_000_000, 42, 17, split="dev")
    counts = Counter(str(t.private_key["family"]) for t in tasks)
    assert len(counts) == 12
    assert set(counts.values()) == {10, 11}
    for family in counts.keys() - {"multiply_subtract", "fraction_sum", "linear"}:
        openings = {
            re.sub(r"\d+", "#", " ".join(t.prompt_turns[0].content.split()[:2]))
            for t in tasks
            if t.private_key["family"] == family
        }
        assert len(openings) >= 2
    assert (
        len({t.group_id for t in tasks})
        == len({t.prompt_turns[0].content for t in tasks})
        == 128
    )
    locked = make_math_eval(5_000_000, 42, 128, split="locked")
    assert {t.group_id for t in tasks}.isdisjoint(t.group_id for t in locked)
    for index, task in enumerate(tasks):
        assert task.task_id.startswith(f"math_l{index % 3 + 1}_dev_")
        assert task.group_id == task.private_key["canonical_key"]
        _check_math(task)


def _passes(task: Task, text: str) -> bool:
    return verify_grounded(
        text,
        expected_answer=task.private_key["answer"],
        expected_evidence_ids=cast("list[str]", task.private_key["evidence_ids"]),
        insufficient=bool(task.private_key["insufficient"]),
    ).passed


def _check_ledger(task: Task) -> None:
    records, question = task.prompt_turns[0].content.split("\n\n")
    docs = dict(line[1:].split("] ", 1) for line in records.splitlines())
    assert len(docs) == len(records.splitlines())
    jobs = [text.split()[-1] for text in docs.values() if ": job " in text]
    counts = [
        sum(text.startswith(job + ": ") for text in docs.values()) for job in jobs
    ]
    assert sorted(counts) == [1, 2, 2]
    (link,) = [
        label
        for label, text in docs.items()
        if ": job " in text and text.split(":")[0] in question.split("?")[0]
    ]
    job = docs[link].split()[-1]
    fields: dict[str, int] = {}
    cites = [link]
    for label, text in docs.items():
        if text.startswith(job + ": "):
            _, number, field = text.split(" ", 2)
            fields[field] = int(number)
            cites.append(label)
    assert _passes(task, _reference(task))
    if len(cites) < 3:
        assert task.task_id.endswith("_missing")
        assert task.private_key["answer"] == "INSUFFICIENT_EVIDENCE"
        assert task.private_key["evidence_ids"] == []
        return
    assert len(cites) == 3
    if "units" in fields:
        answer = fields["units"] * fields["credits per unit"]
    elif "seats" in fields:
        answer = fields["seats"] - fields["seats booked"]
    elif "adults" in fields:
        answer = fields["adults"] + fields["children"]
    elif "passengers" in fields:
        answer = math.ceil(fields["passengers"] / fields["seats per van"])
    else:
        answer = max(fields.values()) - min(fields.values())
    assert _passes(task, json.dumps({"answer": answer, "evidence_ids": cites}))
    assert not _passes(task, json.dumps({"answer": answer, "evidence_ids": cites[1:]}))
    assert not _passes(
        task,
        json.dumps(
            {
                "answer": answer,
                "evidence_ids": [*cites, next(k for k in docs if k not in cites)],
            }
        ),
    )


@pytest.mark.parametrize("budget", [256, 4096, 7168])
def test_matched_ledgers(budget: int) -> None:
    tok = train_tiny_tokenizer(["[DOC-123] Iris: job 451\n[DOC-457] 451: 45 units"])
    groups: set[str] = set()
    for seed in range(64 if budget == 256 else 5):
        normal = make_grounded_eval(seed, tok, budget, split="dev", variant="normal")
        swapped = make_grounded_eval(seed, tok, budget, split="dev", variant="swapped")
        missing = make_grounded_eval(seed, tok, budget, split="dev", variant="missing")
        reordered = make_grounded_eval(
            seed, tok, budget, split="dev", variant="reordered"
        )
        assert normal.group_id not in groups
        groups.add(normal.group_id)
        for task in (normal, swapped, missing, reordered):
            assert task.group_id == normal.group_id == task.private_key["canonical_key"]
            _check_ledger(task)
        assert not _passes(swapped, _reference(normal))
        assert not _passes(missing, _reference(normal))
        assert not _passes(normal, _reference(missing))
        assert _passes(reordered, _reference(normal))
        lines = normal.prompt_turns[0].content.splitlines()
        for twin in (swapped, missing):
            assert (
                sum(
                    a != b
                    for a, b in zip(
                        lines, twin.prompt_turns[0].content.splitlines(), strict=True
                    )
                )
                == 1
            )
        assert lines[:-2] == reordered.prompt_turns[0].content.splitlines()[:-2][::-1]
        prefix = render_generation_prefix(tok, normal.prompt_turns)
        assert EOD_ID not in prefix
        if budget > 256:
            assert 0.65 * budget < len(prefix) < 0.85 * budget
    assert (
        make_grounded_eval(0, tok, budget, split="locked", variant="normal").group_id
        not in groups
    )
    with pytest.raises(ValueError, match="budget"):
        _ = make_grounded_eval(0, tok, 128, split="dev", variant="normal")
