"""Regression checks for preference data and free generation under the same prompts."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from aro.data.posttrain_preferences import (
    HARD_MIX,
    TARGETED_SOURCE_COUNTS,
    make_contrast,
    preference_generation_task,
    preference_panel,
    verify_contract_contrasts,
)
from aro.train.posttrain_sandbox import (
    SandboxInfraError,
    SandboxRawResult,
    SubprocessSandboxBackend,
)
from aro.train.posttrain_worker import score_preference_answer

if TYPE_CHECKING:
    from aro.data.posttrain_preferences import Contrast


def _passes(row: Contrast, answer: str) -> bool:
    task = preference_generation_task(row, "test", 256)
    score, _ = score_preference_answer(task, answer, SubprocessSandboxBackend())
    return score > 0.0


def test_copy_truncation_and_repetition_are_independent_of_length() -> None:
    """Short and long notices need both early-stop and extra-text negatives."""
    for split in ("train", "dev", "locked"):
        modes: Counter[tuple[bool, bool]] = Counter()
        for i in range(8):
            row = make_contrast("lines", 42, i, split=split, variant=i)
            first, second = row.chosen.split("\n")
            assert row.prompt.endswith(row.chosen)
            assert row.rejected in {first, f"{row.chosen}\n{second}"}
            modes[(len(first) > 100, row.rejected == first)] += 1
            assert not _passes(row, first)
            assert not _passes(row, row.rejected)
            assert _passes(row, row.chosen)
        assert modes == {(long, cut): 2 for long in (False, True) for cut in (False, True)}


def test_training_mixture_fills_64_updates_and_balances_copy_errors() -> None:
    """Each 32-pair update has 30 hard negatives and two retention pairs, with as many cut as repeated copies."""
    retention = sum(TARGETED_SOURCE_COUNTS[f"local_verified_{kind}"] for kind in ("code", "math", "tools", "grounded"))
    assert retention == 64 * 2
    assert sum(TARGETED_SOURCE_COUNTS.values()) == 64 * (len(HARD_MIX) + 2) == 2048
    copies = {TARGETED_SOURCE_COUNTS[f"local_verified_{kind}"] for kind in ("lines", "lines_cut", "inline", "inline_cut")}
    assert len(copies) == 1


def test_continued_prose_instead_of_a_second_response() -> None:
    """A model can continue writing after copying the first line correctly."""
    lengths: Counter[bool] = Counter()
    for i in range(16):
        row = make_contrast("outputs", 42, i, split="train", variant=i)
        first, _, second = row.chosen.splitlines()
        if row.rejected.startswith(first + " "):
            assert len(row.rejected.splitlines()) == 1
            assert second not in row.rejected
            assert not _passes(row, row.rejected)
            assert _passes(row, row.chosen)
            lengths[len(first) > 100] += 1
    assert lengths == {True: 1, False: 1}


def test_constraints_reject_correct_shapes_with_incorrect_content() -> None:
    for kind in ("minimum", "maximum", "stars", "kv", "prefix"):
        row = make_contrast(kind, 42, 0, split="dev")
        assert _passes(row, row.chosen)
        assert not _passes(row, row.rejected)
        if kind in {"minimum", "maximum"}:
            assert not _passes(row, " ".join(["irrelevant"] * len(row.chosen.split())))
            assert not _passes(row, row.chosen.replace("open", "closed"))
            assert not _passes(row, row.chosen.replace("minutes", "hours"))
            if kind == "minimum":
                assert _passes(row, row.chosen.split("Registration")[0] + "Registration is currently open for all visitors.")
        elif kind == "stars":
            lines = row.chosen.splitlines()
            assert not _passes(row, "\n".join([lines[0], *reversed(lines[1:])]))
            assert not _passes(row, "\n".join([lines[0], *(["* unrelated"] * (len(lines) - 1))]))
        elif kind == "kv":
            assert not _passes(row, row.chosen.replace("\n", ", "))
        else:
            assert not _passes(row, row.chosen.partition(" ")[2])


def test_preference_text_controls_reject_blank_or_reversed_answers() -> None:
    for row in preference_panel(42, "dev", 9):
        assert not _passes(row, "  \n")
        with pytest.raises(ValueError, match="Invalid preference controls"):
            verify_contract_contrasts([replace(row, chosen=row.rejected, rejected=row.chosen)])
        with pytest.raises(ValueError, match="Invalid preference controls"):
            verify_contract_contrasts([replace(row, rejected=row.chosen)])


def test_code_grades_behavior_and_detects_corrupt_contrasts() -> None:
    """A correct name and arity can still implement the wrong operation."""
    code = [c for c in preference_panel(42, "dev", 48) if c.tests]
    assert len(code) == 12
    verify_contract_contrasts(code)
    for row in code:
        assert _passes(row, row.chosen)
        assert not _passes(row, row.rejected)
        alternative = row.chosen.replace("values", "numbers")
        assert _passes(row, alternative)
        assert {len(xs) for xs, _ in row.examples[3:]} == {0, 1, 2, 5, 7, 17}
        assert row.prompt.splitlines()[1:] == list(row.tests[:3])
        partial = row.chosen.replace("    return sum", "    if len(values) == 5:\n        return 99999\n    return sum")
        assert not _passes(row, partial)
        wrong = row.chosen.replace("sum(1 for", "sum(x for") if "sum(1 for" in row.chosen else row.chosen.replace("sum(x for", "sum(1 for")
        assert not _passes(row, wrong)
        assert not _passes(row, row.chosen + "\n" + wrong)
    # One corrupt row of each contract and mutation must fail on its own.
    corrupt = {(c.kind, c.body_mutation): replace(c, rejected=c.chosen) for c in code}
    assert len(corrupt) == 6
    for row in corrupt.values():
        with pytest.raises(ValueError, match="did not verify"):
            verify_contract_contrasts([row])

    class _Offline:
        @staticmethod
        def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = payload_bytes, timeout_s
            return SandboxRawResult(1, b"", b"", infra_error="offline")

    task = preference_generation_task(code[0], "test", 256)
    with pytest.raises(SandboxInfraError, match="offline"):
        _ = score_preference_answer(task, code[0].chosen, _Offline())
