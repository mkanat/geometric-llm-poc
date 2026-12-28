"""Scoring and paired comparisons for the frozen CD2 transfer and readiness panels."""

from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from aro.data.chat_format import (
    ChatTurn,
    ToolResponse,
    canonical_json,
    parse_assistant_turn_ids,
    render_tool_continuation,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue, ParsedAssistantTurn

SKILLS = ("everyday", "combined", "python", "math", "tools", "grounding")
FAMILIES_PER_SKILL = 128
PAIRED_DRAWS = 10_000
BOOTSTRAP_SEED = 429_017
SINGLE_LIMIT = 512
CHAIN_LIMIT = 1024
MAX_SKILL_LOSS = 0.02
READINESS_SAMPLES = 4
_CODE = re.compile(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL | re.IGNORECASE)
_NUMBER = re.compile(r"\\boxed\s*\{\s*([+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?)\s*\}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class ExpectedCall:
    """One hidden observation, released only for the requested call and exact typed arguments."""

    name: str
    arguments: dict[str, JsonValue]
    observation: JsonValue


@dataclass(frozen=True, slots=True)
class TransferCase:
    """Case identity and answer contract. The model only sees the prompt and earned observations."""

    case_id: str
    skill: str
    grade: Literal["exact", "json", "calculation", "python", "blind"]
    target: str
    steps: tuple[ExpectedCall, ...] = ()
    signature: str = ""
    checks: tuple[str, ...] = ()
    number: int | None = None

    @property
    def limit(self) -> int:
        """The budget includes call payloads and stops, excluding host tokens."""
        return CHAIN_LIMIT if self.skill == "tools" else SINGLE_LIMIT


@dataclass(frozen=True, slots=True)
class Review:
    """An incomplete case must be continued, adjudicated or tested before scoring."""

    state: Literal["fail", "pass", "continue", "blind", "python"]
    reason: str
    host_ids: tuple[int, ...] = ()
    program: str = ""


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated field")
    return result


def _json_fields_match(text: str, target: str) -> bool:
    """Accept numeric booking counts in any exact JSON spelling."""
    expected = cast("dict[str, object]", json.loads(target, object_pairs_hook=_unique))
    try:
        result = cast("object", json.loads(text, object_pairs_hook=_unique, parse_float=Decimal, parse_int=Decimal))
    except (ValueError, RecursionError, ArithmeticError):
        return False
    if not isinstance(result, dict):
        return False
    actual = cast("dict[str, object]", result)
    return isinstance(actual.get("count"), Decimal) and actual == expected


def _matches_number(text: str, answer: int) -> bool:
    # A correct number only opens a blind check of the calculation, units and requested form.
    match = _NUMBER.search(text)
    if not match or text.count(r"\boxed") != 1 or not text[:match.start()].strip():
        return False
    return Decimal(match[1].replace(",", "")) == answer


def _signature_ok(program: str, signature: str) -> bool:
    """Inspect the entry point without importing or running generated code."""
    name, _, params = signature.partition("(")
    try:
        module = ast.parse(program)
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return False
    matches = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        return False
    arguments = matches[0].args
    if arguments.posonlyargs or arguments.kwonlyargs or arguments.vararg or arguments.kwarg:
        return False
    return [a.arg for a in arguments.args] == [s.strip() for s in params.removesuffix(")").split(",") if s.strip()]


def grade_text(case: TransferCase, text: str) -> Review:
    """Check a parsed, stopped answer after validating its trajectory."""
    if case.grade == "blind":
        return Review("blind", "content_and_form")
    if case.grade == "python":
        if not case.signature or not case.checks:
            raise ValueError("Missing Python contract")
        match = _CODE.fullmatch(text)
        if not match or "```" in match[1] or not _signature_ok(match[1], case.signature):
            return Review("fail", "code_form_or_signature")
        return Review("python", "isolated_tests_required", program=match[1])
    if case.grade == "calculation":
        if type(case.number) is not int:
            raise ValueError("Missing arithmetic oracle")
        if _matches_number(text, case.number):
            return Review("blind", "check_derivation")
        return Review("fail", "missing_work_or_wrong_box")
    if case.grade == "json":
        ok = _json_fields_match(text, case.target)
    elif case.grade == "exact":
        ok = text == case.target
    else:
        raise ValueError("Unrecognized answer contract")
    return Review("pass", "matched") if ok else Review("fail", "wrong_value_or_format")


def _advance(
    tok: Tokenizer,
    case: TransferCase,
    turn: ParsedAssistantTurn,
    index: int,
) -> Review:
    if turn.stop_reason != "im_end":
        return Review("fail", "bad_stop:" + turn.stop_reason)
    if index == len(case.steps):
        if turn.tool_calls:
            return Review("fail", "unexpected_call")
        return grade_text(case, turn.content.strip())
    if len(turn.tool_calls) != 1:
        return Review("fail", "expected_one_call")
    call = turn.tool_calls[0]
    expected = case.steps[index]
    if call.name != expected.name or canonical_json(call.arguments) != canonical_json(expected.arguments):
        return Review("fail", "wrong_call_or_arguments")
    response = ToolResponse(id=call.id, name=call.name, content=expected.observation)
    continuation = render_tool_continuation(tok, ChatTurn("tool", tool_responses=(response,)))
    return Review("continue", "observation", continuation)


def review_trace(
    tok: Tokenizer, byte_table: Sequence[bytes], case: TransferCase, actions: Sequence[Sequence[int]]
) -> Review:
    """Replay the complete generated trajectory. Never expose the final answer to generation."""
    if not actions or case.skill not in SKILLS or (case.steps and case.skill != "tools"):
        raise ValueError("Invalid transfer trajectory or task")
    remaining = case.limit
    review = Review("continue", "initial")
    for index, ids in enumerate(actions):
        if review.state != "continue":
            raise ValueError("Unexpected turn after terminal decision")
        if not ids or len(ids) > remaining:
            raise ValueError("Invalid action count")
        if any(type(t) is not int or not 0 <= t < len(byte_table) for t in ids):
            raise ValueError("Invalid token ID")
        remaining -= len(ids)
        review = _advance(tok, case, parse_assistant_turn_ids(ids, byte_table), index)
        if review.state == "continue" and not remaining:
            review = Review("fail", "no_budget_for_answer")
    return review


@dataclass(frozen=True, slots=True)
class TransferScores:
    """Final, adjudicated results in exactly one frozen evaluation protocol."""

    checkpoint_sha256: str
    protocol_sha256: str
    passed: Mapping[str, bool]


@dataclass(frozen=True, slots=True)
class SkillComparison:
    """All rates are proportions. Paired gains and losses refer to individual variants."""

    candidate: float
    incumbent: float
    delta: float
    ci95_low: float
    ci95_high: float
    gains: int
    losses: int
    improved_families: int
    worsened_families: int


@dataclass(frozen=True, slots=True)
class TransferComparison:
    """A positive but uncertain comparison still requires fresh confirmation."""

    by_skill: dict[str, SkillComparison]
    delta: float
    ci95_low: float
    ci95_high: float
    eligible_on_transfer: bool
    needs_confirmation: bool


def transfer_ids() -> tuple[str, ...]:
    """Exclude interventions and readiness diagnostics from the six-skill comparison."""
    return tuple(
        f"transfer-{skill}-{family:03}{side}"
        for skill in SKILLS
        for family in range(FAMILIES_PER_SKILL)
        for side in "ab"
    )


def _validate_scores(scores: TransferScores, keys: tuple[str, ...]) -> None:
    if not _DIGEST.fullmatch(scores.checkpoint_sha256) or not _DIGEST.fullmatch(scores.protocol_sha256):
        raise ValueError("Missing checkpoint or transfer protocol identity")
    if set(scores.passed) != set(keys) or any(type(v) is not bool for v in scores.passed.values()):
        raise ValueError("Incomplete, extraneous or unresolved transfer verdicts")


def compare_transfer(candidate: TransferScores, incumbent: TransferScores) -> TransferComparison:
    """Use one paired family draw for both variants, independent draws by skill and equal skill weight."""
    keys = transfer_ids()
    for scores in (candidate, incumbent):
        _validate_scores(scores, keys)
    if candidate.protocol_sha256 != incumbent.protocol_sha256 or candidate.checkpoint_sha256 == incumbent.checkpoint_sha256:
        raise ValueError("Transfer comparison requires matched protocols and distinct checkpoints")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draw = np.zeros(PAIRED_DRAWS, dtype=np.float64)
    out: dict[str, SkillComparison] = {}
    for skill in SKILLS:
        ids = [k for k in keys if k.startswith("transfer-" + skill + "-")]
        a = np.asarray([candidate.passed[k] for k in ids], dtype=np.float64)
        b = np.asarray([incumbent.passed[k] for k in ids], dtype=np.float64)
        grouped = (a - b).reshape(FAMILIES_PER_SKILL, -1).mean(axis=1)
        samples = rng.choice(grouped, size=(PAIRED_DRAWS, FAMILIES_PER_SKILL), replace=True).mean(axis=1)
        draw += samples
        lo, hi = cast("list[float]", np.quantile(samples, (0.025, 0.975)).tolist())
        out[skill] = SkillComparison(
            float(a.mean()), float(b.mean()), float(grouped.mean()), float(lo), float(hi),
            int((a > b).sum()), int((a < b).sum()), int((grouped > 0).sum()), int((grouped < 0).sum()),
        )
    delta = math.fsum(r.delta for r in out.values()) / len(out)
    lo, hi = cast("list[float]", np.quantile(draw / len(out), (0.025, 0.975)).tolist())
    eligible = delta > 0 and all(r.delta >= -MAX_SKILL_LOSS for r in out.values())
    return TransferComparison(out, delta, float(lo), float(hi), eligible, eligible and float(lo) <= 0)


@dataclass(frozen=True, slots=True)
class Readiness:
    """Preference is measured on a supplied history. Free generation must earn that history."""

    case_id: str
    skill: str
    difficulty: str
    chosen_logp: float
    rejected_logp: float
    greedy: bool
    samples: tuple[bool, ...]


def summarize_readiness(records: Sequence[Readiness]) -> dict[str, dict[str, int]]:
    """Count correct ranking, greedy success and all-wrong, mixed and all-correct groups."""
    remaining = {f"ready-{skill}-{family:03}a" for skill in SKILLS for family in range(128, 144)}
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        if r.case_id not in remaining or not r.case_id.startswith("ready-" + r.skill + "-"):
            raise ValueError("Duplicate or unknown readiness case")
        remaining.remove(r.case_id)
        if r.difficulty not in {"easy", "hard"} or not (math.isfinite(r.chosen_logp) and math.isfinite(r.rejected_logp)):
            raise ValueError("Invalid readiness stratum or ranking")
        if len(r.samples) != READINESS_SAMPLES or any(type(v) is not bool for v in (r.greedy, *r.samples)):
            raise ValueError("Missing or unresolved readiness outcome")
        successes = sum(r.samples)
        key = "all_wrong" if not successes else "all_correct" if successes == READINESS_SAMPLES else "mixed"
        c = counts[r.skill + "/" + r.difficulty]
        c["groups"] += 1
        c["ranked"] += int(r.chosen_logp > r.rejected_logp)
        c["tied"] += int(r.chosen_logp == r.rejected_logp)
        c["greedy"] += int(r.greedy)
        c["successful_samples"] += successes
        c[key] += 1
    if remaining or any(counts[s + "/" + d]["groups"] != 8 for s in SKILLS for d in ("easy", "hard")):
        raise ValueError("Incomplete readiness roster")
    return {k: dict(c) for k, c in sorted(counts.items())}
