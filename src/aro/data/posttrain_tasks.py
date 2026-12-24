"""Deterministic seeded post-training task generators and local stateful tool simulator (`POST_TRAINING.md` §4).

Generates split-partitioned verifiable Math, multi-language Code (with pretested golden solutions,
explicit boundary hidden tests, and non-equivalent symmetric preference mutations), multi-turn Tool
Worlds (4-to-8 sequential dependent calls with optional 4K/8K long-context catalogs), and
Long-Context Grounding tasks (with changed-fact twins, missing-evidence abstention, and reordered
evidence placement). Public prompts and private grading keys are strictly separated.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, cast

from aro.data.chat_format import (
    ChatConversation,
    ChatTurn,
    JsonValue,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
    encode_literal,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tokenizers import Tokenizer

type TaskDomain = Literal["chat", "math", "code", "tools", "grounded"]
type GroundedVariant = Literal["normal", "swapped", "missing", "reordered"]
type TaskSplit = Literal["train", "dev", "locked"]
type ArithmeticDifficulty = Literal["c0", "c1", "c2", "c3"]
type TraceStyle = Literal["compact", "verbose"]


def _split_bucket(canonical_key: str) -> TaskSplit:
    """Deterministically partition canonical problem keys into strictly disjoint train/dev/locked splits."""
    h = int.from_bytes(hashlib.blake2b(canonical_key.encode("utf-8"), digest_size=8).digest(), "little") % 10
    if h == 0:
        return "dev"
    if h == 1:
        return "locked"
    return "train"


def task_prompt_fingerprint(task: Task) -> str:
    """Return a stable SHA-256 fingerprint of a task's rendered prompt turns for contamination checks."""
    blob = "\n---\n".join(f"{t.role}:{t.content}" for t in task.prompt_turns).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class Task:
    """One deterministic task separating public prompt turns from private grading keys."""

    task_id: str
    group_id: str
    domain: TaskDomain
    prompt_turns: tuple[ChatTurn, ...]
    private_key: dict[str, JsonValue]
    max_new_tokens: int
    reference_conversation: ChatConversation | None = None


def _rng_for(tag: str, seed: int) -> random.Random:
    digest = hashlib.blake2b(f"{tag}:{seed}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "little"))  # noqa: S311


# ---------------------------------------------------------------------------
# Math generator (split-partitioned exact integer / reduced rational / linear)
# ---------------------------------------------------------------------------


def _place_parts(n: int) -> list[int]:
    """Return descending non-zero base-10 place-value terms for positive integer `n`."""
    parts: list[int] = []
    place = 1
    rem = n
    while rem > 0:
        d = rem % 10
        if d:
            parts.append(d * place)
        rem //= 10
        place *= 10
    parts.reverse()
    return parts


def _decompose_add(a: int, b: int) -> str:
    """Decompose `a + b` into compact running totals by place value for non-trivial multi-digit operands."""
    if b < 0:
        return _decompose_sub(a, -b)
    if a == 0 or b == 0:
        return f"{a} + {b} = {a + b}"
    parts = _place_parts(b)
    if len(parts) <= 1:
        return f"{a} + {b} = {a + b}"
    cur = a
    steps: list[str] = []
    for p in parts:
        nxt = cur + p
        steps.append(f"{cur} + {p} = {nxt}")
        cur = nxt
    return ", ".join(steps)


def _decompose_sub(a: int, b: int) -> str:
    """Decompose `a - b` into compact running totals by place value, including borrows and negative results."""
    if b < 0:
        return _decompose_add(a, -b)
    if b == 0 or a == b:
        return f"{a} - {b} = {a - b}"
    parts = _place_parts(b)
    if len(parts) <= 1:
        return f"{a} - {b} = {a - b}"
    cur = a
    steps: list[str] = []
    for p in parts:
        nxt = cur - p
        steps.append(f"{cur} - {p} = {nxt}")
        cur = nxt
    return ", ".join(steps)


def _decompose_reduce_fraction(num: int, den: int) -> str:
    """Iteratively divide out common prime factors in `{2, 3, 5, 7, 11, 13}` and verify against `Fraction`."""
    cur_n, cur_d = num, den
    steps: list[str] = []
    for prime in (2, 3, 5, 7, 11, 13):
        while cur_n % prime == 0 and cur_d % prime == 0:
            cur_n //= prime
            cur_d //= prime
            steps.append(f"/{prime} -> {cur_n}/{cur_d}")
    frac = Fraction(num, den)
    assert (cur_n, cur_d) == (frac.numerator, frac.denominator)  # noqa: S101
    ans_str = str(cur_n) if cur_d == 1 else f"{cur_n}/{cur_d}"
    if steps:
        tail = f" = {ans_str}." if cur_d == 1 else f"; coprime, giving {ans_str}."
        return f"Reduce {num}/{den}: {', '.join(steps)}{tail}"
    if cur_d == 1:
        return f"{num}/{den} = {ans_str}."
    return f"{num}/{den} has no common factor in 2,3,5,7,11,13, giving {ans_str}."


def _decompose_div_check(diff: int, divisor: int, quotient: int) -> str:
    """Decompose exact integer division `diff / divisor = quotient` via tens+ones multiplication check."""
    if abs(quotient) < 10 or quotient % 10 == 0:
        return f"Divide by {divisor}: {divisor} * {quotient} = {diff}, so x = {quotient}."
    sign = -1 if quotient < 0 else 1
    tens = sign * ((abs(quotient) // 10) * 10)
    ones = quotient - tens
    p_tens = divisor * tens
    rem = diff - p_tens
    ones_expr = f"+ {ones}" if ones >= 0 else f"- {abs(ones)}"
    rem_sub = f"{diff} - ({p_tens})" if p_tens < 0 else f"{diff} - {p_tens}"
    return (
        f"Divide by {divisor}: {divisor} * {tens} = {p_tens}, "
        f"remainder {rem_sub} = {rem}, {divisor} * {ones} = {rem}, "
        f"so x = {tens} {ones_expr} = {quotient}."
    )


def _mul_by_place(n: int, factor: int) -> str:
    """Decompose `n * factor` left-to-right into single-digit/power-of-10 place-value products."""
    if n < 10 or factor in {0, 1, 10, 100}:
        return f"{n} * {factor} = {n * factor}"
    parts = _place_parts(n)
    if len(parts) <= 1:
        return f"{n} * {factor} = {n * factor}"
    terms = ", ".join(f"{p} * {factor} = {p * factor}" for p in parts)
    sum_expr = " + ".join(str(p * factor) for p in parts)
    return f"{terms}; {sum_expr} = {n * factor}"


def _decompose_product(a: int, b: int) -> str:
    """Decompose `a * b` left-to-right into easy partial products (verbose variant)."""
    hi, lo = (a, b) if a >= b else (b, a)
    if lo < 10 or lo % 10 == 0:
        return _mul_by_place(hi, lo)
    tens = (lo // 10) * 10
    ones = lo % 10
    p_tens = hi * tens
    p_ones = hi * ones
    return f"{_mul_by_place(hi, tens)}; {_mul_by_place(hi, ones)}; {_decompose_add(p_tens, p_ones)}"


def _compact_product(a: int, b: int) -> str:
    """Format `a * b` in 1-2 compact equalities (e.g. `43 * 28 = 860 + 344 = 1204`)."""
    hi, lo = (a, b) if a >= b else (b, a)
    if lo < 10 or lo % 10 == 0:
        if hi >= 10 and 2 <= lo < 10 and hi % 10 != 0:
            parts = _place_parts(hi)
            terms = " + ".join(str(p * lo) for p in parts)
            return f"{a} * {b} = {terms} = {a * b}"
        return f"{a} * {b} = {a * b}"
    tens = (lo // 10) * 10
    ones = lo % 10
    return f"{a} * {b} = {hi * tens} + {hi * ones} = {a * b}"


def _compact_reduce_fraction(num: int, den: int) -> str:
    """Format fraction reduction compactly without repetitive no-common-factor boilerplate."""
    g = math.gcd(abs(num), den)
    frac = Fraction(num, den)
    if frac.denominator == 1:
        return f"{num}/{den} = {frac.numerator}."
    if g > 1:
        return f"{num}/{den} = ({num} / {g})/({den} / {g}) = {frac.numerator}/{frac.denominator}."
    return f"gcd({num}, {den}) = 1."


_MATH_L1_RANGES: dict[ArithmeticDifficulty, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = {
    "c0": ((2, 9), (2, 9), (1, 20)),
    "c1": ((11, 49), (2, 9), (5, 50)),
    "c2": ((12, 79), (7, 29), (10, 120)),
    "c3": ((12, 195), (7, 95), (15, 250)),
}
_MATH_L2_RANGES: dict[ArithmeticDifficulty, tuple[tuple[int, int], tuple[int, int]]] = {
    "c0": ((1, 5), (2, 6)),
    "c1": ((1, 9), (2, 9)),
    "c2": ((1, 14), (2, 12)),
    "c3": ((1, 19), (2, 15)),
}
_MATH_L3_RANGES: dict[ArithmeticDifficulty, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = {
    "c0": ((2, 9), (1, 9), (-9, 9)),
    "c1": ((2, 9), (-9, 15), (-20, 20)),
    "c2": ((2, 12), (-15, 20), (-30, 30)),
    "c3": ((2, 19), (-25, 35), (-40, 40)),
}


def make_math(  # noqa: PLR0912, PLR0914, PLR0915
    seed: int,
    level: int = 1,
    *,
    request_think: bool = False,
    split: TaskSplit = "train",
    difficulty: ArithmeticDifficulty = "c3",
    trace_style: TraceStyle = "compact",
) -> Task:
    """Generate a deterministic split-partitioned math task with compact 2-4 equality default traces."""
    if level not in {1, 2, 3}:
        raise ValueError(f"level must be 1, 2, or 3; got {level}")
    if difficulty != "c3" and split != "train":
        raise ValueError(f"Curriculum difficulty={difficulty!r} is only permitted on split='train'")
    rng_tag = f"math_l{level}_{split}" if difficulty == "c3" else f"math_l{level}_{split}_{difficulty}"
    rng = _rng_for(rng_tag, seed)
    think_instr = (
        " Check your work inside a think block, then write the final answer inside \\boxed{...}."
        if request_think
        else " Write the final answer inside \\boxed{...}."
    )
    canon = ""
    answer_format: Literal["integer", "reduced_rational"] = "integer"
    prompt = ""
    think_body = ""
    answer_str = ""
    sol_text = ""

    if level == 1:
        (a_lo, a_hi), (b_lo, b_hi), (c_lo, c_hi) = _MATH_L1_RANGES[difficulty]
        a, b, c = a_lo, b_lo, c_lo
        for _ in range(256):
            a = rng.randint(a_lo, a_hi)
            b = rng.randint(b_lo, b_hi)
            c = rng.randint(c_lo, c_hi)
            lo_f, hi_f = (a, b) if a <= b else (b, a)
            canon = f"math1:{lo_f}:{hi_f}:{c}"
            if _split_bucket(canon) == split:
                break
        prod = a * b
        ans = prod - c
        prompt = f"Compute {a} * {b} - {c}.{think_instr}"
        if trace_style == "verbose":
            think_body = f"{_decompose_product(a, b)}. {_decompose_sub(prod, c)}."
        else:
            think_body = f"{_compact_product(a, b)}.\n{prod} - {c} = {ans}."
        answer_str = str(ans)
        sol_text = f"The result is \\boxed{{{answer_str}}}."
        answer_format = "integer"
    elif level == 2:
        (n_lo, n_hi), (d_lo, d_hi) = _MATH_L2_RANGES[difficulty]
        n1, d1, n2, d2 = 1, 2, 1, 3
        f1 = Fraction(n1, d1)
        f2 = Fraction(n2, d2)
        want_reducible: bool | None = (seed % 2 == 0) if split == "train" else None
        for attempt in range(256):
            n1, d1 = rng.randint(n_lo, n_hi), rng.randint(d_lo, d_hi)
            n2, d2 = rng.randint(n_lo, n_hi), rng.randint(d_lo, d_hi)
            raw_num, raw_den = n1 * d2 + n2 * d1, d1 * d2
            is_red = math.gcd(raw_num, raw_den) > 1
            if want_reducible is not None and attempt < 192 and is_red != want_reducible:
                continue
            f1 = Fraction(n1, d1)
            f2 = Fraction(n2, d2)
            p1, p2 = (f1, f2) if f1 <= f2 else (f2, f1)
            canon = f"math2:{p1.numerator}/{p1.denominator}+{p2.numerator}/{p2.denominator}"
            if _split_bucket(canon) == split:
                break
        frac = f1 + f2
        prompt = f"Express {n1}/{d1} + {n2}/{d2} as a reduced fraction or integer.{think_instr}"
        answer_str = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
        c1, c2 = n1 * d2, n2 * d1
        num, den = c1 + c2, d1 * d2
        if trace_style == "verbose":
            red_step = _decompose_reduce_fraction(num, den)
            think_body = (
                f"Cross-products: {_decompose_product(n1, d2)}; {_decompose_product(n2, d1)}. "
                f"Numerator: {_decompose_add(c1, c2)}. Denominator: {_decompose_product(d1, d2)}. {red_step}"
            )
        else:
            think_body = (
                f"{n1}/{d1} + {n2}/{d2} = ({c1} + {c2})/{den} = {num}/{den}.\n"
                f"{_compact_reduce_fraction(num, den)}"
            )
        sol_text = f"The reduced value is \\boxed{{{answer_str}}}."
        answer_format = "reduced_rational"
    else:
        (a_lo, a_hi), (x_lo, x_hi), (b_lo, b_hi) = _MATH_L3_RANGES[difficulty]
        a, x, b = a_lo, 1, 3
        for _ in range(256):
            a = rng.randint(a_lo, a_hi)
            x = rng.randint(x_lo, x_hi)
            b = rng.randint(b_lo, b_hi)
            g_lin = math.gcd(a, abs(b))
            canon = f"math3:{a // g_lin}:{b // g_lin}:{x}"
            if _split_bucket(canon) == split:
                break
        rhs = a * x + b
        sign = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        prompt = f"Solve for x: {a}x {sign} = {rhs}.{think_instr}"
        answer_str = str(x)
        diff = rhs - b
        if trace_style == "verbose":
            if b > 0:
                iso_step = f"Subtract {b}: {_decompose_sub(rhs, b)}, so {a}x = {diff}."
            elif b < 0:
                iso_step = f"Add {abs(b)}: {_decompose_add(rhs, abs(b))}, so {a}x = {diff}."
            else:
                iso_step = f"{a}x = {diff}."
            think_body = f"{iso_step} {_decompose_div_check(diff, a, x)}"
        else:
            iso_expr = f"{rhs} - {b}" if b > 0 else (f"{rhs} + {abs(b)}" if b < 0 else f"{rhs}")
            think_body = f"{a}x = {iso_expr} = {diff}.\nx = {diff} / {a} = {x}."
        sol_text = f"Therefore x = \\boxed{{{answer_str}}}."
        answer_format = "integer"

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=sol_text, think=think_body)
    return Task(
        task_id=f"math_l{level}_{split}_{seed}" if difficulty == "c3" else f"math_l{level}_{difficulty}_{split}_{seed}",
        group_id=f"math_l{level}_{split}_{seed}",
        domain="math",
        prompt_turns=(user_turn,),
        private_key={
            "expected_answer": answer_str,
            "answer_format": answer_format,
            "canonical_key": canon,
            "level": level,
            "require_think": request_think,
        },
        max_new_tokens=256,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


_WORD_PROB_NAMES: tuple[str, ...] = ("Maya", "Liam", "Nora", "Owen", "Priya", "Toby", "Elena", "Sam")
_WORD_PROB_ITEMS: tuple[str, ...] = ("pencils", "markers", "stickers", "bolts", "tiles", "folders")


def make_word_problem(  # noqa: PLR0912, PLR0914, PLR0915
    seed: int,
    *,
    split: TaskSplit = "train",
    difficulty: Literal["c1", "c2", "c3"] = "c2",
) -> Task:
    """Generate a verified elementary multi-step math word problem (2-4 ops, GSM8K-style)."""
    if difficulty != "c2" and split != "train":
        raise ValueError(f"Word problem difficulty={difficulty!r} is only permitted on split='train'")
    rng = _rng_for(f"word_prob_{split}_{difficulty}", seed)
    hi_mul = {"c1": 12, "c2": 28, "c3": 55}[difficulty]
    hi_small = {"c1": 8, "c2": 14, "c3": 24}[difficulty]

    fam_name = ""
    prompt = ""
    think_body = ""
    ans = 0
    canon = ""
    for _ in range(256):
        fam = rng.randrange(6)
        name = rng.choice(_WORD_PROB_NAMES)
        item = rng.choice(_WORD_PROB_ITEMS)
        if fam == 0:
            boxes = rng.randint(4, hi_mul)
            per_box = rng.randint(3, hi_small)
            total = boxes * per_box
            sold = rng.randint(5, max(6, total - 4))
            ans = total - sold
            canon = f"wp0:{boxes}:{per_box}:{sold}"
            fam_name = "inventory_sales"
            prompt = (
                f"A store has {boxes} boxes with {per_box} {item} each. "
                f"It sells {sold} {item}. How many {item} remain? "
                "Write the final answer inside \\boxed{...}."
            )
            think_body = f"Total {item}: {_compact_product(boxes, per_box)}.\nRemaining: {total} - {sold} = {ans}."
        elif fam == 1:
            q1 = rng.randint(2, hi_small)
            p1 = rng.randint(3, hi_small)
            q2 = rng.randint(2, hi_small)
            p2 = rng.randint(2, max(4, hi_small // 2 + 2))
            c1, c2 = q1 * p1, q2 * p2
            spent = c1 + c2
            paid = ((spent // 10) + rng.randint(1, 5)) * 10
            ans = paid - spent
            canon = f"wp1:{q1}:{p1}:{q2}:{p2}:{paid}"
            fam_name = "shopping_change"
            prompt = (
                f"{name} buys {q1} notebooks at ${p1} each and {q2} pens at ${p2} each. "
                f"{name} pays with ${paid}. How many dollars in change does {name} receive? "
                "Write the final answer inside \\boxed{...}."
            )
            think_body = (
                f"Notebooks: {q1} * {p1} = {c1}. Pens: {q2} * {p2} = {c2}.\n"
                f"Total spent: {c1} + {c2} = {spent}.\nChange: {paid} - {spent} = {ans}."
            )
        elif fam == 2:
            r1 = rng.randint(4, hi_mul)
            h1 = rng.randint(2, 7)
            r2 = rng.randint(3, hi_mul)
            h2 = rng.randint(2, 6)
            p1_v, p2_v = r1 * h1, r2 * h2
            ans = p1_v + p2_v
            canon = f"wp2:{r1}:{h1}:{r2}:{h2}"
            fam_name = "two_phase_rate"
            prompt = (
                f"A workshop makes {r1} parts per hour for {h1} hours, then makes {r2} parts per hour for {h2} hours. "
                "How many parts does it make in total? Write the final answer inside \\boxed{...}."
            )
            think_body = (
                f"Phase 1: {_compact_product(r1, h1)}.\n"
                f"Phase 2: {_compact_product(r2, h2)}.\n"
                f"Total: {p1_v} + {p2_v} = {ans}."
            )
        elif fam == 3:
            box_size = rng.randint(4, 12)
            full_boxes = rng.randint(3, hi_small)
            kept = rng.randint(4, 24)
            per_tray = rng.randint(4, hi_small)
            total_needed = full_boxes * box_size + kept
            batches = (total_needed + per_tray - 1) // per_tray
            baked = batches * per_tray
            rem = baked - kept
            ans = rem // box_size
            canon = f"wp3:{batches}:{per_tray}:{kept}:{box_size}"
            fam_name = "pack_boxes"
            prompt = (
                f"A bakery bakes {batches} trays of {per_tray} muffins, sets aside {kept} muffins, "
                f"and packs the rest into boxes of {box_size}. How many full boxes can it pack? "
                "Write the final answer inside \\boxed{...}."
            )
            think_body = (
                f"Baked: {_compact_product(batches, per_tray)}.\n"
                f"Left to pack: {baked} - {kept} = {rem}.\n"
                f"Full boxes: {rem} // {box_size} = {ans}."
            )
        elif fam == 4:
            weekly = rng.randint(5, hi_mul)
            weeks = rng.randint(3, 9)
            bonus = rng.randint(10, 45)
            saved = weekly * weeks + bonus
            short = rng.randint(10, 75)
            goal = saved + short
            ans = short
            canon = f"wp4:{weekly}:{weeks}:{bonus}:{goal}"
            fam_name = "savings_goal"
            prompt = (
                f"{name} saves ${weekly} per week for {weeks} weeks and receives a ${bonus} gift. "
                f"If the bicycle costs ${goal}, how many more dollars does {name} need? "
                "Write the final answer inside \\boxed{...}."
            )
            think_body = (
                f"Weekly savings: {_compact_product(weekly, weeks)}.\n"
                f"Total saved: {weekly * weeks} + {bonus} = {saved}.\n"
                f"Still needed: {goal} - {saved} = {ans}."
            )
        else:
            red = rng.randint(4, hi_mul)
            mult = rng.randint(2, 4)
            blue = red * mult
            diff = rng.randint(2, max(3, blue - 3))
            green = blue - diff
            ans = red + blue + green
            canon = f"wp5:{red}:{mult}:{diff}"
            fam_name = "marble_ratios"
            prompt = (
                f"A jar holds {red} red marbles, {mult} times as many blue marbles as red, "
                f"and {diff} fewer green marbles than blue. How many marbles are in the jar in total? "
                "Write the final answer inside \\boxed{...}."
            )
            think_body = (
                f"Blue: {red} * {mult} = {blue}. Green: {blue} - {diff} = {green}.\n"
                f"Total: {red} + {blue} + {green} = {ans}."
            )
        if _split_bucket(canon) == split:
            break

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=f"The answer is \\boxed{{{ans}}}.", think=think_body)
    return Task(
        task_id=f"word_prob_{fam_name}_{split}_{seed}",
        group_id=canon,
        domain="math",
        prompt_turns=(user_turn,),
        private_key={
            "expected_answer": str(ans),
            "answer_format": "integer",
            "canonical_key": canon,
            "math_kind": "word_problem",
            "family": fam_name,
            "difficulty": difficulty,
            "require_think": False,
        },
        max_new_tokens=256,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


def _make_unique_panel(  # noqa: PLR0913
    ns_base: int,
    seed: int,
    count: int,
    make_candidate: Callable[[int, int], Task],
    *,
    split: TaskSplit,
    max_attempts: int,
    label: str,
) -> list[Task]:
    """Generate `count` deterministic tasks with strictly unique `canonical_key` values."""
    tasks: list[Task] = []
    seen_canon: set[str] = set()
    for i in range(count):
        base_seed = ns_base + seed * 10_000 + i
        chosen: Task | None = None
        for attempt in range(max_attempts):
            cand = make_candidate(base_seed + attempt * 10_000_000, i)
            canon = str(cand.private_key["canonical_key"])
            if canon not in seen_canon:
                seen_canon.add(canon)
                chosen = cand
                break
        if chosen is None:  # pragma: no cover - parameter pools vastly exceed panel sizes
            raise ValueError(f"Exhausted unique {label} candidates at split={split!r}, index={i}")
        tasks.append(chosen)
    return tasks


def make_unique_math_panel(
    ns_base: int,
    seed: int,
    count: int,
    *,
    split: TaskSplit,
) -> list[Task]:
    """Generate `count` deterministic math tasks with strictly unique `canonical_key` values."""
    return _make_unique_panel(
        ns_base,
        seed,
        count,
        lambda cand_seed, idx: make_math(cand_seed, level=(idx % 3) + 1, split=split),
        split=split,
        max_attempts=256,
        label="math",
    )


# ---------------------------------------------------------------------------
# Multi-language pure-function Code generator (pretested + symmetric mutations)
# ---------------------------------------------------------------------------

_CODE_LANG_HEADERS: dict[str, str] = {
    "python": "Write a Python function `solve(nums: list[int]) -> int`",
    "javascript": "Write a pure JavaScript function `solve(nums)`",
    "typescript": "Write a pure TypeScript function `solve(nums: number[]): number`",
    "java": "Write a Java method `static int solve(int[] nums)`",
    "cpp": "Write a C++ function `int solve(const std::vector<int>& nums)`",
    "go": "Write a Go function `func solve(nums []int) int`",
    "rust": "Write a Rust function `pub fn solve(nums: &[i64]) -> i64`",
    "sql": "Write a SQL query selecting `ans` from table `items(val)`",
}


def _render_lang_code(  # noqa: PLR0911, PLR0913, PLR0917
    lang: str,
    variant: int,
    k: int,
    aux: int,
    lo_op: str,
    hi_op: str,
    lo_sym: str,
) -> str:
    cap = k + aux
    if lang == "python":
        if variant == 0:
            return f"def solve(nums: list[int]) -> int:\n    return sum(x for x in nums if {k} {lo_sym} x {hi_op} {cap})\n"
        if variant == 1:
            return f"def solve(nums: list[int]) -> int:\n    return sum(x * {aux} for x in nums if x {lo_op} {k})\n"
        if variant == 2:
            return f"def solve(nums: list[int]) -> int:\n    return sum(1 for x in nums if {k} {lo_sym} x {hi_op} {cap})\n"
        if variant == 3:
            return f"def solve(nums: list[int]) -> int:\n    return sum(x + {aux} for x in nums if x {lo_op} {k})\n"
        if variant == 4:
            return f"def solve(nums: list[int]) -> int:\n    return sum(x - {aux} for x in nums if x {lo_op} {k})\n"
        return f"def solve(nums: list[int]) -> int:\n    return sum(x for x in nums if x {lo_op} {k} and x % {aux} != 0)\n"
    if lang in {"javascript", "typescript"}:
        sig = (
            "function solve(nums)"
            if lang == "javascript"
            else "export function solve(nums: number[]): number"
        )
        bodies = (
            f"nums.filter((x) => x {lo_op} {k} && x {hi_op} {cap}).reduce((a, b) => a + b, 0)",
            f"nums.filter((x) => x {lo_op} {k}).reduce((a, b) => a + b * {aux}, 0)",
            f"nums.filter((x) => x {lo_op} {k} && x {hi_op} {cap}).length",
            f"nums.filter((x) => x {lo_op} {k}).reduce((a, b) => a + (b + {aux}), 0)",
            f"nums.filter((x) => x {lo_op} {k}).reduce((a, b) => a + (b - {aux}), 0)",
            f"nums.filter((x) => x {lo_op} {k} && x % {aux} !== 0).reduce((a, b) => a + b, 0)",
        )
        return f"{sig} {{ return {bodies[variant]}; }}\n"
    if lang in {"java", "cpp"}:
        sig = "static int solve(int[] nums)" if lang == "java" else "int solve(const std::vector<int>& nums)"
        loop = "for (int x : nums)"
        bodies = (
            f"int s = 0; {loop} if (x {lo_op} {k} && x {hi_op} {cap}) s += x; return s;",
            f"int s = 0; {loop} if (x {lo_op} {k}) s += x * {aux}; return s;",
            f"int c = 0; {loop} if (x {lo_op} {k} && x {hi_op} {cap}) c++; return c;",
            f"int s = 0; {loop} if (x {lo_op} {k}) s += x + {aux}; return s;",
            f"int s = 0; {loop} if (x {lo_op} {k}) s += x - {aux}; return s;",
            f"int s = 0; {loop} if (x {lo_op} {k} && x % {aux} != 0) s += x; return s;",
        )
        return f"{sig} {{ {bodies[variant]} }}\n"
    if lang == "go":
        bodies = (
            f"s := 0; for _, x := range nums {{ if x {lo_op} {k} && x {hi_op} {cap} {{ s += x }} }}; return s",
            f"s := 0; for _, x := range nums {{ if x {lo_op} {k} {{ s += x * {aux} }} }}; return s",
            f"c := 0; for _, x := range nums {{ if x {lo_op} {k} && x {hi_op} {cap} {{ c++ }} }}; return c",
            f"s := 0; for _, x := range nums {{ if x {lo_op} {k} {{ s += x + {aux} }} }}; return s",
            f"s := 0; for _, x := range nums {{ if x {lo_op} {k} {{ s += x - {aux} }} }}; return s",
            f"s := 0; for _, x := range nums {{ if x {lo_op} {k} && x % {aux} != 0 {{ s += x }} }}; return s",
        )
        return f"func solve(nums []int) int {{ {bodies[variant]} }}\n"
    if lang == "rust":
        bodies = (
            f"nums.iter().copied().filter(|&x| x {lo_op} {k} && x {hi_op} {cap}).sum()",
            f"nums.iter().copied().filter(|&x| x {lo_op} {k}).map(|x| x * {aux}).sum()",
            f"nums.iter().copied().filter(|&x| x {lo_op} {k} && x {hi_op} {cap}).count() as i64",
            f"nums.iter().copied().filter(|&x| x {lo_op} {k}).map(|x| x + {aux}).sum()",
            f"nums.iter().copied().filter(|&x| x {lo_op} {k}).map(|x| x - {aux}).sum()",
            f"nums.iter().copied().filter(|&x| x {lo_op} {k} && x % {aux} != 0).sum()",
        )
        return f"pub fn solve(nums: &[i64]) -> i64 {{ {bodies[variant]} }}\n"
    sql_bodies = (
        f"SELECT COALESCE(SUM(val), 0) AS ans FROM items WHERE val {lo_op} {k} AND val {hi_op} {cap};",
        f"SELECT COALESCE(SUM(val * {aux}), 0) AS ans FROM items WHERE val {lo_op} {k};",
        f"SELECT COUNT(*) AS ans FROM items WHERE val {lo_op} {k} AND val {hi_op} {cap};",
        f"SELECT COALESCE(SUM(val + {aux}), 0) AS ans FROM items WHERE val {lo_op} {k};",
        f"SELECT COALESCE(SUM(val - {aux}), 0) AS ans FROM items WHERE val {lo_op} {k};",
        f"SELECT COALESCE(SUM(val), 0) AS ans FROM items WHERE val {lo_op} {k} AND MOD(val, {aux}) <> 0;",
    )
    return sql_bodies[variant] + "\n"


def _build_code_variant(  # noqa: PLR0912, PLR0913, PLR0914, PLR0917
    lang: str,
    variant: int,
    k: int,
    aux: int,
    flip_op: bool,  # noqa: FBT001
    rng: random.Random,
) -> tuple[str, str, str, list[list[int]], Callable[[list[int]], int], Callable[[list[int]], int]]:
    """Build one verified multi-language task variant with boundary tests and non-equivalent mutation."""
    lo_op = ">=" if flip_op else ">"
    wrong_lo_op = ">" if flip_op else ">="
    lo_sym = "<=" if flip_op else "<"
    wrong_lo_sym = "<" if flip_op else "<="
    hi_op = "<" if flip_op else "<="
    cap = k + aux
    header = _CODE_LANG_HEADERS[lang]
    golden = _render_lang_code(lang, variant, k, aux, lo_op, hi_op, lo_sym)
    wrong = _render_lang_code(lang, variant, k, aux, wrong_lo_op, hi_op, wrong_lo_sym)

    if variant == 0:
        prompt = f"{header} returning the sum of elements `x` with `{k} {lo_sym} x {hi_op} {cap}`."
        def g_fn(xs: list[int]) -> int:
            return sum(x for x in xs if (k <= x < cap if flip_op else k < x <= cap))
        def w_fn(xs: list[int]) -> int:
            return sum(x for x in xs if (k < x < cap if flip_op else k <= x <= cap))
        raw_inputs = [
            [],
            [k - 1, k, k + 1],
            [cap - 1, cap, cap + 1],
            [k - 2, k, cap, cap + 3],
            [rng.randint(k - 5, cap + 5) for _ in range(6)],
        ]
    elif variant == 1:
        rel_txt = f"greater than or equal to {k}" if flip_op else f"strictly greater than {k}"
        prompt = f"{header} returning `{aux}` times the sum of elements {rel_txt}."
        def g_fn(xs: list[int]) -> int:
            return sum(x * aux for x in xs if (x >= k if flip_op else x > k))
        def w_fn(xs: list[int]) -> int:
            return sum(x * aux for x in xs if (x > k if flip_op else x >= k))
        raw_inputs = [
            [],
            [k - 1, k, k + 1],
            [k - 3, k, k + 4],
            [k - 5, k - 2],
            [rng.randint(k - 8, k + 12) for _ in range(6)],
        ]
    elif variant == 2:
        prompt = f"{header} returning the count of elements `x` with `{k} {lo_sym} x {hi_op} {cap}`."
        def g_fn(xs: list[int]) -> int:
            return sum(1 for x in xs if (k <= x < cap if flip_op else k < x <= cap))
        def w_fn(xs: list[int]) -> int:
            return sum(1 for x in xs if (k < x < cap if flip_op else k <= x <= cap))
        raw_inputs = [
            [],
            [k - 1, k, k + 1],
            [cap - 1, cap, cap + 1],
            [k - 2, k, cap, cap + 5],
            [rng.randint(k - 5, cap + 5) for _ in range(6)],
        ]
    elif variant == 3:
        prompt = f"{header} returning the sum of `(x + {aux})` over all elements `x {lo_op} {k}`."
        def g_fn(xs: list[int]) -> int:
            return sum(x + aux for x in xs if (x >= k if flip_op else x > k))
        def w_fn(xs: list[int]) -> int:
            return sum(x + aux for x in xs if (x > k if flip_op else x >= k))
        raw_inputs = [
            [],
            [k - 1, k, k + 1],
            [k - 2, k, k + 5],
            [k - 7],
            [rng.randint(k - 8, k + 12) for _ in range(6)],
        ]
    elif variant == 4:
        prompt = f"{header} returning the sum of `(x - {aux})` over all elements `x {lo_op} {k}`."
        def g_fn(xs: list[int]) -> int:
            return sum(x - aux for x in xs if (x >= k if flip_op else x > k))
        def w_fn(xs: list[int]) -> int:
            return sum(x - aux for x in xs if (x > k if flip_op else x >= k))
        raw_inputs = [
            [],
            [k - 1, k, k + 1],
            [k - 2, k, k + 5],
            [k - 7],
            [rng.randint(k - 8, k + 12) for _ in range(6)],
        ]
    else:
        prompt = f"{header} returning the sum of elements `x {lo_op} {k}` that are not divisible by {aux}."
        def g_fn(xs: list[int]) -> int:
            return sum(x for x in xs if (x >= k if flip_op else x > k) and x % aux != 0)
        def w_fn(xs: list[int]) -> int:
            return sum(x for x in xs if (x > k if flip_op else x >= k) and x % aux != 0)
        mult_above = k + (aux - (k % aux))
        raw_inputs = [
            [],
            [k - 1, k, k + 1],
            [k, mult_above, mult_above + 1],
            [k - aux, k, k + aux],
            [rng.randint(k - 8, k + aux + 8) for _ in range(6)],
        ]
    return golden, wrong, prompt, raw_inputs, g_fn, w_fn


def make_code(  # noqa: PLR0912, PLR0914
    seed: int,
    language: str = "python",
    *,
    split: TaskSplit = "train",
) -> Task:
    """Generate a split-partitioned pure-function coding task with pretested non-equivalent mutation."""
    lang = language.lower()
    if lang not in _CODE_LANG_HEADERS:
        raise ValueError(f"Unsupported code language {language!r}; expected {sorted(_CODE_LANG_HEADERS)}")
    rng = _rng_for(f"code_{lang}_{split}", seed)
    canon = ""
    golden = ""
    wrong = ""
    prompt = ""
    cases: list[JsonValue] = []
    for _ in range(512):
        variant = rng.randint(0, 5)
        k = rng.randint(-200, 500)
        aux = rng.randint(2, 97) if variant in {1, 3, 4, 5} else rng.randint(2, 50)
        flip_op = rng.random() < 0.5
        # Reject zero-contribution / equivalent boundary cases (e.g. k==0 for sum(x), k+aux==0, k-aux==0, or k%aux==0!).
        if variant in {0, 1} and k == 0:
            continue
        if variant == 3 and k + aux == 0:
            continue
        if variant == 4 and k - aux == 0:
            continue
        if variant == 5 and (k == 0 or k % aux == 0):
            continue
        # Canonicalize equivalent integer predicates to inclusive integer bounds BEFORE split routing!
        lo_incl = k if flip_op else k + 1
        if variant in {0, 2}:
            hi_incl = (k + aux - 1) if flip_op else (k + aux)
            canon = f"{lang}:v{variant}:{lo_incl}:{hi_incl}"
        else:
            canon = f"{lang}:v{variant}:{lo_incl}:{aux}"
        if _split_bucket(canon) != split:
            continue
        golden, wrong, prompt, raw_inputs, g_fn, w_fn = _build_code_variant(
            lang, variant, k, aux, flip_op, rng
        )
        # Pretest golden and require an explicit counterexample where wrong != golden!
        if not any(g_fn(a) != w_fn(a) for a in raw_inputs):
            continue
        cases = [{"args": [list(a)], "expected": g_fn(a)} for a in raw_inputs]
        break
    if not cases:  # pragma: no cover - unreachable with 512 draws
        raise RuntimeError(f"Failed to generate verified non-equivalent {lang} code task")

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=f"```{lang}\n{golden}```")
    return Task(
        task_id=f"code_{lang}_{split}_{seed}",
        group_id=f"code_{lang}_{split}_{seed}",
        domain="code",
        prompt_turns=(user_turn,),
        private_key={
            "language": lang,
            "function_name": "solve",
            "cases": cases,
            "golden_solution": golden,
            "wrong_mutation": wrong,
            "canonical_key": canon,
        },
        max_new_tokens=256,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


# ---------------------------------------------------------------------------
# Long-Context Grounding generator (split-partitioned, NO EOD inside prompt!)
# ---------------------------------------------------------------------------

_GROUNDED_NAMES = (
    "Nadia Okafor",
    "David Chen",
    "Elena Ruiz",
    "Samuel Park",
    "Priya Nair",
    "Tomas Novak",
    "Hannah Abbott",
    "Marcus Vance",
)
_GROUNDED_PROJECTS = (
    "Aurora",
    "Helios",
    "Boreal",
    "Vesper",
    "Kestrel",
    "Solstice",
    "Meridian",
    "Zenith",
)
_GROUNDED_CITIES = (
    "Seattle",
    "Denver",
    "Austin",
    "Boston",
    "Chicago",
    "Atlanta",
    "Portland",
    "Phoenix",
)


def make_grounded(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    seed: int,
    tok: Tokenizer,
    budget: int,
    *,
    variant: GroundedVariant = "normal",
    split: TaskSplit = "train",
    train_easy: bool = False,
    trace_style: TraceStyle = "compact",
) -> Task:
    """Generate a split-partitioned multi-document grounding task (strictly zero EOD in prompt)."""
    if budget < 256:
        raise ValueError(f"Grounding budget must be >= 256 tokens, got {budget}")
    if train_easy and split != "train":
        raise ValueError("train_easy is only permitted on split='train'")
    rng = _rng_for(f"grounded_{split}_easy" if train_easy else f"grounded_{split}", seed)
    lead = _GROUNDED_NAMES[0]
    distractor_lead = _GROUNDED_NAMES[1]
    project = _GROUNDED_PROJECTS[0]
    city_a, city_b = _GROUNDED_CITIES[0], _GROUNDED_CITIES[1]
    base_cost = 10 if train_easy else 120
    swap_cost = 25 if train_easy else 150
    units = 2 if train_easy else 3
    canon = ""
    for _ in range(256):
        lead = rng.choice(_GROUNDED_NAMES)
        distractor_lead = rng.choice([n for n in _GROUNDED_NAMES if n != lead])
        project = rng.choice(_GROUNDED_PROJECTS)
        city_a, city_b = rng.sample(_GROUNDED_CITIES, 2)
        if train_easy:
            base_cost = rng.randint(10, 99)
            swap_cost = base_cost + rng.randint(5, 35)
            units = rng.randint(2, 9)
        else:
            base_cost = rng.randint(120, 980)
            swap_cost = base_cost + rng.randint(15, 115)
            units = rng.randint(3, 19)
        canon = f"grounded:{lead}:{project}:{city_a}:{base_cost}:{units}"
        if _split_bucket(canon) == split:
            break
    active_cost = swap_cost if variant == "swapped" else base_cost
    # Sample foil price INDEPENDENTLY (never an offset from base_cost!) and reject accidental equality.
    foil_lo, foil_hi = (10, 140) if train_easy else (120, 1100)
    foil_cost = rng.randint(foil_lo, foil_hi)
    while foil_cost in {base_cost, swap_cost}:
        foil_cost = rng.randint(foil_lo, foil_hi)
    total = active_cost * units

    facts: list[tuple[str, str]] = [
        ("fact_assign", f"Project {project} is assigned to lead {lead} at hub {city_a}."),
        ("fact_order", f"Hub {city_a} authorized {units} units for Project {project}."),
        ("fact_price", f"Current unit cost for Project {project} at hub {city_a} is {active_cost} credits."),
    ]
    distractor = (
        "distractor",
        f"Legacy memo: Project {project} previously listed {distractor_lead} at hub {city_b} "
        + f"with deprecated unit cost {foil_cost} credits (superseded).",
    )
    if variant == "missing":
        facts = facts[:2]

    docs: list[tuple[str, str]] = [*facts, distractor]
    rng_pos = _rng_for("grounded_reorder" if variant == "reordered" else "grounded_order", seed)
    rng_pos.shuffle(docs)

    question = (
        f"Using only the active records above, compute the total credit cost (units * unit cost) "
        f"for Project {project} led by {lead} at hub {city_a}. "
        'Reply with JSON: {"answer": <int or "INSUFFICIENT_EVIDENCE">, "evidence_ids": [<DOC IDs>]}.'
    )
    # Build filler documents in O(N) time to scale cleanly to short / 4K / 8K budgets!
    target_prompt_tokens = max(128, int(budget * 0.72))
    max_prompt_tokens = max(128, budget - 96)
    base_str = "\n".join(f"[DOC-{i + 1:03d}] {text}" for i, (_, text) in enumerate(docs)) + "\n\n" + question
    est_tokens = len(encode_literal(tok, base_str))
    filler_idx = 0
    max_fillers = max(64, budget // 12)
    while filler_idx < max_fillers and est_tokens < target_prompt_tokens:
        filler_proj = _GROUNDED_PROJECTS[(seed + filler_idx) % len(_GROUNDED_PROJECTS)]
        filler_city = _GROUNDED_CITIES[(seed + filler_idx * 3) % len(_GROUNDED_CITIES)]
        filler_text = (
            f"Archive note {filler_idx + 1}: Routine audit for auxiliary depot {filler_city} "
            f"reference {filler_proj}-{100 + filler_idx} recorded batch balance {40 + filler_idx * 7} "
            f"and status nominal under inspection cycle {2020 + (filler_idx % 6)}."
        )
        add_toks = len(encode_literal(tok, f"\n[DOC-999] {filler_text}"))
        if est_tokens + add_toks > max_prompt_tokens:
            break
        insert_pos = (filler_idx * 2 + 1) % (len(docs) + 1)
        docs.insert(insert_pos, (f"filler_{filler_idx}", filler_text))
        est_tokens += add_toks
        filler_idx += 1

    # Assign non-fixed randomized document IDs across the final shuffled document list.
    rng_ids = _rng_for("grounded_docids", seed)
    doc_nums = list(range(10, 10 + len(docs) + 12))
    rng_ids.shuffle(doc_nums)
    doc_labels = [f"DOC-{doc_nums[i]:02d}" for i in range(len(docs))]
    evidence_ids: list[JsonValue] = [
        doc_labels[i] for i, (tag, _) in enumerate(docs) if tag.startswith("fact_")
    ]
    prompt_body = "\n".join(f"[{doc_labels[i]}] {text}" for i, (_, text) in enumerate(docs)) + "\n\n" + question
    insufficient = variant == "missing"
    expected_answer: JsonValue = "INSUFFICIENT_EVIDENCE" if insufficient else total
    expected_evidence: list[JsonValue] = [] if insufficient else evidence_ids
    ref_json = json.dumps(
        {"answer": expected_answer, "evidence_ids": expected_evidence},
        separators=(",", ":"),
    )
    user_turn = ChatTurn(role="user", content=prompt_body)
    if insufficient:
        asst_turn = ChatTurn(role="assistant", content=ref_json)
    else:
        ev_str = ", ".join(str(x) for x in evidence_ids)
        if trace_style == "verbose":
            g_think = (
                f"Active records for Project {project} at hub {city_a} (lead {lead}): "
                f"{ev_str} give units = {units}, unit_cost = {active_cost}. "
                f"{_decompose_product(active_cost, units)}. Total = {total}."
            )
        else:
            g_think = f"{ev_str} establish {units} units at {active_cost} each.\n{_compact_product(units, active_cost)}."
        asst_turn = ChatTurn(role="assistant", content=ref_json, think=g_think)
    return Task(
        task_id=f"grounded_{split}_{seed}_{budget}_{variant}",
        group_id=f"grounded_{split}_{seed}_{budget}",
        domain="grounded",
        prompt_turns=(user_turn,),
        private_key={
            "answer": expected_answer,
            "evidence_ids": expected_evidence,
            "insufficient": insufficient,
            "variant": variant,
            "canonical_key": canon,
        },
        max_new_tokens=256,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


# ---------------------------------------------------------------------------
# Stateful multi-turn Tool World simulator (`POST_TRAINING.md` §4, 4..8 turns)
# ---------------------------------------------------------------------------

_SIM_TOOLS_BASE: tuple[ToolDeclaration, ...] = (
    ToolDeclaration(
        name="lookup_inventory",
        description="Check SKU stock, unit price, and primary/backup warehouses.",
        parameters={
            "type": "object",
            "properties": {"sku": {"type": "string"}},
            "required": ["sku"],
        },
    ),
    ToolDeclaration(
        name="check_warehouse",
        description="Check whether a warehouse is online and its handling fee.",
        parameters={
            "type": "object",
            "properties": {"warehouse": {"type": "string"}},
            "required": ["warehouse"],
        },
    ),
    ToolDeclaration(
        name="quote_shipment",
        description="Compute shipping cost from an online warehouse for a given quantity.",
        parameters={
            "type": "object",
            "properties": {
                "warehouse": {"type": "string"},
                "quantity": {"type": "integer"},
            },
            "required": ["warehouse", "quantity"],
        },
    ),
)

_SIM_TOOLS_TARIFF: tuple[ToolDeclaration, ...] = (
    *_SIM_TOOLS_BASE,
    ToolDeclaration(
        name="check_tariff",
        description="Check regional tariff surcharge for a SKU at an online warehouse.",
        parameters={
            "type": "object",
            "properties": {
                "sku": {"type": "string"},
                "warehouse": {"type": "string"},
            },
            "required": ["sku", "warehouse"],
        },
    ),
)

_SIM_TOOLS_EXTENDED: tuple[ToolDeclaration, ...] = (
    *_SIM_TOOLS_TARIFF,
    ToolDeclaration(
        name="verify_carrier",
        description="Verify carrier availability and carrier fee for a shipment quote.",
        parameters={
            "type": "object",
            "properties": {
                "warehouse": {"type": "string"},
                "quantity": {"type": "integer"},
            },
            "required": ["warehouse", "quantity"],
        },
    ),
)


@dataclass(frozen=True, slots=True)
class ToolWorldState:
    """Immutable state of one multi-turn tool environment episode (4 to 8 sequential tool calls)."""

    world_id: str
    sku: str
    quantity: int
    budget_limit: int
    unit_price: int
    primary_warehouse: str
    backup_warehouse: str
    backup_handling_fee: int
    shipping_per_unit: int
    tools: tuple[ToolDeclaration, ...]
    expected_final_total: int
    within_budget: bool
    transitions_done: tuple[str, ...] = ()
    used_call_ids: frozenset[str] = frozenset()
    max_turns: int = 4
    offline_warehouses: tuple[str, ...] = ()
    tariff_fee: int = 0
    carrier_fee: int = 0
    catalog_context: str = ""
    canonical_key: str = ""

    def required_call_sequence(self) -> tuple[tuple[str, str, dict[str, JsonValue]], ...]:
        """Return the exact ordered `(transition_tag, tool_name, args)` chain for this world."""
        seq: list[tuple[str, str, dict[str, JsonValue]]] = [
            ("lookup_inventory", "lookup_inventory", {"sku": self.sku}),
            ("check_warehouse_primary", "check_warehouse", {"warehouse": self.primary_warehouse}),
        ]
        for idx, wh in enumerate(self.offline_warehouses):
            seq.append((f"check_warehouse_offline_{idx}", "check_warehouse", {"warehouse": wh}))
        seq.append(("check_warehouse_backup", "check_warehouse", {"warehouse": self.backup_warehouse}))
        if self.max_turns >= 6:
            seq.append(("check_tariff", "check_tariff", {"sku": self.sku, "warehouse": self.backup_warehouse}))
        seq.append(
            ("quote_shipment", "quote_shipment", {"warehouse": self.backup_warehouse, "quantity": self.quantity})
        )
        if self.max_turns >= 7:
            seq.append(
                ("verify_carrier", "verify_carrier", {"warehouse": self.backup_warehouse, "quantity": self.quantity})
            )
        return tuple(seq)

    def to_task(self) -> Task:
        """Expose only the public system+user prompt turns derived directly from `required_call_sequence()`."""
        return _world_to_task(self, self.required_call_sequence())


def _world_to_task(
    world: ToolWorldState,
    seq: tuple[tuple[str, str, dict[str, JsonValue]], ...],
) -> Task:
    req_trans: list[JsonValue] = [tag for tag, _, _ in seq]
    parts_sys: list[str] = []
    parts_user: list[str] = []
    if world.max_turns >= 6:
        parts_sys.append("check regional tariffs")
        parts_user.append("tariff")
    if world.max_turns >= 7:
        parts_sys.append("verify carrier fees")
        parts_user.append("carrier")
    extra_sys = f" Also {' and '.join(parts_sys)} before reporting the total." if parts_sys else ""
    extra_user = f", include {' and '.join(parts_user)} surcharges" if parts_user else ""
    sys_turn = ChatTurn(
        role="system",
        content=(
            "Use the declared tools to verify inventory, warehouse availability, and shipping "
            f"before reporting the exact final total cost and budget status.{extra_sys}"
        ),
        tools=world.tools,
    )
    prefix_ctx = f"{world.catalog_context}\n\n" if world.catalog_context else ""
    user_turn = ChatTurn(
        role="user",
        content=(
            f"{prefix_ctx}Order {world.quantity} units of {world.sku}. Our total budget limit is "
            f"{world.budget_limit} credits. Check inventory, verify warehouse availability "
            "(follow fallback warehouses if any are offline), get a shipment quote"
            f"{extra_user}, and "
            'reply with JSON {"total_cost": <int>, "within_budget": <bool>, "warehouse": <str>}.'
        ),
    )
    return Task(
        task_id=world.world_id,
        group_id=world.world_id,
        domain="tools",
        prompt_turns=(sys_turn, user_turn),
        private_key={
            "expected_total": world.expected_final_total,
            "within_budget": world.within_budget,
            "expected_warehouse": world.backup_warehouse,
            "required_transitions": req_trans,
            "canonical_key": world.canonical_key,
        },
        max_new_tokens=160,
    )


def make_tool_world(  # noqa: PLR0913, PLR0914
    seed: int,
    turns: int = 4,
    *,
    split: TaskSplit = "train",
    tok: Tokenizer | None = None,
    context_budget: int = 0,
    train_easy: bool = False,
) -> ToolWorldState:
    """Construct a split-partitioned stateful 4-to-8 turn warehouse recovery tool world."""
    if not 4 <= turns <= 8:
        raise ValueError(f"Tool world turns must be in 4..8, got {turns}")
    if train_easy and split != "train":
        raise ValueError("train_easy is only permitted on split='train'")
    rng = _rng_for(f"tool_world_{turns}_{split}_easy" if train_easy else f"tool_world_{turns}_{split}", seed)
    warehouses_pool = ["west", "central", "east", "north", "south", "pacific"]
    sku = "SKU-100"
    quantity = 2 if train_easy else 4
    unit_price = 5 if train_easy else 8
    primary = "west"
    backup = "east"
    extra_offline: tuple[str, ...] = ()
    handling_fee = 5 if train_easy else 10
    ship_per_unit = 1 if train_easy else 2
    tariff_fee = 0
    carrier_fee = 0
    canon = ""

    # Determine how many extra offline warehouses to chain to hit exact `turns` sequential calls:
    # base (4) = lookup + primary + backup + quote;
    # turns=5 -> +1 extra offline; turns=6 -> +1 extra offline + tariff;
    # turns=7 -> +1 extra offline + tariff + carrier; turns=8 -> +2 extra offline + tariff + carrier.
    n_extra_offline = {4: 0, 5: 1, 6: 1, 7: 1, 8: 2}[turns]

    for _ in range(256):
        sku = f"SKU-{rng.randint(100, 9999)}"
        if train_easy:
            quantity = rng.randint(2, 9)
            unit_price = rng.randint(3, 20)
            handling_fee = rng.randint(5, 20)
            ship_per_unit = rng.randint(1, 5)
            tariff_fee = rng.randint(3, 12) if turns >= 6 else 0
            carrier_fee = rng.randint(3, 10) if turns >= 7 else 0
        else:
            quantity = rng.randint(4, 25)
            unit_price = rng.randint(8, 45)
            handling_fee = rng.randint(10, 45)
            ship_per_unit = rng.randint(2, 9)
            tariff_fee = rng.randint(5, 25) if turns >= 6 else 0
            carrier_fee = rng.randint(4, 20) if turns >= 7 else 0
        picked = rng.sample(warehouses_pool, 2 + n_extra_offline)
        primary = picked[0]
        extra_offline = tuple(picked[1 : 1 + n_extra_offline])
        backup = picked[-1]
        canon = f"tool:{turns}:{sku}:{quantity}:{unit_price}:{primary}:{backup}:{handling_fee}:{ship_per_unit}"
        if _split_bucket(canon) == split:
            break

    total = quantity * (unit_price + ship_per_unit) + handling_fee + tariff_fee + carrier_fee
    budget_limit = total + (rng.randint(10, 60) if rng.random() < 0.5 else -rng.randint(10, 40))

    # Optional long-context operations catalog for 4K / 8K Max tool-world training and evaluation.
    catalog_context = ""
    if context_budget >= 1024 and tok is not None:
        target_ctx = max(512, int(context_budget * 0.60))
        lines: list[str] = []
        est = 0
        idx = 0
        while est < target_ctx and idx < 400:
            aux_sku = f"SKU-AUX-{1000 + (seed + idx) % 8999}"
            aux_wh = warehouses_pool[(seed + idx) % len(warehouses_pool)]
            line = (
                f"[CATALOG-{idx + 1:03d}] Auxiliary item {aux_sku} routed via depot {aux_wh} "
                f"archive rate {12 + (idx % 19)} credits/unit under logistics notice {2021 + (idx % 5)}."
            )
            est += len(encode_literal(tok, line + "\n"))
            lines.append(line)
            idx += 1
        catalog_context = "\n".join(lines)

    return ToolWorldState(
        world_id=f"tool_world_{turns}_{split}_{seed}",
        sku=sku,
        quantity=quantity,
        budget_limit=budget_limit,
        unit_price=unit_price,
        primary_warehouse=primary,
        backup_warehouse=backup,
        backup_handling_fee=handling_fee,
        shipping_per_unit=ship_per_unit,
        tools=(
            _SIM_TOOLS_EXTENDED
            if turns >= 7
            else (_SIM_TOOLS_TARIFF if turns == 6 else _SIM_TOOLS_BASE)
        ),
        expected_final_total=total,
        within_budget=total <= budget_limit,
        max_turns=turns,
        offline_warehouses=extra_offline,
        tariff_fee=tariff_fee,
        carrier_fee=carrier_fee,
        catalog_context=catalog_context,
        canonical_key=canon,
    )


def _exec_single_tool(  # noqa: PLR0911
    world: ToolWorldState,
    call: ToolCall,
    transitions: list[str],
) -> JsonValue:
    if call.name == "lookup_inventory":
        sku = call.arguments.get("sku")
        if sku != world.sku:
            return {"error": f"unknown sku {sku!r}"}
        transitions.append("lookup_inventory")
        resp: dict[str, JsonValue] = {
            "sku": world.sku,
            "unit_price": world.unit_price,
            "stock": world.quantity + 50,
            "primary_warehouse": world.primary_warehouse,
            "backup_warehouse": world.backup_warehouse,
        }
        if world.offline_warehouses:
            resp["fallback_chain"] = [world.primary_warehouse, *world.offline_warehouses, world.backup_warehouse]
        return resp
    if call.name == "check_warehouse":
        wh = call.arguments.get("warehouse")
        if wh == world.primary_warehouse:
            transitions.append("check_warehouse_primary")
            nxt = world.offline_warehouses[0] if world.offline_warehouses else world.backup_warehouse
            return {"warehouse": wh, "status": "offline", "error": "warehouse_maintenance", "next_fallback": nxt}
        for idx, off_wh in enumerate(world.offline_warehouses):
            if wh == off_wh:
                transitions.append(f"check_warehouse_offline_{idx}")
                nxt = (
                    world.offline_warehouses[idx + 1]
                    if idx + 1 < len(world.offline_warehouses)
                    else world.backup_warehouse
                )
                return {"warehouse": wh, "status": "offline", "error": "warehouse_capacity", "next_fallback": nxt}
        if wh == world.backup_warehouse:
            transitions.append("check_warehouse_backup")
            return {"warehouse": wh, "status": "online", "handling_fee": world.backup_handling_fee}
        return {"error": f"unknown warehouse {wh!r}"}
    if call.name == "check_tariff":
        sku = call.arguments.get("sku")
        wh = call.arguments.get("warehouse")
        if sku != world.sku or wh != world.backup_warehouse:
            return {"error": f"invalid tariff lookup sku={sku!r} warehouse={wh!r}"}
        transitions.append("check_tariff")
        return {"sku": sku, "warehouse": wh, "tariff_fee": world.tariff_fee}
    if call.name == "quote_shipment":
        wh = call.arguments.get("warehouse")
        qty = call.arguments.get("quantity")
        if wh != world.backup_warehouse:
            return {"error": f"warehouse {wh!r} unavailable for shipment"}
        if isinstance(qty, bool) or not isinstance(qty, int) or qty != world.quantity:
            return {"error": f"invalid quantity {qty!r}"}
        transitions.append("quote_shipment")
        return {
            "warehouse": wh,
            "quantity": qty,
            "shipping_cost": qty * world.shipping_per_unit,
            "handling_fee": world.backup_handling_fee,
        }
    if call.name == "verify_carrier":
        wh = call.arguments.get("warehouse")
        qty = call.arguments.get("quantity")
        if wh != world.backup_warehouse:
            return {"error": f"carrier unavailable for warehouse {wh!r}"}
        if isinstance(qty, bool) or not isinstance(qty, int) or qty != world.quantity:
            return {"error": f"invalid quantity {qty!r}"}
        transitions.append("verify_carrier")
        return {"warehouse": wh, "quantity": qty, "carrier_status": "available", "carrier_fee": world.carrier_fee}
    return {"error": f"undeclared tool {call.name!r}"}


def advance(
    world: ToolWorldState,
    calls: Sequence[ToolCall],
) -> tuple[ToolWorldState, ChatTurn]:
    """Execute typed local tool calls in order, binding responses to exact call IDs."""
    if not calls:
        raise ValueError("advance requires at least one ToolCall")
    transitions = list(world.transitions_done)
    used_ids = set(world.used_call_ids)
    responses: list[ToolResponse] = []
    for call in calls:
        if call.id in used_ids:
            raise ValueError(f"Reused tool call id {call.id!r}")
        used_ids.add(call.id)
        payload = _exec_single_tool(world, call, transitions)
        responses.append(ToolResponse(id=call.id, name=call.name, content=payload))
    next_world = replace(
        world,
        transitions_done=tuple(transitions),
        used_call_ids=frozenset(used_ids),
    )
    return next_world, ChatTurn(role="tool", tool_responses=tuple(responses))


def expected_next_call(world: ToolWorldState) -> tuple[str, dict[str, JsonValue]] | None:
    """Return the exact permitted next `(tool_name, arguments)` for `world`, or `None` when ready for final JSON."""
    seq = world.required_call_sequence()
    idx = len(world.transitions_done)
    if idx < len(seq):
        _, name, args = seq[idx]
        return name, args
    return None


def make_tool_world_reference_conversation(
    world: ToolWorldState, *, trace_style: TraceStyle = "compact"
) -> ChatConversation:
    """Build a complete verified multi-call + final-JSON recovery trajectory using `advance`."""
    seq = world.required_call_sequence()
    task = _world_to_task(world, seq)
    turns: list[ChatTurn] = list(task.prompt_turns)
    w = world
    for step_idx, (_, name, args) in enumerate(seq):
        call = ToolCall(id=f"c{step_idx}", name=name, arguments=args)
        turns.append(ChatTurn(role="assistant", content="", tool_calls=(call,)))
        w, tool_turn = advance(w, [call])
        turns.append(tool_turn)
    item_cost = world.quantity * world.unit_price
    ship_cost = world.quantity * world.shipping_per_unit
    cmp_op = "<=" if world.within_budget else ">"
    if trace_style == "verbose":
        cur_total = item_cost + ship_cost
        think_steps: list[str] = [
            f"Online warehouse: {world.backup_warehouse}. Items: {_decompose_product(world.quantity, world.unit_price)}.",
            f"Add shipping {ship_cost}: {_decompose_add(item_cost, ship_cost)}.",
        ]
        next_total = cur_total + world.backup_handling_fee
        think_steps.append(
            f"Add handling {world.backup_handling_fee} (once): {_decompose_add(cur_total, world.backup_handling_fee)}."
        )
        cur_total = next_total
        if world.tariff_fee > 0:
            next_total = cur_total + world.tariff_fee
            think_steps.append(f"Add tariff {world.tariff_fee}: {_decompose_add(cur_total, world.tariff_fee)}.")
            cur_total = next_total
        if world.carrier_fee > 0:
            next_total = cur_total + world.carrier_fee
            think_steps.append(f"Add carrier {world.carrier_fee}: {_decompose_add(cur_total, world.carrier_fee)}.")
            cur_total = next_total
        think_steps.append(
            f"Total = {cur_total}. Compare {cur_total} {cmp_op} {world.budget_limit} -> "
            + f"within_budget = {'true' if world.within_budget else 'false'}."
        )
        think_str = " ".join(think_steps)
    else:
        sum_terms = [item_cost, ship_cost, world.backup_handling_fee]
        if world.tariff_fee > 0:
            sum_terms.append(world.tariff_fee)
        if world.carrier_fee > 0:
            sum_terms.append(world.carrier_fee)
        sum_expr = " + ".join(str(x) for x in sum_terms)
        think_str = (
            f"Online warehouse: {world.backup_warehouse}.\n"
            f"Items: {_compact_product(world.quantity, world.unit_price)}.\n"
            f"Total = {sum_expr} = {world.expected_final_total}. "
            f"{world.expected_final_total} {cmp_op} {world.budget_limit} -> "
            f"within_budget = {'true' if world.within_budget else 'false'}."
        )
    turns.append(
        ChatTurn(
            role="assistant",
            think=think_str,
            content=json.dumps(
                {
                    "total_cost": world.expected_final_total,
                    "within_budget": world.within_budget,
                    "warehouse": world.backup_warehouse,
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    )
    return ChatConversation(turns=tuple(turns))


# ---------------------------------------------------------------------------
# Compositional instruction-following Chat generator + strict verifier
# ---------------------------------------------------------------------------

_CHAT_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")
_CHAT_FORBIDDEN_WORDS: tuple[str, ...] = (
    "legacy",
    "obsolete",
    "pending",
    "unknown",
    "draft",
    "manual",
    "cached",
    "temporary",
    "unverified",
    "archived",
    "retired",
    "skipped",
)
_CHAT_REQUIRED_WORDS: tuple[str, ...] = (
    "verified",
    "active",
    "confirmed",
    "ready",
    "current",
    "stable",
    "approved",
    "complete",
    "nominal",
    "audited",
)

# Strictly partitioned by split: tag prefixes, topics, and template families never overlap across splits.
_CHAT_SPLIT_TAGS: dict[TaskSplit, tuple[str, ...]] = {
    "train": ("REPORT", "BRIEF", "NOTE", "PLAN", "RECORD", "SPEC"),
    "dev": ("AUDIT", "LOG", "CHECK", "ACTION"),
    "locked": ("CASE", "MEMO", "DOSSIER", "LEDGER"),
}
_CHAT_SPLIT_ITEMS: dict[TaskSplit, tuple[str, ...]] = {
    "train": ("Harbor", "Cedar", "Granite", "Lantern", "Quartz", "Beacon", "Summit", "Vertex"),
    "dev": ("Cobalt", "Alder", "Saffron", "Osprey", "Tundra", "Rivet"),
    "locked": ("Balsam", "Flint", "Nimbus", "Sable", "Canyon", "Prism"),
}
_CHAT_SPLIT_OWNERS: dict[TaskSplit, tuple[str, ...]] = {
    "train": ("Mina Patel", "Owen Brooks", "Clara Silva", "Liam Cho", "Nora Hayes", "Tariq Amin"),
    "dev": ("Gina Morales", "Evan Ross", "Sonia Kim", "Victor Hale"),
    "locked": ("Tessa Lin", "Marco Bell", "Asha Verma", "Caleb Reid"),
}
_CHAT_SPLIT_REGIONS: dict[TaskSplit, tuple[str, ...]] = {
    "train": ("north", "west", "central", "coastal", "metro", "valley"),
    "dev": ("alpine", "harbor", "delta", "ridge"),
    "locked": ("highland", "bay", "plains", "fjord"),
}


def verify_compositional_chat(task: Task, text: str) -> tuple[bool, str | None]:  # noqa: PLR0911, PLR0912, PLR0914
    """Strictly verify compositional chat constraints without repairing blank lines or preambles."""
    constraints = cast("dict[str, object]", task.private_key["constraints"])
    cleaned = text.removesuffix("\r\n") if text.endswith("\r\n") else text.removesuffix("\n")
    lines = cleaned.split("\n")

    if bool(constraints.get("no_blank_lines", False)) and any(not ln.strip() for ln in lines):
        return False, "blank_line_present"

    exact_lines = constraints.get("exact_lines")
    if isinstance(exact_lines, int) and len(lines) != exact_lines:
        return False, "wrong_line_count"

    first_line = constraints.get("first_line")
    if isinstance(first_line, str) and (not lines or lines[0] != first_line):
        return False, "wrong_first_line"

    list_kind = str(constraints.get("list_kind", "none"))
    kv_values: dict[str, str] = {}
    if list_kind != "none":
        start_i = int(str(constraints.get("list_start_line", 0)))
        count = int(str(constraints.get("list_count", 0)))
        if len(lines) < start_i + count:
            return False, "too_few_list_items"
        item_lines = lines[start_i : start_i + count]
        if list_kind == "bullet":
            prefix = str(constraints["bullet_prefix"])
            for idx, ln in enumerate(item_lines):
                if not (ln.startswith(prefix) and bool(ln[len(prefix) :].strip())):
                    return False, f"invalid_bullet_{idx + 1}"
        elif list_kind == "numbered":
            for idx, ln in enumerate(item_lines):
                pref = f"{idx + 1}. "
                if not (ln.startswith(pref) and bool(ln[len(pref) :].strip())):
                    return False, f"invalid_numbered_{idx + 1}"
        elif list_kind == "kv":
            kv_keys = [str(k) for k in cast("list[object]", constraints["kv_keys"])]
            if len(kv_keys) != len(item_lines):
                return False, "kv_key_count_mismatch"
            for key, ln in zip(kv_keys, item_lines, strict=True):
                pref = f"{key}: "
                val_part = ln[len(pref) :]
                if not (ln.startswith(pref) and bool(val_part.strip())):
                    return False, f"invalid_kv_{key}"
                kv_values[key] = val_part

    exact_sents = constraints.get("exact_sentences")
    if isinstance(exact_sents, int):
        if "\n" in cleaned or cleaned != cleaned.strip():
            return False, "not_single_paragraph"
        matches = list(_CHAT_SENTENCE_RE.finditer(cleaned))
        rebuilt = "".join(m.group(0) for m in matches)
        if rebuilt != cleaned or len(matches) != exact_sents:
            return False, "wrong_sentence_count"
        if any(len(m.group(0).strip().split()) < 2 for m in matches):
            return False, "degenerate_sentence"

    for word in [str(w) for w in cast("list[object]", constraints.get("required_words", []))]:
        if re.search(rf"(?i)\b{re.escape(word)}\b", cleaned) is None:
            return False, f"missing_required_word:{word}"

    low = cleaned.lower()
    for word in [str(w) for w in cast("list[object]", constraints.get("forbidden_words", []))]:
        if word.lower() in low:
            return False, f"forbidden_word_present:{word}"

    for fact_tok in [str(f) for f in cast("list[object]", constraints.get("must_contain_facts", []))]:
        if re.search(rf"(?i)(?<!\w){re.escape(fact_tok)}(?!\w)", cleaned) is None:
            return False, f"missing_fact:{fact_tok}"

    for key, exp_fact in cast("dict[str, object]", constraints.get("kv_expected_facts", {})).items():
        if isinstance(exp_fact, str) and (
            re.search(rf"(?i)(?<!\w){re.escape(exp_fact)}(?!\w)", kv_values.get(key, "")) is None
        ):
            return False, f"kv_fact_mismatch:{key}:{exp_fact}"

    return True, None


def _format_list_lines(
    kind: Literal["bullet", "numbered", "kv"],
    items: Sequence[str],
    *,
    bullet_prefix: str = "- ",
    kv_keys: Sequence[str] = (),
) -> list[str]:
    if kind == "bullet":
        return [f"{bullet_prefix}{it}" for it in items]
    if kind == "numbered":
        return [f"{i + 1}. {it}" for i, it in enumerate(items)]
    return [f"{k}: {it}" for k, it in zip(kv_keys, items, strict=True)]


_CHAT_SPLIT_FAMILIES: dict[TaskSplit, tuple[str, ...]] = {
    "train": (
        "train_header_dash_bullets",
        "train_header_numbered",
        "train_kv_header_item_lead",
        "train_bare_bullets",
        "train_single_para_2_3",
        "train_multiturn_dash_to_numbered",
    ),
    "dev": (
        "dev_header_star_bullets",
        "dev_bare_numbered",
        "dev_kv_bare_subject_owner",
        "dev_multiturn_dash_to_star",
    ),
    "locked": (
        "locked_header_dot_bullets",
        "locked_kv_header_record",
        "locked_single_para_4_5",
        "locked_multiturn_numbered_to_dot",
    ),
}


def make_compositional_chat(seed: int, *, split: TaskSplit = "train") -> Task:  # noqa: PLR0912, PLR0914, PLR0915
    """Generate a split-partitioned, self-verified compositional instruction-following chat task."""
    rng = _rng_for(f"comp_chat_{split}", seed)
    tags = _CHAT_SPLIT_TAGS[split]
    items_pool = _CHAT_SPLIT_ITEMS[split]
    owners = _CHAT_SPLIT_OWNERS[split]
    regions = _CHAT_SPLIT_REGIONS[split]

    tag_prefix = rng.choice(tags)
    tag_num = rng.randint(1000, 9999)
    header = f"{tag_prefix}-{tag_num}"
    subject = rng.choice(items_pool)
    owner = rng.choice(owners)
    region = rng.choice(regions)
    units = rng.randint(12, 95)
    latency = rng.randint(15, 240)
    req_word = rng.choice(_CHAT_REQUIRED_WORDS)
    forb_word = rng.choice(_CHAT_FORBIDDEN_WORDS)

    # Every single clause is 100% grounded in `facts_block` — zero fabricated claims.
    fact_clauses = [
        f"Subject {subject} has status {req_word}",
        f"Owner is {owner}",
        f"Zone is {region}",
        f"Units count is {units}",
        f"Latency is {latency} ms",
    ]
    facts_block = (
        f"Facts:\n"
        f"- Subject: {subject}\n"
        f"- Owner: {owner}\n"
        f"- Zone: {region}\n"
        f"- Units: {units}\n"
        f"- Latency: {latency} ms\n"
        f"- Status: {req_word}"
    )

    families = _CHAT_SPLIT_FAMILIES[split]
    family_name = rng.choice(families)
    prompt_turns: list[ChatTurn] = []
    constraints: dict[str, JsonValue] = {}
    golden = ""

    if family_name == "train_header_dash_bullets":
        n_items = rng.randint(2, 5)
        marker = "- "
        body_lines = _format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix=marker)
        golden = "\n".join([header, *body_lines])
        prompt_text = (
            f"{facts_block}\n\n"
            f"Rewrite these facts with `{header}` alone on line 1, followed immediately on line 2 "
            f"(no blank line) by exactly {n_items} bullet lines starting with `- `. "
            f"Include the word `{req_word}` and avoid the word `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "bullet",
            "list_start_line": 1,
            "list_count": n_items,
            "bullet_prefix": marker,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "train_header_numbered":
        n_items = rng.randint(2, 5)
        body_lines = _format_list_lines("numbered", fact_clauses[:n_items])
        golden = "\n".join([header, *body_lines])
        prompt_text = (
            f"{facts_block}\n\n"
            f"Start with `{header}` on line 1, followed immediately (no blank line) by a "
            f"numbered list `1. ` through `{n_items}. ` summarizing the facts. "
            f"Include `{req_word}` and exclude `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "numbered",
            "list_start_line": 1,
            "list_count": n_items,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "train_kv_header_item_lead":
        kv_rows = [
            ("Item", f"{subject} ({req_word})", subject),
            ("Lead", owner, owner),
            ("Region", region, region),
            ("Count", str(units), str(units)),
        ]
        n_items = rng.randint(2, 4)
        chosen_kv = kv_rows[:n_items]
        keys = [k for k, _, _ in chosen_kv]
        vals = [v for _, v, _ in chosen_kv]
        kv_expected_facts: dict[str, JsonValue] = {k: fact for k, _, fact in chosen_kv}
        golden = "\n".join([header, *_format_list_lines("kv", vals, kv_keys=keys)])
        keys_str = ", ".join(f"`{k}: `" for k in keys)
        prompt_text = (
            f"{facts_block}\n\n"
            f"Begin with `{header}` on line 1 and immediately list {n_items} fields with prefixes "
            f"{keys_str} (no blank lines, no extra text). Include `{req_word}` and omit `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "kv",
            "list_start_line": 1,
            "list_count": n_items,
            "kv_keys": list(keys),
            "kv_expected_facts": kv_expected_facts,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "train_bare_bullets":
        n_items = rng.randint(2, 5)
        marker = rng.choice(("- ", "* "))
        golden = "\n".join(_format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix=marker))
        prompt_text = (
            f"{facts_block}\n\n"
            f"Respond with ONLY {n_items} bullet lines starting with `{marker}` (no heading, no blank lines). "
            f"Include `{req_word}` and do not use `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "no_blank_lines": True,
            "exact_lines": n_items,
            "list_kind": "bullet",
            "list_start_line": 0,
            "list_count": n_items,
            "bullet_prefix": marker,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "train_single_para_2_3":
        n_sents = rng.randint(2, 3)
        sents = [f"{c}." for c in fact_clauses[:n_sents]]
        golden = " ".join(sents)
        prompt_text = (
            f"{facts_block}\n\n"
            f"Summarize the facts in a single paragraph with no line breaks containing exactly "
            f"{n_sents} sentences. Include the word `{req_word}` and never use `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "no_blank_lines": True,
            "exact_lines": 1,
            "list_kind": "none",
            "exact_sentences": n_sents,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "train_multiturn_dash_to_numbered":
        n_items = rng.randint(2, 4)
        new_forb = rng.choice([w for w in _CHAT_FORBIDDEN_WORDS if w != forb_word])
        turn1_prompt = (
            f"{facts_block}\n\n"
            f"Write `{header}` on line 1 followed immediately by {n_items} bullets starting with `- `. "
            f"Include `{req_word}` and avoid `{forb_word}`."
        )
        turn1_reply = "\n".join([header, *_format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix="- ")])
        turn2_prompt = (
            f"Revise that output: keep `{header}` on line 1 with no blank lines, but switch the "
            f"{n_items} items to a numbered list (`1. ` .. `{n_items}. `) and also avoid `{new_forb}`."
        )
        golden = "\n".join([header, *_format_list_lines("numbered", fact_clauses[:n_items])])
        prompt_turns = [
            ChatTurn(role="user", content=turn1_prompt),
            ChatTurn(role="assistant", content=turn1_reply),
            ChatTurn(role="user", content=turn2_prompt),
        ]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "numbered",
            "list_start_line": 1,
            "list_count": n_items,
            "required_words": [req_word],
            "forbidden_words": [forb_word, new_forb],
        }
    elif family_name == "dev_header_star_bullets":
        n_items = rng.randint(2, 5)
        marker = "* "
        golden = "\n".join([header, *_format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix=marker)])
        prompt_text = (
            f"{facts_block}\n\n"
            f"Place `{header}` alone on the first line, then immediately list {n_items} facts as "
            f"asterisk bullets prefixed with `* ` (no blank lines). Keep `{req_word}` and omit `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "bullet",
            "list_start_line": 1,
            "list_count": n_items,
            "bullet_prefix": marker,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "dev_bare_numbered":
        n_items = rng.randint(2, 5)
        golden = "\n".join(_format_list_lines("numbered", fact_clauses[:n_items]))
        prompt_text = (
            f"{facts_block}\n\n"
            f"Output ONLY a numbered list `1. ` through `{n_items}. ` with no title line and no blank lines, "
            f"stating the facts above. Include `{req_word}` and avoid `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "no_blank_lines": True,
            "exact_lines": n_items,
            "list_kind": "numbered",
            "list_start_line": 0,
            "list_count": n_items,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "dev_kv_bare_subject_owner":
        kv_rows = [
            ("Subject", subject, subject),
            ("Owner", owner, owner),
            ("Zone", region, region),
            ("Status", req_word, req_word),
        ]
        n_items = 4
        chosen_kv = kv_rows[:n_items]
        keys = [k for k, _, _ in chosen_kv]
        vals = [v for _, v, _ in chosen_kv]
        kv_expected_facts = {k: fact for k, _, fact in chosen_kv}
        golden = "\n".join(_format_list_lines("kv", vals, kv_keys=keys))
        keys_str = ", ".join(f"`{k}: `" for k in keys)
        prompt_text = (
            f"{facts_block}\n\n"
            f"Return ONLY {n_items} key-value lines (no header line, no blank lines) prefixed with "
            f"{keys_str} in that exact order. Use `{req_word}` and do not write `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "no_blank_lines": True,
            "exact_lines": n_items,
            "list_kind": "kv",
            "list_start_line": 0,
            "list_count": n_items,
            "kv_keys": list(keys),
            "kv_expected_facts": kv_expected_facts,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "dev_multiturn_dash_to_star":
        n_items = rng.randint(2, 4)
        new_forb = rng.choice([w for w in _CHAT_FORBIDDEN_WORDS if w != forb_word])
        turn1_prompt = (
            f"{facts_block}\n\n"
            f"Write `{header}` on line 1 followed immediately by {n_items} bullets starting with `- `. "
            f"Include `{req_word}` and avoid `{forb_word}`."
        )
        turn1_reply = "\n".join([header, *_format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix="- ")])
        turn2_prompt = (
            f"Update that note: preserve `{header}` on line 1 with no blank lines, change every bullet "
            f"prefix to `* `, and also avoid the word `{new_forb}`."
        )
        golden = "\n".join([header, *_format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix="* ")])
        prompt_turns = [
            ChatTurn(role="user", content=turn1_prompt),
            ChatTurn(role="assistant", content=turn1_reply),
            ChatTurn(role="user", content=turn2_prompt),
        ]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "bullet",
            "list_start_line": 1,
            "list_count": n_items,
            "bullet_prefix": "* ",
            "required_words": [req_word],
            "forbidden_words": [forb_word, new_forb],
        }
    elif family_name == "locked_header_dot_bullets":
        n_items = rng.randint(2, 5)
        marker = "• "
        golden = "\n".join([header, *_format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix=marker)])
        prompt_text = (
            f"{facts_block}\n\n"
            f"Format a compact summary with `{header}` on line 1 and immediately (no blank line) "
            f"{n_items} dot-bullet lines prefixed with `• `. Include `{req_word}` and forbid `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "bullet",
            "list_start_line": 1,
            "list_count": n_items,
            "bullet_prefix": marker,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "locked_kv_header_record":
        kv_rows = [
            ("Project", subject, subject),
            ("Contact", owner, owner),
            ("Area", region, region),
            ("Status", req_word, req_word),
            ("Allocation", str(units), str(units)),
        ]
        n_items = rng.randint(4, 5)
        chosen_kv = kv_rows[:n_items]
        keys = [k for k, _, _ in chosen_kv]
        vals = [v for _, v, _ in chosen_kv]
        kv_expected_facts = {k: fact for k, _, fact in chosen_kv}
        golden = "\n".join([header, *_format_list_lines("kv", vals, kv_keys=keys)])
        keys_str = ", ".join(f"`{k}: `" for k in keys)
        prompt_text = (
            f"{facts_block}\n\n"
            f"Emit `{header}` on line 1 followed immediately (no blank lines) by {n_items} record lines "
            f"using prefixes {keys_str} in order. Include `{req_word}` and exclude `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "kv",
            "list_start_line": 1,
            "list_count": n_items,
            "kv_keys": list(keys),
            "kv_expected_facts": kv_expected_facts,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    elif family_name == "locked_single_para_4_5":
        n_sents = rng.randint(4, 5)
        sents = [f"{c}." for c in fact_clauses[:n_sents]]
        golden = " ".join(sents)
        prompt_text = (
            f"{facts_block}\n\n"
            f"Combine the supplied facts into one continuous single-line paragraph with exactly "
            f"{n_sents} sentences and no line breaks. Include `{req_word}` and avoid `{forb_word}`."
        )
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
        constraints = {
            "no_blank_lines": True,
            "exact_lines": 1,
            "list_kind": "none",
            "exact_sentences": n_sents,
            "required_words": [req_word],
            "forbidden_words": [forb_word],
        }
    else:
        # locked_multiturn_numbered_to_dot
        n_items = rng.randint(2, 4)
        new_forb = rng.choice([w for w in _CHAT_FORBIDDEN_WORDS if w != forb_word])
        turn1_prompt = (
            f"{facts_block}\n\n"
            f"Write `{header}` on line 1 followed immediately by a numbered list `1. ` .. `{n_items}. `. "
            f"Include `{req_word}` and avoid `{forb_word}`."
        )
        turn1_reply = "\n".join([header, *_format_list_lines("numbered", fact_clauses[:n_items])])
        turn2_prompt = (
            f"Reformat that answer: keep `{header}` on line 1 with no blank lines, convert the "
            f"{n_items} items to `• ` bullets, and also avoid `{new_forb}`."
        )
        golden = "\n".join([header, *_format_list_lines("bullet", fact_clauses[:n_items], bullet_prefix="• ")])
        prompt_turns = [
            ChatTurn(role="user", content=turn1_prompt),
            ChatTurn(role="assistant", content=turn1_reply),
            ChatTurn(role="user", content=turn2_prompt),
        ]
        constraints = {
            "first_line": header,
            "no_blank_lines": True,
            "exact_lines": 1 + n_items,
            "list_kind": "bullet",
            "list_start_line": 1,
            "list_count": n_items,
            "bullet_prefix": "• ",
            "required_words": [req_word],
            "forbidden_words": [forb_word, new_forb],
        }

    # Require every key supplied fact value that appears in the golden answer (subject, owner, zone, numbers).
    constraints["must_contain_facts"] = list(
        dict.fromkeys(
            val
            for val in (subject, owner, region, str(units), str(latency))
            if re.search(rf"(?i)(?<!\w){re.escape(val)}(?!\w)", golden) is not None
        )
    )

    canon = f"comp_chat:{split}:{family_name}:{header}:{subject}:{owner}:{units}:{latency}"
    asst_turn = ChatTurn(role="assistant", content=golden)
    task = Task(
        task_id=f"comp_chat_{split}_{seed}",
        group_id=f"comp_chat_{split}_{seed}",
        domain="chat",
        prompt_turns=tuple(prompt_turns),
        private_key={
            "family": family_name,
            "constraints": constraints,
            "canonical_key": canon,
        },
        max_new_tokens=192,
        reference_conversation=ChatConversation(turns=(*prompt_turns, asst_turn)),
    )
    ok, err = verify_compositional_chat(task, golden)
    if not ok:  # pragma: no cover - self-verification guard
        raise RuntimeError(f"Generated compositional chat failed self-verification ({err}): {task.task_id}")
    return task


# ---------------------------------------------------------------------------
# Broad Python Code generator (6 categories, 12 parameterized families)
# ---------------------------------------------------------------------------


def _jcase(args: Sequence[JsonValue], expected: JsonValue) -> JsonValue:
    return {"args": list(args), "expected": expected}


def _build_broad_code_family(  # noqa: PLR0912, PLR0914, PLR0915
    family: int,
    p1: int,
    p2: int,
    rng: random.Random,
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    """Return `(category, fn_name, prompt, golden, wrong, cases)` for one broad Python family."""
    if family == 0:
        # String manipulation: filter & normalize prefixed tokens within length bounds.
        min_len = 2 + (p1 % 8)
        max_len = min_len + 3 + ((p1 // 8) % 10)
        letter = "abcdefghiklmnoprstvw"[p2 % 20]
        sort_out = (p2 // 20) % 2 == 1
        fn_name = "filter_words"
        order_txt = "sorted alphabetically" if sort_out else "in their original order"
        prompt = (
            f"Write a Python function `{fn_name}(text: str) -> list[str]` that splits `text` on whitespace, "
            f"strips leading/trailing `.,;:!?`, lowercases each word, and returns a list of words starting "
            f"with `{letter}` whose length is between {min_len} and {max_len} inclusive {order_txt}."
        )
        ret_expr = "sorted(out)" if sort_out else "out"
        golden = (
            f"def {fn_name}(text: str) -> list[str]:\n"
            f"    out: list[str] = []\n"
            f"    for raw in text.split():\n"
            f"        w = raw.strip('.,;:!?').lower()\n"
            f"        if w.startswith('{letter}') and {min_len} <= len(w) <= {max_len}:\n"
            f"            out.append(w)\n"
            f"    return {ret_expr}\n"
        )
        wrong = golden.replace(f"{min_len} <= len(w)", f"{min_len} < len(w)")
        exact_w = letter + "x" * (min_len - 1)
        mid_w = letter.upper() + "ab" + "z" * (min_len - 1)
        too_long_w = letter + "q" * (max_len + 1)
        short_w = letter if min_len > 1 else ""
        inputs = [
            "",
            f"{exact_w}. other {mid_w}! {too_long_w}",
            f"{short_w}, {exact_w}? {exact_w.upper()};",
            f"no match here {mid_w}, {exact_w}",
        ]

        def _g0(s: str) -> list[str]:
            res = [
                w
                for raw in s.split()
                if (w := raw.strip(".,;:!?").lower()).startswith(letter) and min_len <= len(w) <= max_len
            ]
            return sorted(res) if sort_out else res

        cases: list[JsonValue] = [_jcase([s], cast("JsonValue", _g0(s))) for s in inputs]
        return "strings", fn_name, prompt, golden, wrong, cases

    if family == 1:
        # String manipulation: conditional run-length encoding with configurable delimiter, wrapper, and separator.
        min_run = 2 + (p1 % 7)
        delim = ("", ":", "-", "_", "|", "/", "#", "@", ".", "=")[p2 % 10]
        count_first = (p2 // 10) % 2 == 1
        open_b, close_b = (("", ""), ("(", ")"), ("[", "]"), ("{", "}"))[(p1 // 7) % 4]
        join_sep = ("", " ", ",", ";")[(p2 // 20) % 4]
        fn_name = "compress_runs"
        core_desc = f"<count>{delim}<char>" if count_first else f"<char>{delim}<count>"
        fmt_desc = f"`{open_b}{core_desc}{close_b}`"
        open_esc = open_b.replace("{", "{{").replace("}", "}}")
        close_esc = close_b.replace("{", "{{").replace("}", "}}")
        fmt_py = (
            f"f'{open_esc}{{n}}{delim}{{s[i]}}{close_esc}'"
            if count_first
            else f"f'{open_esc}{{s[i]}}{delim}{{n}}{close_esc}'"
        )
        sep_desc = f" joined by `{join_sep}`" if join_sep else ""
        prompt = (
            f"Write a Python function `{fn_name}(s: str) -> str` that groups consecutive identical characters, "
            f"encodes any maximal run of length >= {min_run} as {fmt_desc} while leaving shorter runs unchanged, "
            f"and returns all pieces{sep_desc}."
        )
        golden = (
            f"def {fn_name}(s: str) -> str:\n"
            f"    if not s:\n"
            f"        return ''\n"
            f"    out: list[str] = []\n"
            f"    i = 0\n"
            f"    while i < len(s):\n"
            f"        j = i + 1\n"
            f"        while j < len(s) and s[j] == s[i]:\n"
            f"            j += 1\n"
            f"        n = j - i\n"
            f"        out.append({fmt_py} if n >= {min_run} else s[i:j])\n"
            f"        i = j\n"
            f"    return {join_sep!r}.join(out)\n"
        )
        wrong = golden.replace(f"n >= {min_run}", f"n > {min_run}")

        def _g1(s: str) -> str:
            out: list[str] = []
            i = 0
            while i < len(s):
                j = i + 1
                while j < len(s) and s[j] == s[i]:
                    j += 1
                n = j - i
                piece = (
                    (f"{open_b}{n}{delim}{s[i]}{close_b}" if count_first else f"{open_b}{s[i]}{delim}{n}{close_b}")
                    if n >= min_run
                    else s[i:j]
                )
                out.append(piece)
                i = j
            return join_sep.join(out)

        inputs = ["", "a", "a" * min_run + "b" + "c" * (min_run + 1), "x" * (min_run - 1) + "y" * min_run]
        cases = [_jcase([s], _g1(s)) for s in inputs]
        return "strings", fn_name, prompt, golden, wrong, cases

    if family == 2:
        # Dict / frequency aggregation: bounded scaled category totals.
        thresh = -25 + (p1 % 80)
        scale = 1 + (p2 % 9)
        upper_cap = thresh + 10 + ((p2 // 9) % 40)
        fn_name = "sum_by_key"
        prompt = (
            f"Write a Python function `{fn_name}(pairs: list[list[object]]) -> dict[str, int]` where each "
            f"item is `[key, value]`, summing `value * {scale}` for integer values in `[{thresh}, {upper_cap}]` "
            f"per string key and omitting keys with no qualifying values."
        )
        golden = (
            f"def {fn_name}(pairs: list[list[object]]) -> dict[str, int]:\n"
            f"    totals: dict[str, int] = {{}}\n"
            f"    for k, v in pairs:\n"
            f"        if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and {thresh} <= v <= {upper_cap}:\n"
            f"            totals[k] = totals.get(k, 0) + v * {scale}\n"
            f"    return totals\n"
        )
        wrong = golden.replace(f"{thresh} <= v", f"{thresh} < v")

        def _g2(ps: list[list[JsonValue]]) -> dict[str, JsonValue]:
            totals: dict[str, int] = {}
            for item in ps:
                k, v = item[0], item[1]
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and thresh <= v <= upper_cap:
                    totals[k] = totals.get(k, 0) + v * scale
            return {k: v for k, v in totals.items()}

        raw_ps: list[list[list[JsonValue]]] = [
            [],
            [["a", thresh], ["b", thresh - 1], ["a", thresh + 3], ["c", upper_cap + 1]],
            [["x", thresh - 2], ["y", thresh], ["y", upper_cap]],
        ]
        cases = [_jcase([cast("JsonValue", ps)], _g2(ps)) for ps in raw_ps]
        return "dicts", fn_name, prompt, golden, wrong, cases

    if family == 3:
        # Dict / frequency aggregation: top-k frequent words with min_len, min_freq, and excluded letter.
        k_val = 1 + (p1 % 8)
        min_wlen = 1 + ((p1 // 8) % 6)
        min_freq = 1 + (p2 % 4)
        exclude_ch = "qxzjvwykbfpg"[(p2 // 4) % 12]
        fn_name = "top_k_words"
        prompt = (
            f"Write a Python function `{fn_name}(words: list[str]) -> list[str]` that lowercases words, "
            f"ignores words shorter than {min_wlen} or containing `{exclude_ch}`, keeps words appearing "
            f"at least {min_freq} times, and returns up to {k_val} words by descending frequency then alphabetically."
        )
        golden = (
            f"def {fn_name}(words: list[str]) -> list[str]:\n"
            f"    counts: dict[str, int] = {{}}\n"
            f"    for w in words:\n"
            f"        lw = w.lower()\n"
            f"        if len(lw) >= {min_wlen} and '{exclude_ch}' not in lw:\n"
            f"            counts[lw] = counts.get(lw, 0) + 1\n"
            f"    ranked = sorted(((w, c) for w, c in counts.items() if c >= {min_freq}), key=lambda kv: (-kv[1], kv[0]))\n"
            f"    return [w for w, _ in ranked[:{k_val}]]\n"
        )
        wrong = golden.replace(f"len(lw) >= {min_wlen}", f"len(lw) > {min_wlen}")

        def _g3(ws: list[str]) -> list[str]:
            counts: dict[str, int] = {}
            for w in ws:
                lw = w.lower()
                if len(lw) >= min_wlen and exclude_ch not in lw:
                    counts[lw] = counts.get(lw, 0) + 1
            ranked = sorted(((w, c) for w, c in counts.items() if c >= min_freq), key=lambda kv: (-kv[1], kv[0]))
            return [w for w, _ in ranked[:k_val]]

        ex_w = "a" * min_wlen
        long_ok = "m" * (min_wlen + 1)
        banned_w = exclude_ch + "m" * min_wlen
        word_cases = [
            [],
            [ex_w] * (min_freq + 1) + [long_ok] * min_freq + [banned_w] * (min_freq + 2),
            [ex_w.upper()] * min_freq + ["radar"] * (min_freq + 1) + ["solar"] * min_freq,
            ["ant", "oar", ex_w, long_ok] * min_freq,
        ]
        cases = [_jcase([cast("JsonValue", ws)], cast("JsonValue", _g3(ws))) for ws in word_cases]
        return "dicts", fn_name, prompt, golden, wrong, cases

    if family == 4:
        # Sliding window: maximum or minimum sum over fixed-length window k.
        win_k = 2 + (p1 % 8)
        is_min = (p1 // 8) % 2 == 1
        fallback = -99 + (p2 % 199)
        fn_name = "min_window_sum" if is_min else "max_window_sum"
        ext_word = "minimum" if is_min else "maximum"
        cmp_op = "<" if is_min else ">"
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> int` returning the {ext_word} sum of "
            f"any contiguous subarray of length {win_k}, or {fallback} if `len(nums) < {win_k}`."
        )
        golden = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    if len(nums) < {win_k}:\n"
            f"        return {fallback}\n"
            f"    cur = sum(nums[:{win_k}])\n"
            f"    best = cur\n"
            f"    for i in range({win_k}, len(nums)):\n"
            f"        cur += nums[i] - nums[i - {win_k}]\n"
            f"        if cur {cmp_op} best:\n"
            f"            best = cur\n"
            f"    return best\n"
        )
        wrong = golden.replace("len(nums)):", "len(nums) - 1):")

        def _g4(xs: list[int]) -> int:
            if len(xs) < win_k:
                return fallback
            sums = [sum(xs[i : i + win_k]) for i in range(len(xs) - win_k + 1)]
            return min(sums) if is_min else max(sums)

        tail_edge = [50] * win_k + [-50] if is_min else [1] * win_k + [50]
        win_inputs = [
            [],
            [1] * (win_k - 1),
            tail_edge,
            [-5, -2, -3, -1, 10, 20, -4, 7],
            [rng.randint(-10, 15) for _ in range(win_k + 4)],
        ]
        cases = [_jcase([cast("JsonValue", xs)], _g4(xs)) for xs in win_inputs]
        return "sliding_window", fn_name, prompt, golden, wrong, cases

    if family == 5:
        # Two-pointer: count pairs (i < j) among elements >= min_val with nums[i] + nums[j] <= limit.
        min_val = -40 + (p2 % 80)
        limit = 2 * min_val + 2 + (p1 % 80)
        fn_name = "count_pairs_at_most"
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> int` returning the number of index "
            f"pairs `(i, j)` with `i < j`, both elements `>= {min_val}`, and `nums[i] + nums[j] <= {limit}`."
        )
        golden = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    arr = sorted(x for x in nums if x >= {min_val})\n"
            f"    lo, hi = 0, len(arr) - 1\n"
            f"    total = 0\n"
            f"    while lo < hi:\n"
            f"        if arr[lo] + arr[hi] <= {limit}:\n"
            f"            total += hi - lo\n"
            f"            lo += 1\n"
            f"        else:\n"
            f"            hi -= 1\n"
            f"    return total\n"
        )
        wrong = golden.replace(f"<= {limit}", f"< {limit}")

        def _g5(xs: list[int]) -> int:
            filt = [x for x in xs if x >= min_val]
            n = len(filt)
            return sum(1 for i in range(n) for j in range(i + 1, n) if filt[i] + filt[j] <= limit)

        p_inputs = [
            [],
            [min_val],
            [min_val - 3, min_val, limit - min_val, limit - min_val + 1],
            [min_val, min_val + 1, limit - min_val - 1, limit],
            [rng.randint(min_val - 5, limit - min_val + 5) for _ in range(6)],
        ]
        cases = [_jcase([cast("JsonValue", xs)], _g5(xs)) for xs in p_inputs]
        return "sliding_window", fn_name, prompt, golden, wrong, cases

    if family == 6:
        # Sorting / deduplication: preserve order of first occurrence within [min_v, max_v].
        min_v = -40 + (p1 % 100)
        max_v = min_v + 5 + (p2 % 60)
        fn_name = "dedupe_in_range"
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> list[int]` returning the distinct "
            f"elements in `[{min_v}, {max_v}]` in order of their first appearance."
        )
        golden = (
            f"def {fn_name}(nums: list[int]) -> list[int]:\n"
            f"    seen: set[int] = set()\n"
            f"    out: list[int] = []\n"
            f"    for x in nums:\n"
            f"        if {min_v} <= x <= {max_v} and x not in seen:\n"
            f"            seen.add(x)\n"
            f"            out.append(x)\n"
            f"    return out\n"
        )
        wrong = golden.replace(f"{min_v} <= x", f"{min_v} < x")

        def _g6(xs: list[int]) -> list[int]:
            seen: set[int] = set()
            out: list[int] = []
            for x in xs:
                if min_v <= x <= max_v and x not in seen:
                    seen.add(x)
                    out.append(x)
            return out

        d_inputs = [
            [],
            [min_v + 2, min_v, min_v - 1, max_v + 1, min_v + 2, min_v],
            [min_v - 3, min_v, max_v, min_v + 1],
        ]
        cases = [_jcase([cast("JsonValue", xs)], cast("JsonValue", _g6(xs))) for xs in d_inputs]
        return "sorting_dedup", fn_name, prompt, golden, wrong, cases

    if family == 7:
        # Sorting / deduplication: merge overlapping or near-touching intervals and filter by minimum span.
        gap = p1 % 50
        min_width = p2 % 30
        desc_out = (p2 // 30) % 2 == 1
        fn_name = "merge_intervals"
        gap_txt = "overlapping or touching" if gap == 0 else f"overlapping or separated by at most {gap}"
        order_txt = "in descending order of start" if desc_out else "in ascending order of start"
        prompt = (
            f"Write a Python function `{fn_name}(intervals: list[list[int]]) -> list[list[int]]` that "
            f"sorts `[start, end]` integer intervals, merges any {gap_txt} intervals (`cur[0] <= prev[1] + {gap}`), "
            f"keeps merged intervals with `end - start >= {min_width}`, and returns them {order_txt}."
        )
        ret_expr = "list(reversed(out))" if desc_out else "out"
        golden = (
            f"def {fn_name}(intervals: list[list[int]]) -> list[list[int]]:\n"
            f"    if not intervals:\n"
            f"        return []\n"
            f"    ordered = sorted(intervals)\n"
            f"    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]\n"
            f"    for lo, hi in ordered[1:]:\n"
            f"        if lo <= merged[-1][1] + {gap}:\n"
            f"            merged[-1][1] = max(merged[-1][1], hi)\n"
            f"        else:\n"
            f"            merged.append([lo, hi])\n"
            f"    out = [iv for iv in merged if iv[1] - iv[0] >= {min_width}]\n"
            f"    return {ret_expr}\n"
        )
        wrong = golden.replace(f"<= merged[-1][1] + {gap}", f"< merged[-1][1] + {gap}")

        def _g7(ivs: list[list[int]]) -> list[list[int]]:
            if not ivs:
                return []
            ordered = sorted(ivs)
            merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
            for lo, hi in ordered[1:]:
                if lo <= merged[-1][1] + gap:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            out = [iv for iv in merged if iv[1] - iv[0] >= min_width]
            return list(reversed(out)) if desc_out else out

        span = max(2, min_width + 3)
        iv_inputs = [
            [],
            [[1, 1 + span], [1 + span + gap, 1 + 2 * span + gap], [200 + 2 * gap, 200 + 2 * gap + span]],
            [[50, 50 + span], [1, 4], [2, 3], [50 + span + gap, 50 + 2 * span + gap]],
        ]
        cases = [_jcase([cast("JsonValue", ivs)], cast("JsonValue", _g7(ivs))) for ivs in iv_inputs]
        return "sorting_dedup", fn_name, prompt, golden, wrong, cases

    if family == 8:
        # Boundary-condition loop: longest contiguous streak of elements in [thresh, upper].
        thresh = -50 + (p1 % 120)
        upper = thresh + 5 + (p2 % 50)
        fn_name = "longest_streak"
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> int` returning the length of the "
            f"longest contiguous run of elements in `[{thresh}, {upper}]`."
        )
        golden = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    best = 0\n"
            f"    cur = 0\n"
            f"    for x in nums:\n"
            f"        if {thresh} <= x <= {upper}:\n"
            f"            cur += 1\n"
            f"            if cur > best:\n"
            f"                best = cur\n"
            f"        else:\n"
            f"            cur = 0\n"
            f"    return best\n"
        )
        wrong = golden.replace(f"{thresh} <= x", f"{thresh} < x")

        def _g8(xs: list[int]) -> int:
            best = cur = 0
            for x in xs:
                if thresh <= x <= upper:
                    cur += 1
                    best = max(best, cur)
                else:
                    cur = 0
            return best

        s_inputs = [
            [],
            [thresh - 1, thresh, thresh + 1, upper, upper + 1],
            [thresh + 2, thresh - 2, thresh, thresh, upper],
            [thresh - 5, upper + 3],
        ]
        cases = [_jcase([cast("JsonValue", xs)], _g8(xs)) for xs in s_inputs]
        return "boundary_loops", fn_name, prompt, golden, wrong, cases

    if family == 9:
        # Boundary-condition loop: clamp to [lo, hi] and scale.
        lo_v = -30 + (p1 % 40)
        hi_v = lo_v + 4 + (p2 % 30)
        scale = 2 + ((p1 + p2) % 5)
        fn_name = "clamp_and_scale"
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> list[int]` that clamps each element "
            f"to the closed interval `[{lo_v}, {hi_v}]` and multiplies the clamped value by {scale}."
        )
        golden = (
            f"def {fn_name}(nums: list[int]) -> list[int]:\n"
            f"    return [min({hi_v}, max({lo_v}, x)) * {scale} for x in nums]\n"
        )
        wrong = (
            f"def {fn_name}(nums: list[int]) -> list[int]:\n"
            f"    return [x * {scale} for x in nums if {lo_v} <= x <= {hi_v}]\n"
        )

        def _g9(xs: list[int]) -> list[int]:
            return [min(hi_v, max(lo_v, x)) * scale for x in xs]

        c_inputs = [
            [],
            [lo_v - 5, lo_v, (lo_v + hi_v) // 2, hi_v, hi_v + 5],
            [lo_v - 1, hi_v + 1],
        ]
        cases = [_jcase([cast("JsonValue", xs)], cast("JsonValue", _g9(xs))) for xs in c_inputs]
        return "boundary_loops", fn_name, prompt, golden, wrong, cases

    if family == 10:
        # Debugging / bug-fix: off-by-one binary search returning `index + offset` or `not_found`.
        not_found = -(1 + (p1 % 100))
        offset = p2 % 25
        fn_name = "find_sorted"
        ret_hit = f"mid + {offset}" if offset > 0 else "mid"
        wrong = (
            f"def {fn_name}(nums: list[int], target: int) -> int:\n"
            f"    lo, hi = 0, len(nums) - 1\n"
            f"    while lo < hi:\n"
            f"        mid = (lo + hi) // 2\n"
            f"        if nums[mid] == target:\n"
            f"            return {ret_hit}\n"
            f"        if nums[mid] < target:\n"
            f"            lo = mid + 1\n"
            f"        else:\n"
            f"            hi = mid - 1\n"
            f"    return {not_found}\n"
        )
        golden = wrong.replace("while lo < hi:", "while lo <= hi:")
        idx_desc = f"`index + {offset}` of `target`" if offset > 0 else "the index of `target`"
        prompt = (
            f"Fix the bug in the Python function below so `{fn_name}(nums: list[int], target: int) -> int` "
            f"returns {idx_desc} in sorted list `nums`, or `{not_found}` if not present.\n\n"
            f"```python\n{wrong}```"
        )
        base = -10 + ((p2 // 25) % 25)
        arr = [base, base + 3, base + 7, base + 12, base + 20]
        bs_cases: list[tuple[list[int], int, int]] = [
            ([], base, not_found),
            ([base], base, offset),
            (arr, arr[0], offset),
            (arr, arr[-1], len(arr) - 1 + offset),
            (arr, base + 4, not_found),
        ]
        cases = [_jcase([cast("JsonValue", a), t], e) for a, t, e in bs_cases]
        return "debugging", fn_name, prompt, golden, wrong, cases

    if family == 11:
        # Debugging / bug-fix: init-to-zero bug on max drop (negative values) or max gain (positive values).
        floor_val = p1 % 80
        mult = 1 + (p2 % 20)
        is_gain = (p1 // 80) % 2 == 1
        if is_gain:
            fn_name = "max_gain"
            wrong = (
                f"def {fn_name}(nums: list[int]) -> int:\n"
                f"    low = 0\n"
                f"    best = {floor_val}\n"
                f"    for x in nums:\n"
                f"        if x < low:\n"
                f"            low = x\n"
                f"        elif (x - low) * {mult} > best:\n"
                f"            best = (x - low) * {mult}\n"
                f"    return best\n"
            )
            golden = (
                f"def {fn_name}(nums: list[int]) -> int:\n"
                f"    if not nums:\n"
                f"        return {floor_val}\n"
                f"    low = nums[0]\n"
                f"    best = {floor_val}\n"
                f"    for x in nums[1:]:\n"
                f"        if x < low:\n"
                f"            low = x\n"
                f"        elif (x - low) * {mult} > best:\n"
                f"            best = (x - low) * {mult}\n"
                f"    return best\n"
            )
            prompt = (
                f"Fix the bug in the Python function below so `{fn_name}(nums: list[int]) -> int` returns "
                f"`max({floor_val}, max_{{i < j}} (nums[j] - nums[i]) * {mult})` even when all numbers are positive.\n\n"
                f"```python\n{wrong}```"
            )

            def _g11_gain(xs: list[int]) -> int:
                if not xs:
                    return floor_val
                low = xs[0]
                best = floor_val
                for x in xs[1:]:
                    if x < low:
                        low = x
                    elif (x - low) * mult > best:
                        best = (x - low) * mult
                return best

            off = 5 + ((p2 // 20) % 10)
            gain_span = floor_val + 4
            mg_inputs = [
                [],
                [off],
                [off, off + 2, off + gain_span],
                [off + 10, off + 3, off + 9, off + 2],
                [-4, 2, 10 + floor_val, 3],
            ]
            cases = [_jcase([cast("JsonValue", xs)], _g11_gain(xs)) for xs in mg_inputs]
            return "debugging", fn_name, prompt, golden, wrong, cases

        fn_name = "max_drop"
        wrong = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    peak = 0\n"
            f"    best = {floor_val}\n"
            f"    for x in nums:\n"
            f"        if x > peak:\n"
            f"            peak = x\n"
            f"        elif (peak - x) * {mult} > best:\n"
            f"            best = (peak - x) * {mult}\n"
            f"    return best\n"
        )
        golden = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    if not nums:\n"
            f"        return {floor_val}\n"
            f"    peak = nums[0]\n"
            f"    best = {floor_val}\n"
            f"    for x in nums[1:]:\n"
            f"        if x > peak:\n"
            f"            peak = x\n"
            f"        elif (peak - x) * {mult} > best:\n"
            f"            best = (peak - x) * {mult}\n"
            f"    return best\n"
        )
        prompt = (
            f"Fix the bug in the Python function below so `{fn_name}(nums: list[int]) -> int` returns "
            f"`max({floor_val}, max_{{i < j}} (nums[i] - nums[j]) * {mult})` even when all numbers are negative.\n\n"
            f"```python\n{wrong}```"
        )

        def _g11_drop(xs: list[int]) -> int:
            if not xs:
                return floor_val
            peak = xs[0]
            best = floor_val
            for x in xs[1:]:
                if x > peak:
                    peak = x
                elif (peak - x) * mult > best:
                    best = (peak - x) * mult
            return best

        off = 5 + ((p2 // 20) % 10)
        drop_span = floor_val + 4
        md_inputs = [
            [],
            [-off],
            [-off, -off - drop_span, -off - 2],
            [-10 - floor_val, -2, -9 - floor_val, -1],
            [4, 10 + floor_val, 3, 8],
        ]
        cases = [_jcase([cast("JsonValue", xs)], _g11_drop(xs)) for xs in md_inputs]
        return "debugging", fn_name, prompt, golden, wrong, cases

    if family == 12:
        # Strings: run-length encoding filtered by minimum run length (tests flush-at-end boundary).
        min_run = 1 + (p1 % 2)
        fn_name = "rle_runs"
        golden = (
            f"def {fn_name}(s: str) -> list[list[object]]:\n"
            f"    if not s:\n"
            f"        return []\n"
            f"    out: list[list[object]] = []\n"
            f"    cur, cnt = s[0], 1\n"
            f"    for ch in s[1:]:\n"
            f"        if ch == cur:\n"
            f"            cnt += 1\n"
            f"        else:\n"
            f"            if cnt >= {min_run}:\n"
            f"                out.append([cur, cnt])\n"
            f"            cur, cnt = ch, 1\n"
            f"    if cnt >= {min_run}:\n"
            f"        out.append([cur, cnt])\n"
            f"    return out\n"
        )
        wrong = (
            f"def {fn_name}(s: str) -> list[list[object]]:\n"
            f"    if not s:\n"
            f"        return []\n"
            f"    out: list[list[object]] = []\n"
            f"    cur, cnt = s[0], 1\n"
            f"    for ch in s[1:]:\n"
            f"        if ch == cur:\n"
            f"            cnt += 1\n"
            f"        else:\n"
            f"            if cnt >= {min_run}:\n"
            f"                out.append([cur, cnt])\n"
            f"            cur, cnt = ch, 1\n"
            f"    return out\n"
        )
        c_a = chr(ord("a") + (p2 % 10))
        c_b = chr(ord("k") + ((p2 // 10) % 10))
        c_c = chr(ord("u") + ((p2 // 100) % 6))
        prompt = (
            f"Write a Python function `{fn_name}(s: str) -> list[list[object]]` that run-length encodes "
            f"consecutive identical characters in `s` as `[char, count]` pairs, keeping only runs with "
            f"`count >= {min_run}` (return `[]` for empty `s`)."
        )

        def _g12(s: str) -> list[JsonValue]:
            if not s:
                return []
            out: list[JsonValue] = []
            cur, cnt = s[0], 1
            for ch in s[1:]:
                if ch == cur:
                    cnt += 1
                else:
                    if cnt >= min_run:
                        out.append([cur, cnt])
                    cur, cnt = ch, 1
            if cnt >= min_run:
                out.append([cur, cnt])
            return out

        rle_inputs = ["", c_a, c_a * 3 + c_b + c_c * 2, c_b * 2 + c_a * 4]
        cases = [_jcase([s], _g12(s)) for s in rle_inputs]
        return "strings", fn_name, prompt, golden, wrong, cases

    if family == 13:
        # Dicts/aggregation: filter `(key, val)` pairs by `val >= min_val`, sum per key, return sorted `[key, total]`.
        min_val = (p1 % 15) - 3
        fn_name = "sum_by_key"
        golden = (
            f"def {fn_name}(pairs: list[list[object]]) -> list[list[object]]:\n"
            f"    totals: dict[str, int] = {{}}\n"
            f"    for k, v in pairs:\n"
            f"        if v >= {min_val}:\n"
            f"            totals[k] = totals.get(k, 0) + v\n"
            f"    return [[k, totals[k]] for k in sorted(totals)]\n"
        )
        wrong = golden.replace(f"if v >= {min_val}:", f"if v > {min_val}:")
        k1 = f"k{p2 % 7}"
        k2 = f"m{(p2 // 7) % 7}"
        k3 = f"a{(p2 // 49) % 7}"
        prompt = (
            f"Write a Python function `{fn_name}(pairs: list[list[object]]) -> list[list[object]]` that "
            f"takes `[key, value]` pairs, keeps entries with `value >= {min_val}`, sums values per key, "
            f"and returns `[[key, total], ...]` sorted alphabetically by `key`."
        )

        def _g13(pairs: list[list[JsonValue]]) -> list[JsonValue]:
            totals: dict[str, int] = {}
            for pair in pairs:
                k = str(pair[0])
                v = int(str(pair[1]))
                if v >= min_val:
                    totals[k] = totals.get(k, 0) + v
            return [[k, totals[k]] for k in sorted(totals)]

        agg_inputs: list[list[list[JsonValue]]] = [
            [],
            [[k1, min_val], [k1, min_val + 4], [k2, min_val - 1], [k3, min_val + 2]],
            [[k2, min_val], [k3, min_val], [k2, min_val + 3]],
        ]
        cases = [_jcase([cast("JsonValue", inp)], _g13(inp)) for inp in agg_inputs]
        return "dicts", fn_name, prompt, golden, wrong, cases

    if family == 14:
        # Sorting & intervals: merge overlapping closed intervals (or within `gap`).
        gap = p1 % 2
        fn_name = "merge_spans"
        golden = (
            f"def {fn_name}(intervals: list[list[int]]) -> list[list[int]]:\n"
            f"    if not intervals:\n"
            f"        return []\n"
            f"    ordered = sorted(intervals)\n"
            f"    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]\n"
            f"    for lo, hi in ordered[1:]:\n"
            f"        if lo <= merged[-1][1] + {gap}:\n"
            f"            if hi > merged[-1][1]:\n"
            f"                merged[-1][1] = hi\n"
            f"        else:\n"
            f"            merged.append([lo, hi])\n"
            f"    return merged\n"
        )
        wrong = golden.replace(
            "            if hi > merged[-1][1]:\n                merged[-1][1] = hi\n",
            "            merged[-1][1] = hi\n",
        )
        b0 = (p2 % 11) - 4
        gap_desc = "overlapping or adjacent (within 1)" if gap == 1 else "overlapping"
        prompt = (
            f"Write a Python function `{fn_name}(intervals: list[list[int]]) -> list[list[int]]` that "
            f"merges all {gap_desc} closed integer intervals `[start, end]` and returns the merged list "
            "sorted by start."
        )

        def _g14(intervals: list[list[int]]) -> list[JsonValue]:
            if not intervals:
                return []
            ordered = sorted(intervals)
            merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
            for lo, hi in ordered[1:]:
                if lo <= merged[-1][1] + gap:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            return [cast("JsonValue", m) for m in merged]

        iv_inputs = [
            [],
            [[b0, b0 + 2]],
            [[b0 + 5, b0 + 7], [b0, b0 + 10], [b0 + 2, b0 + 4]],
            [[b0 + 12, b0 + 15], [b0, b0 + 3], [b0 + 4, b0 + 6]],
        ]
        cases = [_jcase([cast("JsonValue", iv)], _g14(iv)) for iv in iv_inputs]
        return "sorting_dedup", fn_name, prompt, golden, wrong, cases

    if family == 15:
        # Dynamic programming: count ordered ways to reach `n` using steps `(1, 2, big_step)`.
        big_step = 3 + (p1 % 2)
        fn_name = "count_step_ways"
        golden = (
            f"def {fn_name}(n: int) -> int:\n"
            f"    if n < 0:\n"
            f"        return 0\n"
            f"    dp = [0] * (n + 1)\n"
            f"    dp[0] = 1\n"
            f"    for i in range(1, n + 1):\n"
            f"        for s in (1, 2, {big_step}):\n"
            f"            if i >= s:\n"
            f"                dp[i] += dp[i - s]\n"
            f"    return dp[n]\n"
        )
        wrong = golden.replace(f"for s in (1, 2, {big_step}):", "for s in (1, 2):")
        prompt = (
            f"Write a Python function `{fn_name}(n: int) -> int` that returns the number of ordered ways "
            f"to climb `n` steps taking `1`, `2`, or `{big_step}` steps at a time (`0` for `n < 0`, `1` for `n == 0`)."
        )

        def _g15(n: int) -> int:
            if n < 0:
                return 0
            dp = [0] * (n + 1)
            dp[0] = 1
            for i in range(1, n + 1):
                for s in (1, 2, big_step):
                    if i >= s:
                        dp[i] += dp[i - s]
            return dp[n]

        extra_n = 5 + (p2 % 5)
        cases = [_jcase([n], _g15(n)) for n in (-1, 0, 1, 2, big_step, extra_n)]
        return "dp_recursion", fn_name, prompt, golden, wrong, cases

    if family == 16:
        # Multi-function: cooperating helper `digit_sum` + main aggregator `sum_digit_div`.
        # Skip divisors 3 and 9 where `x % d == 0` is mathematically equivalent to `digit_sum(x) % d == 0`.
        divisor = (2, 4, 5, 7)[p1 % 4]
        fn_name = "sum_digit_div"
        golden = (
            "def _digit_sum(x: int) -> int:\n"
            "    total = 0\n"
            "    x = abs(x)\n"
            "    while x > 0:\n"
            "        total += x % 10\n"
            "        x //= 10\n"
            "    return total\n\n"
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    return sum(x for x in nums if x > 0 and _digit_sum(x) % {divisor} == 0)\n"
        )
        wrong = f"def {fn_name}(nums: list[int]) -> int:\n    return sum(x for x in nums if x > 0 and x % {divisor} == 0)\n"
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> int` (using a helper function for digit sums) "
            f"that returns the sum of all strictly positive integers `x` in `nums` whose decimal digit sum is "
            f"divisible by `{divisor}`."
        )

        def _g16(xs: list[int]) -> int:
            return sum(x for x in xs if x > 0 and sum(int(ch) for ch in str(x)) % divisor == 0)

        # Include a number whose digit sum is divisible by `divisor` while `x % divisor != 0` (e.g. 10 + (divisor - 1)).
        probe_a = 10 + (divisor - 1)
        probe_b = 20 + ((2 * divisor - 2) % 10)
        shift = (p2 % 5) * 10
        mf_inputs = [[], [-12, 0, divisor], [probe_a, probe_b, divisor * 10 + 1, 100 + shift]]
        cases = [_jcase([cast("JsonValue", xs)], _g16(xs)) for xs in mf_inputs]
        return "multi_function", fn_name, prompt, golden, wrong, cases

    # family == 17: Boundary loops — second-largest DISTINCT integer (dedup + negatives + short list).
    default_val = -(1 + (p1 % 50))
    fn_name = "second_largest"
    golden = (
        f"def {fn_name}(nums: list[int]) -> int:\n"
        f"    uniq = sorted(set(nums))\n"
        f"    if len(uniq) < 2:\n"
        f"        return {default_val}\n"
        f"    return uniq[-2]\n"
    )
    wrong = (
        f"def {fn_name}(nums: list[int]) -> int:\n"
        f"    if len(nums) < 2:\n"
        f"        return {default_val}\n"
        f"    return sorted(nums)[-2]\n"
    )
    prompt = (
        f"Write a Python function `{fn_name}(nums: list[int]) -> int` that returns the second-largest "
        f"distinct integer in `nums`, or `{default_val}` if `nums` has fewer than 2 distinct values."
    )

    def _g17(xs: list[int]) -> int:
        u = sorted(set(xs))
        return default_val if len(u) < 2 else u[-2]

    b = (p2 % 20) - 8
    sl_inputs = [[], [b], [b, b, b], [b, b + 5, b + 5, b + 2], [-20, -3, -3, -9]]
    cases = [_jcase([cast("JsonValue", xs)], _g17(xs)) for xs in sl_inputs]
    return "boundary_loops", fn_name, prompt, golden, wrong, cases


def make_broad_code(seed: int, *, split: TaskSplit = "train") -> Task:  # noqa: PLR0914
    """Generate a diverse split-partitioned Python coding task across 8 categories (18 families) with unit tests."""
    rng = _rng_for(f"broad_code_{split}", seed)
    category = ""
    fn_name = ""
    prompt = ""
    golden = ""
    wrong = ""
    cases: list[JsonValue] = []
    canon = ""
    for _ in range(512):
        family = rng.randrange(18)
        p1 = rng.randint(0, 9999)
        p2 = rng.randint(0, 9999)
        category, fn_name, prompt, golden, wrong, cases = _build_broad_code_family(family, p1, p2, rng)
        p_digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).hexdigest()
        canon = f"broad_code:{category}:{fn_name}:{p_digest}"
        if _split_bucket(canon) != split:
            cases = []
            continue
        break
    if not cases:  # pragma: no cover - unreachable with 512 draws
        raise RuntimeError(f"Failed to generate broad Python code task for split={split!r}, seed={seed}")

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=f"```python\n{golden}```")
    return Task(
        task_id=f"broad_code_{split}_{seed}",
        group_id=canon,
        domain="code",
        prompt_turns=(user_turn,),
        private_key={
            "language": "python",
            "category": category,
            "function_name": fn_name,
            "cases": cases,
            "golden_solution": golden,
            "wrong_mutation": wrong,
            "canonical_key": canon,
        },
        max_new_tokens=256,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


def make_unique_broad_code_panel(
    ns_base: int,
    seed: int,
    count: int,
    *,
    split: TaskSplit = "train",
) -> list[Task]:
    """Generate `count` deterministic broad Python tasks with strictly unique prompts and canonical keys."""
    return _make_unique_panel(
        ns_base,
        seed,
        count,
        lambda cand_seed, _idx: make_broad_code(cand_seed, split=split),
        split=split,
        max_attempts=512,
        label="broad_code",
    )


# ---------------------------------------------------------------------------
# Python-interpreter tool-calling tasks (`run_python`, clean + debug-and-fix)
# ---------------------------------------------------------------------------

PYTHON_TOOL_DECLARATION = ToolDeclaration(
    name="run_python",
    description="Execute a Python 3 script in an isolated sandbox and return captured stdout or any error.",
    parameters={
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
)

_PYTOOL_LABELS: tuple[str, ...] = ("alpha", "bravo", "cedar", "delta", "ember", "flint", "grove", "haven")
_PYTOOL_KEEP_SETS: tuple[tuple[str, str], ...] = (
    ("aeiou", "vowels (a, e, i, o, u)"),
    ("abcdefghijklm", "letters in a-m"),
    ("nopqrstuvwxyz", "letters in n-z"),
    ("rstlne", "letters in r, s, t, l, n, e"),
)


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def _build_python_tool_family(  # noqa: PLR0914
    family: int,
    rng: random.Random,
) -> tuple[str, str, int, str, str, str]:
    """Return `(family_name, user_prompt, expected_int, golden_code, buggy_code, buggy_error)`."""
    if family == 0:
        lo = rng.randint(15, 95)
        hi = lo + rng.randint(45, 160)
        a = rng.randint(3, 29)
        b = rng.randint(5, 47)
        m = rng.randint(13, 89)
        ans = sum((i * a + b) % m for i in range(lo, hi + 1))
        prompt = (
            f"Compute the sum of `(i * {a} + {b}) % {m}` for all integers `i` from `{lo}` to `{hi}` inclusive. "
            "Use the `run_python` tool to calculate the exact value and place the final integer inside \\boxed{...}."
        )
        golden = f"total = sum((i * {a} + {b}) % {m} for i in range({lo}, {hi} + 1))\nprint(total)\n"
        buggy = f"total = sum((i * {a} + {b}) % {m} for i in range({lo}, {hi} + 1))\nprint(totl)\n"
        return "arith_combo", prompt, ans, golden, buggy, "NameError: name 'totl' is not defined"

    if family == 1:
        n_rows = rng.randint(5, 7)
        labels = rng.sample(_PYTOOL_LABELS, n_rows)
        rows = [(lbl, rng.randint(2, 24), rng.randint(11, 89)) for lbl in labels]
        thresh = rng.randint(6, 15)
        ans = sum(q * p for _, q, p in rows if q >= thresh)
        rows_txt = ", ".join(f"({lbl!r}, {q}, {p})" for lbl, q, p in rows)
        prompt = (
            f"Given order records `(item, qty, unit_price)`: `[{rows_txt}]`, compute the total revenue "
            f"`sum(qty * unit_price)` over records with `qty >= {thresh}`. "
            "Use the `run_python` tool and write the final integer inside \\boxed{...}."
        )
        golden = f"rows = [{rows_txt}]\nans = sum(q * p for _, q, p in rows if q >= {thresh})\nprint(ans)\n"
        buggy = f"rows = [{rows_txt}]\nans = sum(q * p for q, p in rows if q >= {thresh})\nprint(ans)\n"
        return (
            "table_stats",
            prompt,
            ans,
            golden,
            buggy,
            "ValueError: too many values to unpack (expected 2, got 3)",
        )

    if family == 2:
        lo = rng.randint(20, 160)
        hi = lo + rng.randint(60, 190)
        ans = sum(n for n in range(lo, hi + 1) if _is_prime_int(n))
        prompt = (
            f"Find the sum of all prime numbers between `{lo}` and `{hi}` inclusive. "
            "Use the `run_python` tool and place the final integer inside \\boxed{...}."
        )
        golden = (
            "def is_prime(n: int) -> bool:\n"
            "    if n < 2:\n"
            "        return False\n"
            "    d = 2\n"
            "    while d * d <= n:\n"
            "        if n % d == 0:\n"
            "            return False\n"
            "        d += 1\n"
            "    return True\n\n"
            f"print(sum(n for n in range({lo}, {hi} + 1) if is_prime(n)))\n"
        )
        buggy = golden.replace("    d = 2\n", "    d = 0\n", 1)
        return "prime_divisors", prompt, ans, golden, buggy, "ZeroDivisionError: division by zero"

    if family == 3:
        length = rng.randint(18, 30)
        alpha = "abcdefghijklmnopqrstuvwxyz"
        keep_str, keep_desc = rng.choice(_PYTOOL_KEEP_SETS)
        keep_set = set(keep_str)
        text = "".join(rng.choice(alpha) for _ in range(length))
        while not any(ch in keep_set for ch in text):
            text = "".join(rng.choice(alpha) for _ in range(length))
        ans = sum((idx + 1) * (ord(ch) - 96) for idx, ch in enumerate(text) if ch in keep_set)
        prompt = (
            f"For the lowercase string `{text}`, compute the weighted checksum "
            f"`sum((idx + 1) * (ord(ch) - 96))` using 0-based index `idx` over characters that are {keep_desc}. "
            "Use the `run_python` tool and write the final integer inside \\boxed{...}."
        )
        golden = (
            f"s = {text!r}\n"
            f"keep = set({keep_str!r})\n"
            "print(sum((i + 1) * (ord(c) - 96) for i, c in enumerate(s) if c in keep))\n"
        )
        buggy = (
            f"s = {text!r}\n"
            f"keep = set({keep_str!r})\n"
            "print(sum((i + 1) * (ord(c) - 'a') for i, c in enumerate(s) if c in keep))\n"
        )
        return (
            "string_transform",
            prompt,
            ans,
            golden,
            buggy,
            "TypeError: unsupported operand type(s) for -: 'int' and 'str'",
        )

    if family == 4:
        # Translate a multi-step word problem into executable Python calculations.
        boxes = rng.randint(14, 65)
        per_box = rng.randint(12, 48)
        unit_cost = rng.randint(7, 35)
        sold = rng.randint(40, boxes * per_box - 25)
        sell_price = unit_cost + rng.randint(4, 19)
        overhead = rng.randint(120, 650)
        ans = sold * sell_price - (boxes * per_box * unit_cost + overhead)
        prompt = (
            f"A distributor buys {boxes} boxes containing {per_box} parts each at ${unit_cost} per part, "
            f"plus ${overhead} in shipping overhead. It sells {sold} parts at ${sell_price} each. "
            "What is the net profit (revenue minus total cost, in dollars)? "
            "Use the `run_python` tool and place the final integer inside \\boxed{...}."
        )
        golden = (
            f"cost = {boxes} * {per_box} * {unit_cost} + {overhead}\n"
            f"rev = {sold} * {sell_price}\n"
            "print(rev - cost)\n"
        )
        buggy = (
            f"cost = {boxes} * {per_box} * {unit_cost} + {overhead}\n"
            f"rev = {sold} * {sell_price}\n"
            "print(revenue - cost)\n"
        )
        return "word_problem_py", prompt, ans, golden, buggy, "NameError: name 'revenue' is not defined"

    if family == 5:
        # Structured JSON-like record filtering and aggregation.
        depts = ("ops", "eng", "sales")
        target_dept = rng.choice(depts)
        recs = [
            {
                "dept": rng.choice(depts),
                "active": rng.random() < 0.7,
                "units": rng.randint(5, 45),
                "rate": rng.randint(12, 95),
            }
            for _ in range(7)
        ]
        recs[0]["dept"] = target_dept
        recs[0]["active"] = True
        ans = sum(int(r["units"]) * int(r["rate"]) for r in recs if r["dept"] == target_dept and r["active"])
        recs_lit = repr(recs)
        prompt = (
            f"Given records `records = {recs_lit}`, compute the total `units * rate` across all records "
            f"where `dept == {target_dept!r}` and `active` is `True`. "
            "Use the `run_python` tool and place the final integer inside \\boxed{...}."
        )
        golden = (
            f"records = {recs_lit}\n"
            f"print(sum(r['units'] * r['rate'] for r in records if r['dept'] == {target_dept!r} and r['active']))\n"
        )
        buggy = (
            f"records = {recs_lit}\n"
            f"print(sum(r['unit'] * r['rate'] for r in records if r['dept'] == {target_dept!r} and r['active']))\n"
        )
        return "structured_records_py", prompt, ans, golden, buggy, "KeyError: 'unit'"

    if family == 6:
        # Debugging a buggy snippet supplied in the user prompt and running the corrected version.
        lo = rng.randint(10, 45)
        hi = lo + rng.randint(35, 95)
        mod = rng.randint(3, 9)
        # Ensure `hi` satisfies `i % mod == rem` so omitting `hi` always changes the answer by `hi * hi`.
        rem = hi % mod
        ans = sum(i * i for i in range(lo, hi + 1) if i % mod == rem)
        shown_bug = (
            "total = 0\n"
            f"for i in range({lo}, {hi}):\n"
            f"    if i % {mod} == {rem}:\n"
            "        total += i * i\n"
            "print(total)\n"
        )
        prompt = (
            f"The snippet below is meant to compute `sum(i * i for i in range({lo}, {hi} + 1) if i % {mod} == {rem})` "
            "inclusive of both endpoints, but has an off-by-one bug:\n"
            f"```python\n{shown_bug}```\n"
            "Fix and run it with the `run_python` tool, then place the final integer inside \\boxed{...}."
        )
        golden = shown_bug.replace(f"range({lo}, {hi})", f"range({lo}, {hi} + 1)")
        buggy = shown_bug.replace(f"range({lo}, {hi})", f"range({lo}, {hi} + 1, 0)")
        return "debug_snippet_py", prompt, ans, golden, buggy, "ValueError: range() arg 3 must not be zero"

    # family == 7: Calculator-assisted grounding over active vs superseded records (separate augmented track).
    lead = rng.choice(_GROUNDED_NAMES)
    distractor_lead = rng.choice([n for n in _GROUNDED_NAMES if n != lead])
    project = rng.choice(_GROUNDED_PROJECTS)
    city_a, city_b = rng.sample(_GROUNDED_CITIES, 2)
    units = rng.randint(14, 65)
    active_cost = rng.randint(145, 985)
    foil_cost = rng.randint(145, 985)
    while foil_cost == active_cost:
        foil_cost = rng.randint(145, 985)
    surcharge = rng.randint(25, 350)
    ans = units * active_cost + surcharge
    prompt = (
        f"[DOC-11] Legacy memo: Project {project} previously listed {distractor_lead} at hub {city_b} "
        f"with deprecated unit cost {foil_cost} credits (superseded).\n"
        f"[DOC-17] Project {project} is assigned to lead {lead} at hub {city_a} with {units} authorized units.\n"
        f"[DOC-23] Active unit cost for Project {project} at hub {city_a} is {active_cost} credits, "
        f"with a flat hub surcharge of {surcharge} credits.\n\n"
        f"Using only the active records above, use the `run_python` tool to compute "
        f"`units * unit_cost + surcharge` for Project {project} at hub {city_a}, and write the final integer inside \\boxed{{...}}."
    )
    golden = f"print({units} * {active_cost} + {surcharge})\n"
    buggy = f"print({units} * {str(active_cost)!r} + {surcharge})\n"
    return (
        "grounded_records_py",
        prompt,
        ans,
        golden,
        buggy,
        'TypeError: can only concatenate str (not "int") to str',
    )


_PYTOOL_NAME_TYPOS: tuple[str, ...] = ("totl", "res_val", "out_sum", "subtotal", "acc_val")


def _syntax_bug_for_script(code: str) -> tuple[str, str]:
    """Strip one closing parenthesis on the last `print(...)` line to produce a realistic SyntaxError."""
    lines = code.splitlines()
    for idx in range(len(lines) - 1, -1, -1):
        if "print(" in lines[idx] and lines[idx].rstrip().endswith(")"):
            broken = lines[idx].rstrip()[:-1]
            patched = [*lines[:idx], broken, *lines[idx + 1 :]]
            return "\n".join(patched) + "\n", f"SyntaxError: '(' was never closed (<script>, line {idx + 1})"
    return code + "(\n", f"SyntaxError: '(' was never closed (<script>, line {len(lines) + 1})"


def _family_error_diagnosis(family_name: str, err: str) -> str:
    if family_name == "arith_combo":
        return f"The sandbox raised {err}. I will replace the undefined variable name with `total` and re-run."
    if family_name == "table_stats":
        return (
            f"The sandbox raised {err}. Each tuple has 3 elements `(item, qty, unit_price)`, "
            "so I will unpack `(_, q, p)` and re-run."
        )
    if family_name == "prime_divisors":
        return f"The sandbox raised {err}. Trial division must start at `d = 2` instead of `0`, so I will fix `d = 2` and re-run."
    if family_name == "word_problem_py":
        return f"The sandbox raised {err}. I will use the defined variable `rev` and re-run."
    if family_name == "structured_records_py":
        return f"The sandbox raised {err}. The record key is `'units'`, not `'unit'`, so I will fix it and re-run."
    if family_name == "debug_snippet_py":
        return f"The sandbox raised {err}. `range` step cannot be 0, so I will remove the step argument and re-run."
    if family_name == "grounded_records_py":
        return f"The sandbox raised {err}. Unit cost must be an integer rather than a string, so I will fix it and re-run."
    return f"The sandbox raised {err}. `ord(c)` is an integer, so I will subtract `96` instead of `'a'` and re-run."


def _build_python_debug_steps(
    family_name: str,
    golden: str,
    default_buggy: str,
    default_err: str,
    dbg_rng: random.Random,
) -> list[tuple[str, str, str]]:
    """Return 1 or 2 `(buggy_code, buggy_error, fix_think)` failure steps leading to `golden`."""
    # Vary NameError identifier on arith_combo so the model generalizes beyond `totl`.
    fam_buggy = default_buggy
    fam_err = default_err
    if family_name == "arith_combo":
        bad_var = dbg_rng.choice(_PYTOOL_NAME_TYPOS)
        fam_buggy = default_buggy.replace("print(totl)", f"print({bad_var})", 1)
        fam_err = f"NameError: name {bad_var!r} is not defined"
    fam_diag = _family_error_diagnosis(family_name, fam_err)

    roll = dbg_rng.random()
    if roll < 0.25:
        # Two-failure recovery (call 1 SyntaxError -> call 2 runtime error -> call 3 golden), matching 3-call budget.
        syn_code, syn_err = _syntax_bug_for_script(fam_buggy)
        syn_diag = f"The sandbox raised {syn_err}. I will add the missing closing parenthesis and re-run."
        return [(syn_code, syn_err, syn_diag), (fam_buggy, fam_err, fam_diag)]
    if roll < 0.55:
        # Single-failure SyntaxError recovery directly to golden.
        syn_code, syn_err = _syntax_bug_for_script(golden)
        syn_diag = f"The sandbox raised {syn_err}. I will close the parenthesis on `print(...)` and re-run."
        return [(syn_code, syn_err, syn_diag)]
    return [(fam_buggy, fam_err, fam_diag)]


def make_python_tool_task(  # noqa: PLR0914
    seed: int,
    *,
    split: TaskSplit = "train",
    include_debug_turn: bool | None = None,
) -> Task:
    """Generate a split-partitioned `run_python` tool-calling task with clean or error-recovery reference trace."""
    rng = _rng_for(f"pytool_{split}", seed)
    family_name = ""
    prompt = ""
    ans = 0
    golden = ""
    buggy = ""
    buggy_err = ""
    canon = ""
    for _ in range(512):
        fam = rng.randrange(8)
        family_name, prompt, ans, golden, buggy, buggy_err = _build_python_tool_family(fam, rng)
        p_digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).hexdigest()
        canon = f"pytool:{family_name}:{p_digest}"
        if _split_bucket(canon) == split:
            break
    else:  # pragma: no cover - unreachable with 512 draws
        raise RuntimeError(f"Failed to generate python tool task for split={split!r}, seed={seed}")

    sys_turn = ChatTurn(
        role="system",
        content=(
            "You may call the `run_python` tool to execute Python 3 code in an isolated sandbox and inspect stdout, "
            "then write the final answer inside \\boxed{...}."
        ),
        tools=(PYTHON_TOOL_DECLARATION,),
    )
    user_turn = ChatTurn(role="user", content=prompt)
    use_debug = (rng.random() < 0.30) if include_debug_turn is None else include_debug_turn

    turns: list[ChatTurn] = [sys_turn, user_turn]
    if use_debug:
        dbg_rng = _rng_for(f"pytool_debug_{split}", seed)
        fail_steps = _build_python_debug_steps(family_name, golden, buggy, buggy_err, dbg_rng)
        prev_think: str | None = None
        for step_idx, (step_code, step_err, fix_think) in enumerate(fail_steps, start=1):
            call_id = f"call_py_{step_idx}"
            turns.extend(
                (
                    ChatTurn(
                        role="assistant",
                        content="",
                        think=prev_think,
                        tool_calls=(ToolCall(id=call_id, name="run_python", arguments={"code": step_code}),),
                    ),
                    ChatTurn(
                        role="tool",
                        content="",
                        tool_responses=(
                            ToolResponse(
                                id=call_id,
                                name="run_python",
                                content={"ok": False, "stdout": "", "error": step_err, "truncated": False},
                            ),
                        ),
                    ),
                )
            )
            prev_think = fix_think
        final_call_id = f"call_py_{len(fail_steps) + 1}"
        turns.extend(
            (
                ChatTurn(
                    role="assistant",
                    content="",
                    think=prev_think,
                    tool_calls=(ToolCall(id=final_call_id, name="run_python", arguments={"code": golden}),),
                ),
                ChatTurn(
                    role="tool",
                    content="",
                    tool_responses=(
                        ToolResponse(
                            id=final_call_id,
                            name="run_python",
                            content={"ok": True, "stdout": f"{ans}\n", "error": None, "truncated": False},
                        ),
                    ),
                ),
                ChatTurn(
                    role="assistant",
                    content=f"After fixing the script error, the computed result is \\boxed{{{ans}}}.",
                ),
            )
        )
    else:
        turns.extend(
            (
                ChatTurn(
                    role="assistant",
                    content="",
                    tool_calls=(ToolCall(id="call_py_1", name="run_python", arguments={"code": golden}),),
                ),
                ChatTurn(
                    role="tool",
                    content="",
                    tool_responses=(
                        ToolResponse(
                            id="call_py_1",
                            name="run_python",
                            content={"ok": True, "stdout": f"{ans}\n", "error": None, "truncated": False},
                        ),
                    ),
                ),
                ChatTurn(role="assistant", content=f"The computed result is \\boxed{{{ans}}}."),
            )
        )

    return Task(
        task_id=f"pytool_{family_name}_{split}_{seed}",
        group_id=canon,
        domain="tools",
        prompt_turns=(sys_turn, user_turn),
        private_key={
            "tool_kind": "python_repl",
            "family": family_name,
            "expected_answer": str(ans),
            "answer_format": "integer",
            "canonical_key": canon,
            "reference_code": golden,
            "has_debug_turn": use_debug,
        },
        max_new_tokens=256,
        reference_conversation=ChatConversation(turns=tuple(turns)),
    )


def make_unique_python_tool_panel(
    ns_base: int,
    seed: int,
    count: int,
    *,
    split: TaskSplit = "train",
) -> list[Task]:
    """Generate `count` deterministic `run_python` tasks with strictly unique prompts and canonical keys."""
    return _make_unique_panel(
        ns_base,
        seed,
        count,
        lambda cand_seed, _idx: make_python_tool_task(cand_seed, split=split),
        split=split,
        max_attempts=512,
        label="python_tool",
    )
