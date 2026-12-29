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
from aro.data.ifeval_verifier import (
    ASCII_WORD_RE,
    WORD_RE,
    check_ifeval_instruction,
    count_sentences,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tokenizers import Tokenizer

type TaskDomain = Literal["chat", "math", "code", "tools", "grounded"]
type GroundedVariant = Literal["normal", "swapped", "missing", "reordered"]
type TaskSplit = Literal["train", "dev", "locked"]
type ArithmeticDifficulty = Literal["c0", "c1", "c2", "c3"]
type PrimitiveMathOp = Literal["mul", "add_sub", "div_reduce", "compare"]
type VerifiedIFCategory = Literal[
    "brief",
    "combo",
    "paragraphs",
    "keywords_case",
    "placeholders_lists",
    "lengths",
    "format_endings",
]
type ContractCodeStyle = Literal["prose", "docstring", "examples"]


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
# Shared deterministic base-10 arithmetic trace renderer
# ---------------------------------------------------------------------------


def _pow10(exp: int) -> int:
    """Return exact integer `10 ** exp` for non-negative `exp` with concrete `int` return type."""
    val = 1
    for _ in range(exp):
        val *= 10
    return val


def _is_pow10(n: int) -> bool:
    """Return True iff positive `n` is a power of ten (`1, 10, 100, ...`)."""
    s = str(n)
    return s[0] == "1" and all(ch == "0" for ch in s[1:])


def _fmt_rhs(n: int) -> str:
    """Wrap negative integers in parentheses when used on the right of an infix operator."""
    return f"({n})" if n < 0 else str(n)


def _mul_complexity(n: int) -> tuple[int, int]:
    """Rank multiplier complexity by nonzero digit count first, then total digit width."""
    s = str(n)
    return (sum(1 for ch in s if ch != "0"), len(s))


def render_add_steps(a: int, b: int) -> str:
    """Render deterministic base-10 right-to-left column addition with explicit carries."""
    if a == 0 or b == 0:
        return f"{a} + {_fmt_rhs(b)} = {a + b}"
    if a < 0 and b < 0:
        ua, ub = -a, -b
        return f"{a} + ({b}) = -({ua} + {ub})\n{render_add_steps(ua, ub)}\n{a} + ({b}) = {a + b}"
    if a < 0:
        if b == -a:
            return f"{a} + {b} = 0"
        return f"{a} + {b} = {b} - {-a}\n{render_sub_steps(b, -a)}"
    if b < 0:
        if a == -b:
            return f"{a} + ({b}) = 0"
        return f"{a} + ({b}) = {a} - {-b}\n{render_sub_steps(a, -b)}"
    if a < 10 and b < 10:
        return f"{a} + {b} = {a + b}"

    da = [int(ch) for ch in reversed(str(a))]
    db = [int(ch) for ch in reversed(str(b))]
    width = max(len(da), len(db))
    carry = 0
    steps: list[str] = []
    for i in range(width):
        x = da[i] if i < len(da) else 0
        y = db[i] if i < len(db) else 0
        col_sum = x + y + carry
        expr = f"{x} + {y} + {carry}" if carry else f"{x} + {y}"
        if col_sum >= 10 and i < width - 1:
            steps.append(f"{expr} = {col_sum} carry {col_sum // 10}")
            carry = col_sum // 10
        else:
            steps.append(f"{expr} = {col_sum}")
            carry = 0
    return f"{a} + {b}: {', '.join(steps)} -> {a + b}"


def render_sub_steps(a: int, b: int) -> str:
    """Render deterministic base-10 right-to-left column subtraction with explicit borrows."""
    if b == 0:
        return f"{a} - 0 = {a}"
    if a == b:
        return f"{a} - {_fmt_rhs(b)} = 0"
    if a == 0:
        return f"0 - {_fmt_rhs(b)} = {-b}"
    if b < 0:
        return f"{a} - ({b}) = {a} + {-b}\n{render_add_steps(a, -b)}"
    if a < 0:
        ua = -a
        return f"{a} - {b} = -({ua} + {b})\n{render_add_steps(ua, b)}\n{a} - {b} = {a - b}"
    if a < b:
        return f"{a} - {b} = -({b} - {a})\n{render_sub_steps(b, a)}\n{a} - {b} = {a - b}"
    if a < 10 and b < 10:
        return f"{a} - {b} = {a - b}"

    da = [int(ch) for ch in reversed(str(a))]
    db = [int(ch) for ch in reversed(str(b))]
    borrow = 0
    steps: list[str] = []
    for i, x_orig in enumerate(da):
        y = db[i] if i < len(db) else 0
        x_after = x_orig - borrow
        if x_after < y:
            x_eff = x_after + 10
            diff = x_eff - y
            if borrow:
                steps.append(f"borrow 1 ({x_orig} + 10 - 1 = {x_eff}): {x_eff} - {y} = {diff}")
            else:
                steps.append(f"borrow 1: {x_eff} - {y} = {diff}")
            borrow = 1
        else:
            diff = x_after - y
            if borrow and x_after == 0 and y == 0 and i == len(da) - 1:
                steps.append(f"{x_orig} - 1 = 0")
            elif borrow:
                steps.append(f"{x_orig} - 1 = {x_after}, {x_after} - {y} = {diff}")
            else:
                steps.append(f"{x_orig} - {y} = {diff}")
            borrow = 0
    return f"{a} - {b}: {'; '.join(steps)} -> {a - b}"


def _render_mul_by_digit(n: int, digit: int) -> str:
    """Render right-to-left base-10 multiplication of multi-digit `n` by single digit `digit` (2..9)."""
    digits = [int(ch) for ch in reversed(str(n))]
    carry = 0
    steps: list[str] = []
    for i, d in enumerate(digits):
        val = d * digit + carry
        expr = f"{d} * {digit} + {carry}" if carry else f"{d} * {digit}"
        if val >= 10 and i < len(digits) - 1:
            steps.append(f"{expr} = {val} carry {val // 10}")
            carry = val // 10
        else:
            steps.append(f"{expr} = {val}")
            carry = 0
    return f"{n} * {digit}: {', '.join(steps)} -> {n * digit}"


def render_mul_steps(a: int, b: int) -> str:
    """Render deterministic base-10 digit-by-digit multiplication with carries, shifts, and column sums."""
    if a == 0 or b == 0:
        return f"{a} * {_fmt_rhs(b)} = 0"
    ua, ub = abs(a), abs(b)
    if (ua < 10 and ub < 10) or _is_pow10(ua) or _is_pow10(ub):
        return f"{a} * {_fmt_rhs(b)} = {a * b}"

    m, k = (ub, ua) if _mul_complexity(ua) < _mul_complexity(ub) else (ua, ub)
    lines: list[str] = []
    if k < 10:
        lines.append(_render_mul_by_digit(m, k))
        lines.append(f"Product: {a} * {_fmt_rhs(b)} = {a * b}")
        return "\n".join(lines)

    shifted_rows: list[int] = []
    for pos, ch in enumerate(reversed(str(k))):
        d = int(ch)
        if d == 0:
            continue
        place = _pow10(pos)
        if d == 1:
            shifted = m * place
            lines.append(f"{m} * {place} = {shifted}")
            shifted_rows.append(shifted)
        else:
            lines.append(_render_mul_by_digit(m, d))
            row_val = m * d
            if place > 1:
                shifted = row_val * place
                lines.append(f"{row_val} * {place} = {shifted}")
                shifted_rows.append(shifted)
            else:
                shifted_rows.append(row_val)

    acc = shifted_rows[0]
    for nxt in shifted_rows[1:]:
        lines.append(render_add_steps(acc, nxt))
        acc += nxt
    lines.append(f"Product: {a} * {_fmt_rhs(b)} = {a * b}")
    return "\n".join(lines)


def render_div_steps(dividend: int, divisor: int) -> str:
    """Render signed/unsigned base-10 long division showing quotient, remainder, and check equation."""
    if dividend == 0:
        return f"0 / {_fmt_rhs(divisor)} = 0 (check: {divisor} * 0 + 0 = 0)"
    ua, ub = abs(dividend), abs(divisor)
    uq, _ = divmod(ua, ub)
    q = -uq if (dividend < 0) ^ (divisor < 0) else uq
    r = dividend - divisor * q
    if ua < ub:
        return f"{ua} < {ub}: quotient 0, remainder {r} (check: {divisor} * 0 + {_fmt_rhs(r)} = {dividend})"

    steps: list[str] = []
    rem = 0
    started = False
    for ch in str(ua):
        cur = rem * 10 + int(ch)
        if not started and cur < ub:
            rem = cur
            continue
        started = True
        qd = cur // ub
        new_rem = cur - qd * ub
        steps.append(f"{cur} = {ub} * {qd} + {new_rem}")
        rem = new_rem
    summary = (
        f"{dividend} / {_fmt_rhs(divisor)} = {q}"
        if r == 0
        else f"Quotient {q}, remainder {r}"
    )
    return f"{ua} / {ub}: {'; '.join(steps)}\n{summary} (check: {divisor} * {_fmt_rhs(q)} + {_fmt_rhs(r)} = {dividend})"


def render_gcd_steps(a: int, b: int) -> str:
    """Render Euclidean-algorithm remainder steps until 0 for positive `a` and `b`."""
    hi, lo = (a, b) if a >= b else (b, a)
    steps: list[str] = []
    while lo > 0:
        q, rem = divmod(hi, lo)
        steps.append(f"{hi} = {lo} * {q} + {rem}")
        hi, lo = lo, rem
    return f"Euclidean: {'; '.join(steps)} -> gcd({a}, {b}) = {hi}"


def render_reduce_fraction_steps(num: int, den: int) -> str:
    """Render Euclidean GCD and exact division steps to reduce positive `num/den` to lowest terms."""
    g = math.gcd(num, den)
    lines: list[str] = [render_gcd_steps(num, den)]
    if g == 1:
        lines.append(f"{num}/{den} is already reduced.")
    else:
        lines.append(render_div_steps(num, g))
        if den == g:
            lines.append(f"{den} / {g} = 1")
            lines.append(f"{num}/{den} = {num // g}")
        else:
            lines.append(render_div_steps(den, g))
            lines.append(f"{num}/{den} = {num // g}/{den // g}")
    return "\n".join(lines)


def render_cmp_steps(a: int, b: int) -> str:
    """Compare two integers by sign, digit count, and first differing digit (`<=` equality accepted)."""
    if a == b:
        return f"Compare {a} vs {b}: identical digits -> {a} == {b} ({a} <= {b} is true)."
    if a < 0 <= b:
        return f"Compare {a} vs {b}: negative < non-negative -> {a} < {b} ({a} <= {b} is true)."
    if b < 0 <= a:
        return f"Compare {a} vs {b}: non-negative > negative -> {a} > {b} ({a} <= {b} is false)."
    le_txt = "true" if a <= b else "false"
    if a >= 0:
        sa, sb = str(a), str(b)
        rel = "<" if a < b else ">"
        if len(sa) != len(sb):
            return f"Compare {a} vs {b}: {len(sa)} vs {len(sb)} digits -> {a} {rel} {b} ({a} <= {b} is {le_txt})."
        idx = next(i for i in range(len(sa)) if sa[i] != sb[i])
        place = _pow10(len(sa) - 1 - idx)
        return (
            f"Compare {a} vs {b}: {len(sa)} digits each, {place}s digit "
            f"{sa[idx]} {rel} {sb[idx]} -> {a} {rel} {b} ({a} <= {b} is {le_txt})."
        )
    ua, ub = -a, -b
    sa, sb = str(ua), str(ub)
    rel = "<" if a < b else ">"
    if len(sa) != len(sb):
        return (
            f"Compare {a} vs {b}: both negative, magnitudes {len(sa)} vs {len(sb)} digits "
            f"-> {a} {rel} {b} ({a} <= {b} is {le_txt})."
        )
    idx = next(i for i in range(len(sa)) if sa[i] != sb[i])
    place = _pow10(len(sa) - 1 - idx)
    mag_rel = "<" if sa[idx] < sb[idx] else ">"
    return (
        f"Compare {a} vs {b}: both negative, {len(sa)} digits each, {place}s magnitude digit "
        f"{sa[idx]} {mag_rel} {sb[idx]} -> {a} {rel} {b} ({a} <= {b} is {le_txt})."
    )


# ---------------------------------------------------------------------------
# Math generator (split-partitioned exact integer / reduced rational / linear)
# ---------------------------------------------------------------------------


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
) -> Task:
    """Generate a deterministic split-partitioned math task with base-10 step-by-step traces."""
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
        else:
            raise RuntimeError(f"No level 1 math problem routed to {split} for seed={seed}")
        prod = a * b
        ans = prod - c
        prompt = f"Compute {a} * {b} - {c}.{think_instr}"
        think_body = f"{render_mul_steps(a, b)}\n{render_sub_steps(prod, c)}"
        if request_think:
            think_body += f"\nVerify by reversing both operations. {ans} + {c} = {prod} and {prod} / {a} = {b}."
        answer_str = str(ans)
        sol_text = f"The result is \\boxed{{{answer_str}}}."
        answer_format = "integer"
    elif level == 2:
        (n_lo, n_hi), (d_lo, d_hi) = _MATH_L2_RANGES[difficulty]
        n1, d1, n2, d2 = 1, 2, 1, 3
        f1 = Fraction(n1, d1)
        f2 = Fraction(n2, d2)
        want_reducible: bool | None = bool(rng.getrandbits(1)) if split == "train" else None
        for attempt in range(256):
            n1, d1 = rng.randint(n_lo, n_hi), rng.randint(d_lo, d_hi)
            n2, d2 = rng.randint(n_lo, n_hi), rng.randint(d_lo, d_hi)
            # Balance the reduction the student actually sees in the trace.
            raw_num, raw_den = (n1 + n2, d1) if d1 == d2 else (n1 * d2 + n2 * d1, d1 * d2)
            is_red = math.gcd(raw_num, raw_den) > 1
            if want_reducible is not None and attempt < 192 and is_red != want_reducible:
                continue
            f1 = Fraction(n1, d1)
            f2 = Fraction(n2, d2)
            p1, p2 = (f1, f2) if f1 <= f2 else (f2, f1)
            canon = f"math2:{p1.numerator}/{p1.denominator}+{p2.numerator}/{p2.denominator}"
            if _split_bucket(canon) == split:
                break
        else:
            raise RuntimeError(f"No level 2 math problem routed to {split} for seed={seed}")
        frac = f1 + f2
        prompt = f"Express {n1}/{d1} + {n2}/{d2} as a reduced fraction or integer.{think_instr}"
        answer_str = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
        if d1 == d2:
            num, den = n1 + n2, d1
            think_body = (
                f"Fractions: {n1}/{d1} + {n2}/{d2} (same denominator {d1})\n"
                f"Numerator: {n1} + {n2}\n"
                f"{render_add_steps(n1, n2)}\n"
                f"Fraction: {num}/{den}\n"
                f"{render_reduce_fraction_steps(num, den)}"
            )
        else:
            c1, c2 = n1 * d2, n2 * d1
            num, den = c1 + c2, d1 * d2
            think_body = (
                f"Fractions: {n1}/{d1} + {n2}/{d2}\n"
                f"Cross 1: {n1} * {d2}\n"
                f"{render_mul_steps(n1, d2)}\n"
                f"Cross 1 result: {c1}\n"
                f"Cross 2: {n2} * {d1}\n"
                f"{render_mul_steps(n2, d1)}\n"
                f"Cross 2 result: {c2}\n"
                f"Denominator: {d1} * {d2}\n"
                f"{render_mul_steps(d1, d2)}\n"
                f"Denominator result: {den}\n"
                f"Numerator: {c1} + {c2}\n"
                f"{render_add_steps(c1, c2)}\n"
                f"Fraction: {num}/{den}\n"
                f"{render_reduce_fraction_steps(num, den)}"
            )
        if request_think:
            think_body += (
                f"\nVerify by multiplying both sides by {d1 * d2}. "
                f"{n1} * {d2} + {n2} * {d1} = {n1 * d2 + n2 * d1} = ({answer_str}) * {d1 * d2}."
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
            g_lin = math.gcd(a, b)
            canon = f"math3:{a // g_lin}:{b // g_lin}:{x}"
            if _split_bucket(canon) == split:
                break
        else:
            raise RuntimeError(f"No level 3 math problem routed to {split} for seed={seed}")
        rhs = a * x + b
        sign = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        prompt = f"Solve for x: {a}x {sign} = {rhs}.{think_instr}"
        answer_str = str(x)
        diff = rhs - b
        iso_step = (
            render_sub_steps(rhs, b)
            if b > 0
            else (render_add_steps(rhs, -b) if b < 0 else f"{a}x = {rhs}")
        )
        sub_check = f"{a * x} + {b} = {rhs}" if b >= 0 else f"{a * x} - {abs(b)} = {rhs}"
        think_body = (
            f"Isolate {a}x: {iso_step}\n"
            f"{a}x = {diff}\n"
            f"{render_div_steps(diff, a)}\n"
            f"Verify x = {x}: {a} * {_fmt_rhs(x)} = {a * x}, {sub_check}"
        )
        sol_text = f"Therefore x = \\boxed{{{answer_str}}}."
        answer_format = "integer"

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(
        role="assistant",
        content=sol_text if request_think else f"{think_body}\n{sol_text}",
        think=think_body if request_think else None,
    )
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
        max_new_tokens=640 if level == 2 else 384,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


def _sample_primitive_mul(rng: random.Random) -> tuple[str, str, str, str]:
    """Sample `(prompt, trace, answer_str, canon)` for primitive multiplication (1-3 x 1-3 digits + edges)."""
    mode = rng.randrange(10)
    if mode == 0:
        a = rng.choice((0, 1, 10, 100, 1000, -10))
        b = rng.randint(-99, 999)
    elif mode <= 3:
        a = rng.randint(10, 999)
        b = rng.randint(2, 9)
        if rng.random() < 0.5:
            a, b = b, a
    elif mode <= 6:
        a = rng.randint(11, 99)
        b = rng.randint(11, 99)
    else:
        a = rng.randint(100, 999)
        b = rng.randint(11, 299)
        if rng.random() < 0.15:
            b = -b
    lo_f, hi_f = (a, b) if a <= b else (b, a)
    canon = f"prim_mul:{lo_f}:{hi_f}"
    prompt = f"Compute {a} * {_fmt_rhs(b)}. Write the final answer inside \\boxed{{...}}."
    trace = render_mul_steps(a, b)
    return prompt, trace, str(a * b), canon


def _sample_primitive_add_sub(rng: random.Random) -> tuple[str, str, str, str]:
    """Sample `(prompt, trace, answer_str, canon)` for multi-carry add, cross-zero borrow, signed, and zero."""
    mode = rng.randrange(4)
    if mode == 0:
        # Multi-carry addition (2-4 digits, biased toward carries including boundary rollovers).
        if rng.random() < 0.25:
            a = rng.choice((99, 199, 299, 999, 1999, 2099)) + rng.randint(-2, 0)
            b = rng.randint(1, 999)
        else:
            a = rng.randint(15, 4999)
            b = rng.randint(15, 4999)
        lo_f, hi_f = (a, b) if a <= b else (b, a)
        canon = f"prim_add:{lo_f}:{hi_f}"
        prompt = f"Compute {a} + {b}. Write the final answer inside \\boxed{{...}}."
        return prompt, render_add_steps(a, b), str(a + b), canon
    if mode == 1:
        # Cross-zero borrow subtraction (e.g., 1004 - 237, 2000 - 418, 1204 - 226).
        thousands = rng.randint(1, 5)
        zeros_kind = rng.randrange(3)
        if zeros_kind == 0:
            a = thousands * 1000
        elif zeros_kind == 1:
            a = thousands * 1000 + rng.randint(1, 9)
        else:
            a = thousands * 1000 + rng.randint(1, 9) * 100 + rng.randint(0, 9)
        b = rng.randint(7, a - 1)
        canon = f"prim_sub:{a}:{b}"
        prompt = f"Compute {a} - {b}. Write the final answer inside \\boxed{{...}}."
        return prompt, render_sub_steps(a, b), str(a - b), canon
    if mode == 2:
        # General subtraction including `a < b` negative differences.
        a = rng.randint(5, 2500)
        b = rng.randint(5, 2500)
        canon = f"prim_sub:{a}:{b}"
        prompt = f"Compute {a} - {b}. Write the final answer inside \\boxed{{...}}."
        return prompt, render_sub_steps(a, b), str(a - b), canon
    # Signed addition / subtraction and zero operands.
    a = rng.randint(-400, 400)
    b = rng.randint(-400, 400)
    if rng.random() < 0.15:
        if rng.random() < 0.5:
            a = 0
        else:
            b = 0
    if rng.random() < 0.5:
        lo_f, hi_f = (a, b) if a <= b else (b, a)
        canon = f"prim_add:{lo_f}:{hi_f}"
        prompt = f"Compute {a} + {_fmt_rhs(b)}. Write the final answer inside \\boxed{{...}}."
        return prompt, render_add_steps(a, b), str(a + b), canon
    canon = f"prim_sub:{a}:{b}"
    prompt = f"Compute {a} - {_fmt_rhs(b)}. Write the final answer inside \\boxed{{...}}."
    return prompt, render_sub_steps(a, b), str(a - b), canon


def _sample_primitive_div_reduce(rng: random.Random) -> tuple[str, str, str, str, Literal["integer", "reduced_rational"]]:
    """Sample exact division, quotient/remainder, Euclidean GCD, or fraction reduction."""
    mode = rng.randrange(4)
    if mode == 0:
        d = rng.randint(2, 35)
        q = rng.randint(-45, 45)
        a = d * q
        canon = f"prim_div_exact:{a}:{d}"
        prompt = f"Compute {a} / {d}. Write the final answer inside \\boxed{{...}}."
        return prompt, render_div_steps(a, d), str(q), canon, "integer"
    if mode == 1:
        d = rng.randint(3, 35)
        q = rng.randint(2, 65)
        r = rng.randint(1, d - 1)
        a = d * q + r
        ask_rem = bool(rng.getrandbits(1))
        # Both answers occur in either long-division demonstration.
        canon = f"prim_div_qr:{a}:{d}"
        if ask_rem:
            prompt = f"What is the remainder when {a} is divided by {d}? Write the final answer inside \\boxed{{...}}."
            ans = str(r)
        else:
            prompt = f"What is the integer quotient when {a} is divided by {d}? Write the final answer inside \\boxed{{...}}."
            ans = str(q)
        return prompt, render_div_steps(a, d), ans, canon, "integer"
    if mode == 2:
        if rng.random() < 0.5:
            g = rng.randint(2, 18)
            a = g * rng.randint(2, 24)
            b = g * rng.randint(2, 24)
        else:
            a = rng.randint(15, 450)
            b = rng.randint(12, 450)
        lo_f, hi_f = (a, b) if a <= b else (b, a)
        canon = f"prim_gcd:{lo_f}:{hi_f}"
        prompt = f"Compute gcd({a}, {b}). Write the final answer inside \\boxed{{...}}."
        return prompt, render_gcd_steps(a, b), str(math.gcd(a, b)), canon, "integer"
    if rng.random() < 0.55:
        g = rng.randint(2, 16)
        num = g * rng.randint(1, 28)
        den = g * rng.randint(2, 24)
    else:
        num = rng.randint(3, 360)
        den = rng.randint(4, 240)
    frac = Fraction(num, den)
    ans = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
    canon = f"prim_red:{num}:{den}"
    prompt = f"Reduce the fraction {num}/{den} to lowest terms. Write the final answer inside \\boxed{{...}}."
    return prompt, render_reduce_fraction_steps(num, den), ans, canon, "reduced_rational"


def _sample_primitive_compare(rng: random.Random) -> tuple[str, str, str, str]:
    """Sample integer comparisons across tight `-1/0/+1` margins, digit-width jumps, negatives, and wide gaps."""
    margin_kind = rng.randrange(4)
    if margin_kind < 2:
        a = rng.randint(10, 9999)
        b = a + rng.choice((-1, 0, 1))
    elif margin_kind == 2:
        base_edge = rng.choice((9, 10, 99, 100, 999, 1000))
        a = base_edge + rng.randint(-5, 5)
        b = base_edge + rng.randint(-5, 5)
    else:
        a = rng.randint(-500, 5000)
        delta = rng.choice((-200, -50, -10, 10, 50, 200)) + rng.randint(-9, 9)
        b = a + delta
    rel = rng.choice(("<=", "<=", ">", "=="))
    ok = (a <= b) if rel == "<=" else ((a > b) if rel == ">" else (a == b))
    ans = "true" if ok else "false"
    # The trace reveals the full order, even for a single Boolean question.
    canon = f"prim_cmp:{min(a, b)}:{max(a, b)}"
    prompt = f"Is {a} {rel} {b}? Answer true or false inside \\boxed{{...}}."
    trace = f"{render_cmp_steps(a, b)}\nTherefore {a} {rel} {b} is {ans}."
    return prompt, trace, ans, canon


def make_primitive_math(
    seed: int,
    *,
    op: PrimitiveMathOp,
    split: TaskSplit = "train",
) -> Task:
    """Generate a split-partitioned primitive base-10 arithmetic task (`mul`, `add_sub`, `div_reduce`, `compare`)."""
    rng = _rng_for(f"prim_math_{op}_{split}", seed)

    prompt = ""
    trace = ""
    answer_str = ""
    canon = ""
    answer_format: Literal["integer", "reduced_rational", "boolean"] = "integer"
    for _ in range(256):
        if op == "mul":
            prompt, trace, answer_str, canon = _sample_primitive_mul(rng)
            answer_format = "integer"
        elif op == "add_sub":
            prompt, trace, answer_str, canon = _sample_primitive_add_sub(rng)
            answer_format = "integer"
        elif op == "div_reduce":
            prompt, trace, answer_str, canon, answer_format = _sample_primitive_div_reduce(rng)
        else:
            prompt, trace, answer_str, canon = _sample_primitive_compare(rng)
            answer_format = "boolean"
        if _split_bucket(canon) == split:
            break
    else:
        raise RuntimeError(f"No primitive calculation routed to {split} for seed={seed}")

    final_line = (
        f"The answer is \\boxed{{{answer_str}}}."
        if op == "compare"
        else f"The result is \\boxed{{{answer_str}}}."
    )
    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=f"{trace}\n{final_line}")
    return Task(
        task_id=f"prim_math_{op}_{split}_{seed}",
        group_id=canon,
        domain="math",
        prompt_turns=(user_turn,),
        private_key={
            "expected_answer": answer_str,
            "answer_format": answer_format,
            "canonical_key": canon,
            "math_kind": "primitive",
            "primitive_op": op,
            "require_think": False,
        },
        max_new_tokens=384,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


_WORD_PROB_NAMES: tuple[str, ...] = ("Maya", "Liam", "Nora", "Owen", "Priya", "Toby", "Elena", "Sam")
_WORD_PROB_ITEMS: tuple[str, ...] = ("pencils", "markers", "stickers", "bolts", "tiles", "folders")


def _wp_step(label: str, unit: str, body: str) -> str:
    """Format one labeled binary arithmetic step with explicit quantity name and unit."""
    return f"{label} ({unit}):\n{body}"


def _product_key(*pairs: tuple[int, int]) -> str:
    """Keep commutative products and reordering of whole terms in the same split."""
    terms = sorted((min(a, b), max(a, b)) for a, b in pairs)
    return ":".join(str(factor) for term in terms for factor in term)


def _build_word_problem_original(  # noqa: PLR0912, PLR0914, PLR0915
    fam: int,
    rng: random.Random,
    hi_mul: int,
    hi_small: int,
    name: str,
    item: str,
) -> tuple[str, str, str, int, str]:
    """Build one of the 6 core word-problem families upgraded to base-10 binary traces."""
    phrasing = rng.randrange(2)
    if fam == 0:
        boxes = rng.randint(4, hi_mul)
        per_box = rng.randint(3, hi_small)
        total = boxes * per_box
        sold = rng.randint(5, max(6, total - 4))
        rem = total - sold
        # Asking for sales or the remainder reveals the same partition.
        canon = f"wp0:{_product_key((boxes, per_box))}:{min(sold, rem)}"
        ask_sold = bool(rng.getrandbits(1))
        if ask_sold:
            ans = sold
            prompt = (
                f"After selling some {item}, a store has {rem} {item} left from {boxes} full boxes of {per_box} {item} each. "
                + f"How many {item} were sold? Write the final answer inside \\boxed{{...}}."
                if phrasing == 0
                else f"A store started with {boxes} boxes holding {per_box} {item} apiece and ended the day with {rem} {item}. "
                + f"How many {item} did it sell? Write the final answer inside \\boxed{{...}}."
            )
            trace = "\n".join(
                (
                    _wp_step(f"Initial {item}", item, render_mul_steps(boxes, per_box)),
                    _wp_step(f"Sold {item}", item, render_sub_steps(total, rem)),
                )
            )
        else:
            ans = rem
            prompt = (
                f"A store has {boxes} boxes with {per_box} {item} each. "
                + f"It sells {sold} {item}. How many {item} remain? "
                + "Write the final answer inside \\boxed{...}."
                if phrasing == 0
                else f"A shop sells {sold} {item} out of an inventory of {boxes} crates containing {per_box} {item} per crate. "
                + f"How many {item} are left? Write the final answer inside \\boxed{{...}}."
            )
            trace = "\n".join(
                (
                    _wp_step(f"Total {item}", item, render_mul_steps(boxes, per_box)),
                    _wp_step(f"Remaining {item}", item, render_sub_steps(total, sold)),
                )
            )
        return "inventory_sales", prompt, trace, ans, canon

    if fam == 1:
        q1 = rng.randint(2, hi_small)
        p1 = rng.randint(3, hi_small)
        q2 = rng.randint(2, hi_small)
        p2 = rng.randint(2, max(4, hi_small // 2 + 2))
        c1, c2 = q1 * p1, q2 * p2
        spent = c1 + c2
        paid = ((spent // 10) + rng.randint(1, 5)) * 10
        ans = paid - spent
        canon = f"wp1:{_product_key((q1, p1), (q2, p2))}:{paid}"
        prompt = (
            f"{name} buys {q1} notebooks at ${p1} each and {q2} pens at ${p2} each. "
            + f"{name} pays with ${paid}. How many dollars in change does {name} receive? "
            + "Write the final answer inside \\boxed{...}."
            if phrasing == 0
            else f"{name} hands a cashier ${paid} after picking up {q2} pens costing ${p2} each and {q1} notebooks at ${p1} apiece. "
            + f"How many dollars does {name} get back in change? Write the final answer inside \\boxed{{...}}."
        )
        trace = "\n".join(
            (
                _wp_step("Notebooks cost", "dollars", render_mul_steps(q1, p1)),
                _wp_step("Pens cost", "dollars", render_mul_steps(q2, p2)),
                _wp_step("Total spent", "dollars", render_add_steps(c1, c2)),
                _wp_step("Change received", "dollars", render_sub_steps(paid, spent)),
            )
        )
        return "shopping_change", prompt, trace, ans, canon

    if fam == 2:
        r1 = rng.randint(4, hi_mul)
        h1 = rng.randint(2, 7)
        r2 = rng.randint(3, hi_mul)
        h2 = rng.randint(2, 6)
        p1_v, p2_v = r1 * h1, r2 * h2
        ans = p1_v + p2_v
        canon = f"wp2:{_product_key((r1, h1), (r2, h2))}"
        prompt = (
            f"A workshop makes {r1} parts per hour for {h1} hours, then makes {r2} parts per hour for {h2} hours. "
            + "How many parts does it make in total? Write the final answer inside \\boxed{...}."
            if phrasing == 0
            else f"During an afternoon shift a line produces {r2} parts per hour for {h2} hours, following a morning run of {h1} hours at {r1} parts per hour. "
            + "How many parts are produced altogether? Write the final answer inside \\boxed{...}."
        )
        trace = "\n".join(
            (
                _wp_step("Phase 1 output", "parts", render_mul_steps(r1, h1)),
                _wp_step("Phase 2 output", "parts", render_mul_steps(r2, h2)),
                _wp_step("Total output", "parts", render_add_steps(p1_v, p2_v)),
            )
        )
        return "two_phase_rate", prompt, trace, ans, canon

    if fam == 3:
        box_size = rng.randint(4, 12)
        full_boxes = rng.randint(3, hi_small)
        kept = rng.randint(4, 24)
        per_tray = rng.randint(4, hi_small)
        total_needed = full_boxes * box_size + kept
        batches = (total_needed + per_tray - 1) // per_tray
        baked = batches * per_tray
        rem = baked - kept
        ans = rem // box_size
        canon = f"wp3:{_product_key((batches, per_tray))}:{kept}:{box_size}"
        prompt = (
            f"A bakery bakes {batches} trays of {per_tray} muffins, sets aside {kept} muffins, "
            + f"and packs the rest into boxes of {box_size}. How many full boxes can it pack? "
            + "Write the final answer inside \\boxed{...}."
            if phrasing == 0
            else f"Each gift box holds {box_size} muffins. If a bakery makes {batches} trays with {per_tray} muffins per tray and keeps {kept} for display, "
            + "how many complete gift boxes can be filled? Write the final answer inside \\boxed{...}."
        )
        trace = "\n".join(
            (
                _wp_step("Total baked", "muffins", render_mul_steps(batches, per_tray)),
                _wp_step("Left to pack", "muffins", render_sub_steps(baked, kept)),
                _wp_step("Full boxes", "boxes", render_div_steps(rem, box_size)),
            )
        )
        return "pack_boxes", prompt, trace, ans, canon

    if fam == 4:
        weekly = rng.randint(5, hi_mul)
        weeks = rng.randint(3, 9)
        bonus = rng.randint(10, 45)
        w_save = weekly * weeks
        saved = w_save + bonus
        short = rng.randint(10, 75)
        goal = saved + short
        ans = short
        canon = f"wp4:{_product_key((weekly, weeks))}:{bonus}:{goal}"
        prompt = (
            f"{name} saves ${weekly} per week for {weeks} weeks and receives a ${bonus} gift. "
            + f"If the bicycle costs ${goal}, how many more dollars does {name} need? "
            + "Write the final answer inside \\boxed{...}."
            if phrasing == 0
            else f"A bicycle is priced at ${goal}. {name} has a ${bonus} gift and puts aside ${weekly} each week for {weeks} weeks. "
            + f"How many additional dollars must {name} save? Write the final answer inside \\boxed{{...}}."
        )
        trace = "\n".join(
            (
                _wp_step(f"Savings over {weeks} weeks", "dollars", render_mul_steps(weekly, weeks)),
                _wp_step("Total saved", "dollars", render_add_steps(w_save, bonus)),
                _wp_step("Still needed", "dollars", render_sub_steps(goal, saved)),
            )
        )
        return "savings_goal", prompt, trace, ans, canon

    red = rng.randint(4, hi_mul)
    mult = rng.randint(2, 4)
    blue = red * mult
    diff = rng.randint(2, max(3, blue - 3))
    green = blue - diff
    red_blue = red + blue
    ans = red_blue + green
    canon = f"wp5:{red}:{mult}:{diff}"
    prompt = (
        f"A jar holds {red} red marbles, {mult} times as many blue marbles as red, "
        + f"and {diff} fewer green marbles than blue. How many marbles are in the jar in total? "
        + "Write the final answer inside \\boxed{...}."
        if phrasing == 0
        else f"There are {diff} fewer green marbles than blue marbles in a jar, {mult} times as many blue marbles as red marbles, "
        + f"and {red} red marbles. What is the total number of marbles? Write the final answer inside \\boxed{{...}}."
    )
    trace = "\n".join(
        (
            _wp_step("Blue marbles", "marbles", render_mul_steps(red, mult)),
            _wp_step("Green marbles", "marbles", render_sub_steps(blue, diff)),
            _wp_step("Red plus blue", "marbles", render_add_steps(red, blue)),
            _wp_step("Total marbles", "marbles", render_add_steps(red_blue, green)),
        )
    )
    return "marble_ratios", prompt, trace, ans, canon


def _build_word_problem_extended(  # noqa: PLR0912, PLR0914, PLR0915
    fam: int,
    rng: random.Random,
    hi_mul: int,
    hi_small: int,
    name: str,
    item: str,
) -> tuple[str, str, str, int, str]:
    """Build one of the 9 expanded word-problem families (rates, nested diffs, reverse %, remainder fractions, cents, time, unequal groups, comparisons, distractors)."""
    phrasing = rng.randrange(2)
    other_name = rng.choice([n for n in _WORD_PROB_NAMES if n != name])

    if fam == 6:
        # Unit rates with exact divisibility.
        pack_qty = rng.randint(3, min(12, hi_small))
        unit_price = rng.randint(4, hi_mul)
        pack_cost = pack_qty * unit_price
        want_qty = rng.randint(4, hi_mul)
        while want_qty == pack_qty:
            want_qty = rng.randint(4, hi_mul)
        ans = unit_price * want_qty
        canon = f"wp_unit_rate:{pack_qty}:{unit_price}:{want_qty}"
        prompt = (
            f"A pack of {pack_qty} {item} costs ${pack_cost}. At the same unit rate, how many dollars do {want_qty} {item} cost? "
            + "Write the final answer inside \\boxed{...}."
            if phrasing == 0
            else f"{name} wants to buy {want_qty} {item}. The supply shop sells {pack_qty} {item} for ${pack_cost} with a constant per-item price. "
            + "What is the cost in dollars? Write the final answer inside \\boxed{...}."
        )
        trace = "\n".join(
            (
                _wp_step("Unit price", "dollars per item", render_div_steps(pack_cost, pack_qty)),
                _wp_step(f"Cost of {want_qty} {item}", "dollars", render_mul_steps(unit_price, want_qty)),
            )
        )
        return "unit_rate", prompt, trace, ans, canon

    if fam == 7:
        # Nested differences (A -> B -> C; vary unknown target: C or sum A+B+C).
        a_val = rng.randint(15, hi_mul * 2 + 20)
        d1 = rng.randint(4, hi_small + 8)
        d2 = rng.randint(3, hi_small + 6)
        b_more = bool(rng.getrandbits(1))
        b_val = a_val + d1 if b_more else a_val - min(d1, a_val - 5)
        d1_eff = abs(b_val - a_val)
        c_more = bool(rng.getrandbits(1))
        c_val = b_val + d2 if c_more else b_val - min(d2, b_val - 3)
        d2_eff = abs(c_val - b_val)
        ask_total = bool(rng.getrandbits(1))
        third_name = rng.choice([n for n in _WORD_PROB_NAMES if n not in {name, other_name}])
        b_rel = f"{d1_eff} more" if b_more else f"{d1_eff} fewer"
        c_rel = f"{d2_eff} more" if c_more else f"{d2_eff} fewer"
        canon = f"wp_nested_diff:{int(ask_total)}:{a_val}:{b_val}:{c_val}"
        if ask_total:
            ab = a_val + b_val
            ans = ab + c_val
            prompt = (
                f"{name} collected {a_val} {item}. {other_name} collected {b_rel} {item} than {name}, "
                f"and {third_name} collected {c_rel} {item} than {other_name}. "
                f"How many {item} did all three collect together? Write the final answer inside \\boxed{{...}}."
            )
            step_b = render_add_steps(a_val, d1_eff) if b_more else render_sub_steps(a_val, d1_eff)
            step_c = render_add_steps(b_val, d2_eff) if c_more else render_sub_steps(b_val, d2_eff)
            trace = "\n".join(
                (
                    _wp_step(f"{other_name}'s {item}", item, step_b),
                    _wp_step(f"{third_name}'s {item}", item, step_c),
                    _wp_step(f"{name} and {other_name}", item, render_add_steps(a_val, b_val)),
                    _wp_step("Combined total", item, render_add_steps(ab, c_val)),
                )
            )
        else:
            ans = c_val
            prompt = (
                f"{third_name} has {c_rel} {item} than {other_name}. {other_name} has {b_rel} {item} than {name}, "
                + f"who has {a_val} {item}. How many {item} does {third_name} have? "
                + "Write the final answer inside \\boxed{...}."
                if phrasing == 0
                else f"{name} owns {a_val} {item}, {other_name} owns {b_rel} than {name}, and {third_name} owns {c_rel} than {other_name}. "
                + f"How many {item} does {third_name} own? Write the final answer inside \\boxed{{...}}."
            )
            step_b = render_add_steps(a_val, d1_eff) if b_more else render_sub_steps(a_val, d1_eff)
            step_c = render_add_steps(b_val, d2_eff) if c_more else render_sub_steps(b_val, d2_eff)
            trace = "\n".join(
                (
                    _wp_step(f"{other_name}'s {item}", item, step_b),
                    _wp_step(f"{third_name}'s {item}", item, step_c),
                )
            )
        return "nested_difference", prompt, trace, ans, canon

    if fam == 8:
        # Reverse percentage (exact integer divisibility chosen at generation time!).
        pct = rng.choice((10, 20, 25, 50))
        is_increase = bool(rng.getrandbits(1))
        factor_num = (100 + pct) if is_increase else (100 - pct)
        g_pf = math.gcd(factor_num, 100)
        red_num = factor_num // g_pf
        red_den = 100 // g_pf
        unit_k = rng.randint(3, max(8, hi_mul // 2 + 4))
        orig = unit_k * red_den
        new_val = unit_k * red_num
        ans = orig
        canon = f"wp_rev_pct:{'inc' if is_increase else 'dec'}:{pct}:{orig}"
        if is_increase:
            prompt = (
                f"After a {pct}% price increase, a jacket sells for ${new_val}. What was the original price in dollars? "
                + "Write the final answer inside \\boxed{...}."
                if phrasing == 0
                else f"Attendance rose by {pct}% this month to {new_val} visitors. How many visitors attended before the increase? "
                + "Write the final answer inside \\boxed{...}."
            )
            eff_pct_step = _wp_step("New percentage of original", "percent", render_add_steps(100, pct))
        else:
            prompt = (
                f"After a {pct}% discount, a coat costs ${new_val}. What was the original price in dollars before the discount? "
                + "Write the final answer inside \\boxed{...}."
                if phrasing == 0
                else f"A {pct}% reduction brought a monthly fee down to ${new_val}. What was the fee in dollars before the reduction? "
                + "Write the final answer inside \\boxed{...}."
            )
            eff_pct_step = _wp_step("Remaining percentage of original", "percent", render_sub_steps(100, pct))
        scaled = new_val * 100
        trace = "\n".join(
            (
                eff_pct_step,
                _wp_step("Scale by 100", "percent-units", render_mul_steps(new_val, 100)),
                _wp_step("Original value", "units", render_div_steps(scaled, factor_num)),
            )
        )
        return "reverse_percentage", prompt, trace, ans, canon

    if fam == 9:
        # Fractions of a remainder (exact divisibility guaranteed by construction).
        d1 = rng.choice((2, 3, 4, 5))
        d2 = rng.choice((2, 3, 4, 5))
        k_mult = rng.randint(2, max(5, hi_small // 2 + 2))
        total = d1 * d2 * k_mult
        used1 = total // d1
        rem1 = total - used1
        used2 = rem1 // d2
        ans = rem1 - used2
        canon = f"wp_frac_rem:{total}:{min(d1, d2)}:{max(d1, d2)}"
        prompt = (
            f"{name} starts with {total} {item}. {name} gives away 1/{d1} of them, then uses 1/{d2} of the remaining {item}. "
            + f"How many {item} does {name} have left? Write the final answer inside \\boxed{{...}}."
            if phrasing == 0
            else f"Out of {total} {item}, 1/{d1} are shipped first, and then 1/{d2} of what remains are damaged. "
            + f"How many undamaged {item} are left? Write the final answer inside \\boxed{{...}}."
        )
        trace = "\n".join(
            (
                _wp_step(f"First fraction (1/{d1})", item, render_div_steps(total, d1)),
                _wp_step("Remainder after first step", item, render_sub_steps(total, used1)),
                _wp_step(f"Second fraction (1/{d2} of remainder)", item, render_div_steps(rem1, d2)),
                _wp_step("Final remaining", item, render_sub_steps(rem1, used2)),
            )
        )
        return "fraction_of_remainder", prompt, trace, ans, canon

    if fam == 10:
        # Money in cents (convert dollars.cents -> exact integer cents).
        q1 = rng.randint(2, min(9, hi_small))
        p1_cents = rng.randint(1, 4) * 100 + rng.choice((15, 25, 35, 45, 55, 65, 75, 85, 95))
        q2 = rng.randint(2, min(8, hi_small))
        p2_cents = rng.choice((35, 45, 55, 65, 75, 85, 95, 115, 125))
        c1 = q1 * p1_cents
        c2 = q2 * p2_cents
        total_cents = c1 + c2
        paid_dollars = (total_cents // 100) + rng.randint(1, 5)
        paid_cents = paid_dollars * 100
        ask_change = bool(rng.getrandbits(1))
        p1_str = f"${p1_cents // 100}.{p1_cents % 100:02d}"
        p2_str = f"${p2_cents // 100}.{p2_cents % 100:02d}"
        # Both questions reveal the same total. Never split on an unseen payment.
        canon = f"wp_cents:{_product_key((q1, p1_cents), (q2, p2_cents))}"
        if ask_change:
            ans = paid_cents - total_cents
            prompt = (
                f"{name} buys {q1} snacks at {p1_str} each and {q2} drinks at {p2_str} each, and pays with ${paid_dollars}.00. "
                "How many cents in change does "
                f"{name} receive? Write the final answer inside \\boxed{{...}}."
            )
            trace = "\n".join(
                (
                    _wp_step("Snacks cost", "cents", render_mul_steps(q1, p1_cents)),
                    _wp_step("Drinks cost", "cents", render_mul_steps(q2, p2_cents)),
                    _wp_step("Total cost", "cents", render_add_steps(c1, c2)),
                    _wp_step("Amount paid", "cents", render_mul_steps(paid_dollars, 100)),
                    _wp_step("Change", "cents", render_sub_steps(paid_cents, total_cents)),
                )
            )
        else:
            ans = total_cents
            prompt = (
                f"At a kiosk, {q1} muffins cost {p1_str} each and {q2} apples cost {p2_str} each. "
                "What is the total cost in cents? Write the final answer inside \\boxed{...}."
            )
            trace = "\n".join(
                (
                    _wp_step("Muffins cost", "cents", render_mul_steps(q1, p1_cents)),
                    _wp_step("Apples cost", "cents", render_mul_steps(q2, p2_cents)),
                    _wp_step("Total cost", "cents", render_add_steps(c1, c2)),
                )
            )
        return "money_in_cents", prompt, trace, ans, canon

    if fam == 11:
        # Elapsed time in minutes with break subtraction.
        start_h = rng.randint(7, 13)
        start_m = rng.choice((0, 10, 15, 20, 25, 30, 35, 40, 45, 50))
        dur_min = rng.randint(75, 285)
        start_total = start_h * 60 + start_m
        end_total = start_total + dur_min
        end_h, end_m = divmod(end_total, 60)
        brk = rng.randint(10, 45)
        ans = dur_min - brk
        canon = f"wp_time:{start_total}:{end_total}:{brk}"
        prompt = (
            f"A seminar runs from {start_h}:{start_m:02d} to {end_h}:{end_m:02d} on the same day, with a {brk}-minute break in the middle. "
            + "How many minutes of active seminar time are there? Write the final answer inside \\boxed{...}."
            if phrasing == 0
            else f"{name} works from {start_h}:{start_m:02d} until {end_h}:{end_m:02d}, pausing for a {brk}-minute lunch break. "
            + f"How many minutes does {name} spend working? Write the final answer inside \\boxed{{...}}."
        )
        prompt = "Use the twenty-four-hour clock. " + prompt
        start_h_min = start_h * 60
        end_h_min = end_h * 60
        trace = "\n".join(
            (
                _wp_step("Start hours in minutes", "minutes", render_mul_steps(start_h, 60)),
                _wp_step("Start time from midnight", "minutes", render_add_steps(start_h_min, start_m)),
                _wp_step("End hours in minutes", "minutes", render_mul_steps(end_h, 60)),
                _wp_step("End time from midnight", "minutes", render_add_steps(end_h_min, end_m)),
                _wp_step("Total span", "minutes", render_sub_steps(end_total, start_total)),
                _wp_step("Active time after break", "minutes", render_sub_steps(dur_min, brk)),
            )
        )
        return "elapsed_time", prompt, trace, ans, canon

    if fam == 12:
        # Unequal groups / ratio sharing (exact integer shares).
        r_a = rng.randint(2, 5)
        r_b = rng.randint(2, 6)
        while r_a == r_b:
            r_b = rng.randint(2, 6)
        parts = r_a + r_b
        share_unit = rng.randint(4, max(10, hi_mul // 2 + 4))
        total = parts * share_unit
        ask_first = bool(rng.getrandbits(1))
        ans = (r_a * share_unit) if ask_first else (r_b * share_unit)
        target_person = name if ask_first else other_name
        target_ratio = r_a if ask_first else r_b
        # Reordering people or scaling both ratio terms preserves the two shares.
        canon = f"wp_unequal:{total}:{min(r_a, r_b) * share_unit}"
        prompt = (
            f"{name} and {other_name} split {total} {item} in the ratio {r_a}:{r_b}. "
            + f"How many {item} does {target_person} receive? Write the final answer inside \\boxed{{...}}."
            if phrasing == 0
            else f"A prize of {total} {item} is divided between {name} ({r_a} parts) and {other_name} ({r_b} parts). "
            + f"How many {item} go to {target_person}? Write the final answer inside \\boxed{{...}}."
        )
        trace = "\n".join(
            (
                _wp_step("Total ratio parts", "parts", render_add_steps(r_a, r_b)),
                _wp_step("Value of one part", item, render_div_steps(total, parts)),
                _wp_step(f"{target_person}'s share", item, render_mul_steps(target_ratio, share_unit)),
            )
        )
        return "unequal_groups", prompt, trace, ans, canon

    if fam == 13:
        # Comparison gap between two multi-step totals.
        n1 = rng.randint(3, hi_small)
        k1 = rng.randint(4, hi_mul)
        n2 = rng.randint(3, hi_small)
        k2 = rng.randint(4, hi_mul)
        t1 = n1 * k1
        t2 = n2 * k2
        if t1 == t2:
            k1 += 2
            t1 = n1 * k1
        hi_v, lo_v = (t1, t2) if t1 > t2 else (t2, t1)
        ans = hi_v - lo_v
        canon = f"wp_cmp_gap:{_product_key((n1, k1), (n2, k2))}"
        prompt = (
            f"Team A packs {n1} crates of {k1} {item} each, while Team B packs {n2} crates of {k2} {item} each. "
            + f"How many more {item} does the larger shipment have than the smaller shipment? "
            + "Write the final answer inside \\boxed{...}."
            if phrasing == 0
            else f"{name} stacks {n1} boxes of {k1} {item} and {other_name} stacks {n2} boxes of {k2} {item}. "
            + f"What is the positive difference between their total counts of {item}? Write the final answer inside \\boxed{{...}}."
        )
        trace = "\n".join(
            (
                _wp_step("First total", item, render_mul_steps(n1, k1)),
                _wp_step("Second total", item, render_mul_steps(n2, k2)),
                render_cmp_steps(t1, t2),
                _wp_step("Difference", item, render_sub_steps(hi_v, lo_v)),
            )
        )
        return "comparison_gap", prompt, trace, ans, canon

    # fam == 14: Irrelevant distractor numbers (must ignore unasked numbers!).
    rows = rng.randint(3, hi_small)
    per_row = rng.randint(4, hi_mul)
    added = rng.randint(5, hi_mul)
    distractor_age = rng.randint(18, 65)
    distractor_other = rng.randint(12, 95)
    distractor_room = rng.randint(101, 499)
    base_total = rows * per_row
    ans = base_total + added
    canon = f"wp_distract:{_product_key((rows, per_row))}:{added}"
    prompt = (
        f"In room {distractor_room}, {name} (age {distractor_age}) arranges {rows} shelves with {per_row} {item} on each shelf "
        + f"and adds {added} extra {item} from a cart. Across the hall are {distractor_other} folders. "
        + f"How many {item} did {name} arrange in room {distractor_room}? Write the final answer inside \\boxed{{...}}."
        if phrasing == 0
        else f"{name} keeps {distractor_other} notebooks in locker {distractor_room}. For a project, {name} buys {rows} kits of {per_row} {item} each "
        + f"plus {added} loose {item}. Ignoring unrelated items, how many {item} does {name} have for the project? "
        + "Write the final answer inside \\boxed{...}."
    )
    distractor_note = (
        f"Ignore unrelated numbers ({distractor_room}, {distractor_age}, {distractor_other})."
        if phrasing == 0
        else f"Ignore unrelated numbers ({distractor_other}, {distractor_room})."
    )
    trace = "\n".join(
        (
            distractor_note,
            _wp_step(f"Grouped {item}", item, render_mul_steps(rows, per_row)),
            _wp_step(f"Total {item}", item, render_add_steps(base_total, added)),
        )
    )
    return "distractor_numbers", prompt, trace, ans, canon


def make_word_problem(  # noqa: PLR0914
    seed: int,
    *,
    split: TaskSplit = "train",
    difficulty: Literal["c1", "c2", "c3"] = "c2",
) -> Task:
    """Generate a verified multi-step math word problem across 15 diverse families with base-10 traces."""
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
        fam = rng.randrange(15)
        name = rng.choice(_WORD_PROB_NAMES)
        item = rng.choice(_WORD_PROB_ITEMS)
        if fam < 6:
            fam_name, prompt, think_body, ans, canon = _build_word_problem_original(
                fam, rng, hi_mul, hi_small, name, item
            )
        else:
            fam_name, prompt, think_body, ans, canon = _build_word_problem_extended(
                fam, rng, hi_mul, hi_small, name, item
            )
        if _split_bucket(canon) == split:
            break
    else:
        raise RuntimeError(f"No word problem routed to {split} for seed={seed}")

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=f"{think_body}\nThe answer is \\boxed{{{ans}}}.")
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
        max_new_tokens=512,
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
) -> tuple[str, str, str, list[list[int]], Callable[[list[int]], int]]:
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
        mult_above = k + (aux - (k % aux))
        raw_inputs = [
            [],
            [k - 1, k, k + 1],
            [k, mult_above, mult_above + 1],
            [k - aux, k, k + aux],
            [rng.randint(k - 8, k + aux + 8) for _ in range(6)],
        ]
    return golden, wrong, prompt, raw_inputs, g_fn


def make_code(  # noqa: PLR0912, PLR0914
    seed: int,
    language: str = "python",
    *,
    split: TaskSplit = "train",
) -> Task:
    """Generate a split-partitioned pure-function coding task with pretested non-equivalent mutation."""
    rng = _rng_for(f"code_{language}_{split}", seed)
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
        if variant == 5 and k % aux == 0:
            continue
        # Canonicalize equivalent integer predicates to inclusive integer bounds BEFORE split routing!
        lo_incl = k if flip_op else k + 1
        if variant in {0, 2}:
            hi_incl = (k + aux - 1) if flip_op else (k + aux)
            canon = f"{language}:v{variant}:{lo_incl}:{hi_incl}"
        else:
            canon = f"{language}:v{variant}:{lo_incl}:{aux}"
        if _split_bucket(canon) != split:
            continue
        golden, wrong, prompt, raw_inputs, g_fn = _build_code_variant(
            language, variant, k, aux, flip_op, rng
        )
        cases = [{"args": [list(a)], "expected": g_fn(a)} for a in raw_inputs]
        break
    else:  # pragma: no cover - unreachable with 512 draws
        raise RuntimeError(f"Failed to generate verified non-equivalent {language} code task")

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=f"```{language}\n{golden}```")
    return Task(
        task_id=f"code_{language}_{split}_{seed}",
        group_id=f"code_{language}_{split}_{seed}",
        domain="code",
        prompt_turns=(user_turn,),
        private_key={
            "language": language,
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
    else:
        raise RuntimeError(f"No grounded task routed to {split} for seed={seed}")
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
    other_proj = ""
    other_city = ""
    if variant == "missing":
        other_proj = rng.choice([p for p in _GROUNDED_PROJECTS if p != project])
        other_city = rng.choice([c for c in _GROUNDED_CITIES if c not in {city_a, city_b}])
        facts = [
            facts[0],
            facts[1],
            (
                "unrelated_price",
                f"Current unit cost for Project {other_proj} at hub {other_city} is {active_cost} credits.",
            ),
        ]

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
    tag_to_label = {tag: doc_labels[i] for i, (tag, _) in enumerate(docs)}
    assign_id = tag_to_label["fact_assign"]
    order_id = tag_to_label["fact_order"]
    user_turn = ChatTurn(role="user", content=prompt_body)
    if insufficient:
        unrelated_id = tag_to_label["unrelated_price"]
        g_think = (
            f"Target: {project}, {city_a}.\n"
            f"Assignment: {assign_id}. Units: {order_id}, {units}.\n"
            f"Price: {unrelated_id}, {other_proj}, {other_city}. Mismatch.\n"
            f"No active price for {project} at {city_a}."
        )
    else:
        price_id = tag_to_label["fact_price"]
        g_think = (
            f"Target: {project}, {city_a}.\n"
            f"Assignment: {assign_id}. Units: {order_id}, {units}.\n"
            f"Price: {price_id}, {project}, {city_a}. Match.\n"
            f"{units} units at {active_cost} each.\n"
            f"{render_mul_steps(units, active_cost)}."
        )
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
        max_new_tokens=384,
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
    quote_only: bool = False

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
    # The declared tools can quote and check costs. None can place an order.
    request = "We need a quote for" if world.quote_only else "Order"
    user_turn = ChatTurn(
        role="user",
        content=(
            f"{prefix_ctx}{request} {world.quantity} units of {world.sku}. Our total budget limit is "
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
        max_new_tokens=512 if world.max_turns <= 4 else 768,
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
    else:
        raise RuntimeError(f"No tool world routed to {split} for seed={seed}")

    total = quantity * (unit_price + ship_per_unit) + handling_fee + tariff_fee + carrier_fee
    if split == "train" and rng.random() < 0.25:
        budget_limit = total + rng.choice((-1, 0, 1))
    else:
        offset = rng.randint(10, 60) if rng.random() < 0.5 else -rng.randint(10, 40)
        budget_limit = max(0, total + offset)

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
        quote_only=split == "train",
    )


def _exec_single_tool(world: ToolWorldState, call: ToolCall, transitions: list[str]) -> JsonValue:
    """Answer one call already checked against `expected_next_call`."""
    if call.name == "lookup_inventory":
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
        wh = call.arguments["warehouse"]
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
        transitions.append("check_warehouse_backup")
        return {"warehouse": wh, "status": "online", "handling_fee": world.backup_handling_fee}
    if call.name == "check_tariff":
        transitions.append("check_tariff")
        return {"sku": world.sku, "warehouse": world.backup_warehouse, "tariff_fee": world.tariff_fee}
    if call.name == "quote_shipment":
        transitions.append("quote_shipment")
        return {
            "warehouse": world.backup_warehouse,
            "quantity": world.quantity,
            "shipping_cost": world.quantity * world.shipping_per_unit,
            "handling_fee": world.backup_handling_fee,
        }
    transitions.append("verify_carrier")
    return {
        "warehouse": world.backup_warehouse,
        "quantity": world.quantity,
        "carrier_status": "available",
        "carrier_fee": world.carrier_fee,
    }


def advance(
    world: ToolWorldState,
    calls: Sequence[ToolCall],
) -> tuple[ToolWorldState, ChatTurn]:
    """Execute expected tool calls with unused IDs in order, binding responses to exact call IDs."""
    transitions = list(world.transitions_done)
    used_ids = set(world.used_call_ids)
    responses: list[ToolResponse] = []
    for call in calls:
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


def make_tool_world_reference_conversation(world: ToolWorldState) -> ChatConversation:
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
    running = item_cost + ship_cost
    fees_note = f"Shipping: {ship_cost}. Handling: {world.backup_handling_fee}."
    if world.tariff_fee > 0:
        fees_note += f" Tariff: {world.tariff_fee}."
    if world.carrier_fee > 0:
        fees_note += f" Carrier: {world.carrier_fee}."
    think_lines: list[str] = [
        f"Online warehouse: {world.backup_warehouse}.",
        f"Items: {render_mul_steps(world.quantity, world.unit_price)}",
        fees_note,
        render_add_steps(item_cost, ship_cost),
        render_add_steps(running, world.backup_handling_fee),
    ]
    running += world.backup_handling_fee
    if world.tariff_fee > 0:
        think_lines.append(render_add_steps(running, world.tariff_fee))
        running += world.tariff_fee
    if world.carrier_fee > 0:
        think_lines.append(render_add_steps(running, world.carrier_fee))
        running += world.carrier_fee
    think_lines.append(f"Total = {world.expected_final_total}.")
    think_lines.append(render_cmp_steps(world.expected_final_total, world.budget_limit))
    think_lines.append(f"within_budget = {'true' if world.within_budget else 'false'}.")
    think_str = "\n".join(think_lines)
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

    if "units" in constraints:
        units = constraints["units"]
        if not re.search(
            rf"\b(?:units?(?: count)?(?: is| are| of)?\s*[:=]?\s*{units}\b|{units}\s+units?\b)", cleaned, re.I
        ):
            return False, "wrong_unit_count"
    if "latency_ms" in constraints and not re.search(
        rf"\b{constraints['latency_ms']}\s*(?:ms|milliseconds?)\b", cleaned, re.I
    ):
        return False, "wrong_latency"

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
        "train_header_bullets",
        "train_header_numbered",
        "train_kv_crossed",
        "train_bare_bullets",
        "train_single_para_2_3",
        "train_multiturn_list_revision",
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
# Diverse train KV key vocabularies holding out dev (`Subject/Owner/Zone/Status`) and locked (`Project/Contact/Area/Status/Allocation`).
_TRAIN_KV_VOCABS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("Item", "Lead", "Region", "Count", "Delay", "State"),
    ("Entity", "Assignee", "Sector", "Quantity", "Response", "Condition"),
    ("Target", "Custodian", "Site", "Volume", "Timing", "Status"),
    ("Asset", "Steward", "District", "Load", "Metric", "Status"),
)
_TRAIN_REVISION_PAIRS: tuple[tuple[str, str], ...] = (
    ("- ", "+ "),
    ("- ", "• "),
    ("- ", "numbered"),
    ("* ", "- "),
    ("* ", "+ "),
    ("* ", "numbered"),
    ("+ ", "- "),
    ("+ ", "* "),
    ("+ ", "• "),
    ("numbered", "- "),
    ("numbered", "+ "),
    ("numbered", "* "),
)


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

    def grouped_facts(count: int) -> list[str]:
        """Fit all the facts into the requested number of items or sentences."""
        if count == 5:
            return fact_clauses
        totals = f"Unit count is {units} and latency is {latency} ms"
        if count == 4:
            return [*fact_clauses[:3], totals]
        if count == 3:
            return [fact_clauses[0], f"{owner} owns {subject} in zone {region}", totals]
        return [f"{subject} in zone {region} is owned by {owner} and has status {req_word}", totals]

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

    if family_name == "train_header_bullets":
        n_items = rng.randint(2, 5)
        marker = rng.choice(("- ", "* ", "+ ", "• "))
        chosen_clauses = grouped_facts(n_items)
        body_lines = _format_list_lines("bullet", chosen_clauses, bullet_prefix=marker)
        golden = "\n".join([header, *body_lines])
        prompt_text = (
            f"{facts_block}\n\n"
            f"Rewrite these facts with `{header}` alone on line 1, followed immediately on line 2 "
            f"(no blank line) by exactly {n_items} bullet lines starting with `{marker}`. "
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
        chosen_clauses = grouped_facts(n_items)
        body_lines = _format_list_lines("numbered", chosen_clauses)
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
    elif family_name == "train_kv_crossed":
        # Cross header presence (50% bare KV starting on line 1, 50% headed), 2-6 fields, key vocab, order, and status placement.
        k_item, k_lead, k_reg, k_cnt, k_lat, k_stat = rng.choice(_TRAIN_KV_VOCABS)
        has_header = bool(rng.getrandbits(1))
        status_standalone = bool(rng.getrandbits(1))
        if status_standalone:
            other_rows = [
                (k_item, subject, subject),
                (k_lead, owner, owner),
                (k_reg, region, region),
                (k_cnt, str(units), str(units)),
                (k_lat, f"{latency} ms", str(latency)),
            ]
            n_items = rng.randint(2, 6)
            chosen_kv = [(k_stat, req_word, req_word), *rng.sample(other_rows, n_items - 1)]
        else:
            other_rows = [
                (k_lead, owner, owner),
                (k_reg, region, region),
                (k_cnt, str(units), str(units)),
                (k_lat, f"{latency} ms", str(latency)),
            ]
            n_items = rng.randint(2, 5)
            chosen_kv = [(k_item, f"{subject} ({req_word})", subject), *rng.sample(other_rows, n_items - 1)]
        rng.shuffle(chosen_kv)
        keys = [k for k, _, _ in chosen_kv]
        vals = [v for _, v, _ in chosen_kv]
        kv_expected_facts: dict[str, JsonValue] = {k: fact for k, _, fact in chosen_kv}
        kv_lines = _format_list_lines("kv", vals, kv_keys=keys)
        keys_str = ", ".join(f"`{k}: `" for k in keys)
        forb_words: list[JsonValue] = [forb_word]
        if rng.random() < 0.5:
            extra_forb = rng.choice([w for w in _CHAT_FORBIDDEN_WORDS if w != forb_word])
            forb_words.append(extra_forb)
            forb_txt = f"avoid `{forb_word}` and `{extra_forb}`"
        else:
            forb_txt = f"omit `{forb_word}`"
        if has_header:
            golden = "\n".join([header, *kv_lines])
            prompt_text = (
                f"{facts_block}\n\n"
                f"Begin with `{header}` on line 1 and immediately list {n_items} key-value fields with prefixes "
                f"{keys_str} in that exact order (no blank lines, no extra text). Include `{req_word}` and {forb_txt}."
            )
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
                "forbidden_words": forb_words,
            }
        else:
            golden = "\n".join(kv_lines)
            bare_phrasing = rng.randrange(2)
            prompt_text = (
                f"{facts_block}\n\n"
                + f"Return ONLY {n_items} key-value lines (no header line, no blank lines) prefixed with "
                + f"{keys_str} in that exact order. Use `{req_word}` and {forb_txt}."
                if bare_phrasing == 0
                else f"{facts_block}\n\n"
                + f"Output {n_items} key-value lines starting directly on line 1 (no title, no blank lines, no commentary) "
                + f"with exact prefixes {keys_str} in order. Include `{req_word}` and {forb_txt}."
            )
            constraints = {
                "no_blank_lines": True,
                "exact_lines": n_items,
                "list_kind": "kv",
                "list_start_line": 0,
                "list_count": n_items,
                "kv_keys": list(keys),
                "kv_expected_facts": kv_expected_facts,
                "required_words": [req_word],
                "forbidden_words": forb_words,
            }
        prompt_turns = [ChatTurn(role="user", content=prompt_text)]
    elif family_name == "train_bare_bullets":
        n_items = rng.randint(2, 5)
        marker = rng.choice(("- ", "* ", "+ ", "• "))
        chosen_clauses = grouped_facts(n_items)
        golden = "\n".join(_format_list_lines("bullet", chosen_clauses, bullet_prefix=marker))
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
        chosen_clauses = grouped_facts(n_sents)
        sents = [f"{c}." for c in chosen_clauses]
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
    elif family_name == "train_multiturn_list_revision":
        n_items = rng.randint(2, 4)
        new_forb = rng.choice([w for w in _CHAT_FORBIDDEN_WORDS if w != forb_word])
        src_style, dst_style = rng.choice(_TRAIN_REVISION_PAIRS)
        has_header = bool(rng.getrandbits(1))
        chosen_clauses = grouped_facts(n_items)
        src_lines = (
            _format_list_lines("numbered", chosen_clauses)
            if src_style == "numbered"
            else _format_list_lines("bullet", chosen_clauses, bullet_prefix=src_style)
        )
        dst_lines = (
            _format_list_lines("numbered", chosen_clauses)
            if dst_style == "numbered"
            else _format_list_lines("bullet", chosen_clauses, bullet_prefix=dst_style)
        )
        src_desc = f"a numbered list `1. ` .. `{n_items}. `" if src_style == "numbered" else f"{n_items} bullets starting with `{src_style}`"
        dst_desc = f"a numbered list (`1. ` .. `{n_items}. `)" if dst_style == "numbered" else f"bullets starting with `{dst_style}`"
        if has_header:
            turn1_prompt = (
                f"{facts_block}\n\n"
                f"Write `{header}` on line 1 followed immediately by {src_desc}. "
                f"Include `{req_word}` and avoid `{forb_word}`."
            )
            turn1_reply = "\n".join([header, *src_lines])
            turn2_prompt = (
                f"Revise that output: keep `{header}` on line 1 with no blank lines, switch the "
                f"{n_items} items to {dst_desc}, and also avoid `{new_forb}`."
            )
            golden = "\n".join([header, *dst_lines])
            constraints = {
                "first_line": header,
                "no_blank_lines": True,
                "exact_lines": 1 + n_items,
                "list_kind": "numbered" if dst_style == "numbered" else "bullet",
                "bullet_prefix": "" if dst_style == "numbered" else dst_style,
                "list_start_line": 1,
                "list_count": n_items,
                "required_words": [req_word],
                "forbidden_words": [forb_word, new_forb],
            }
        else:
            turn1_prompt = (
                f"{facts_block}\n\n"
                f"Output ONLY {src_desc} with no header line and no blank lines. "
                f"Include `{req_word}` and avoid `{forb_word}`."
            )
            turn1_reply = "\n".join(src_lines)
            turn2_prompt = (
                f"Revise that output: keep no header line and no blank lines, convert the "
                f"{n_items} items to {dst_desc}, and also avoid `{new_forb}`."
            )
            golden = "\n".join(dst_lines)
            constraints = {
                "no_blank_lines": True,
                "exact_lines": n_items,
                "list_kind": "numbered" if dst_style == "numbered" else "bullet",
                "bullet_prefix": "" if dst_style == "numbered" else dst_style,
                "list_start_line": 0,
                "list_count": n_items,
                "required_words": [req_word],
                "forbidden_words": [forb_word, new_forb],
            }
        prompt_turns = [
            ChatTurn(role="user", content=turn1_prompt),
            ChatTurn(role="assistant", content=turn1_reply),
            ChatTurn(role="user", content=turn2_prompt),
        ]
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
        n_items = len(kv_rows)
        keys = [k for k, _, _ in kv_rows]
        vals = [v for _, v, _ in kv_rows]
        kv_expected_facts = {k: fact for k, _, fact in kv_rows}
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

    # Training rewrites must cover the input even if a reference drops a fact. KV tasks
    # request a subset of fields. Preserve the historical dev and locked rubrics.
    require_all = split == "train" and constraints.get("list_kind") != "kv"
    constraints["must_contain_facts"] = list(
        dict.fromkeys(
            val
            for val in (subject, owner, region, str(units), str(latency))
            if require_all or re.search(rf"(?i)(?<!\w){re.escape(val)}(?!\w)", golden) is not None
        )
    )

    if constraints.get("list_kind") != "kv":
        if require_all or "Units count" in golden:
            constraints["units"] = units
        if require_all or "Latency is" in golden:
            constraints["latency_ms"] = latency

    canon = f"comp_chat:{split}:{family_name}:{header}:{subject}:{owner}:{units}:{latency}"
    asst_turn = ChatTurn(role="assistant", content=golden)
    return Task(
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


# ---------------------------------------------------------------------------
# Format-only unconstrained-content Chat generator (no Facts block, 1..5 items)
# ---------------------------------------------------------------------------

_FMT_CHAT_HEADER_PREFIXES: tuple[str, ...] = (
    "NOTE",
    "BRIEF",
    "MEMO",
    "UPDATE",
    "LOG",
    "SYNC",
    "ALERT",
    "HANDOFF",
    "PLAN",
    "DISPATCH",
)
_FMT_CHAT_HEADER_SUBCODES: tuple[str, ...] = ("OPS", "ENG", "QA", "REL", "SRE", "DEV", "SYS", "CORE")
_FMT_CHAT_MARKERS: tuple[str, ...] = ("- ", "* ", "+ ", "• ", "numbered")
_FMT_CHAT_FORBIDDEN_WORDS: tuple[str, ...] = (
    "obsolete",
    "legacy",
    "urgent",
    "broken",
    "manual",
    "pending",
    "unknown",
    "draft",
    "temporary",
    "skipped",
    "archived",
    "retired",
    "fragile",
    "silent",
    "frozen",
    "random",
    "hidden",
    "cached",
    "unverified",
    "delayed",
    "stalled",
    "redundant",
    "tentative",
    "partial",
    "blocked",
    "expired",
    "abandoned",
    "deferred",
)
_FMT_CHAT_SUBJECTS: tuple[str, ...] = (
    "checkout API",
    "search index",
    "mobile app",
    "warehouse scanner",
    "billing pipeline",
    "staging cluster",
    "onboarding portal",
    "analytics dashboard",
    "backup job",
    "print queue",
    "build farm",
    "auth gateway",
    "support inbox",
    "inventory sync",
    "telemetry feed",
    "cache tier",
    "field tablets",
    "dispatch board",
    "sensor fleet",
    "packaging line",
    "schedule planner",
    "alert router",
    "docs portal",
    "report exporter",
)
_FMT_CHAT_TEAMS: tuple[str, ...] = (
    "platform team",
    "QA group",
    "operations desk",
    "release crew",
    "infra squad",
    "support team",
    "core engineering group",
    "site reliability team",
    "product ops team",
    "data platform group",
    "field engineering team",
    "backend squad",
)
_FMT_CHAT_WINDOWS: tuple[str, ...] = (
    "morning shift",
    "afternoon rollout",
    "evening window",
    "Friday release",
    "weekly review",
    "Monday launch",
    "current sprint",
    "overnight cycle",
    "client demo",
    "midday check",
    "upcoming patch",
    "next maintenance slot",
)
_FMT_CHAT_AUDIENCES: tuple[str, ...] = (
    "for the team channel",
    "for incoming teammates",
    "for the engineering group",
    "for operations staff",
    "for the sprint board",
    "for today's sync",
    "for the release log",
    "for quick reference",
)
_FMT_CHAT_CATEGORIES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "status_update",
        (
            "a brief team update",
            "a concise progress update",
            "a quick operational update",
            "a compact project update",
        ),
        (
            "Core checks for the {subj} passed ahead of the {win}.",
            "Error rates across the {subj} stayed within normal thresholds.",
            "The {team} finished reviewing open telemetry charts for the {subj}.",
            "Throughput on the {subj} recovered cleanly after the config adjustment.",
            "No customer-facing alerts fired for the {subj} since the previous check.",
            "Capacity headroom for the {subj} remains comfortable ahead of the {win}.",
            "Automated smoke tests for the {subj} completed on schedule.",
            "Traffic routing to the {subj} balanced evenly across active nodes.",
            "Recent log metrics from the {subj} show steady response times.",
            "The {team} confirmed that rollout scripts for the {subj} are ready.",
            "Dashboard alerts for the {subj} cleared with zero follow-up tickets.",
            "Queue depth on the {subj} held steady leading into the {win}.",
        ),
        (
            "Service health checks across active clusters stayed green all morning.",
            "Deployment verification completed on time with zero rollback triggers.",
            "Response times remained steady throughout peak traffic hours.",
            "The build pipeline finished nightly integration suites cleanly.",
            "Incoming support volume stayed below forecast for the current cycle.",
            "Database replica lag remained well inside target operating limits.",
            "Capacity alerts cleared automatically after worker scaling completed.",
            "Cross-team sign-off wrapped up ahead of the afternoon release window.",
            "Monitoring dashboards show normal memory usage across worker pools.",
            "Scheduled maintenance scripts ran cleanly without disrupting users.",
            "Priority bug fixes merged into the main branch before code freeze.",
            "Log ingestion rates stayed balanced with comfortable disk headroom.",
        ),
    ),
    (
        "shift_handoff",
        (
            "a shift handoff",
            "an on-call handoff",
            "a brief desk handoff",
            "a concise shift turnover",
        ),
        (
            "Monitor queue latency on the {subj} during the first hour of the {win}.",
            "The {team} rotated credentials for the {subj} and verified clean logins.",
            "Keep an eye on worker CPU for the {subj} while batch exports run.",
            "Escalation contacts for the {subj} are posted in the {team} channel.",
            "Health probes for the {subj} passed after the midday restart.",
            "Confirm that nightly snapshots for the {subj} finish before the {win}.",
            "No active pages remain open for the {subj} heading into the next shift.",
            "Log rotation for the {subj} completed cleanly on every primary host.",
            "Review the traffic graph for the {subj} once regional load ramps up.",
            "Notify the {team} if retry counts on the {subj} climb above baseline.",
            "Failover drills for the {subj} succeeded without dropping requests.",
            "Disk usage on the {subj} dropped to normal levels after cleanup.",
        ),
        (
            "Overnight batch jobs finished cleanly before morning traffic ramped up.",
            "Watch worker memory graphs closely during the midday traffic peak.",
            "Primary alert channels are quiet with no active incidents to carry over.",
            "Certificate renewal checks passed across edge gateways earlier today.",
            "Escalate any sustained error spikes directly to the platform on-call lead.",
            "Replica synchronization caught up fully after the scheduled index rebuild.",
            "Verify that the afternoon backup sweep logs a clean completion stamp.",
            "Recent config updates rolled out smoothly across every production host.",
            "Keep an eye on third-party webhook latency over the next two hours.",
            "Storage headroom returned to comfortable levels after routine log pruning.",
            "Runbook links for the billing queue were refreshed for quick lookup.",
            "No follow-up tickets require immediate action at the start of the shift.",
        ),
    ),
    (
        "reminder",
        (
            "a quick reminder list",
            "a set of team reminders",
            "brief action reminders",
            "a compact reminder note",
        ),
        (
            "Confirm access permissions for the {subj} ahead of the {win}.",
            "Share updated rollout timelines for the {subj} with the {team}.",
            "Double-check alert thresholds on the {subj} before traffic increases.",
            "Post test sign-off links for the {subj} in the project channel.",
            "Verify rollback steps for the {subj} prior to the {win}.",
            "Clean up old dashboard tabs for the {subj} once metrics settle.",
            "Sync with the {team} on ownership schedules for the {subj}.",
            "Review quota headroom on the {subj} before adding new tenants.",
            "Check that staging mirrors for the {subj} match production configs.",
            "Update contact tags for the {subj} in the team directory.",
            "Schedule a brief retro with the {team} after the {subj} launch.",
            "Verify log retention settings on the {subj} meet policy targets.",
        ),
        (
            "Submit weekly project milestones before the Thursday afternoon cutoff.",
            "Verify staging test results before tagging the next release candidate.",
            "Update the on-call rotation calendar ahead of next month's schedule.",
            "Share demo slides with the group at least one hour before the review.",
            "Close resolved issues in the tracker so sprint counts stay accurate.",
            "Confirm travel and remote-work coverage with your backup contact.",
            "Review open pull requests assigned to you before end of day.",
            "Back up local configuration profiles prior to the workstation upgrade.",
            "Check license renewal dates for shared developer tooling this week.",
            "Post brief launch notes in the announcements channel once live.",
            "Confirm meeting agendas early so participants arrive prepared.",
            "Refresh team documentation whenever deployment flags change.",
        ),
    ),
    (
        "checklist",
        (
            "a short checklist",
            "a pre-flight checklist",
            "a quick verification checklist",
            "a compact inspection checklist",
        ),
        (
            "Confirm clean unit and integration test runs for the {subj}.",
            "Verify configuration flags for the {subj} match the {win} plan.",
            "Check that rollback artifacts for the {subj} are stored and reachable.",
            "Ensure the {team} has live dashboard access for the {subj}.",
            "Validate rate limits and timeouts on the {subj} under sample load.",
            "Confirm database migrations tied to the {subj} apply cleanly.",
            "Check alert routing rules for the {subj} send pings to the right room.",
            "Verify disk and memory headroom on hosts running the {subj}.",
            "Confirm API schema compatibility between the {subj} and callers.",
            "Run a quick canary check on the {subj} before widening traffic.",
            "Verify audit logging captures key state changes in the {subj}.",
            "Sign off with the {team} once post-deploy checks for the {subj} pass.",
        ),
        (
            "Verify that automated build and test suites are completely green.",
            "Confirm environment variables match the target deployment tier.",
            "Check that rollback images are tagged and accessible from every zone.",
            "Validate alert routing so critical pages reach the active responder.",
            "Confirm database schema migrations run cleanly on staging snapshots.",
            "Review CPU, memory, and disk headroom across every worker node.",
            "Run a live canary request and inspect structured log output.",
            "Confirm upstream clients support the current response contract.",
            "Verify TLS certificates have ample validity before going live.",
            "Check dashboard panels for fresh metrics right after rollout.",
            "Confirm change tickets include owner names and rollback triggers.",
            "Record final sign-off timestamps once smoke tests finish.",
        ),
    ),
    (
        "recommendation",
        (
            "practical recommendations",
            "a concise recommendation list",
            "brief engineering recommendations",
            "a short set of suggestions",
        ),
        (
            "Add structured timing logs to the {subj} to isolate slow queries faster.",
            "Automate canary validation for the {subj} ahead of the {win}.",
            "Split read and write queues on the {subj} to smooth burst traffic.",
            "Have the {team} document common recovery steps for the {subj}.",
            "Set tighter connection timeouts on the {subj} to prevent thread buildup.",
            "Run weekly load drills on the {subj} using realistic request mixes.",
            "Consolidate duplicate alert rules for the {subj} to reduce noise.",
            "Expose queue depth metrics from the {subj} on the main {team} board.",
            "Add schema validation at the {subj} boundary to catch bad payloads early.",
            "Schedule automatic index maintenance for the {subj} during quiet hours.",
            "Batch outbound retries from the {subj} with jittered backoff.",
            "Keep dependency versions pinned cleanly for the {subj} build image.",
        ),
        (
            "Automate repetitive verification checks so releases require fewer clicks.",
            "Add clear timeout defaults to every outbound network client.",
            "Group noisy low-priority alerts into a single daily digest.",
            "Keep runbooks short and link each alert directly to its recovery page.",
            "Measure tail latency alongside averages when tuning service pools.",
            "Pin build dependencies so CI results stay reproducible across runs.",
            "Use small incremental rollouts to limit blast radius during launches.",
            "Rotate service credentials automatically on a predictable cadence.",
            "Capture structured request IDs in logs to speed up cross-service tracing.",
            "Schedule brief weekly triage sessions to keep technical debt manageable.",
            "Run periodic failover tests to verify backup paths actually work.",
            "Trim unused feature flags regularly to keep branching logic simple.",
        ),
    ),
    (
        "shift_note",
        (
            "brief shift notes",
            "a concise operations log",
            "short floor notes",
            "a compact watch note",
        ),
        (
            "All {subj} monitors reported healthy heading into the {win}.",
            "Cleared two routine capacity notices on the {subj} after autoscaling.",
            "Coordinated with the {team} to test backup failover for the {subj}.",
            "Observed normal throughput on the {subj} across the full window.",
            "Completed scheduled log verification on the {subj} without issues.",
            "Confirmed replica health for the {subj} stayed synchronized all shift.",
            "Verified incoming webhook streams into the {subj} processed on time.",
            "Updated shift metrics for the {subj} on the {team} tracking sheet.",
            "Checked worker pool utilization on the {subj} after batch completion.",
            "No escalations were needed for the {subj} throughout the watch.",
            "Confirmed clean restart behavior for the {subj} during staging drills.",
            "Handed over steady {subj} dashboards to the incoming shift team.",
        ),
        (
            "Opened the shift with core monitors green and queues clear.",
            "Completed routine backup verification across every regional cluster.",
            "Traffic rose smoothly at midday with zero latency threshold breaches.",
            "Verified that worker autoscaling added capacity cleanly under load.",
            "Closed two informational tickets after confirming healthy retry recovery.",
            "Confirmed log shippers stayed current across production hosts.",
            "Reviewed overnight maintenance summaries with the incoming lead.",
            "Checked storage margins and confirmed ample free space on primary volumes.",
            "Tested alert delivery channels and verified immediate notification.",
            "Wrapped up the watch with clean graphs and zero open escalations.",
            "Documented minor tuning tweaks in the shared operations notebook.",
            "Verified that scheduled cleanup tasks completed inside their window.",
        ),
    ),
    (
        "release_notes",
        (
            "compact release notes",
            "a short changelog",
            "brief patch highlights",
            "concise release highlights",
        ),
        (
            "Improved query latency across the {subj} under heavy concurrent load.",
            "Fixed an edge-case retry bug in the {subj} request handler.",
            "Added clearer validation errors to the {subj} configuration loader.",
            "Reduced memory overhead in the {subj} background worker pool.",
            "Updated telemetry dashboards for the {subj} requested by the {team}.",
            "Improved startup time for the {subj} ahead of the {win}.",
            "Hardened timeout handling when the {subj} calls upstream services.",
            "Added export filters to the {subj} reporting endpoint.",
            "Improved batch throughput on the {subj} by pooling connections.",
            "Resolved a formatting glitch in {subj} audit summaries.",
            "Tightened input validation for requests to the {subj}.",
            "Expanded health-check detail emitted by the {subj} status route.",
        ),
        (
            "Reduced startup time by streamlining configuration initialization.",
            "Fixed a pagination edge case when filtering empty result sets.",
            "Improved connection pooling to cut tail latency under peak traffic.",
            "Added clearer error messages for malformed request payloads.",
            "Lowered worker memory footprint during large batch exports.",
            "Updated dashboard charts to display per-region throughput cleanly.",
            "Resolved a timezone rounding issue in weekly summary reports.",
            "Hardened retry logic with jittered backoff on transient timeouts.",
            "Added keyboard shortcuts to speed up common table navigation tasks.",
            "Improved CSV export escaping for fields containing embedded commas.",
            "Tightened permission checks on administrative configuration endpoints.",
            "Expanded health endpoints to report queue depth and worker readiness.",
        ),
    ),
    (
        "standup",
        (
            "daily standup notes",
            "a brief standup note",
            "concise standup points",
            "a short daily sync note",
        ),
        (
            "Finished implementing rate-limit tests for the {subj} yesterday.",
            "Pairing with the {team} today to tune {subj} worker concurrency.",
            "Preparing rollout verification scripts for the {subj} ahead of the {win}.",
            "Reviewed pull requests covering retry metrics in the {subj}.",
            "Cleaning up staging fixtures for the {subj} before afternoon testing.",
            "Benchmarking query plans on the {subj} with fresh sample data.",
            "Updating onboarding docs for the {subj} based on recent feedback.",
            "Checking canary telemetry on the {subj} after yesterday's merge.",
            "Coordinating schema rollout timing for the {subj} with the {team}.",
            "Adding unit coverage for boundary inputs in the {subj} parser.",
            "Wrapping up dashboard cleanup for the {subj} before the demo.",
            "Investigating minor log verbosity spikes in the {subj} worker logs.",
        ),
        (
            "Merged the parser cleanup branch and verified CI checks passed.",
            "Focusing today on integration tests for the new export endpoint.",
            "Reviewed two teammate pull requests before this morning's sync.",
            "Finishing dashboard metric tags ahead of Friday's sprint demo.",
            "Pairing with platform engineers to tune connection pool limits.",
            "Updating developer setup instructions after the recent tooling bump.",
            "Profiling memory usage on large input batches this afternoon.",
            "Ready for code review by mid-afternoon with zero open blockers.",
            "Triaged incoming QA feedback and scheduled fixes for this sprint.",
            "Validating staging migration scripts before requesting final approval.",
            "Documenting API error codes for partner teams integrating next week.",
            "Wrapping up unit tests for edge-case date formatting behavior.",
        ),
    ),
)


def _format_only_header(rng: random.Random) -> str:
    """Sample a varied header identifier strictly excluding `SUMMARY-`."""
    prefix = rng.choice(_FMT_CHAT_HEADER_PREFIXES)
    style = rng.randrange(20)
    if style < 13:
        width = rng.randrange(3)
        if width == 0:
            num = rng.randint(1000, 9999)
        elif width == 1:
            num = rng.randint(10_000, 99_999)
        else:
            num = rng.randint(1_000_000, 9_999_999)
        return f"{prefix}-{num}"
    if style < 17:
        sub = rng.choice(_FMT_CHAT_HEADER_SUBCODES)
        num = rng.randint(1000, 99_999)
        return f"{prefix}-{sub}-{num}"
    num = rng.randint(1000, 999_999)
    return f"[{prefix}-{num}]"


def _format_only_prompt(  # noqa: PLR0913
    rng: random.Random,
    *,
    req_noun: str,
    topic_clause: str,
    header: str | None,
    n_items: int,
    marker: str,
    forb_words: Sequence[str],
) -> str:
    """Render diverse format-only prompts strictly avoiding the eval `SUMMARY-`/`deprecated` template."""
    is_num = marker == "numbered"
    if is_num:
        list_desc = (
            rng.choice(("a single numbered line `1. `", "exactly 1 numbered line starting with `1. `"))
            if n_items == 1
            else rng.choice(
                (
                    f"a numbered list `1. ` through `{n_items}. `",
                    f"exactly {n_items} numbered lines (`1. ` to `{n_items}. `)",
                )
            )
        )
    else:
        list_desc = (
            rng.choice(("exactly 1 bullet line", "a single bullet line", "1 bullet item"))
            if n_items == 1
            else rng.choice((f"exactly {n_items} bullet lines", f"{n_items} bullet items", f"exactly {n_items} bullets"))
        )

    if len(forb_words) == 1:
        fw = forb_words[0]
        forb_sent = rng.choice(
            (
                f"Avoid the word `{fw}`.",
                f"Do not include `{fw}`.",
                f"Never write `{fw}`.",
                f"Omit the word `{fw}`.",
                f"Exclude `{fw}` anywhere in your reply.",
            )
        )
    else:
        fw1, fw2 = forb_words[0], forb_words[1]
        forb_sent = rng.choice(
            (
                f"Avoid both `{fw1}` and `{fw2}`.",
                f"Do not include `{fw1}` or `{fw2}`.",
                f"Omit `{fw1}` and `{fw2}` from your response.",
            )
        )

    if header is not None:
        if is_num:
            tmpl = rng.randrange(3)
            if tmpl == 0:
                return (
                    f"Compose {req_noun}{topic_clause} with `{header}` alone on line 1, "
                    f"immediately followed by {list_desc} (no blank lines or extra commentary). {forb_sent}"
                )
            if tmpl == 1:
                return (
                    f"Put `{header}` on line 1 and directly follow it with {list_desc} "
                    f"for {req_noun}{topic_clause} (no blank lines). {forb_sent}"
                )
            return (
                f"Create {req_noun}{topic_clause}: line 1 must be `{header}`, then {list_desc} "
                f"starting on line 2 with zero blank lines. {forb_sent}"
            )
        tmpl = rng.randrange(4)
        if tmpl == 0:
            return (
                f"Compose {req_noun}{topic_clause}. Place `{header}` alone on line 1, then immediately add "
                f"{list_desc} prefixed with `{marker}` (no blank lines, no extra prose). {forb_sent}"
            )
        if tmpl == 1:
            return (
                f"Put `{header}` on the first line, immediately followed by {list_desc} using `{marker}` "
                f"for {req_noun}{topic_clause}. Keep the output strictly to those lines. {forb_sent}"
            )
        if tmpl == 2:
            return (
                f"Draft {req_noun}{topic_clause} with `{header}` as line 1 and {list_desc} beginning with `{marker}` "
                f"right below it (zero blank lines). {forb_sent}"
            )
        return (
            f"Format {req_noun}{topic_clause}: line 1 must be `{header}`, directly followed by {list_desc} "
            f"prefixed with `{marker}` and nothing else. {forb_sent}"
        )

    if is_num:
        tmpl = rng.randrange(2)
        if tmpl == 0:
            return (
                f"Output ONLY {list_desc} for {req_noun}{topic_clause}, starting directly on line 1 "
                f"with no header or blank lines. {forb_sent}"
            )
        return (
            f"Provide {req_noun}{topic_clause} using only {list_desc} "
            f"(no heading, no intro, no blank lines). {forb_sent}"
        )
    tmpl = rng.randrange(3)
    if tmpl == 0:
        return (
            f"Give {req_noun}{topic_clause} as ONLY {list_desc} starting with `{marker}` "
            f"(no header, no blank lines, no intro). {forb_sent}"
        )
    if tmpl == 1:
        return (
            f"List {list_desc} prefixed with `{marker}` for {req_noun}{topic_clause}, "
            f"starting directly on line 1 with no title or extra lines. {forb_sent}"
        )
    return (
        f"Respond with {list_desc} using `{marker}` for {req_noun}{topic_clause} "
        f"(omit any title or blank lines). {forb_sent}"
    )


def make_format_from_notes(seed: int, *, split: TaskSplit = "train") -> Task:  # noqa: PLR0914
    """Supply the facts for each status line. Keep variants of the same handoff together."""
    rng = _rng_for(f"format_from_notes_{split}", seed)
    for _ in range(128):
        subject = rng.choice(_FMT_CHAT_SUBJECTS)
        team = rng.choice(_FMT_CHAT_TEAMS)
        n_items = rng.randint(1, 5)
        count = rng.randint(2, 45)
        facts = [
            f"the {team} reviewed {count} reports about the {subject}",
            f"all {count} reports are now logged",
            f"the review took {rng.randint(12, 90)} minutes",
            f"the {team} requested a follow-up on {rng.choice(('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'))}",
            f"the next update will cover the {subject}",
        ]
        selected = rng.sample(facts, n_items)
        # Both "all N reports" and "the review" refer to the lead note.
        if facts[1] in selected or facts[2] in selected:
            selected = [facts[0], *[note for note in selected if note != facts[0]][:n_items - 1]]
        canon = "format_notes|" + "|".join(sorted(selected))
        if _split_bucket(canon) == split:
            break
    else:
        raise RuntimeError(f"Could not find a notes group for {split}")
    marker = rng.choice(_FMT_CHAT_MARKERS)
    header = _format_only_header(rng) if rng.random() < 0.75 else None
    omit = rng.choice(_FMT_CHAT_FORBIDDEN_WORDS)
    instructions = _format_only_prompt(
        rng, req_noun="a short update", topic_clause=" " + rng.choice(_FMT_CHAT_AUDIENCES),
        header=header, n_items=n_items, marker=marker, forb_words=[omit],
    )
    notes = " / ".join(selected)
    direction = "Use one line per note in the order given. Capitalize the first letter and add a period to each note. Keep the wording."
    user = ChatTurn("user", f"{instructions} {direction}\n\n{notes}")
    numbered = marker == "numbered"
    items = [text[0].upper() + text[1:] + "." for text in selected]
    lines = _format_list_lines("numbered" if numbered else "bullet", items, bullet_prefix=marker)
    reply = "\n".join([header, *lines] if header else lines)
    constraints: dict[str, JsonValue] = {
        "no_blank_lines": True, "exact_lines": len(lines) + int(bool(header)),
        "list_kind": "numbered" if numbered else "bullet", "list_start_line": int(bool(header)),
        "list_count": n_items, "forbidden_words": [omit],
    }
    if header:
        constraints["first_line"] = header
    if not numbered:
        constraints["bullet_prefix"] = marker
    task = Task(
        task_id=f"format_from_notes_{split}_{seed}", group_id=canon, domain="chat", prompt_turns=(user,),
        private_key={"family": "format_from_notes", "constraints": constraints, "canonical_key": canon},
        max_new_tokens=192, reference_conversation=ChatConversation((user, ChatTurn("assistant", reply))),
    )
    ok, err = verify_compositional_chat(task, reply)
    if not ok:
        raise ValueError(f"Invalid formatted notes for {seed} ({err})")
    return task


def make_format_only_chat(seed: int, *, split: TaskSplit = "train") -> Task:  # noqa: PLR0912, PLR0914, PLR0915
    """Generate a self-verified short format-only chat task with no Facts block (1..5 items)."""
    rng = _rng_for(f"format_only_chat_{split}", seed)
    cat_name = ""
    header: str | None = None
    n_items = 1
    marker = "- "
    forb_words: list[str] = []
    prompt_text = ""
    golden = ""
    canon = ""

    for _ in range(128):
        cat_name, nouns, topic_templates, open_pool = rng.choice(_FMT_CHAT_CATEGORIES)
        req_noun = rng.choice(nouns)
        n_items = rng.randint(1, 5)
        marker = rng.choice(_FMT_CHAT_MARKERS)
        has_header = rng.random() < 0.75
        header = _format_only_header(rng) if has_header else None
        n_forb = 2 if rng.random() < 0.15 else 1
        forb_words = rng.sample(_FMT_CHAT_FORBIDDEN_WORDS, n_forb)

        use_topic = rng.random() < 0.65
        if use_topic:
            subj = rng.choice(_FMT_CHAT_SUBJECTS)
            team = rng.choice(_FMT_CHAT_TEAMS)
            win = rng.choice(_FMT_CHAT_WINDOWS)
            topic_style = rng.randrange(3)
            if topic_style == 0:
                topic_clause = f" about the {subj} for the {win}"
            elif topic_style == 1:
                topic_clause = f" covering the {subj} for the {team}"
            else:
                topic_clause = f" for the {subj} ahead of the {win}"
            raw_candidates = [tpl.format(subj=subj, team=team, win=win) for tpl in topic_templates]
        else:
            topic_clause = f" {rng.choice(_FMT_CHAT_AUDIENCES)}" if rng.random() < 0.5 else ""
            raw_candidates = list(open_pool)

        eligible = [
            ln
            for ln in raw_candidates
            if all(fw.lower() not in ln.lower() for fw in forb_words)
        ]
        if len(eligible) < n_items:
            continue
        chosen_items = rng.sample(eligible, n_items)
        list_lines = (
            _format_list_lines("numbered", chosen_items)
            if marker == "numbered"
            else _format_list_lines("bullet", chosen_items, bullet_prefix=marker)
        )
        golden = "\n".join([header, *list_lines]) if header is not None else "\n".join(list_lines)
        prompt_text = _format_only_prompt(
            rng,
            req_noun=req_noun,
            topic_clause=topic_clause,
            header=header,
            n_items=n_items,
            marker=marker,
            forb_words=forb_words,
        )
        p_digest = hashlib.blake2b(prompt_text.encode("utf-8"), digest_size=8).hexdigest()
        canon = f"format_only_chat:{cat_name}:{p_digest}"
        if _split_bucket(canon) == split:
            break
    else:  # pragma: no cover - unreachable with 128 draws
        raise RuntimeError(f"Failed to generate format-only chat task for split={split!r}, seed={seed}")

    expected_lines = (1 if header is not None else 0) + n_items
    constraints: dict[str, JsonValue] = {
        "no_blank_lines": True,
        "exact_lines": expected_lines,
        "list_kind": "numbered" if marker == "numbered" else "bullet",
        "list_start_line": 1 if header is not None else 0,
        "list_count": n_items,
        "forbidden_words": list(forb_words),
    }
    if header is not None:
        constraints["first_line"] = header
    if marker != "numbered":
        constraints["bullet_prefix"] = marker

    user_turn = ChatTurn(role="user", content=prompt_text)
    asst_turn = ChatTurn(role="assistant", content=golden)
    task = Task(
        task_id=f"format_only_chat_{split}_{seed}",
        group_id=canon,
        domain="chat",
        prompt_turns=(user_turn,),
        private_key={
            "family": f"format_only_{cat_name}",
            "constraints": constraints,
            "canonical_key": canon,
        },
        max_new_tokens=192,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )
    ok, err = verify_compositional_chat(task, golden)
    if not ok:
        raise ValueError(f"format_only_chat failed verify_compositional_chat: {err}")
    return task


# ---------------------------------------------------------------------------
# Self-verified Instruction-Following generator (6 IFEval-compatible buckets)
# ---------------------------------------------------------------------------

_IF_FORBIDDEN_POOL: tuple[str, ...] = (
    "obsolete",
    "luxury",
    "secret",
    "urgent",
    "broken",
    "ancient",
    "frozen",
    "hollow",
    "shadow",
    "velvet",
    "marble",
    "copper",
    "silent",
    "sudden",
    "random",
    "boring",
    "tricky",
    "clumsy",
    "fragile",
    "hidden",
    "narrow",
    "bitter",
    "shallow",
    "plastic",
    "quartz",
    "crimson",
    "phantom",
    "glacier",
    "canyon",
    "velour",
    "banquet",
    "compassion",
    "turmoil",
    "nebula",
    "verdict",
    "scarlet",
    "whistle",
    "lantern",
    "cobalt",
    "trophy",
    "cipher",
    "citadel",
    "mirage",
    "falcon",
    "bronze",
    "tundra",
    "riddle",
    "anchor",
)
_IF_END_PHRASES: tuple[str, ...] = (
    "Any other questions?",
    "Please confirm receipt.",
    "Reach out anytime for updates.",
    "That concludes the briefing.",
    "Let me know how you would like to proceed.",
    "Happy to share more details.",
    "Thanks for reviewing these notes.",
    "Send along any follow up items.",
    "We appreciate your steady support.",
    "Feel free to suggest revisions.",
    "End of operational summary.",
    "Keep this checklist close at hand.",
    "Let the team know if conditions shift.",
    "Ready for the next review cycle.",
    "Please file a copy in the logbook.",
    "Hope this outline helps your crew.",
    "Share feedback after the first trial.",
    "All steps are ready for rollout.",
    "Contact the coordinator with questions.",
    "Thank you for keeping standards high.",
)
_IF_OPENERS: tuple[str, ...] = (
    "Notably",
    "Additionally",
    "Importantly",
    "Furthermore",
    "Also",
    "Specifically",
)
_IF_ORGS: tuple[str, ...] = (
    "Alder Creek Collective",
    "Bayside Civic Trust",
    "Cedar Ridge Center",
    "Driftwood Commons",
    "Elmwood Guild",
    "Fairview Alliance",
    "Glenwood Hub",
    "Harborview Cooperative",
    "Ironwood Workshop",
    "Juniper Basin Group",
    "Kestrel Point Studio",
    "Linden Park Network",
    "Mapleton District",
    "Northgate Council",
    "Oakridge Association",
    "Pinehurst Chapter",
    "Quarry Hill Society",
    "Riverbend Depot",
    "Silverleaf Coalition",
    "Timberline Station",
    "Upland Conservancy",
    "Valley Forge Guild",
    "Westbrook Initiative",
    "Willow Creek Bureau",
    "Birchwood Commons",
    "Clearwater Exchange",
    "Meadowbrook League",
    "Redwood Stewards",
)
_IF_CITIES: tuple[str, ...] = (
    "Asheville",
    "Bellingham",
    "Boise",
    "Burlington",
    "Chattanooga",
    "Duluth",
    "Eugene",
    "Flagstaff",
    "Ithaca",
    "Madison",
    "Missoula",
    "Olympia",
    "Portland",
    "Providence",
    "Roanoke",
    "Santa Fe",
    "Savannah",
    "Spokane",
    "Tacoma",
    "Traverse City",
    "Tucson",
    "Winona",
    "Ann Arbor",
    "Bend",
)
_IF_COASTAL_ORGS: frozenset[str] = frozenset(
    {
        "Bayside Civic Trust",
        "Harborview Cooperative",
    }
)
_IF_INLAND_ORGS: tuple[str, ...] = tuple(
    org for org in _IF_ORGS if org not in _IF_COASTAL_ORGS
)
_IF_COASTAL_CITIES: tuple[str, ...] = (
    "Bellingham",
    "Olympia",
    "Providence",
    "Savannah",
    "Tacoma",
)
_IF_WINTER_CITIES: tuple[str, ...] = tuple(c for c in _IF_CITIES if c != "Savannah")
_IF_COASTAL_DESTINATIONS: tuple[str, ...] = (
    "the Oregon coast",
    "the Olympic coast",
    "the Maine coast",
    "the Monterey coast",
    "the Cape Cod shoreline",
    "the Outer Banks",
)
_IF_INCOMING_AUDIENCES: frozenset[str] = frozenset(
    {
        "incoming staff",
        "new volunteers",
        "seasonal interns",
        "operations trainees",
        "first-time participants",
    }
)
_IF_INCOMING_HANDOFF_ACTIONS: tuple[str, str] = (
    "During the seasonal handoff confirm how to {correction} if {problem}.",
    "Request written handoff notes from the outgoing lead explaining how to {correction} if {problem}.",
)
_IF_NON_DAILY_FOCUSES: tuple[str, ...] = (
    "preventive checks",
    "incident reporting",
    "seasonal handoffs",
    "quality verification",
    "common troubleshooting",
    "follow-up checks",
    "team coordination",
)
_IF_AUDIENCES: tuple[str, ...] = (
    "new volunteers",
    "weekend coordinators",
    "shift leads",
    "neighborhood residents",
    "seasonal interns",
    "operations trainees",
    "committee members",
    "field stewards",
    "incoming staff",
    "workshop attendees",
    "site supervisors",
    "first-time participants",
    "local organizers",
    "returning helpers",
)
_IF_SEASONS: tuple[str, ...] = (
    "spring opening",
    "early summer",
    "midsummer",
    "late summer",
    "autumn transition",
    "late autumn",
    "winter preparation",
    "midwinter",
    "first quarter review",
    "second quarter rollout",
    "third quarter audit",
    "fourth quarter handoff",
)
_IF_FRAMINGS: tuple[str, ...] = (
    "orientation brief",
    "handbook note",
    "field memo",
    "shift guide",
    "reference summary",
    "onboarding sheet",
    "practical overview",
    "operations note",
    "staff handout",
    "seasonal bulletin",
    "coordinator note",
    "quick reference",
    "training brief",
    "dispatch summary",
    "team primer",
    "maintenance note",
)
# Both variants must stand alone for the two-response constraint. Keep commas
# out of the templates so the no-comma variant remains grammatical.
_IF_FOCUS_ACTIONS: dict[str, tuple[str, str]] = {
    "daily routines": (
        "Check each morning whether {problem} and if so {correction}.",
        "Add a daily reminder to {correction} if {problem}.",
    ),
    "preventive checks": (
        "Start by checking whether {problem} and if so {correction}.",
        "Make it a standing rule to {correction} if {problem}.",
    ),
    "incident reporting": (
        "If {problem} then {correction} and log the incident with the shift lead.",
        "Notify the coordinator and {correction} whenever {problem}.",
    ),
    "seasonal handoffs": (
        "At the seasonal handoff tell the incoming team to {correction} if {problem}.",
        "Give the next season's lead written instructions to {correction} if {problem}.",
    ),
    "quality verification": (
        "Before signing off check whether {problem} and if so {correction}.",
        "Withhold signoff and {correction} if {problem}.",
    ),
    "common troubleshooting": (
        "If {problem} then {correction}.",
        "The first step when {problem} is to {correction}.",
    ),
    "follow-up checks": (
        "If {problem} then {correction} and schedule a follow-up check.",
        "Ask the lead to {correction} if {problem} and record the result in the follow-up log.",
    ),
    "team coordination": (
        "Assign one person to check whether {problem} and another to {correction} if needed.",
        "Have the shift lead alert the team and delegate someone to {correction} if {problem}.",
    ),
}
_IF_SECTION_MARKERS: tuple[str, ...] = ("Section", "SECTION", "Part", "PART", "Step", "Stage", "Phase", "Module")
_IF_POSTSCRIPT_MARKERS: tuple[str, ...] = ("P.S.", "P.P.S")
_IF_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "again",
        "along",
        "around",
        "before",
        "below",
        "between",
        "during",
        "every",
        "first",
        "keeps",
        "other",
        "should",
        "their",
        "there",
        "these",
        "those",
        "through",
        "under",
        "using",
        "where",
        "which",
        "while",
        "within",
        "without",
    }
)


@dataclass(frozen=True, slots=True)
class _IFContext:
    org: str
    city: str
    audience: str
    season: str
    framing: str
    focus: str
    destination: str | None = None


@dataclass(frozen=True, slots=True)
class _IFTopic:
    topic_id: str
    problem: str
    correction: str
    subject: str
    noun_phrase: str
    sentences: tuple[str, ...]
    alt_sentences: tuple[str, ...]
    deep_sentences: tuple[str, ...]
    placeholders: tuple[str, ...]
    json_fields: dict[str, JsonValue]
    key_phrases: tuple[str, ...]
    supports_daily_routine: bool = False
    stage_phrase: str | None = None


_IF_TOPICS: tuple[_IFTopic, ...] = (
    _IFTopic(
        topic_id="botanical_garden",
        problem="a bed stays dry after watering",
        correction="check the bed's drip line for blocked emitters",
        subject="maintaining a neighborhood botanical garden",
        noun_phrase="neighborhood botanical garden",
        sentences=(
            "Volunteers water raised vegetable beds early each morning before sunlight warms the soil.",
            "Compost bins turn kitchen scraps and dry leaves into a useful soil amendment.",
            "Mulch around perennial shrubs helps retain moisture between watering days.",
            "Pathway gravel drains heavy rain away from delicate root systems along every border.",
            "Native milkweed and lavender beds attract pollinators throughout the growing season.",
            "Label stakes mark planting dates and watering intervals for rotating weekend caretakers.",
            "Rain barrels beside the tool shed capture roof runoff for hand watering seedlings.",
            "Clean sharp pruning shears make neat cuts on small branches.",
            "Seasonal seed swaps let nearby residents share hardy herbs and heirloom tomatoes.",
            "Stretch shade cloth over leafy greens during hot spells.",
            "Soil tests can guide the choice and quantity of amendments for each bed.",
            "Benches near the pond give visitors a quiet spot to sketch blooming irises.",
        ),
        alt_sentences=(
            "Shade trees can keep garden paths cooler on hot days.",
            "Shared plots cut neighborhood stormwater surges by letting rain soak into deep loam.",
            "Local schools use garden beds as outdoor laboratories for measuring plant growth rates.",
            "Modest municipal grants cover fencing lumber and durable hoses for several seasons.",
        ),
        deep_sentences=(
            "Checking drip emitter pressure weekly catches clogged nozzles before tender lettuce rows wilt overnight.",
            "Rotating crops between beds can limit the spread of soilborne diseases.",
            "Rinsing muddy hand trowels before hanging them inside the shed stops rust from pitting steel blades.",
            "Recording sowing dates in a shared binder helps new growers plan successive plantings.",
            "Edging turf borders neatly along gravel paths keeps creeping grass from invading herb beds.",
            "Removing spent flowers encourages some plants to produce a second flush of blooms.",
            "Storing potting bark under cover keeps the stockpile from getting soaked during storms.",
            "Mapping sunny and shaded microclimates guides where heat loving peppers and cool ferns thrive best.",
            "Sifting finished compost through quarter inch wire screens yields fine topdressing for fragile seedlings.",
            "Securing climbing bean trellises with sturdy twine prevents gusty afternoon winds from snapping vines.",
            "Inspecting hoses and checking connections helps volunteers locate small leaks.",
            "Posting clear harvest signs shows visitors which ripe herbs are ready for community kitchen baskets.",
            "Checking perimeter rabbit fencing after heavy storms seals small gaps before young sprouts disappear.",
            "Pairing experienced plot stewards with new neighbors builds steady weekend attendance all year.",
        ),
        placeholders=(
            "Plot stewards at [garden_name] coordinate weekly watering shifts.",
            "Contact [coordinator] before adding new perennials to shared borders.",
            "Open workdays gather every [meeting_day] morning beside the shed.",
            "Drip lines in [water_zone] run for twenty minutes at sunrise.",
            "Return clean trowels and gloves to [tool_locker] before locking up.",
            "Deposit chopped stems into [compost_bay] and cover with dry straw.",
            "Our planting target for [season_goal] emphasizes drought tolerant herbs.",
        ),
        json_fields={
            "topic": "neighborhood botanical garden",
            "primary_task": "morning watering and mulch maintenance",
            "recommended_plants": ["lavender", "milkweed", "rosemary"],
            "volunteer_shift_hours": 2,
        },
        key_phrases=(
            "raised vegetable beds", "soil amendment", "perennial shrubs", "delicate root systems",
            "lavender beds", "watering intervals", "tool shed", "pruning shears",
            "heirloom tomatoes", "shade cloth", "garden paths", "stormwater surges",
            "drip emitter pressure", "soilborne diseases", "hand trowels", "sowing dates",
            "potting bark", "wire screens", "bean trellises", "rabbit fencing",
        ),
        supports_daily_routine=True,
    ),
    _IFTopic(
        topic_id="bike_share",
        problem="a brake lever touches the handlebar",
        correction="remove the bike from service for a brake inspection",
        subject="servicing a municipal bike share fleet",
        noun_phrase="municipal bike share fleet",
        sentences=(
            "Technicians inspect tire pressure and brake pads at docking stations each weekday morning.",
            "Worn chains get replaced before stretched links skip gears on steep downtown hills.",
            "Solar panels mounted on station kiosks power electronic locks without grid trenching.",
            "Rebalancing vans move extra bicycles from downhill commuter hubs back to residential ridges.",
            "Sealed hub gears help protect shifting mechanisms from grit on wet roads.",
            "Reflective sidewalls and steady hub dynamos keep evening riders visible at intersections.",
            "Diagnostic logs flag sticky latches so repair crews swap faulty docks within hours.",
            "Puncture resistant casings cut roadside flat repairs across busy commercial corridors.",
            "Fenders and full chain guards help office commuters arrive clean during damp commutes.",
            "Spare wheels stay pretrued in the depot workshop for rapid morning turnarounds.",
            "Rider feedback tags highlight loose bells or squeaking rotors for immediate bench review.",
            "Quarterly frame inspections check welds and headsets to extend fleet service life.",
        ),
        alt_sentences=(
            "Transit agencies treat shared bikes as flexible feeders connecting outer blocks to rail stops.",
            "Predictable docking density matters more to daily riders than flashy frame styling.",
            "Transparent pass pricing encourages short errands rather than single weekend trips.",
            "Clear lane markings near docks reduce sidewalk congestion during peak commuting waves.",
        ),
        deep_sentences=(
            "Testing rear coaster and drum brakes on wet pavement confirms reliable stopping power before deployment.",
            "Cleaning magnetic lock pins with dry lint free rags resolves stubborn dock release faults quickly.",
            "Checking seatpost quick release clamps keeps saddles from slipping downward during bumpy rides.",
            "Tracking battery voltage on station solar controllers flags shaded kiosks needing seasonal panel tilts.",
            "A quick check for frayed cables can explain sluggish shifting.",
            "Tightening front basket struts stops cargo racks from rattling loudly across brick downtown streets.",
            "Swapping scuffed grip sleeves improves wet weather handling for daily rail station commuters.",
            "Auditing dock occupancy patterns every Friday guides weekend rebalancing vans toward busy park trails.",
            "Truing minor wheel wobbles early prevents broken spokes and uneven rim wear across older frames.",
            "Cleaning road grime off the chainrings makes wear on individual teeth easier to spot.",
            "Inspecting kickstand springs keeps parked bikes upright inside cramped repair staging bays.",
            "Logging replacement tube batches helps fleet managers spot weak valve stems across suppliers.",
            "Verifying bright rear tail LEDs stay lit while paused at red signals boosts evening rider confidence.",
            "Standardizing hex bolt sizes across dock anchors lets field crews finish roadside swaps rapidly.",
        ),
        placeholders=(
            "Fleet operations in [depot_city] log daily station health checks.",
            "Report bent rims or worn cables directly to [lead_mechanic].",
            "Docking kiosk [station_id] needs three additional bicycles before noon.",
            "Field vans complete rebalancing routes during [shift_window].",
            "Inflate every commuter tire to [tire_psi] pounds per square inch.",
            "Tag retired frames under [fleet_code] in the warehouse ledger.",
            "Schedule quarterly torque inspections ahead of [audit_date].",
        ),
        json_fields={
            "topic": "municipal bike share service",
            "inspection_cycle": "daily station rounds",
            "priority_parts": ["brake pads", "tires", "chains"],
            "target_turnaround_hours": 4,
        },
        key_phrases=(
            "tire pressure", "brake pads", "docking stations", "station kiosks",
            "commuter hubs", "shifting mechanisms", "hub dynamos", "sticky latches",
            "roadside flat repairs", "chain guards", "depot workshop", "frame inspections",
            "docking density", "lane markings", "drum brakes", "magnetic lock pins",
            "quick release clamps", "solar controllers", "frayed cables", "basket struts",
            "grip sleeves", "rebalancing vans", "broken spokes", "kickstand springs",
            "valve stems", "rear tail LEDs", "hex bolt sizes",
        ),
        supports_daily_routine=True,
    ),
    _IFTopic(
        topic_id="sourdough_schedule",
        problem="the starter has not risen by Saturday morning",
        correction="delay mixing and move the planned Sunday bake back accordingly",
        subject="baking sourdough over a weekend",
        noun_phrase="weekend sourdough bake",
        sentences=(
            "Feeding the starter with equal weights of warm water and flour wakes active yeast.",
            "Autolyse rests flour and water together so gluten strands hydrate before salt arrives.",
            "Gentle stretch and fold intervals build dough strength without tearing delicate gas bubbles.",
            "Room temperature controls bulk fermentation speed more strongly than exact clock minutes.",
            "Preshaping rounds on a lightly floured counter creates surface tension for tall oven spring.",
            "Overnight cold proofing in lined baskets deepens tangy flavor and simplifies clean scoring.",
            "Preheating a heavy Dutch oven traps steam during the crucial first twenty baking minutes.",
            "Shallow razor slashes guide crust expansion along predictable decorative ridges.",
            "Removing the lid midway lets the crust caramelize to a deep chestnut color.",
            "Cooling baked loaves on wire racks prevents trapped steam from softening the crumb.",
            "Recording hydration ratios and room warmth makes future loaves consistently repeatable.",
            "Whole rye flour adds nutty aroma when blended at ten percent of total flour weight.",
        ),
        alt_sentences=(
            "Busy home bakers often prefer chill schedules that pause dough overnight in the refrigerator.",
            "Weigh flour and water for a more consistent dough between batches.",
            "Simpler country loaves with modest hydration forgive minor shaping mistakes effortlessly.",
            "Storing sliced bread in linen bags preserves crisp crust better than sealed containers.",
        ),
        deep_sentences=(
            "Marking the starting level on the jar makes it easy to track how far the starter rises.",
            "Checking the dough temperature after mixing helps the baker plan the first rise.",
            "Dissolving fine sea salt evenly during the second fold strengthens gluten without slowing wild yeast.",
            "Watching dough volume rise by fifty percent beats relying rigidly on fixed kitchen timer alarms.",
            "Using a bench scraper with brisk confident strokes builds taut skins without dusting excessive flour.",
            "Chilling shaped loaves for twelve to sixteen hours gives blistered golden crusts after baking.",
            "Sliding parchment slings into hot cast iron kettles lowers raw dough safely without burning knuckles.",
            "Keep the lid on the Dutch oven for the first part of the bake to trap steam.",
            "Letting loaves cool before slicing gives the crumb time to set.",
            "Resting finished boules for two full hours prevents gummy slices when serrated knives cut inside.",
            "Refreshing reserve starter jars weekly keeps lively acidity balanced between infrequent bakes.",
            "Blending ten percent toasted whole wheat adds warm caramel notes without weighing down open crumb.",
            "Scrubbing proofing basket liners with dry stiff brushes removes dough flecks without soggy mildew.",
            "Drafting a backward timeline from Sunday lunch keeps feeding and folding steps calm and predictable.",
        ),
        placeholders=(
            "Weekend baking notes prepared by [baker_name] track dough timing.",
            "Mix [flour_blend] with filtered water at lukewarm temperature.",
            "This country boule targets [hydration_pct] percent hydration.",
            "Allow bulk fermentation to run for [bulk_hours] hours with folds.",
            "Preheat the cast iron pot to [oven_temp] degrees before scoring.",
            "Dust [proof_basket] lightly with rice flour to prevent sticking.",
            "Log crumb observations and crust color from [bake_date].",
        ),
        json_fields={
            "topic": "weekend sourdough schedule",
            "hydration_percent": 74,
            "key_stages": ["feed", "autolyse", "bulk", "cold proof"],
            "bake_minutes": 42,
        },
        key_phrases=(
            "active yeast", "gluten strands", "gas bubbles", "bulk fermentation",
            "surface tension", "cold proofing", "Dutch oven", "crust expansion",
            "wire racks", "hydration ratios", "rye flour", "chill schedules",
            "country loaves", "dough temperature", "sea salt", "dough volume",
            "bench scraper", "parchment slings", "reserve starter jars",
            "proofing basket liners", "backward timeline",
        ),
        stage_phrase="before Saturday mixing",
    ),
    _IFTopic(
        topic_id="tidepool_notes",
        problem="waves reach the return path",
        correction="end the outing and move to higher ground",
        subject="observing coastal tidepools safely at low tide",
        noun_phrase="coastal tidepool field outing",
        sentences=(
            "Checking local tide predictions helps walkers plan their visit around low water.",
            "Sturdy grippy footwear protects ankles on slick kelp beds and sharp barnacle ledges.",
            "Watching incoming ocean swells prevents surprise sneaker waves from trapping shoreline visitors.",
            "Stepping on bare rock instead of mussel clusters avoids crushing fragile intertidal habitats.",
            "Green sea anemones close their tentacles when gentle water ripples brush past their rims.",
            "Hermit crabs carry borrowed snail shells across shallow sandy crevices in search of algae.",
            "Ochre sea stars cling tightly beneath shaded overhangs until rising surf returns.",
            "Keeping wet hands out of pools avoids transferring sunscreen oils to sensitive gill tissues.",
            "Returning lifted cobbles to their exact resting position shields small crabs from gulls.",
            "Field notebooks and macro lenses let observers study tiny blennies without removing animals.",
            "Layered windbreakers keep coastal explorers comfortable when afternoon sea breezes strengthen.",
            "Leaving shells and driftwood untouched preserves shelter materials along the upper beach.",
        ),
        alt_sentences=(
            "Marine educators emphasize quiet observation so shy octopuses emerge from rock pockets.",
            "Seasonal minus tides expose deeper urchin zones rarely visible during ordinary months.",
            "Community citizen science logs help biologists monitor sea star recovery along rocky headlands.",
            "Short briefing signs at trailheads sharply reduce accidental trampling on busy holiday mornings.",
        ),
        deep_sentences=(
            "Checking local swell height alongside tide tables warns explorers when surging surf makes benches hazardous.",
            "Designating one group member to scan outer reefs catches rising sets before paths flood behind.",
            "Polarized sunglasses cut harsh surface glare so camouflaged sculpins stand out against pebble bottoms.",
            "Rinsing salty tripod legs and boots with fresh tap water afterward stops corrosion on metal clasps.",
            "Kneeling gently on dry upper ledges lets observers sketch delicate nudibranchs without crushing barnacles.",
            "Recording water clarity and kelp canopy health gives marine monitors useful year over year baselines.",
            "Keeping dogs leashed back on sandy upper flats prevents startled shorebirds from abandoning nests.",
            "Packing dry woolen socks and a thermos warms cold hands quickly once ocean spray chills fingers.",
            "Mapping exit staircases before descending rocky shelves prevents hurried scrambles during incoming floods.",
            "Avoid prying limpets or chitons off basalt boulders because exposed undersides dry rapidly in wind.",
            "Using waterproof paper field sheets keeps pencil sketches legible even under misty coastal drizzle.",
            "Noting red algae blooms alongside anemone counts helps educators explain seasonal upwelling cycles.",
            "Sharing parking turnout etiquette keeps narrow coastal access roads clear for rescue vehicles.",
            "Plan the return route and departure time using local tide forecasts and site guidance.",
        ),
        placeholders=(
            "Low tide survey along [beach_name] starts one hour before trough.",
            "Field checklist assigned to [observer_name] for shoreline transects.",
            "Lowest water level arrives at [tide_time] according to harbor tables.",
            "Focus species counts inside rocky bench [zone_code] near the headland.",
            "Record surface reading of [water_temp] degrees before moving on.",
            "Photograph healthy clusters of [species_focus] without touching stones.",
            "Check back in with [safety_lead] before the incoming tide rises.",
        ),
        json_fields={
            "topic": "coastal tidepool field guide",
            "best_window": "one hour before low tide",
            "wildlife": ["sea stars", "anemones", "hermit crabs"],
            "leave_no_trace": True,
        },
        key_phrases=(
            "tide predictions", "kelp beds", "barnacle ledges", "ocean swells",
            "sneaker waves", "mussel clusters", "intertidal habitats", "sea anemones",
            "snail shells", "sea stars", "gill tissues", "macro lenses",
            "sea breezes", "minus tides", "urchin zones", "rocky headlands",
            "swell height", "tide tables", "outer reefs", "kelp canopy health",
            "exit staircases", "basalt boulders", "field sheets", "upwelling cycles",
            "tide forecasts",
        ),
        stage_phrase="during the low-tide outing",
    ),
    _IFTopic(
        topic_id="backyard_telescope",
        problem="a centered target disappears at higher magnification",
        correction="return to the low power eyepiece and recenter the target",
        subject="setting up a backyard refractor telescope",
        noun_phrase="backyard refractor telescope setup",
        sentences=(
            "Carrying the optical tube outdoors thirty minutes early lets glass lenses reach air equilibrium.",
            "Leveling the tripod legs on firm grass reduces high magnification vibrations during viewing.",
            "Aligning the red dot finder on a distant streetlight simplifies aiming at faint star clusters.",
            "Starting with the widest eyepiece gives a bright field before switching to tighter magnification.",
            "Dim red flashlights preserve night adapted vision while checking printed star atlases.",
            "Lunar craters reveal dramatic ridge shadows along the terminator line during quarter phases.",
            "Dew shields slip over front objectives to slow moisture buildup on cool clear nights.",
            "Balanced mount counterweights let slow motion cables track planets smoothly across the eyepiece.",
            "Stepping away from porch lamps boosts contrast on nebulae and open galactic clusters.",
            "Covering eyepieces promptly inside padded cases keeps dust specks off antireflective coatings.",
            "Sketching Saturn rings or Jupiter cloud belts trains the eye to catch fleeting steady moments.",
            "Allowing chilled optics to warm inside capped tubes prevents condensation when returning indoors.",
        ),
        alt_sentences=(
            "Beginners often see more detail through binoculars than through shaky overmagnified scopes.",
            "Local astronomy clubs host open star parties where newcomers test mounts before buying gear.",
            "Atmospheric steadiness matters more for planetary sharpness than sheer aperture diameter alone.",
            "Short observing lists of five bright targets keep the session manageable for beginners.",
        ),
        deep_sentences=(
            "Securing the tripod spreader helps reduce vibration in a light breeze.",
            "Confirming diagonal mirror thumbscrews are snug prevents heavy glass eyepieces from slipping onto lawns.",
            "Using an adjustable observing stool lets viewers stay steady enough to catch faint cloud detail.",
            "Focusing carefully on a bright neighboring star before slewing to dim galaxies sharpens faint cores.",
            "Avoiding views directly over warm house rooftops sidesteps rising heat plumes that blur crisp moons.",
            "Checking star diffraction rings slightly inside and outside focus verifies clean optical alignment quickly.",
            "Packing a gentle rubber air blower removes stray pollen grains without scratching delicate lens coatings.",
            "Grouping targets by constellation reduces frantic mount swings and preserves calm dark adaptation.",
            "Testing manual slow motion clutches in daylight makes midnight tracking adjustments intuitive and smooth.",
            "Choose a clear moonless evening to look for faint galaxies away from city lights.",
            "Using simple green or neutral filters dims dazzling lunar highlands for comfortable extended sketching.",
            "Keeping spare button cells for red dot finders saves clear sessions when old batteries fade.",
            "Logging eyepiece focal lengths beside drawings builds reliable references for future seasonal returns.",
            "Put the caps on dry optics before storing the telescope to keep dust out.",
        ),
        placeholders=(
            "Night sky session logged by [observer_id] under clear skies.",
            "Set the tripod on level ground at [site_name] away from glare.",
            "Center [target_object] first using the twenty five millimeter eyepiece.",
            "Mount [scope_model] securely and verify counterweight balance.",
            "Record seeing conditions and transparency for [session_date].",
            "Step up to [eyepiece_mm] millimeters once atmospheric shimmer calms.",
            "Summarize cloud bands or star colors inside [sky_note].",
        ),
        json_fields={
            "topic": "backyard refractor setup",
            "cooldown_minutes": 30,
            "starter_targets": ["lunar terminator", "jupiter", "pleiades"],
            "flashlight_color": "red",
        },
        key_phrases=(
            "optical tube", "air equilibrium", "tripod legs", "red dot finder",
            "star clusters", "widest eyepiece", "star atlases", "terminator line",
            "front objectives", "slow motion cables", "porch lamps", "antireflective coatings",
            "cloud belts", "star parties", "aperture diameter", "tripod spreader",
            "diagonal mirror thumbscrews", "observing stool", "heat plumes",
            "diffraction rings", "air blower", "dark adaptation", "neutral filters",
            "button cells", "focal lengths",
        ),
        stage_phrase="during night observing",
    ),
    _IFTopic(
        topic_id="library_book_repair",
        problem="a page tears at the binding",
        correction="set the book aside for a conservator",
        subject="running a public library book repair workshop",
        noun_phrase="public library book repair workshop",
        sentences=(
            "Archival pH neutral paste mends torn paper edges without yellowing pages over decades.",
            "Japanese tissue strips bridge split inner hinges while keeping bindings flexible during reading.",
            "Bone folders smooth glued endpapers flat so air bubbles never wrinkle inside covers.",
            "Waxed paper barriers protect adjacent leaves while repaired spines dry overnight under weights.",
            "Soft vinyl erasers lift stray pencil notes gently without scuffing delicate printed ink.",
            "Tight linen thread reinforces loose signatures when heavy reference volumes see constant checkout.",
            "Sorting damaged returns into minor tears and full recasing speeds up weekly volunteer tables.",
            "Clear archival tape stays reserved for circulating paperbacks rather than rare local histories.",
            "Pressing repaired hardcovers between smooth wooden boards restores crisp square spine joints.",
            "Sharp scalpels trim frayed cloth corners neatly before fresh bookcloth patches go on.",
            "Simple repair cards tucked inside volumes track fix dates and materials for future staff.",
            "Teaching patrons to pull books by the middle spine prevents top headband tears.",
        ),
        alt_sentences=(
            "Replacing heavily worn popular novels sometimes costs less staff time than rebuilding bindings.",
            "Preservation labs reserve intensive sewing for out of print regional titles and photo albums.",
            "Clean dry shelving with moderate humidity prevents far more damage than any bench adhesive.",
            "Hands on mending clinics build strong patron appreciation for shared civic collections.",
        ),
        deep_sentences=(
            "Inspecting grain direction on replacement endpapers keeps freshly glued hinges opening smoothly without warping.",
            "Measuring spine widths precisely with metal rulers ensures cloth backstrips wrap neatly around text blocks.",
            "Keeping glue brushes soaking in clean water jars stops dried paste from stiffening soft bristles.",
            "Tearing archival mending tissue along a wet hairline produces feathered edges that blend invisibly into pages.",
            "Flagging moldy or waterlogged returns separately protects clean workshop benches from stray fungal spores.",
            "Reinforcing heavy hardcover corners with rounded cloth tips prevents cardboard boards from fraying again.",
            "Storing brass pressing weights beside padded blocks gives volunteers uniform pressure across tall folios.",
            "Checking barcode and spine label legibility before reshelving ensures circulation scanners read smoothly.",
            "Using blunt microspatulas lifts stubborn old tape strips safely without tearing printed text underneath.",
            "Recording total mended volumes each month demonstrates clear budget savings to library trustees.",
            "Arranging clean cutting mats and steel straightedges at every bench speeds safe paper trimming.",
            "Separating loose map inserts into archival sleeves keeps delicate folds intact during patron checkout.",
            "Teaching volunteers to apply thin paste films avoids sticky bleed along inner gutter margins.",
            "Reviewing local history items with reference librarians ensures rare bindings receive specialized conservation.",
        ),
        placeholders=(
            "Mending table at [branch_name] opens every Wednesday afternoon.",
            "Log spine work completed on [item_barcode] in the catalog note.",
            "Ask [repair_lead] before trimming margins on older editions.",
            "Apply a thin coat of [adhesive_type] along the inner hinge.",
            "Leave pressed volumes under bricks for [dry_hours] hours minimum.",
            "Return mended books to [shelf_code] once endpapers feel dry.",
            "Inventory linen thread and tissue sheets before [workshop_date].",
        ),
        json_fields={
            "topic": "library book repair workshop",
            "adhesive": "ph neutral pva",
            "tools": ["bone folder", "waxed paper", "linen thread"],
            "drying_hours": 12,
        },
        key_phrases=(
            "neutral paste", "tissue strips", "inner hinges", "glued endpapers",
            "adjacent leaves", "vinyl erasers", "linen thread", "volunteer tables",
            "archival tape", "wooden boards", "spine joints", "bookcloth patches",
            "repair cards", "preservation labs", "grain direction", "spine widths",
            "glue brushes", "mending tissue", "fungal spores", "pressing weights",
            "circulation scanners", "cutting mats", "archival sleeves", "gutter margins",
        ),
        stage_phrase="during bench intake",
    ),
    _IFTopic(
        topic_id="rainwater_cistern",
        problem="the inlet screen is clogged",
        correction="clear the screen before the next rainfall",
        subject="installing a residential rainwater harvesting cistern",
        noun_phrase="residential rainwater harvesting cistern",
        sentences=(
            "Leaf screens mounted inside roof gutters block twigs before water enters downspouts.",
            "First flush diverters route dusty initial runoff away from clean storage tanks.",
            "Opaque food grade barrels prevent sunlight from triggering green algae blooms inside.",
            "Compacted gravel pads support full tank weight evenly without tilting fittings over time.",
            "Fine stainless mesh over overflow pipes keeps mosquitoes out of stored rainwater.",
            "Elevated spigots let watering cans fill quickly under steady gravity pressure.",
            "Overflow channels direct excess storm water safely away from house foundations.",
            "Regular downspout inspections reveal clogs before they block the flow of water.",
            "Gravity drip hoses linked to cistern valves hydrate ornamental beds slowly and evenly.",
            "A map of exposed pipes helps the team trace the source of a leak.",
            "Simple sight gauges mounted along tank walls show remaining storage volume at a glance.",
            "Connecting twin barrels with bottom balance pipes doubles capacity across narrow side yards.",
        ),
        alt_sentences=(
            "Roof material choice matters because metal panels shed cleaner runoff than aging shingles.",
            "Municipal water rebates often reimburse homeowners for half of verified cistern hardware.",
            "Stormwater engineers favor distributed barrels because they ease pressure on street drains.",
            "Nonpotable garden tanks require clear labeling so nobody mistakes spigots for drinking taps.",
        ),
        deep_sentences=(
            "Calculating catchment roof square footage estimates realistic storage gains from each inch of rainfall.",
            "Strapping tall slimline tanks securely to exterior framing studs prevents tipping on sloped ground.",
            "Installing bulkhead gaskets snugly with silicone grease stops slow seepage around lower brass valves.",
            "Pitching downspout inlet pipes smoothly toward barrels prevents standing puddles that invite insects.",
            "Checking overflow discharge aprons after cloudbursts verifies mulch beds are not washing toward sidewalks.",
            "Cleaning fine stainless basket filters twice each season maintains steady flow during heavy downpours.",
            "Adding a simple ball valve ahead of drip manifolds makes seasonal pressure maintenance quick.",
            "Painting exposed PVC intake lines with exterior latex shields plastic walls from harsh ultraviolet rays.",
            "Testing hose bib clearance above garden wheelbarrows guarantees comfortable bucket filling without crouching.",
            "Flushing bottom sediment ports once yearly clears fine roof grit before it clogs irrigation emitters.",
            "Verifying local setback codes ensures cistern placement respects property lines and utility easements.",
            "Keeping spare washers in the shed makes minor repairs easier.",
            "Recording monthly water meter drops lets homeowners quantify real outdoor irrigation savings accurately.",
            "Disconnecting diverter hoses during peak pollen weeks keeps yellow pine dust out of storage tanks.",
        ),
        placeholders=(
            "Cistern pad layout for [property_zone] uses compacted crushed rock.",
            "Primary polyethylene barrel stores [tank_gallons] gallons of runoff.",
            "Verify gutter slope and mesh clips with [installer_name].",
            "Route excess storm water toward [overflow_path] away from footings.",
            "Empty first flush chambers and rinse screens on [flush_date].",
            "Install brass shutoff fitting sized at [valve_size] inches.",
            "Connect gravity drip line from tank outlet to [garden_bed].",
        ),
        json_fields={
            "topic": "rainwater harvesting cistern",
            "pretreatment": ["leaf screen", "first flush diverter"],
            "storage_gallons": 110,
            "winterize_required": True,
        },
        key_phrases=(
            "roof gutters", "initial runoff", "storage tanks", "algae blooms",
            "gravel pads", "stainless mesh", "overflow pipes", "gravity pressure",
            "storm water", "downspout inspections", "cistern valves", "sight gauges",
            "balance pipes", "water rebates", "street drains", "catchment roof",
            "bulkhead gaskets", "brass valves", "basket filters", "ball valve",
            "drip manifolds", "intake lines", "sediment ports", "setback codes",
            "diverter hoses",
        ),
        stage_phrase="before the next rainfall",
    ),
    _IFTopic(
        topic_id="acoustic_guitar",
        problem="open strings buzz after tuning",
        correction="check the string seating at the nut and bridge",
        subject="performing a basic acoustic guitar setup",
        noun_phrase="basic acoustic guitar setup",
        sentences=(
            "Fresh phosphor bronze strings restore bright harmonic sustain across all six courses.",
            "Winding strings neatly downward around tuning posts stabilizes pitch during heavy strumming.",
            "Checking neck relief with a capo and feeler gauge reveals whether truss rod adjustment helps.",
            "A technician can assess neck relief before deciding whether to adjust the truss rod.",
            "Inspecting the edges of the fretboard for cracks helps identify damage early.",
            "Measuring string height at the twelfth fret balances comfortable fretting with clean resonance.",
            "A nut slot cut too deep can make an open string buzz against the first fret.",
            "Masking tape protects the fretboard while a suitable fret polish removes tarnish from the metal frets.",
            "A hygrometer in the case helps track humidity changes around the guitar.",
            "Snug bridge pins seat ball ends firmly against the internal maple bridge plate.",
            "Wiping strings with a dry microfiber cloth after practice removes sweat and debris.",
            "Stretching fresh strings gently upward settles wrap coils so tuning locks in quickly.",
        ),
        alt_sentences=(
            "Major saddle sanding or bridge regluing belongs on a trained luthier bench rather than home tables.",
            "Lighter gauge strings ease finger fatigue for new learners while sacrificing a bit of bass punch.",
            "Regular humidity checks protect wooden instruments far more reliably than expensive hard cases alone.",
            "Keeping simple setup notes lets players compare string brands objectively over several months.",
        ),
        deep_sentences=(
            "Inspecting tuning machine bushings and tiny gear screws stops metallic rattles on loud open chords.",
            "Checking intonation with a strobe tuner at fret twelve reveals whether saddle compensation looks true.",
            "Placing a clean padded neck cradle under the headstock protects delicate finish coats on bench tops.",
            "Tightening strap buttons firmly prevents sudden drops while players shift posture during practice.",
            "Inspecting interior spruce braces with a small mirror catches loose glue seams before tops belly.",
            "Graphite pencil dust rubbed lightly inside nut slots helps wound strings glide smoothly during tuning.",
            "Trimming excess string ends close to tuning posts keeps fingertips safe from sharp wire pokes.",
            "Measuring bridge saddle protrusion confirms ample break angle for crisp projection and warm sustain.",
            "Testing every single fret across all six strings quickly locates isolated high frets causing buzz.",
            "Checking pickup battery clips before swapping strings avoids unstringing again during gig prep.",
            "Cleaning sticky sweat residue off glossy neck backs restores effortless left hand position shifts.",
            "Checking the hygrometer against a calibration pack helps detect inaccurate readings.",
            "Replacement bridge pins need to match the taper of the existing holes.",
            "Giving adjusted wooden necks twenty four hours to settle yields reliable final action measurements.",
        ),
        placeholders=(
            "Bench setup sheet for acoustic guitar [instrument_id] starts with cleaning.",
            "Install fresh [string_gauge] phosphor bronze strings across all pegs.",
            "Confirm bridge pin seating and nut slot depth with [tech_name].",
            "Keep case humidifier steady near [humidity_pct] percent.",
            "Measure low string height at [action_mm] millimeters over fret twelve.",
            "Log truss rod turns and tuning stability on [service_date].",
            "Record player strumming preferences inside [owner_note].",
        ),
        json_fields={
            "topic": "acoustic guitar setup",
            "target_humidity_percent": 45,
            "checks": ["neck relief", "action height", "bridge pins"],
            "string_alloy": "phosphor bronze",
        },
        key_phrases=(
            "phosphor bronze strings", "tuning posts", "neck relief", "feeler gauge",
            "truss rod", "twelfth fret", "nut slot", "fret polish",
            "bridge pins", "maple bridge plate", "microfiber cloth", "luthier bench",
            "humidity checks", "setup notes", "tuning machine bushings", "strobe tuner",
            "saddle compensation", "neck cradle", "strap buttons", "spruce braces",
            "bridge saddle protrusion", "battery clips", "calibration pack",
        ),
        stage_phrase="during setup and tuning",
    ),
    _IFTopic(
        topic_id="winter_trail",
        problem="a spare layer gets wet in the pack",
        correction="replace the wet layer with a dry layer in a waterproof bag before leaving",
        subject="packing safely for a winter day hike",
        noun_phrase="winter day hike preparation",
        sentences=(
            "Moisture wicking merino base layers pull perspiration away before chilly ridges cool skin.",
            "Insulating midlayers and windproof shells trap warmth during sudden gusts along exposed passes.",
            "Microspikes tucked into an outer pocket provide instant traction on packed icy switchbacks.",
            "Insulated bottles stored upside down slow lid freezing when trail temperatures dip below freezing.",
            "High calorie trail snacks keep steady energy flowing without requiring stove preparation.",
            "Paper topographic maps and compasses remain reliable backups when cold drains phone batteries.",
            "Headlamps with fresh lithium cells guard against early winter sunsets along shaded canyons.",
            "Dry spare mittens sealed inside waterproof sacks rescue numb fingers after snow squalls.",
            "Telling a trusted friend your trailhead and turnaround hour ensures timely overdue checks.",
            "Sunscreen and dark sunglasses block intense glare reflecting upward from fresh snowfields.",
            "Compact foam sitting pads insulate hikers from frozen logs during brief lunch stops.",
            "Turning around early whenever trail drift deepens keeps every group member warm and strong.",
        ),
        alt_sentences=(
            "Short winter daylight windows reward early trailhead starts over ambitious mileage goals.",
            "Cotton sweatshirts stay home because damp fabric loses insulating power almost immediately.",
            "Checking avalanche bulletins before entering steep slopes prevents avoidable backcountry hazards.",
            "Group pace should match the slowest hiker so nobody sweats heavily while waiting at junctions.",
        ),
        deep_sentences=(
            "Testing microspike rubber harnesses over insulated winter boots at home avoids frozen trailhead struggles.",
            "Venting jacket zippers early on steep climbs prevents sweat soaked layers from chilling stops later.",
            "Carrying trekking poles fitted with wide snow baskets improves balance across drifted stream crossings.",
            "Tucking spare battery packs inside inner chest pockets preserves phone charge during subzero mornings.",
            "Packing a lightweight emergency bivy sack adds vital heat retention if someone twists an ankle.",
            "Checking trailhead road plowing reports before dawn avoids getting stranded on icy forest switchbacks.",
            "Applying lip balm and wind barrier salve protects cheeks from raw gusts above treeline.",
            "Choosing waterproof gaiters over ankle cuffs stops wet slush from trickling inside hiking socks.",
            "Keeping hot ginger tea in vacuum flasks boosts morale and core warmth during ridge breaks.",
            "Offline maps let hikers check the route even when mobile data is unavailable.",
            "Inspecting headlamp lock switches prevents accidental battery drain inside crowded outer pack pockets.",
            "Monitoring toe and fingertip sensation regularly catches mild frostnip before numbness sets in.",
            "Spacing snack breaks every forty five minutes maintains steady heat production on crisp ascents.",
            "Leaving dry spare boots and wool socks inside the parked car makes post hike drives cozy.",
        ),
        placeholders=(
            "Winter day hike along [trail_name] requires full traction gear.",
            "Share emergency return times with [hiker_lead] prior to departure.",
            "Every hiker commits to turning back by [turnaround_time] sharp.",
            "Expect brisk wind gusts near [elevation_ft] feet along the ridge.",
            "Pack at least [water_liters] liters inside insulated sleeves.",
            "Review forecast notes from [weather_check] the evening before.",
            "Keep daypack load near [pack_weight] pounds for agile footing.",
        ),
        json_fields={
            "topic": "winter day hike packing",
            "essentials": ["microspikes", "headlamp", "paper map", "spare mittens"],
            "cotton_allowed": False,
            "battery_type": "lithium",
        },
        key_phrases=(
            "merino base layers", "windproof shells", "icy switchbacks", "lid freezing",
            "trail snacks", "topographic maps", "lithium cells", "waterproof sacks",
            "snow squalls", "turnaround hour", "snowfields", "sitting pads",
            "daylight windows", "avalanche bulletins", "rubber harnesses", "winter boots",
            "jacket zippers", "trekking poles", "snow baskets", "battery packs",
            "emergency bivy sack", "waterproof gaiters", "vacuum flasks",
            "headlamp lock switches", "mild frostnip",
        ),
        stage_phrase="before leaving the trailhead",
    ),
    _IFTopic(
        topic_id="tool_coop",
        problem="a returned tool has a cracked handle",
        correction="mark the tool unavailable until repaired",
        subject="organizing a neighborhood tool lending library",
        noun_phrase="neighborhood tool lending library",
        sentences=(
            "Barcoded inventory tags link every drill and ladder cleanly to member checkout records.",
            "Pegboard outlines behind hanging wrenches show volunteers immediately which tools remain out.",
            "Battery chargers stay clustered on a dedicated metal bench so packs stay topped up.",
            "One week loan limits keep high demand pressure washers circulating fairly across households.",
            "Laminated safety cards tucked inside tool cases remind borrowers about eye and ear protection.",
            "Quick intake checks verify power cords and blade guards before returning gear to shelves.",
            "Sliding membership dues let renters and homeowners access costly saws without heavy outlays.",
            "Weekend open hours match when residents actually tackle home repairs and yard projects.",
            "Donation drives accept sturdy hand tools while declining unsafe frayed corded machines.",
            "Repair volunteers host monthly clinics to sharpen mower blades and tighten loose handles.",
            "Clear late reminder emails encourage prompt returns without harsh punitive fines.",
            "Shelves near the counter give members a clear view of tools in high demand.",
        ),
        alt_sentences=(
            "Shared neighborhood workshops save apartment dwellers precious closet space and redundant purchases.",
            "Starting small with fifty reliable hand tools builds trust faster than stocking specialty machines.",
            "Ask the project lead which insurance paperwork is needed per tool loan.",
            "Partnering with local hardware stores often brings discounted replacement bits and sandpaper.",
        ),
        deep_sentences=(
            "Color coding battery brands on dedicated charger rails prevents volunteers from forcing mismatched packs.",
            "Check returned fastener kits and blade boxes for missing parts and visible damage.",
            "Mounting heavy miter saws on rolling locking carts protects volunteer backs during busy Saturday shifts.",
            "Tracking checkout frequency across categories shows coordinators which popular sanders need duplicate units.",
            "Review local safety requirements before storing flammable finishing oils in shared workshop storage cabinets.",
            "Printing large clear diagrams of safe table saw stances boosts confidence for cautious beginners.",
            "Checking extension cord ground prongs during intake spots damaged plugs before borrowers head home.",
            "Creating short seasonal bundles for gutter cleaning or deck staining simplifies member planning.",
            "Maintaining a visible waitlist board helps households reserve popular tile cutters weeks in advance.",
            "Sanitizing shared safety goggles and ear muffs after each loan keeps protective gear welcoming.",
            "Logging repair parts costs per machine helps stewards decide when aging drills deserve retirement.",
            "Hosting short tool orientation tours during open hours turns casual visitors into loyal members.",
            "Labeling storage bins with both text and crisp photos makes reshelving effortless for new volunteers.",
            "Sharing simple project guides beside checkout counters sparks creative home repairs across the block.",
        ),
        placeholders=(
            "Member desk at [coop_name] processes tool loans on Saturdays.",
            "Verify current membership status for [member_id] at checkout.",
            "Inspect cord insulation and safety switch on [tool_sku].",
            "Return borrowed items clean and dry by [due_date].",
            "Flag dull blades or missing bits for [steward_name].",
            "Restock checked drills neatly inside [shelf_bay].",
            "Next monthly skill share covers [clinic_topic] basics.",
        ),
        json_fields={
            "topic": "neighborhood tool lending library",
            "loan_days": 7,
            "intake_checks": ["power cord", "blade guard", "battery charge"],
            "open_days": ["Wednesday", "Saturday"],
        },
        key_phrases=(
            "inventory tags", "checkout records", "battery chargers", "loan limits",
            "pressure washers", "safety cards", "intake checks", "power cords",
            "blade guards", "membership dues", "home repairs", "hand tools",
            "mower blades", "reminder emails", "neighborhood workshops", "insurance paperwork",
            "hardware stores", "charger rails", "fastener kits", "miter saws",
            "checkout frequency", "finishing oils", "table saw stances", "ground prongs",
            "seasonal bundles", "waitlist board", "safety goggles", "orientation tours",
            "storage bins",
        ),
        stage_phrase="during tool intake",
    ),
    _IFTopic(
        topic_id="solar_microgrid",
        problem="the battery monitor loses its connection",
        correction="ask the site technician to verify the readings before resuming dispatch",
        subject="operating a small community solar battery microgrid",
        noun_phrase="community solar battery microgrid",
        sentences=(
            "Rooftop photovoltaic arrays charge lithium iron phosphate banks across sunny midday peaks.",
            "Smart inverters hold frequency steady when local loads shift smoothly from grid to island mode.",
            "Load shedding relays prioritize medical refrigeration and lighting during extended storms.",
            "Shading audits trim nearby branches so panel strings avoid mismatched current bottlenecks.",
            "Thermal sensors inside battery cabinets verify cooling fans keep cells within safe bounds.",
            "Daily telemetry summaries compare solar generation against neighborhood evening demand curves.",
            "Manual transfer switches give utility lineworkers clear physical isolation during street repairs.",
            "Check the manufacturer's guidance on how the minimum charge setting affects expected battery cycle life.",
            "Annual inspections by a qualified technician can reveal damage to rooftop conduits.",
            "Community dashboards explain peak tariff hours so families run laundry during sunny windows.",
            "The maintenance record identifies which surge protectors have been inspected.",
            "Routine black start drills confirm backup circuits energize smoothly within seconds.",
        ),
        alt_sentences=(
            "Modest community batteries stabilize fragile rural feeders more cheaply than full line rebuilds.",
            "Clear governance rules decide upfront how stored kilowatts get rationed during multi day outages.",
            "Right sizing storage for critical circuits avoids overpaying for rarely used surplus capacity.",
            "Transparent maintenance reserves ensure inverter replacements stay funded ten years later.",
        ),
        deep_sentences=(
            "Verifying balanced charge across battery modules prevents single weak cells from throttling total output.",
            "Checking the inverter maintenance schedule helps the team plan filter inspections.",
            "Documenting breaker panel schedules inside weatherproof sleeves helps emergency responders isolate feeders safely.",
            "Monitoring round trip storage efficiency flags rising resistance inside aging busbar lugs early.",
            "A test alert helps the team check whether messages reach the duty operator.",
            "A record of debris on the panels can help explain a drop in output.",
            "Checking ground fault protection logs monthly keeps rooftop string circuits safe after windstorms.",
            "Coordinating heavy pump schedules around sunny afternoon surpluses lowers evening battery cycling wear.",
            "Maintaining spare DC fuses and torque wrenches inside the control shed speeds rapid fault recovery.",
            "Comparing predicted weather irradiance against real generation spots tripped string breakers within hours.",
            "Training two backup neighborhood operators eliminates single points of failure during holiday travel.",
            "Posting plain language outage tiers lets residents know exactly when nonessential outlets shed automatically.",
            "Reviewing annual firmware release notes ensures grid interconnect profiles remain utility compliant.",
            "Running seasonal thermal camera scans across combiner boxes detects loose terminals before arcing starts.",
        ),
        placeholders=(
            "Microgrid controller at [site_code] monitors bus voltage continuously.",
            "Escalate inverter fault alarms directly to [operator_name].",
            "Maintain storm reserve floor at [reserve_pct] percent charge.",
            "Schedule quarterly islanding transition test on [drill_date].",
            "Array nameplate output equals [panel_kw] kilowatts under full sun.",
            "Critical loads on [priority_bus] stay powered during outages.",
            "Archive hourly generation charts inside [log_channel].",
        ),
        json_fields={
            "topic": "community solar microgrid",
            "chemistry": "lithium iron phosphate",
            "reserve_floor_percent": 20,
            "critical_loads": ["refrigeration", "lighting", "communications"],
        },
        key_phrases=(
            "photovoltaic arrays", "lithium iron phosphate banks", "island mode",
            "medical refrigeration", "panel strings", "battery cabinets", "cooling fans",
            "telemetry summaries", "demand curves", "transfer switches", "physical isolation",
            "battery cycle life", "rooftop conduits", "peak tariff hours", "surge protectors",
            "backup circuits", "rural feeders", "maintenance reserves", "battery modules",
            "filter inspections", "breaker panel schedules", "busbar lugs",
            "ground fault protection logs", "thermal camera scans", "combiner boxes",
        ),
        supports_daily_routine=True,
    ),
    _IFTopic(
        topic_id="indoor_herbs",
        problem="water collects in the saucer",
        correction="empty the saucer and check the drainage holes",
        subject="growing culinary herbs on a sunny windowsill",
        noun_phrase="windowsill culinary herb garden",
        sentences=(
            "South facing windows supply the six bright hours basil and thyme need daily.",
            "Terracotta pots with drainage holes let excess water escape before roots rot.",
            "Coarse potting mix blended with perlite keeps container soil light and airy.",
            "Rotating planters a quarter turn weekly prevents stems from leaning sharply toward glass.",
            "Pinching flower buds off sweet basil redirects plant energy into tender leafy shoots.",
            "Checking soil moisture with a fingertip stops overwatering on cool cloudy weeks.",
            "Mint thrives in its own separate pot because vigorous runners crowd slower neighbors.",
            "Harvesting upper stem tips encourages bushy branching across chives and oregano.",
            "Emptying excess water from saucers helps keep roots from sitting in standing water.",
            "Diluted organic liquid fertilizer once monthly replenishes nutrients washed from small pots.",
            "Inspecting leaf undersides early catches tiny aphids before populations spread indoors.",
            "Leaving space between the glass and the leaves helps protect tender foliage.",
        ),
        alt_sentences=(
            "A small grow light can supplement natural light on a dim windowsill.",
            "Starting with nursery seedlings skips slow indoor germination for woody herbs like rosemary.",
            "Grouping thirsty basil away from dry loving sage makes weekly watering routines simpler.",
            "Fresh homegrown snips cut food waste compared with buying oversized grocery bunches.",
        ),
        deep_sentences=(
            "Snipping woody thyme stems just above healthy leaf nodes encourages dense compact kitchen growth.",
            "Leaving at least two thirds of foliage intact during harvest keeps small potted plants vigorous.",
            "Flushing mineral salt crust from terracotta rims every two months protects tender root tips.",
            "Checking the soil before watering helps avoid soaking an already damp pot.",
            "Spacing pots slightly apart allows gentle air circulation that discourages powdery mildew indoors.",
            "Wiping dust off the window lets more light reach the leaves.",
            "Rooting healthy rosemary or oregano cuttings in clean jars refreshes leggy mature pots cheaply.",
            "Choosing wide shallow bowls suits spreading creeping thyme far better than narrow deep cups.",
            "Checking saucers ten minutes after watering ensures standing puddles never drown delicate roots.",
            "Blending worm castings into fresh top soil restores gentle trace nutrients without burning leaves.",
            "Starting flat leaf parsley in taller pots accommodates its deep taproot without cramped curling.",
            "Placing cork trivets underneath damp clay saucers protects painted wood sills from moisture rings.",
            "Labeling sowing dates on wooden craft sticks reminds cooks when fast cilantro needs replanting.",
            "Keeping basil away from drafts helps protect the leaves from sudden temperature changes.",
        ),
        placeholders=(
            "Place terracotta pots along the [window_side] kitchen sill.",
            "Pinch growing tips on [herb_variety] every ten days.",
            "Fill clean containers with [soil_mix] and coarse perlite.",
            "Test soil dampness every [water_day] before adding water.",
            "Care calendar maintained by [grower_name] tracks feedings.",
            "Provide [light_hours] hours of light daily.",
            "Repot crowded rootballs into [pot_size] inch planters.",
        ),
        json_fields={
            "topic": "windowsill culinary herbs",
            "sunlight_hours": 6,
            "beginner_herbs": ["basil", "chives", "mint", "thyme"],
            "drainage_required": True,
        },
        key_phrases=(
            "drainage holes", "potting mix", "container soil", "flower buds",
            "sweet basil", "leafy shoots", "soil moisture", "stem tips",
            "standing water", "liquid fertilizer", "leaf undersides", "tender foliage",
            "grow light", "nursery seedlings", "watering routines", "leaf nodes",
            "salt crust", "terracotta rims", "root tips", "air circulation",
            "powdery mildew", "creeping thyme", "worm castings", "cork trivets",
            "craft sticks",
        ),
        supports_daily_routine=True,
    ),
    _IFTopic(
        topic_id="kiln_firing",
        problem="a shelf has a visible crack",
        correction="set the cracked shelf aside for inspection before loading the kiln",
        subject="loading and firing a studio ceramics kiln",
        noun_phrase="studio ceramics kiln firing",
        sentences=(
            "Completely bone dry greenware enters bisque firings so trapped moisture never cracks walls.",
            "Kiln wash brushed neatly onto shelves catches accidental glaze drips during hot cycles.",
            "Three refractory posts spaced evenly beneath each shelf keep heavy stacks level.",
            "Witness cones placed near peepholes confirm real heat work across top and bottom zones.",
            "Leaving fingertip gaps between glazed mugs stops melted silica from fusing rims together.",
            "Slow initial candling ramps drive off residual atmospheric humidity safely below boiling.",
            "Overhead exhaust vents pull fumes outside the studio throughout medium and high stages.",
            "Wiping glaze cleanly off foot rings ensures bowls lift smoothly off shelves after cooling.",
            "Waiting until kiln interiors drop under two hundred degrees prevents thermal craze cracks.",
            "Logging peak temperatures and ramp durations helps potters diagnose uneven glaze colors.",
            "Vacuuming loose clay crumbs from heating element grooves prolongs wire element lifespan.",
            "Pairing similar height bowls on each tier maximizes usable kiln capacity per firing.",
        ),
        alt_sentences=(
            "Shared studio kilns work best when members sign glaze test tiles before loading production runs.",
            "Electric kilns deliver predictable oxidation colors while gas kilns unlock smoky reduction finishes.",
            "Rushing lid opening for eager students ruins more pots than almost any wheel throwing mistake.",
            "Routine thermocouple checks keep digital controllers aligned with physical witness cones.",
        ),
        deep_sentences=(
            "Grinding stubborn glaze beads off kiln shelves with silicon carbide stones keeps future bases flat.",
            "Brushing three thin overlapping kiln wash coats prevents flaking chips from dropping onto bowls below.",
            "Checking soft firebrick lids for loose pins stops fragile brick dust from spotting glossy ware.",
            "Placing thick sculptural pieces on lower tiers gives trapped steam extra time to escape gently.",
            "Testing element resistance with a multimeter twice yearly identifies worn coils before slow firings stall.",
            "Keeping dark welder shade glasses near peepholes protects studio eyes during glowing peak checks.",
            "Spacing tall pitchers safely away from glowing side elements prevents localized blistering on glazes.",
            "Verifying relay click patterns during ramp starts catches sticking switches before overfiring occurs.",
            "Placing catch cookies underneath experimental runny glazes saves pricey cordierite shelves from ruin.",
            "Allowing slow controlled cooling through quartz inversion avoids subtle hairline cracks in flat plates.",
            "Posting clear hot kiln warning cones around the room prevents accidental burns during crowded classes.",
            "Sorting bisque shelves by glaze firing cone eliminates catastrophic low fire meltdowns in high loads.",
            "Inspecting power cord plugs for warm discoloration catches loose wall outlet contacts early.",
            "Archiving glaze recipes beside firing graphs helps studio members reproduce favorite celadon tones.",
        ),
        placeholders=(
            "Kiln load schedule in [studio_room] posts every Friday noon.",
            "Verify shelf post stability with [kiln_tech] prior to firing.",
            "Program digital controller to reach [cone_target] smoothly.",
            "Inspect all pieces staged for the [cycle_type] firing.",
            "Confirm exhaust hood draw via [vent_check] before start.",
            "Keep lid latched until [cool_time] after peak shutoff.",
            "Record witness cone bend angles under [batch_id].",
        ),
        json_fields={
            "topic": "studio ceramics kiln firing",
            "cone_check": "witness cones at peepholes",
            "safety_steps": ["bone dry check", "wipe foot rings", "run vent"],
            "open_below_f": 200,
        },
        key_phrases=(
            "bisque firings", "glaze drips", "refractory posts", "witness cones",
            "melted silica", "candling ramps", "exhaust vents", "foot rings",
            "thermal craze cracks", "peak temperatures", "heating element grooves",
            "kiln capacity", "test tiles", "oxidation colors", "reduction finishes",
            "thermocouple checks", "kiln shelves", "silicon carbide stones",
            "kiln wash coats", "firebrick lids", "element resistance", "welder shade glasses",
            "relay click patterns", "catch cookies", "cordierite shelves", "quartz inversion",
            "glaze recipes",
        ),
        stage_phrase="before loading the kiln",
    ),
    _IFTopic(
        topic_id="weather_station",
        problem="rainfall totals stay at zero during rain",
        correction="inspect the rain gauge inlet for debris",
        subject="calibrating a backyard amateur weather station",
        noun_phrase="backyard amateur weather station",
        sentences=(
            "Mounting temperature sensors inside white louvered radiation shields blocks direct solar heating.",
            "Placing rain gauges well clear of tall trees prevents canopy drip from skewing totals.",
            "Positioning anemometers on open masts captures steady wind speed free of roof eddies.",
            "Leveling tipping bucket funnels with a bullseye bubble ensures accurate rainfall counts.",
            "Comparing barometric pressure readings against nearby airport reports anchors local sea level offsets.",
            "Inspecting spider webs inside rain funnels monthly prevents clogged drainage tips.",
            "Grass ground cover below sensors avoids artificial heat spikes radiating off dark asphalt.",
            "Backup batteries help keep wireless transmitters running during power interruptions.",
            "Checking solar radiation vents after hailstorms confirms plastic louvers stayed intact.",
            "Archiving minute data locally preserves clean graphs even when home internet drops out.",
            "Replacing bearings inside spinning wind cups restores responsiveness to light morning breezes.",
            "Sharing vetted readings with regional hydrology networks improves neighborhood flood awareness.",
        ),
        alt_sentences=(
            "Careful siting matters far more than buying expensive sensors mounted awkwardly near chimneys.",
            "Simple manual rain cylinders beside automated buckets catch calibration drift within one season.",
            "Urban backyard readings often run warmer overnight than open rural airport weather fields.",
            "Consistent metadata notes about nearby tree growth help analysts interpret multi year trends.",
        ),
        deep_sentences=(
            "Pouring a measured syringe of water slowly through tipping buckets checks exact hundredth inch counts.",
            "Orienting wind vanes squarely toward true geographic north rather than magnetic north eliminates directional bias.",
            "Checking console clock synchronization keeps five minute observation timestamps aligned with regional networks.",
            "Cleaning dust from the charging panel helps it collect more sunlight.",
            "Inspecting hygrometer filter membranes annually prevents salt spray or pollen from slowing humidity tracking.",
            "Securing guy wires cleanly around tall aluminum masts dampens wobble that skews peak gust readings.",
            "Comparing dawn minimum temperatures against an ice water bath verifies thermometer zero point stability.",
            "Checking coaxial and sensor cables for squirrel chew marks prevents mysterious midday data dropouts.",
            "Elevating radiation shields roughly five feet above mowed turf matches standard climatology siting rules.",
            "Recording station elevation accurately from topographic benchmarks anchors local sea level pressure math.",
            "Checking the station after strong winds can reveal loose clamps and tilted sensors.",
            "Installing bird spikes gently around funnel rims stops perching sparrows from fouling rain sensors.",
            "Backing up console memory cards each quarter protects multi year precipitation records from corruption.",
            "Flagging debris in the funnel helps explain unexpected changes in the rainfall record.",
        ),
        placeholders=(
            "Calibration log for weather station [station_name] updates monthly.",
            "Anemometer cups sit mounted at [mast_height] feet above turf.",
            "Adjust sea level pressure against [ref_airport] hourly reports.",
            "Funnel cleaning completed by [operator_id] after storm fronts.",
            "Current barometer correction factor equals [offset_hpa] hectopascals.",
            "Verify tipping bucket level and batteries on [check_date].",
            "Export daily summary tables directly to [archive_path].",
        ),
        json_fields={
            "topic": "backyard weather station calibration",
            "surface": "short grass",
            "sensors": ["thermometer", "tipping rain gauge", "anemometer"],
            "check_interval_days": 30,
        },
        key_phrases=(
            "temperature sensors", "radiation shields", "solar heating", "rain gauges",
            "canopy drip", "open masts", "roof eddies", "tipping bucket funnels",
            "bullseye bubble", "barometric pressure readings", "sea level offsets",
            "rain funnels", "wireless transmitters", "solar radiation vents", "wind cups",
            "hydrology networks", "rain cylinders", "calibration drift", "tipping buckets",
            "wind vanes", "clock synchronization", "charging panel", "filter membranes",
            "guy wires", "ice water bath", "sensor cables", "bird spikes", "memory cards",
        ),
        stage_phrase="during station calibration",
    ),
    _IFTopic(
        topic_id="ferry_etiquette",
        problem="the boarding line blocks the exit",
        correction="move the line behind the marked waiting area",
        subject="boarding a regional commuter ferry smoothly",
        noun_phrase="regional commuter ferry crossing",
        sentences=(
            "Arriving ten minutes before departure leaves time to scan passes and settle calmly.",
            "Allowing arriving passengers and cyclists to disembark first clears gangways rapidly.",
            "Parking bicycles along designated deck racks keeps main walkways open for strollers.",
            "Keeping phone calls brief or stepping onto outer decks preserves quiet indoor cabins.",
            "Stowing backpacks under bench seats frees neighboring spots during busy morning crossings.",
            "Listening closely to crew announcements helps travelers prepare for rough harbor wakes.",
            "Holding railings firmly while climbing exterior stairs prevents slips on sea spray.",
            "Disposing coffee cups inside sorted bins keeps wind from blowing litter overboard.",
            "Closing heavy weather doors snugly behind you blocks chilly gusts from indoor riders.",
            "Checking evening return timetables avoids long waits at exposed terminal piers.",
            "Yielding accessible main deck seating helps older passengers stay balanced underway.",
            "Following crew hand signals during vehicle loading speeds dock turnarounds for everyone.",
        ),
        alt_sentences=(
            "Waterfront commuters value ferries for predictable schedules immune to highway gridlock.",
            "Clear deck signage reduces confusion for first time weekend visitors carrying bulky luggage.",
            "Covered waiting shelters give riders a place to stay dry when it rains.",
            "Integrated transit cards simplify transferring directly from ferry docks onto local buses.",
        ),
        deep_sentences=(
            "Having transit passes out before reaching ticket turnstiles keeps morning boarding queues moving briskly.",
            "Stepping smoothly off gangway aprons onto open foredecks avoids bottlenecks near entry ramps.",
            "Checking marine fog advisories on mobile alerts warns commuters early about slower harbor crossings.",
            "Wearing muted headphones during podcasts or video calls maintains peaceful reading spaces indoors.",
            "Securing folded strollers beside marked bulkhead straps keeps center aisles unobstructed during swells.",
            "Waiting for crew members to latch safety chains before approaching bow rails ensures safe docking.",
            "Sharing long cafeteria tables politely during rush hour lets solo riders enjoy comfortable seating.",
            "Clearing damp raincoats and umbrellas off empty cushions keeps benches dry for later arrivals.",
            "Noting lifejacket storage cabinets during occasional crossings builds calm readiness for emergencies.",
            "Walking bicycles steadily across wet steel ramps prevents sudden tire slips near terminal gates.",
            "Bringing reusable travel mugs cuts single use cup waste across busy commuter galley counters.",
            "Moving smoothly toward exit doors only after vessels tie securely avoids crowding narrow stairwells.",
            "Reporting spilled drinks promptly to deck stewards prevents hazardous slick spots in indoor cabins.",
            "Allow extra time between the ferry's arrival and the next train in windy weather.",
        ),
        placeholders=(
            "Commuter guidelines for the [route_name] crossing apply daily.",
            "Board promptly at [terminal_pier] ten minutes ahead of sailing.",
            "Morning express vessel departs at [departure_time] sharp.",
            "Secure commuter bicycles along [bike_deck] using provided straps.",
            "Notify [crew_contact] immediately regarding accessibility needs.",
            "Tap transit cards for [fare_zone] before crossing the gate.",
            "Last weekday evening ferry leaves at [return_boat].",
        ),
        json_fields={
            "topic": "commuter ferry etiquette",
            "arrive_early_minutes": 10,
            "courtesies": ["disembark first", "stow bags", "quiet cabin"],
            "bike_racks_provided": True,
        },
        key_phrases=(
            "deck racks", "main walkways", "outer decks", "indoor cabins",
            "bench seats", "crew announcements", "harbor wakes", "exterior stairs",
            "sea spray", "weather doors", "return timetables", "terminal piers",
            "main deck seating", "dock turnarounds", "deck signage", "waiting shelters",
            "transit cards", "ferry docks", "ticket turnstiles", "boarding queues",
            "gangway aprons", "marine fog advisories", "bulkhead straps", "safety chains",
            "lifejacket storage cabinets", "steel ramps", "travel mugs", "deck stewards",
        ),
        supports_daily_routine=True,
    ),
    _IFTopic(
        topic_id="seed_archive",
        problem="a packet lacks a collection date",
        correction="consult the original field log before adding the packet to the archive",
        subject="cataloging a community heirloom seed archive",
        noun_phrase="community heirloom seed archive",
        sentences=(
            "Harvesting fully ripened pods during dry weather ensures strong embryo viability.",
            "Drying cleaned seeds on labeled coffee filters prevents mold inside airtight jars.",
            "Silica gel packets in sealed containers absorb residual moisture around the seeds.",
            "Recording harvest year and garden location keeps regional adaptation lineages transparent.",
            "Cool dark pantry shelves preserve germination rates far better than warm sunny counters.",
            "Testing ten seeds on damp paper towels gives a rough estimate of germination.",
            "Keeping open pollinated squash varieties spaced apart prevents unintended cross pollination.",
            "Envelopes stamped with sowing depth and spacing help beginner borrowers succeed quickly.",
            "Returning fresh seed from thriving plants replenishes rare varieties for future neighbors.",
            "Screening dried chaff through nested kitchen sieves separates clean kernels efficiently.",
            "Digital inventory sheets highlight low stock cultivars needing priority grow outs.",
            "Small batch envelopes prevent hoarding so more households sample unusual regional beans.",
        ),
        alt_sentences=(
            "Local seed libraries protect flavor diversity rarely found inside commercial garden centers.",
            "Simple crops like peas and lettuce make ideal starter varieties for first time savers.",
            "Clear germination test dates keep community drawers trustworthy from year to year.",
            "Seed cleaning workshops pair experienced savers with neighbors learning to process new harvests.",
        ),
        deep_sentences=(
            "Fermenting tomato pulp in labeled glass jars dissolves gelatinous coats and kills surface pathogens.",
            "Freezing thoroughly dried bean lots for seventy two hours halts hidden weevil larvae before storage.",
            "Sorting accession folders by botanical family helps coordinators prevent accidental cross pollination risks.",
            "Writing indelible pencil backup tags protects drawer labels if damp basement air smudges printer ink.",
            "Checking relative humidity gauges inside archive cabinets verifies storage air stays safely crisp.",
            "Weighing thousand seed samples quickly estimates packet counts without tedious hand counting.",
            "Recording days to maturity beside regional flavor notes helps short season gardeners pick winners.",
            "Cleaning winnowing trays thoroughly between varieties stops stray lettuce seeds from contaminating lots.",
            "Reviewing the dates on older envelopes helps identify lots that need another germination test.",
            "Using glassine inner liners protects oily herb seeds from sticking inside ordinary paper packets.",
            "Tracking isolation distances on grower intake forms strengthens genetic purity across rare corn lines.",
            "Sharing simple blossom bagging guides equips home volunteers to save true to type peppers.",
            "Rotating fresh silica gel beads through a warm oven restores crisp drying capacity cheaply.",
            "Hosting seed exchanges gives neighbors a chance to compare notes on local varieties.",
        ),
        placeholders=(
            "Catalog entries for [archive_name] follow standard harvest tags.",
            "Verify dry weight and germination rate for [cultivar_id].",
            "Seed lot contributed by [grower_name] after drying.",
            "Stamp [harvest_year] clearly across every paper packet.",
            "Store sealed glass jars inside cabinet [jar_location].",
            "A damp paper towel test showed [germ_pct] percent germination.",
            "Print planting depth of [sow_depth] inches on checkout cards.",
        ),
        json_fields={
            "topic": "community seed archive",
            "storage": "cool dark airtight glass",
            "starter_crops": ["peas", "beans", "lettuce", "tomatoes"],
            "viability_test_sample": 10,
        },
        key_phrases=(
            "embryo viability", "coffee filters", "airtight jars", "sealed containers",
            "residual moisture", "harvest year", "pantry shelves", "germination rates",
            "paper towels", "cross pollination", "sowing depth", "kitchen sieves",
            "inventory sheets", "seed libraries", "starter varieties", "germination test dates",
            "glass jars", "surface pathogens", "weevil larvae", "botanical family",
            "backup tags", "humidity gauges", "archive cabinets", "seed samples",
            "winnowing trays", "inner liners", "isolation distances", "silica gel beads",
            "seed exchanges",
        ),
        stage_phrase="during intake cataloging",
    ),
    _IFTopic(
        topic_id="canoe_restoration",
        problem="the canvas wrinkles over a rib",
        correction="check the rib alignment before fastening the canvas",
        subject="restoring a classic wood and canvas canoe",
        noun_phrase="wood and canvas canoe restoration",
        sentences=(
            "Removing brittle cracked canvas exposes cedar ribs and planking for careful inspection.",
            "Steaming fresh white cedar strips inside a simple box lets replacement ribs bend cleanly.",
            "Brass tacks clenched smoothly over a backing iron hold new planking snug against ribs.",
            "Sanding interior varnish lightly prepares seasoned wood for fresh marine spar coats.",
            "Stretching heavy cotton duck tightly over the hull removes wrinkles before tacking gunwales.",
            "Rubbing traditional silica filler paste into canvas weave creates a smooth waterproof skin.",
            "Curing filled hulls for several warm weeks ensures finish enamel bonds without blistering.",
            "Ash thwarts and woven cane seats add crisp rigidity along the central cockpit beam.",
            "Three thin coats of marine enamel protect outer hulls against rocky river landings.",
            "Checking stem tips carefully catches hidden rot where rainwater often lingers.",
            "Supporting stored canoes on padded racks helps prevent hull distortion.",
            "Labeling removed brass hardware in small jars simplifies accurate reassembly months later.",
        ),
        alt_sentences=(
            "Patient workshop prep takes longer than painting yet determines how gracefully hulls age.",
            "Many paddlers cherish wood canvas boats because quiet hulls glide smoothly across glassy lakes.",
            "Rebuilding an existing vintage frame preserves skilled historic joinery at modest material cost.",
            "Simple fiberglass cloth repairs sometimes add weight while traditional canvas remains easily renewable.",
        ),
        deep_sentences=(
            "Measuring hull rocker and beam width before stripping prevents subtle distortion while ribs stay loose.",
            "Replacing split inwales with clear straight grained spruce restores crisp longitudinal stiffness along rails.",
            "Scarfing new gunwale tips at a twelve to one slope creates clean invisible waterproof joints.",
            "Checking brass stem bands for bent screw holes ensures tight alignment along rocky bow curves.",
            "Wiping raw cedar interiors with boiled linseed oil nourishes dry vintage fibers before varnishing.",
            "Clamping temporary spreader bars across gunwales holds graceful beam symmetry during canvas stretching.",
            "Sanding cured canvas filler lightly with fine grit paper builds a satin glasslike hull finish.",
            "Bedding deck screws and keel bolts in flexible marine sealant stops capillary rot along seams.",
            "Soaking natural strand cane briefly in warm water lets hand woven seats tighten drum taut overnight.",
            "Adding thin sacrificial outer ash keel strips shields tender painted hulls on gravelly portages.",
            "Priming filled canvas with flat marine undercoat highlights tiny pinholes needing touchup glazing.",
            "Matching replacement cedar planking thickness carefully avoids unsightly ridges beneath taut cotton cloth.",
            "Photographing original builder serial numbers stamped on stems preserves valuable craft provenance.",
            "Record the weight of the finished canoe to help paddlers plan for portages.",
        ),
        placeholders=(
            "Restoration log for wooden canoe [boat_name] tracks hull repairs.",
            "Confirm steam bent rib fitment with [builder_name].",
            "Order unbleached cotton duck rated at [canvas_oz] ounces.",
            "Allow hull filler to cure for [cure_weeks] weeks indoors.",
            "Finish outer hull with three thin coats of [paint_color].",
            "Replace [rib_count] cracked ribs along the midship section.",
            "Target calm lake trials ahead of [launch_date].",
        ),
        json_fields={
            "topic": "wood canvas canoe restoration",
            "hull_woods": ["white cedar", "ash"],
            "finish_coats": 3,
            "storage": "upside down on padded racks",
        },
        key_phrases=(
            "cedar ribs", "white cedar strips", "replacement ribs", "backing iron",
            "interior varnish", "marine spar coats", "cotton duck", "silica filler paste",
            "canvas weave", "finish enamel", "woven cane seats", "cockpit beam",
            "marine enamel", "river landings", "stem tips", "padded racks",
            "hull distortion", "brass hardware", "historic joinery", "fiberglass cloth repairs",
            "hull rocker", "beam width", "stem bands", "boiled linseed oil",
            "spreader bars", "canvas filler", "marine sealant", "strand cane",
            "keel strips", "marine undercoat", "cedar planking",
        ),
        stage_phrase="during canvas fitting",
    ),
    _IFTopic(
        topic_id="beeswax_candles",
        problem="a taper develops a ridge",
        correction="check the dip depth and cooling interval before the next coat",
        subject="making hand dipped beeswax taper candles",
        noun_phrase="hand dipped beeswax taper candle craft",
        sentences=(
            "Filtering raw cappings wax through fine cheesecloth removes stray hive specks cleanly.",
            "Melting wax inside a dedicated water bath prevents overheating and preserves honey aroma.",
            "Braided square cotton wicks match beeswax viscosity so tapers burn evenly without dripping.",
            "Holding molten dipping vats near one hundred sixty degrees builds smooth uniform coats.",
            "Pausing briefly between dips lets each thin layer cool before adding the next pass.",
            "Trimming thickened wax drips from bottom tips keeps finished pairs straight and balanced.",
            "Dipping pairs connected over wooden frames speeds production and produces matching dinner tapers.",
            "Hanging finished candles vertically overnight lets cores harden completely without bending.",
            "Warming metal dipping cans slowly avoids trapped air bubbles along smooth outer walls.",
            "Cutting wicks to one quarter inch before lighting ensures a steady smoke free flame.",
            "Draft free tables keep tall tapers burning cleanly without tunneling down one side.",
            "Wrapping cured candles in kraft paper protects delicate surfaces during pantry storage.",
        ),
        alt_sentences=(
            "Pure beeswax burns brighter and slower than paraffin while requiring zero artificial fragrance.",
            "Dedicated thrift shop pots keep sticky wax residue completely away from everyday cooking pans.",
            "Natural white bloom appears gradually on pure beeswax and buffs away effortlessly with cloth.",
            "Small batches give each participant time to practice dipping at a steady pace.",
        ),
        deep_sentences=(
            "Tying small brass washers to bottom wick ends keeps slender tapers hanging plumb during early passes.",
            "Checking digital probe thermometers every fifteen minutes keeps molten vats from scorching honey notes.",
            "Covering worktables with heavy kraft rolls simplifies cleanup when stray wax droplets harden quickly.",
            "Topping off dipping tanks with prewarmed reserve wax preserves full candle height across long batches.",
            "Submerging wicks steadily without jerky ripples avoids trapped air collars along slender shoulders.",
            "Testing wick gauge on a trial burn verifies a clean dry wax pool without smoking soot.",
            "Spacing cooling racks away from chilly exterior doors prevents sudden surface cracking on fresh layers.",
            "Rolling warm candle bases gently across a heated iron plate levels bottoms for snug brass holders.",
            "Blending light cappings wax with darker brood comb wax creates rich amber seasonal gradients.",
            "Labeling storage cartons with batch date and wick size makes future reorders completely repeatable.",
            "Never pouring leftover molten wax down kitchen drains prevents costly solid plumbing blockages.",
            "Allowing newly dipped tapers to cure forty eight hours yields noticeably longer steady burn times.",
            "Storing finished beeswax flat in cool dark cupboards keeps golden honey scents vibrant for months.",
            "Pairing tall tapers with simple drip catchers protects polished dining linens during breezy dinners.",
        ),
        placeholders=(
            "Dipping batch [batch_code] uses filtered local apiary wax.",
            "Temperature checks monitored by [maker_name] during dipping.",
            "Hold melted wax steady near [vat_temp] degrees Fahrenheit.",
            "Cut braided cotton spool [wick_size] to sixteen inch lengths.",
            "Complete [dip_count] calm passes to reach standard taper width.",
            "Pack wrapped pairs into storage boxes after [cure_day].",
            "Trim base edges flat for [candle_len] inch dinner tapers.",
        ),
        json_fields={
            "topic": "hand dipped beeswax tapers",
            "vat_temp_f": 160,
            "wick_type": "square braided cotton",
            "trim_wick_inches": 0.25,
        },
        key_phrases=(
            "cappings wax", "fine cheesecloth", "water bath", "honey aroma",
            "cotton wicks", "beeswax viscosity", "dipping vats", "wooden frames",
            "dinner tapers", "dipping cans", "air bubbles", "kraft paper",
            "pantry storage", "artificial fragrance", "white bloom", "brass washers",
            "probe thermometers", "kraft rolls", "dipping tanks", "reserve wax",
            "air collars", "wick gauge", "trial burn", "wax pool",
            "cooling racks", "iron plate", "brood comb wax", "storage cartons",
            "plumbing blockages", "drip catchers",
        ),
        stage_phrase="during candle dipping",
    ),
    _IFTopic(
        topic_id="train_timetable",
        problem="a revised arrival misses the connecting train",
        correction="flag the transfer for the scheduling team before publication",
        subject="coordinating a regional commuter rail timetable",
        noun_phrase="regional commuter rail timetable",
        sentences=(
            "Clockface departures at predictable minute marks help daily riders memorize schedules effortlessly.",
            "Coordinate bus arrivals with train departures to shorten transfer waits at suburban stations.",
            "Short schedule recovery buffers absorb minor door delays without cascading into late trains.",
            "Express skips serve distant towns quickly while local stops preserve frequent inner service.",
            "Single track passing sidings dictate tight timing symmetry between northbound and southbound runs.",
            "Clear platform audio boards show car crowding levels so passengers spread evenly along trains.",
            "Dedicated turnback tracks at terminal hubs keep delayed arrivals from blocking outgoing departures.",
            "Off peak maintenance windows give track crews safe daylight hours for signal inspections.",
            "Consistent weekend frequencies encourage recreational riders to leave personal cars parked at home.",
            "Real time departure feeds let commuters check platform numbers before stepping onto concourses.",
            "Simple fare zones speed ticket inspections across bustling multi city rail corridors.",
            "Seasonal timetable reviews incorporate ridership counts to refine peak carriage lengths.",
        ),
        alt_sentences=(
            "Reliable on time performance builds deeper commuter loyalty than slightly faster peak speeds.",
            "Pulsed regional hubs let passengers switch smoothly between branch lines without long waits.",
            "Coordinating freight windows overnight keeps daytime passenger punctuality consistently high.",
            "Clear graphic route maps printed on station pillars help occasional travelers navigate rapidly.",
        ),
        deep_sentences=(
            "Auditing dwell times at busy downtown stops identifies doors needing wider platform queuing zones.",
            "Scheduling crew changes at major stations can reduce delays along the route.",
            "Publishing stringline distance time charts lets dispatchers spot tight junction conflicts at a glance.",
            "Reserving midday layover sidings near central terminals lets extra rush hour trains deploy smoothly.",
            "Scheduling extra time for track maintenance helps accommodate reported problems with rail adhesion.",
            "Integrating bicycle car placement diagrams onto digital screens speeds smooth boarding for cyclists.",
            "Testing fallback shuttle plans before weekend track closures keeps regular commuters informed early.",
            "Balancing express overtaking loops prevents slow local trains from sitting idly at suburban platforms.",
            "Synchronizing ticket machine clocks with dispatch control ensures accurate transfer window validation.",
            "Grouping minor station stop adjustments into twice yearly timetable updates reduces rider confusion.",
            "Tracking ninety fifth percentile trip times flags bottlenecks hidden by clean average punctuality scores.",
            "Designing consistent platform assignments lets habitual morning riders walk straight to preferred doors.",
            "Coordinating late evening last train departures with theater districts boosts off peak farebox recovery.",
            "Collecting station agent delay notes weekly surfaces recurring gate or signal glitches rapidly.",
        ),
        placeholders=(
            "Clockface timetable draft for [line_name] starts next quarter.",
            "Review passing siding windows with [planner_id] before release.",
            "Schedule peak trains every [headway_min] minutes.",
            "Timed bus connections meet arrivals at [hub_station].",
            "Allow [buffer_min] minutes of recovery time before reaching the terminal.",
            "Publish updated pocket guides ahead of [effective_date].",
            "Assign [car_count] coaches to morning express departures.",
        ),
        json_fields={
            "topic": "regional rail timetable",
            "clockface_headway_minutes": 15,
            "priorities": ["punctuality", "timed transfers", "recovery buffers"],
            "real_time_feed": True,
        },
        key_phrases=(
            "minute marks", "bus arrivals", "train departures", "transfer waits",
            "suburban stations", "recovery buffers", "door delays", "passing sidings",
            "timing symmetry", "audio boards", "crowding levels", "turnback tracks",
            "terminal hubs", "maintenance windows", "signal inspections", "weekend frequencies",
            "departure feeds", "fare zones", "rail corridors", "timetable reviews",
            "ridership counts", "branch lines", "freight windows", "route maps",
            "dwell times", "crew changes", "junction conflicts", "layover sidings",
            "rail adhesion", "digital screens", "shuttle plans", "overtaking loops",
            "ticket machine clocks", "platform assignments",
        ),
        stage_phrase="before publishing the timetable",
    ),
    _IFTopic(
        topic_id="civic_composting",
        problem="a bin contains plastic packaging",
        correction="separate the packaging before turning the pile",
        subject="managing a neighborhood drop off composting hub",
        noun_phrase="neighborhood drop off composting hub",
        sentences=(
            "Balancing wet vegetable scraps with dry wood shavings keeps aerated bins smelling earthy.",
            "Three bay wooden systems rotate fresh inputs cleanly into active heating and curing stages.",
            "Long stem thermometers verify core temperatures climb high enough to neutralize weed seeds.",
            "Locking hardware cloth liners along bin bases blocks burrowing rodents from entering bays.",
            "Clear photo signs at drop off totes show members which scraps belong inside bins.",
            "Chopping fibrous corn cobs and melons speeds microbial breakdown across every turning cycle.",
            "Turning piles weekly introduces oxygen pockets that prevent sour anaerobic odors.",
            "Checking moisture by squeezing a handful confirms mixes feel damp like wrung sponges.",
            "Screened finished compost returns dark crumbly soil amendment back to participating families.",
            "Weighing weekly drop offs lets coordinators track tons diverted from municipal landfills.",
            "Covered brown bins beside intake scales keep dry sawdust ready during rainy weeks.",
            "Short orientation chats onboard new neighbors quickly and prevent plastic stickers entering bays.",
        ),
        alt_sentences=(
            "Local drop off hubs slash collection truck mileage by processing organics within walking distance.",
            "Consistent carbon supply from nearby woodshops matters more than fancy rotating tumblers.",
            "Sharing finished compost with volunteers shows the value of their work.",
            "Simple volunteer shift rosters prevent burnout by sharing weekly pile turning across teams.",
        ),
        deep_sentences=(
            "Turning compacted material at the bottom of the pile helps restore airflow after heavy rain.",
            "Keeping dedicated wash stations stocked with scrub brushes helps members rinse collection buckets cleanly.",
            "Cover fresh food scraps with dry leaves to help keep fruit flies away.",
            "Checking curing bay temperatures confirms mature piles have cooled near ambient air before screening.",
            "Storing wooden sifting frames on raised hooks keeps wire mesh dry and taut between harvest days.",
            "Separating woody brush twigs for shredder days stops bulky sticks from jamming hand turned bays.",
            "Logging moisture adjustments alongside weekly probe charts trains new captains to read microbial balance.",
            "Installing durable hinged lids on intake bins shields food scraps from raccoons and urban crows.",
            "Testing finished humus with quick radish seed jars confirms compost is mature and plant safe.",
            "Mulch on paths around the bins helps reduce mud in wet weather.",
            "Posting monthly diversion totals on neighborhood bulletin boards celebrates collective waste reduction wins.",
            "Checking thermometer calibration in boiling water twice yearly keeps pathogen reduction records trustworthy.",
            "Swapping worn cotton work gloves regularly protects volunteer hands while handling rough wood chips.",
            "Coordinating surplus cured compost deliveries to school gardens builds strong civic partnerships nearby.",
        ),
        placeholders=(
            "Drop off totes at [hub_name] accept fruit and coffee scraps.",
            "Log core bay temperatures with [site_captain] every Sunday.",
            "Turn active pile inside [bay_number] and add two buckets sawdust.",
            "Probe reading reached [core_temp] degrees at center depth.",
            "Sift cured compost for member pickup on [shift_date].",
            "Restock dry browns using [carbon_source] from partner shops.",
            "Weekly scale sheet logged [diverted_lbs] pounds diverted.",
        ),
        json_fields={
            "topic": "neighborhood composting hub",
            "bay_count": 3,
            "inputs": ["vegetable scraps", "coffee grounds", "wood shavings"],
            "weekly_turning": True,
        },
        key_phrases=(
            "vegetable scraps", "wood shavings", "aerated bins", "curing stages",
            "core temperatures", "weed seeds", "hardware cloth liners", "drop off totes",
            "corn cobs", "microbial breakdown", "turning cycle", "oxygen pockets",
            "anaerobic odors", "soil amendment", "municipal landfills", "intake scales",
            "dry sawdust", "orientation chats", "plastic stickers", "carbon supply",
            "rotating tumblers", "shift rosters", "wash stations", "scrub brushes",
            "collection buckets", "food scraps", "fruit flies", "curing bay temperatures",
            "sifting frames", "wire mesh", "brush twigs", "probe charts",
            "hinged lids", "radish seed jars", "diversion totals", "thermometer calibration",
            "work gloves", "school gardens",
        ),
        stage_phrase="before turning the pile",
    ),
)


def _pick_absent_forbidden(response: str, rng: random.Random, count: int) -> list[str]:
    """Select `count` distinct forbidden words verified absent from `response`."""
    candidates = [w for w in _IF_FORBIDDEN_POOL if re.search(rf"\b{re.escape(w)}\b", response, re.IGNORECASE) is None]
    return rng.sample(candidates, min(count, len(candidates)))


def _pick_present_keywords(response: str, rng: random.Random, count: int) -> list[str]:
    """Select `count` distinct substantive words (>= 5 letters) present in `response`."""
    words = list(
        dict.fromkeys(
            m.group(0).lower()
            for m in re.finditer(r"\b[A-Za-z]{5,}\b", response)
            if m.group(0).lower() not in _IF_STOPWORDS
        )
    )
    return rng.sample(words, min(count, len(words)))


def _sample_if_context(topic: _IFTopic, rng: random.Random) -> _IFContext:
    """Choose compatible city, destination, season, and work-stage focus without shifting valid seeds."""
    org = rng.choice(_IF_ORGS)
    raw_city = rng.choice(_IF_CITIES)
    audience = rng.choice(_IF_AUDIENCES)
    season = rng.choice(("winter preparation", "midwinter") if topic.topic_id == "winter_trail" else _IF_SEASONS)
    framing = rng.choice(_IF_FRAMINGS)
    focus = rng.choice(tuple(_IF_FOCUS_ACTIONS))

    city_idx = _IF_CITIES.index(raw_city)
    if topic.topic_id == "ferry_etiquette" and raw_city not in _IF_COASTAL_CITIES:
        city = _IF_COASTAL_CITIES[city_idx % len(_IF_COASTAL_CITIES)]
    elif topic.topic_id == "winter_trail" and raw_city not in _IF_WINTER_CITIES:
        city = _IF_WINTER_CITIES[city_idx % len(_IF_WINTER_CITIES)]
    else:
        city = raw_city

    if org in _IF_COASTAL_ORGS and city not in _IF_COASTAL_CITIES:
        org = _IF_INLAND_ORGS[(city_idx + _IF_ORGS.index(org)) % len(_IF_INLAND_ORGS)]

    destination = (
        _IF_COASTAL_DESTINATIONS[(city_idx + _IF_ORGS.index(org)) % len(_IF_COASTAL_DESTINATIONS)]
        if topic.topic_id == "tidepool_notes" and city not in _IF_COASTAL_CITIES
        else None
    )
    if not topic.supports_daily_routine and focus == "daily routines":
        remap_idx = (city_idx + _IF_ORGS.index(org)) % len(_IF_NON_DAILY_FOCUSES)
        focus = _IF_NON_DAILY_FOCUSES[remap_idx]
    return _IFContext(
        org=org,
        city=city,
        audience=audience,
        season=season,
        framing=framing,
        focus=focus,
        destination=destination,
    )


def _if_action(topic: _IFTopic, ctx: _IFContext, *, alternate: bool = False) -> str:
    """Give an actionable response aligned with the reader role and work stage."""
    idx = int(alternate)
    if ctx.focus == "seasonal handoffs" and ctx.audience in _IF_INCOMING_AUDIENCES:
        tmpl = _IF_INCOMING_HANDOFF_ACTIONS[idx]
    elif ctx.focus == "incident reporting" and ctx.audience == "shift leads":
        tmpl = (
            "If {problem} then {correction} and record the incident in the shift log.",
            "Notify the site supervisor and {correction} whenever {problem}.",
        )[idx]
    elif ctx.focus == "incident reporting" and ctx.audience == "weekend coordinators":
        tmpl = (
            "If {problem} then {correction} and log the incident with the shift lead.",
            "Notify the site supervisor and {correction} whenever {problem}.",
        )[idx]
    elif ctx.focus == "team coordination" and ctx.audience == "shift leads":
        tmpl = (
            "Assign one person to check whether {problem} and another to {correction} if needed.",
            "Alert the team and delegate someone to {correction} if {problem}.",
        )[idx]
    elif ctx.focus == "preventive checks" and topic.stage_phrase is not None:
        stage_cap = topic.stage_phrase[0].upper() + topic.stage_phrase[1:]
        tmpl = (
            f"{stage_cap} check whether {{problem}} and if so {{correction}}.",
            f"Make it a standing rule {topic.stage_phrase} to {{correction}} if {{problem}}.",
        )[idx]
    else:
        tmpl = _IF_FOCUS_ACTIONS[ctx.focus][idx]
    return tmpl.format(problem=topic.problem, correction=topic.correction)


def _if_topic_sentences(topic: _IFTopic, ctx: _IFContext, rng: random.Random) -> list[str]:
    """Start with the requested intervention before adding background facts."""
    body_pool = [*topic.sentences, *topic.alt_sentences, *topic.deep_sentences]
    rng.shuffle(body_pool)
    if topic.topic_id == "sourdough_schedule":
        body_pool[0] = "Mix on Saturday once the starter is active and shape the dough after bulk fermentation."
        body_pool[1] = "Proof the shaped loaf in the refrigerator overnight and bake on Sunday morning."
    elif ctx.focus == "seasonal handoffs":
        if ctx.audience in _IF_INCOMING_AUDIENCES:
            body_pool[0] = (
                f"Review the dated list of unfinished tasks and their owners from the outgoing team at {ctx.org}."
            )
        else:
            body_pool[0] = f"Give the incoming team at {ctx.org} a dated list of unfinished tasks and their owners."
    return [_if_action(topic, ctx), *body_pool]


def _if_topic_placeholders(topic: _IFTopic, ctx: _IFContext, rng: random.Random) -> list[str]:
    """Start the fillable template with a concrete check and an accountable lead."""
    trip_loc = f"to {ctx.destination} " if ctx.destination is not None else ""
    checklist_line = (
        f"Review onboarding guidance on {topic.subject} {trip_loc}using checklist edition [guide_rev]."
        if ctx.audience in _IF_INCOMING_AUDIENCES
        else f"Share checklist edition [guide_rev] covering {topic.subject} {trip_loc}with {ctx.org} teammates."
    )
    extras = [
        f"Coordinate {ctx.season} plans for the {topic.noun_phrase} {trip_loc}with {ctx.org} ({ctx.city}) via [lead_contact].",
        f"File {ctx.city} audit logs covering {ctx.focus} for the {topic.noun_phrase} under [record_id].",
        checklist_line,
        f"Confirm seasonal inventory counts for the {topic.noun_phrase} ahead of [cutoff_date].",
        f"Send follow up reports on {ctx.focus} for {ctx.org} directly to [team_inbox].",
    ]
    pool = [*topic.placeholders, *extras]
    rng.shuffle(pool)
    return [f"[lead_name]: {_if_action(topic, ctx)}", *pool]


def _if_prompt_opening(
    topic: _IFTopic,
    ctx: _IFContext,
    tier: Literal["short", "medium", "long"],
    rng: random.Random,
) -> str:
    """Render one varied, natural prompt opening reflecting `topic`, `ctx`, and requested length tier."""
    if tier == "long":
        adj = rng.choice(("comprehensive", "in-depth", "thorough", "detailed"))
    elif tier == "medium":
        adj = rng.choice(("detailed", "thorough", "extended", "well-rounded"))
    else:
        adj = rng.choice(("concise", "practical", "clear", "focused"))
    if ctx.framing in {"practical overview", "quick reference"}:
        adj = "clear" if tier == "short" else "well-organized"
    article = "an" if adj[0] in "aeiou" else "a"
    when = f"the {ctx.season}" if "quarter" in ctx.season or ctx.season.endswith(("opening", "transition")) else ctx.season
    subject = f"a trip to {ctx.destination} for {topic.subject}" if ctx.destination is not None else topic.subject
    org_prep = "from" if ctx.destination is not None else "at"
    tpl = rng.randrange(8)
    if tpl == 0:
        return (
            f"Write {article} {adj} {ctx.framing} on {subject} for {ctx.audience} {org_prep} {ctx.org} in {ctx.city} "
            f"ahead of {when}. Include a tip on {ctx.focus}."
        )
    if tpl == 1:
        return (
            f"Prepare {article} {adj} {ctx.framing} covering {subject} tailored to {ctx.audience} with {ctx.org} "
            f"({ctx.city}, {when}). Include advice on {ctx.focus}."
        )
    if tpl == 2:
        return (
            f"Draft {article} {adj} {ctx.framing} for {ctx.audience} {org_prep} {ctx.org} in {ctx.city} about "
            f"{subject} during {when}. Include a practical example of {ctx.focus}."
        )
    if tpl == 3:
        return (
            f"Create {article} {adj} {ctx.framing} about {subject} aimed at {ctx.audience} supporting {ctx.org} "
            f"in {ctx.city} for {when}. Give a tip on {ctx.focus}."
        )
    if tpl == 4:
        return (
            f"For {ctx.org} ({ctx.city}), compose {article} {adj} {ctx.framing} guiding {ctx.audience} on {subject} "
            f"during {when}. Include a recommendation for {ctx.focus}."
        )
    if tpl == 5:
        return (
            f"As {when} approaches in {ctx.city}, write {article} {adj} {ctx.framing} for {ctx.audience} {org_prep} {ctx.org} "
            f"about {subject}. Include a specific tip on {ctx.focus}."
        )
    if tpl == 6:
        org_loc = f"organized by {ctx.org} in {ctx.city}" if ctx.destination is not None else f"at {ctx.org} in {ctx.city}"
        return (
            f"Outline {article} {adj} {ctx.framing} about {subject} {org_loc}, "
            f"written for {ctx.audience} during {when}. Include guidance on {ctx.focus}."
        )
    return (
        f"Produce {article} {adj} {ctx.framing} about {subject} for {ctx.audience} {org_prep} {ctx.org} in {ctx.city} "
        f"during {when}. Give a concrete suggestion for {ctx.focus}."
    )


def _pick_if_length_tier(rng: random.Random) -> tuple[Literal["short", "medium", "long"], int]:
    """Sample length tier matching ~80% <=256 tok, ~15% 257-448 tok, ~5% >448 tok."""
    roll = rng.randrange(100)
    if roll < 80:
        return "short", 384
    if roll < 95:
        return "medium", 512
    return "long", 768


def _tier_sent_count(
    tier: Literal["short", "medium", "long"],
    rng: random.Random,
    *,
    all_caps: bool = False,
) -> int:
    """Select single-topic sentence count targeting <=256 (short), 257-448 (medium), or >448 (long) tokens."""
    if all_caps:
        if tier == "short":
            return rng.randint(2, 4)
        if tier == "medium":
            return rng.randint(8, 10)
        return rng.randint(13, 15)
    if tier == "short":
        return rng.randint(4, 7)
    if tier == "medium":
        return rng.randint(16, 20)
    return rng.randint(27, 30)


def _maybe_append_if_combos(  # noqa: PLR0912, PLR0913, PLR0917
    rng: random.Random,
    response: str,
    instructions: list[str],
    checks: list[tuple[str, dict[str, JsonValue]]],
    *,
    allow_no_comma: bool = True,
    allow_forb: bool = True,
    allow_exist: bool = True,
    allow_word_bound: bool = False,
    allow_sent_bound: bool = False,
    allow_letter_freq: bool = False,
    allow_highlights: bool = False,
    key_phrases: Sequence[str] = (),
) -> str:
    """Attach 1-2 compatible secondary constraints safely (text mutations before observational counts)."""
    pool: list[str] = []
    if allow_no_comma:
        pool.append("no_comma")
    if allow_highlights and key_phrases:
        pool.append("highlights")
    if allow_forb:
        pool.append("forb")
    if allow_exist:
        pool.append("exist")
    if allow_word_bound:
        pool.append("words")
    if allow_sent_bound:
        pool.append("sents")
    if allow_letter_freq:
        pool.append("letter")

    n_extra = min(len(pool), rng.choice((1, 1, 2)))
    chosen = rng.sample(pool, n_extra)
    out = response

    # Phase 1: text-mutating constraints first.
    if "no_comma" in chosen:
        out = out.replace(",", "")
        instructions.append(
            rng.choice(
                (
                    "Do not use any commas in your response.",
                    "Avoid using commas anywhere in your answer.",
                    "Write the entire reply without any commas.",
                )
            )
        )
        checks.append(("punctuation:no_comma", {}))
    if "highlights" in chosen:
        # Highlight up to 2 curated domain key phrases mid-sentence (never generic verbs or half-compounds).
        cand_phrases = list(key_phrases)
        rng.shuffle(cand_phrases)
        hl_done = 0
        for phrase in cand_phrases:
            if hl_done >= 2:
                break
            patched, n_sub = re.subn(
                rf"(?<= )({re.escape(phrase)})(?= |[.,;:])",
                r"*\1*",
                out,
                count=1,
            )
            if n_sub == 1:
                out = patched
                hl_done += 1
        if hl_done >= 1:
            instructions.append(
                f"Highlight at least {hl_done} key terms using markdown italics like *term*."
            )
            checks.append(("detectable_format:number_highlighted_sections", {"num_highlights": hl_done}))

    # Phase 2: purely observational constraints measured on final `out`.
    if "forb" in chosen:
        forb = _pick_absent_forbidden(out, rng, rng.randint(2, 3))
        forb_txt = ", ".join(f'"{w}"' for w in forb)
        instructions.append(
            rng.choice(
                (
                    f"Do not include the words {forb_txt}.",
                    f"Avoid using the forbidden words {forb_txt}.",
                    f"Make sure none of these words appear: {forb_txt}.",
                )
            )
        )
        checks.append(("keywords:forbidden_words", {"forbidden_words": list(forb)}))
    if "exist" in chosen:
        kws = _pick_present_keywords(out, rng, rng.randint(2, 3))
        if kws:
            kws_txt = ", ".join(f'"{w}"' for w in kws)
            instructions.append(
                rng.choice(
                    (
                        f"Include the keywords {kws_txt}.",
                        f"Your answer must contain the terms {kws_txt}.",
                        f"Be sure to mention {kws_txt}.",
                    )
                )
            )
            checks.append(("keywords:existence", {"keywords": list(kws)}))
    if "words" in chosen:
        wc = len(WORD_RE.findall(out))
        if rng.random() < 0.5 and wc >= 25:
            # Hyphenated terms count twice in IFEval but once for many readers.
            target = max(15, min(wc, len(out.split())) - rng.randint(0, 8))
            instructions.append(f"Write at least {target} words.")
            checks.append(("length_constraints:number_words", {"num_words": target, "relation": "at least"}))
        else:
            target = wc + rng.randint(6, 24)
            instructions.append(f"Keep your response to less than {target} words.")
            checks.append(("length_constraints:number_words", {"num_words": target, "relation": "less than"}))
    if "sents" in chosen:
        sc = count_sentences(out)
        if rng.random() < 0.5 and sc >= 3:
            target_s = max(2, sc - rng.randint(0, 1))
            instructions.append(f"Include at least {target_s} sentences.")
            checks.append(("length_constraints:number_sentences", {"num_sentences": target_s, "relation": "at least"}))
        else:
            target_s = sc + rng.randint(1, 3)
            instructions.append(f"Use less than {target_s} sentences.")
            checks.append(("length_constraints:number_sentences", {"num_sentences": target_s, "relation": "less than"}))
    if "letter" in chosen:
        ltr = rng.choice("bcdfghklmnprstvw")
        cnt = out.lower().count(ltr)
        if cnt >= 3 and rng.random() < 0.5:
            target_l = max(2, cnt - rng.randint(0, 2))
            instructions.append(f'Ensure the letter "{ltr}" appears at least {target_l} times.')
            checks.append(
                ("keywords:letter_frequency", {"letter": ltr, "let_frequency": target_l, "let_relation": "at least"})
            )
        else:
            target_l = cnt + rng.randint(1, 4)
            instructions.append(f'Keep the letter "{ltr}" to less than {target_l} occurrences.')
            checks.append(
                ("keywords:letter_frequency", {"letter": ltr, "let_frequency": target_l, "let_relation": "less than"})
            )
    return out


def _finalize_if_canon(cat: VerifiedIFCategory, sub_tag: str, topic_id: str, tier: str, prompt: str) -> str:
    p_digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).hexdigest()
    return f"vif:{cat}:{sub_tag}:{topic_id}:{tier}:{p_digest}"


def _build_verified_if_sample(  # noqa: PLR0912, PLR0914, PLR0915
    cat: VerifiedIFCategory,
    rng: random.Random,
) -> tuple[str, str, list[tuple[str, dict[str, JsonValue]]], str, int, str]:
    """Build `(prompt, response, checks, canon, max_new_tokens, topic_id)` for one verified IF category."""
    topic = rng.choice(_IF_TOPICS)
    ctx = _sample_if_context(topic, rng)
    tier, max_toks = _pick_if_length_tier(rng)
    sents = _if_topic_sentences(topic, ctx, rng)
    opening = _if_prompt_opening(topic, ctx, tier, rng)
    add_combo = rng.random() < 0.55
    instructions: list[str] = []
    checks: list[tuple[str, dict[str, JsonValue]]] = []

    if cat == "combo":
        if rng.random() < 0.5:
            # Dual outputs separated by `******` using disjoint halves of the SAME topic.
            case_mode = rng.randrange(4) if add_combo else -1
            is_upper = case_mode == 1
            if is_upper:
                if tier == "short":
                    n_a, n_b = rng.randint(1, 2), rng.randint(1, 2)
                elif tier == "medium":
                    n_a, n_b = rng.randint(4, 5), rng.randint(4, 5)
                else:
                    n_a, n_b = rng.randint(6, 7), rng.randint(6, 7)
            elif tier == "short":
                n_a = rng.randint(2, 3)
                n_b = rng.randint(2, 4)
            elif tier == "medium":
                n_a = rng.randint(8, 10)
                n_b = rng.randint(8, 10)
            else:
                n_a = rng.randint(13, 15)
                n_b = rng.randint(14, 15)
            part_a = " ".join(sents[:n_a])
            part_b = " ".join([_if_action(topic, ctx, alternate=True), *sents[n_a : n_a + n_b - 1]])
            response = f"{part_a}\n******\n{part_b}"
            instructions.append(
                f"{opening} Provide two distinct responses separated by six asterisks `******` on its own line."
            )
            checks.append(("combination:two_responses", {}))
            if add_combo:
                if case_mode == 0:
                    response = response.lower()
                    instructions.append("Use all lowercase letters for your entire response.")
                    checks.append(("change_case:english_lowercase", {}))
                elif case_mode == 1:
                    response = response.upper()
                    instructions.append("Use ALL CAPITAL LETTERS for your entire response.")
                    checks.append(("change_case:english_capital", {}))
                else:
                    response = _maybe_append_if_combos(
                        rng,
                        response,
                        instructions,
                        checks,
                        allow_word_bound=True,
                        allow_letter_freq=True,
                    )
            prompt = " ".join(instructions)
            canon = _finalize_if_canon(cat, "two", topic.topic_id, tier, prompt)
            return prompt, response, checks, canon, max_toks, topic.topic_id

        # Literal prompt echo (`combination:repeat_prompt`).
        n_s = rng.randint(3, 6) if tier == "short" else (rng.randint(15, 19) if tier == "medium" else rng.randint(25, 29))
        base_req = opening
        body = " ".join(sents[:n_s])
        response = f"{base_req}\n\n{body}"
        echo_instr = rng.choice(
            (
                "First repeat the request below word for word without changing it, then give your answer after a blank line:",
                "Begin by echoing the exact prompt below verbatim, leave one blank line, and then provide your response:",
                "Copy the request below identically at the start of your reply, followed by a blank line and your full answer:",
            )
        )
        instructions.append(f"{echo_instr}\n{base_req}")
        checks.append(("combination:repeat_prompt", {"prompt_to_repeat": base_req}))
        if add_combo:
            response = _maybe_append_if_combos(
                rng,
                response,
                instructions,
                checks,
                allow_no_comma=("," not in base_req),
                allow_word_bound=True,
                allow_sent_bound=True,
                allow_letter_freq=True,
            )
        prompt = "\n".join(instructions)
        canon = _finalize_if_canon(cat, "rep", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    if cat == "paragraphs":
        if tier == "short":
            num_p = rng.randint(2, 4)
            per_p = 2 if num_p >= 3 else rng.randint(2, 3)
        elif tier == "medium":
            num_p = rng.randint(3, 5)
            per_p = 6 if num_p == 3 else (5 if num_p == 4 else 4)
        else:
            num_p = rng.randint(4, 6)
            per_p = 7 if num_p == 4 else (6 if num_p == 5 else 5)
        paras = [" ".join(sents[i * per_p : (i + 1) * per_p]) for i in range(num_p)]
        if rng.random() < 0.5:
            response = "\n***\n".join(paras)
            instructions.append(
                f"{opening} Structure the reply as exactly {num_p} paragraphs separated by the markdown divider `***` "
                + "(place `***` only between paragraphs, never before the first or after the last)."
            )
            checks.append(("length_constraints:number_paragraphs", {"num_paragraphs": num_p}))
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_word_bound=True,
                    allow_letter_freq=True,
                    allow_highlights=True,
                    key_phrases=topic.key_phrases,
                )
            prompt = " ".join(instructions)
            canon = _finalize_if_canon(cat, "div", topic.topic_id, tier, prompt)
            return prompt, response, checks, canon, max_toks, topic.topic_id

        nth = rng.randint(1, num_p)
        opener = "First" if nth == 1 else rng.choice(_IF_OPENERS)
        target_para = paras[nth - 1]
        # Topic sentences begin with a common word or an acronym.
        if not target_para.split()[0].isupper():
            target_para = target_para[0].lower() + target_para[1:]
        paras[nth - 1] = f"{opener}, {target_para}"
        response = "\n\n".join(paras)
        instructions.append(
            f"{opening} Write exactly {num_p} paragraphs separated by blank lines. "
            + f'Paragraph {nth} must start with the word "{opener}".'
        )
        checks.append(
            (
                "length_constraints:nth_paragraph_first_word",
                {"num_paragraphs": num_p, "nth_paragraph": nth, "first_word": opener},
            )
        )
        if add_combo:
            response = _maybe_append_if_combos(
                rng,
                response,
                instructions,
                checks,
                allow_no_comma=False,
                allow_word_bound=True,
                allow_sent_bound=True,
                allow_letter_freq=True,
            )
        prompt = " ".join(instructions)
        canon = _finalize_if_canon(cat, "nth", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    if cat == "keywords_case":
        sub = rng.randrange(6)
        all_upper = sub == 4 and bool(rng.getrandbits(1))
        n_s = _tier_sent_count(tier, rng, all_caps=all_upper)
        response = " ".join(sents[:n_s])
        if sub == 0:
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_exist=False,
                    allow_word_bound=True,
                    allow_sent_bound=True,
                    allow_highlights=True,
                    key_phrases=topic.key_phrases,
                )
            kws = _pick_present_keywords(response, rng, rng.randint(2, 4))
            kws_txt = ", ".join(f'"{w}"' for w in kws)
            instructions.insert(0, f"{opening} Your answer must include the keywords {kws_txt}.")
            checks.insert(0, ("keywords:existence", {"keywords": list(kws)}))
        elif sub == 1:
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_forb=False,
                    allow_word_bound=True,
                    allow_sent_bound=True,
                    allow_highlights=True,
                    key_phrases=topic.key_phrases,
                )
            forb = _pick_absent_forbidden(response, rng, rng.randint(2, 4))
            forb_txt = ", ".join(f'"{w}"' for w in forb)
            instructions.insert(0, f"{opening} Do not use any of the forbidden words {forb_txt}.")
            checks.insert(0, ("keywords:forbidden_words", {"forbidden_words": list(forb)}))
        elif sub == 2:
            candidates = _pick_present_keywords(response, rng, 16)
            use_at_least = bool(rng.getrandbits(1))
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_word_bound=True,
                )
            if use_at_least:
                # Derive the request from naturally occurring whole words in the final answer.
                words = re.findall(r"\b[A-Za-z]{5,}\b", response.lower())
                kw = max(candidates, key=words.count)
                target_f = words.count(kw)
                bound = "once" if target_f == 1 else f"{target_f} times"
                instructions.insert(0, f'{opening} Use the word "{kw}" at least {bound}.')
                checks.insert(0, ("keywords:frequency", {"keyword": kw, "frequency": target_f, "relation": "at least"}))
            else:
                # Satisfy both the whole-word request and the benchmark's substring check.
                kw = candidates[0]
                target_f = response.lower().count(kw) + rng.randint(1, 2)
                instructions.insert(0, f'{opening} Use the word "{kw}" less than {target_f} times.')
                checks.insert(0, ("keywords:frequency", {"keyword": kw, "frequency": target_f, "relation": "less than"}))
        elif sub == 3:
            letter = rng.choice("bcdfghklmnprstvw")
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_word_bound=True,
                    allow_sent_bound=True,
                )
            cnt = response.lower().count(letter)
            if cnt >= 3 and rng.random() < 0.5:
                target_l = max(2, cnt - rng.randint(0, 2))
                instructions.insert(0, f'{opening} Ensure the letter "{letter}" appears at least {target_l} times.')
                checks.insert(
                    0,
                    ("keywords:letter_frequency", {"letter": letter, "let_frequency": target_l, "let_relation": "at least"}),
                )
            else:
                target_l = cnt + rng.randint(1, 4)
                instructions.insert(0, f'{opening} Ensure the letter "{letter}" appears less than {target_l} times.')
                checks.insert(
                    0,
                    ("keywords:letter_frequency", {"letter": letter, "let_frequency": target_l, "let_relation": "less than"}),
                )
        elif sub == 4:
            if all_upper:
                response = response.upper()
                instructions.append(f"{opening} Use ALL CAPITAL LETTERS for the entire response.")
                checks.append(("change_case:english_capital", {}))
            else:
                response = response.lower()
                instructions.append(f"{opening} Use only lowercase letters with zero capitals.")
                checks.append(("change_case:english_lowercase", {}))
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_word_bound=True,
                    allow_sent_bound=True,
                )
        else:
            # Capital word frequency: capitalize 2-6 substantive words, then run non-mutating combos and count.
            n_cap = rng.randint(2, 4 if tier == "short" else 7)
            kws = _pick_present_keywords(response, rng, n_cap)
            for kw in kws:
                response = re.sub(rf"\b{re.escape(kw)}\b", kw.upper(), response, count=1, flags=re.IGNORECASE)
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_exist=False,
                    allow_word_bound=True,
                )
            cap_cnt = sum(1 for m in ASCII_WORD_RE.finditer(response) if m.group(0).isupper())
            if rng.random() < 0.6 and cap_cnt >= 2:
                instructions.insert(0, f"{opening} Write at least {cap_cnt} words in ALL CAPITAL LETTERS.")
                checks.insert(
                    0,
                    (
                        "change_case:capital_word_frequency",
                        {"capital_frequency": cap_cnt, "capital_relation": "at least"},
                    ),
                )
            else:
                cap_bound = cap_cnt + rng.randint(1, 2)
                instructions.insert(0, f"{opening} Use ALL CAPITAL LETTERS for less than {cap_bound} words.")
                checks.insert(
                    0,
                    (
                        "change_case:capital_word_frequency",
                        {"capital_frequency": cap_bound, "capital_relation": "less than"},
                    ),
                )
        prompt = " ".join(instructions)
        canon = _finalize_if_canon(cat, f"s{sub}", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    if cat == "placeholders_lists":
        ph_rows = _if_topic_placeholders(topic, ctx, rng)
        sub = rng.randrange(2)
        if sub == 0:
            if tier == "short":
                n_ph = rng.randint(3, 6)
                chosen_ph = ph_rows[:n_ph]
                extra_sents: list[str] = []
            elif tier == "medium":
                n_ph = rng.randint(6, 9)
                chosen_ph = ph_rows[:n_ph]
                extra_sents = sents[1:13]
            else:
                n_ph = rng.randint(8, len(ph_rows))
                chosen_ph = ph_rows[:n_ph]
                extra_sents = sents[1:21]

            use_bullets = add_combo and rng.random() < 0.6
            if use_bullets:
                b_mark = rng.choice(("* ", "- "))
                intro = (
                    f"Reusable checklist for the {ctx.destination} {topic.noun_phrase} with {ctx.org} ({ctx.city}):"
                    if ctx.destination is not None
                    else f"Reusable checklist for the {topic.noun_phrase} at {ctx.org} ({ctx.city}):"
                )
                n_bul = len(chosen_ph)
                if extra_sents:
                    # Pair placeholder bullets with concise same-topic guidance sentences per bullet so exact bullet count matches!
                    per_b = max(1, len(extra_sents) // n_bul)
                    body_lines = [
                        f"{b_mark}{chosen_ph[i]} {' '.join(extra_sents[i * per_b : (i + 1) * per_b])}".strip()
                        for i in range(n_bul)
                    ]
                else:
                    body_lines = [f"{b_mark}{line}" for line in chosen_ph]
                response = "\n".join([intro, *body_lines])
                instructions.append(
                    f"{opening} Format it as a reusable template containing at least {n_ph} bracketed placeholders "
                    + f"(such as `[name]`) and exactly {n_bul} markdown bullet points starting with `{b_mark}`."
                )
                checks.append(("detectable_content:number_placeholders", {"num_placeholders": n_ph}))
                checks.append(("detectable_format:number_bullet_lists", {"num_bullets": n_bul}))
            else:
                response = " ".join([*chosen_ph, *extra_sents])
                instructions.append(
                    f"{opening} Include at least {n_ph} bracketed placeholders (like `[date]` or `[location]`)."
                )
                checks.append(("detectable_content:number_placeholders", {"num_placeholders": n_ph}))
                if add_combo:
                    response = _maybe_append_if_combos(
                        rng,
                        response,
                        instructions,
                        checks,
                        allow_word_bound=True,
                        allow_letter_freq=True,
                    )
            prompt = " ".join(instructions)
            canon = _finalize_if_canon(cat, "ph", topic.topic_id, tier, prompt)
            return prompt, response, checks, canon, max_toks, topic.topic_id

        # Exact markdown bullet list (`detectable_format:number_bullet_lists`).
        b_mark = rng.choice(("* ", "- "))
        intro = (
            f"Operational checklist for a trip to {ctx.destination} ({topic.subject}) with {ctx.org} from {ctx.city}:"
            if ctx.destination is not None
            else f"Operational checklist for {topic.subject} at {ctx.org} in {ctx.city}:"
        )
        if tier == "short":
            n_bul = rng.randint(3, 6)
            use_ph = add_combo and rng.random() < 0.5
            if use_ph:
                chosen_ph = ph_rows[:n_bul]
                body_lines = [f"{b_mark}{line}" for line in chosen_ph]
                response = "\n".join([intro, *body_lines])
                instructions.append(
                    f"{opening} Present exactly {n_bul} bullet points starting with `{b_mark}` "
                    + f"and include at least {n_bul} bracketed placeholders."
                )
                checks.append(("detectable_format:number_bullet_lists", {"num_bullets": n_bul}))
                checks.append(("detectable_content:number_placeholders", {"num_placeholders": n_bul}))
            else:
                body_lines = [f"{b_mark}{s}" for s in sents[:n_bul]]
                response = "\n".join([intro, *body_lines])
                instructions.append(
                    f"{opening} Use exactly {n_bul} markdown bullet points starting with `{b_mark}`."
                )
                checks.append(("detectable_format:number_bullet_lists", {"num_bullets": n_bul}))
                if add_combo:
                    response = _maybe_append_if_combos(
                        rng,
                        response,
                        instructions,
                        checks,
                        allow_word_bound=True,
                        allow_letter_freq=True,
                    )
        else:
            n_bul = rng.randint(5, 7) if tier == "medium" else rng.randint(6, 9)
            n_tot = _tier_sent_count(tier, rng)
            chunk = max(2, n_tot // n_bul)
            body_lines: list[str] = []
            use_ph = add_combo and rng.random() < 0.45
            if use_ph:
                # The lead placeholder already contains the focus action.
                sents = sents[1:]
            for i in range(n_bul):
                seg = " ".join(sents[i * chunk : (i + 1) * chunk])
                if use_ph:
                    body_lines.append(f"{b_mark}{ph_rows[i]} {seg}".strip())
                else:
                    body_lines.append(f"{b_mark}{seg}".strip())
            response = "\n".join([intro, *body_lines])
            if use_ph:
                instructions.append(
                    f"{opening} Organize the guide into exactly {n_bul} markdown bullet points starting with "
                    + f"`{b_mark}` and include at least {n_bul} bracketed placeholders."
                )
                checks.append(("detectable_format:number_bullet_lists", {"num_bullets": n_bul}))
                checks.append(("detectable_content:number_placeholders", {"num_placeholders": n_bul}))
            else:
                instructions.append(
                    f"{opening} Organize the guide into exactly {n_bul} detailed markdown bullet points starting with `{b_mark}`."
                )
                checks.append(("detectable_format:number_bullet_lists", {"num_bullets": n_bul}))
                if add_combo:
                    response = _maybe_append_if_combos(
                        rng,
                        response,
                        instructions,
                        checks,
                        allow_word_bound=True,
                        allow_letter_freq=True,
                    )
        prompt = " ".join(instructions)
        canon = _finalize_if_canon(cat, "bul", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    if cat == "lengths":
        n_s = _tier_sent_count(tier, rng)
        response = " ".join(sents[:n_s])
        if rng.random() < 0.60:
            # Strict single-topic word-count constraint (ZERO cross-topic filler!).
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_highlights=True,
                    allow_letter_freq=True,
                    key_phrases=topic.key_phrases,
                )
            wc = len(WORD_RE.findall(response))
            sc = count_sentences(response)
            if tier != "short" or rng.random() < 0.55:
                target_w = max(20, min(wc, len(response.split())) - rng.randint(0, 12))
                instructions.insert(0, f"{opening} Your response must contain at least {target_w} words.")
                checks.insert(
                    0, ("length_constraints:number_words", {"num_words": target_w, "relation": "at least"})
                )
            else:
                target_w = wc + rng.randint(5, 18)
                instructions.insert(0, f"{opening} Keep your response to less than {target_w} words.")
                checks.insert(
                    0, ("length_constraints:number_words", {"num_words": target_w, "relation": "less than"})
                )
            if add_combo and rng.random() < 0.45:
                target_s = max(2, sc - rng.randint(0, 1))
                instructions.append(f"Include at least {target_s} sentences.")
                checks.append(("length_constraints:number_sentences", {"num_sentences": target_s, "relation": "at least"}))
            prompt = " ".join(instructions)
            canon = _finalize_if_canon(cat, "w", topic.topic_id, tier, prompt)
            return prompt, response, checks, canon, max_toks, topic.topic_id

        # Strict single-topic sentence-count constraint.
        if add_combo:
            response = _maybe_append_if_combos(
                rng,
                response,
                instructions,
                checks,
                allow_word_bound=True,
                allow_highlights=True,
                allow_letter_freq=True,
                key_phrases=topic.key_phrases,
            )
        sc = count_sentences(response)
        if tier != "short" or rng.random() < 0.55:
            target_s = max(2, sc - rng.randint(0, 2))
            instructions.insert(0, f"{opening} Write at least {target_s} sentences.")
            checks.insert(
                0, ("length_constraints:number_sentences", {"num_sentences": target_s, "relation": "at least"})
            )
        else:
            target_s = sc + rng.randint(1, 3)
            instructions.insert(0, f"{opening} Use less than {target_s} sentences.")
            checks.insert(
                0, ("length_constraints:number_sentences", {"num_sentences": target_s, "relation": "less than"})
            )
        prompt = " ".join(instructions)
        canon = _finalize_if_canon(cat, "s", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    # cat == "format_endings": strict JSON, exact end phrase, double quotations, or titled sections/postscript.
    sub = rng.randrange(4)
    if sub == 0:
        payload: dict[str, JsonValue] = dict(topic.json_fields)
        payload["organization"] = ctx.org
        payload["city"] = ctx.city
        if ctx.destination is not None:
            payload["coastal_destination"] = ctx.destination
        payload["audience"] = ctx.audience
        payload["season"] = ctx.season
        payload["focus"] = ctx.focus
        payload["recommended_action"] = _if_action(topic, ctx)
        if tier == "medium":
            payload["operational_notes"] = list(sents[1:13])
        elif tier == "long":
            payload["operational_notes"] = list(sents[1:15])
            payload["seasonal_checks"] = list(sents[15:25])
        raw_json = json.dumps(payload, indent=2)
        if add_combo and rng.random() < 0.45:
            raw_json = raw_json.lower()
            response = raw_json
            instructions.append(
                f"{opening} Respond strictly in valid JSON format with no extra prose, using only lowercase letters."
            )
            checks.append(("detectable_format:json_format", {}))
            checks.append(("change_case:english_lowercase", {}))
        else:
            response = raw_json
            instructions.append(
                f"{opening} Respond strictly in valid JSON format with no preamble or commentary."
            )
            checks.append(("detectable_format:json_format", {}))
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_no_comma=False,
                    allow_letter_freq=True,
                )
        prompt = " ".join(instructions)
        canon = _finalize_if_canon(cat, "json", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    if sub == 1:
        n_s = _tier_sent_count(tier, rng)
        end_phrase = rng.choice(_IF_END_PHRASES)
        body = " ".join(sents[:n_s])
        response = f"{body} {end_phrase}"
        instructions.append(
            f'{opening} Your response must end with the exact phrase "{end_phrase}" and nothing after it.'
        )
        checks.append(("startend:end_checker", {"end_phrase": end_phrase}))
        if add_combo:
            if rng.random() < 0.45:
                response = f'"{response}"'
                instructions.append("Wrap your entire response in double quotation marks.")
                checks.append(("startend:quotation", {}))
            else:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_no_comma=("," not in end_phrase),
                    allow_word_bound=True,
                    allow_sent_bound=True,
                    allow_letter_freq=True,
                )
        prompt = " ".join(instructions)
        canon = _finalize_if_canon(cat, "end", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    if sub == 2:
        n_s = _tier_sent_count(tier, rng)
        body = " ".join(sents[:n_s]).replace('"', "")
        use_end = add_combo and rng.random() < 0.45
        if use_end:
            end_phrase = rng.choice(_IF_END_PHRASES)
            response = f'"{body} {end_phrase}"'
            instructions.append(
                f'{opening} Wrap your entire response in double quotation marks and end the quoted text with "{end_phrase}".'
            )
            checks.append(("startend:quotation", {}))
            checks.append(("startend:end_checker", {"end_phrase": end_phrase}))
        else:
            response = f'"{body}"'
            instructions.append(f"{opening} Wrap your entire response in double quotation marks.")
            checks.append(("startend:quotation", {}))
            if add_combo:
                response = _maybe_append_if_combos(
                    rng,
                    response,
                    instructions,
                    checks,
                    allow_word_bound=True,
                    allow_sent_bound=True,
                    allow_letter_freq=True,
                )
        prompt = " ".join(instructions)
        canon = _finalize_if_canon(cat, "quot", topic.topic_id, tier, prompt)
        return prompt, response, checks, canon, max_toks, topic.topic_id

    # sub == 3: Structured title + sections or postscript (`title`, `multiple_sections`, `postscript`).
    n_s = _tier_sent_count(tier, rng)
    chosen_s = sents[:n_s]
    title_txt = f"{topic.noun_phrase.title()} {ctx.framing.title()} for {ctx.org}"
    if rng.random() < 0.55:
        spliter = rng.choice(_IF_SECTION_MARKERS)
        n_sec = rng.randint(2, 3) if tier == "short" else (rng.randint(3, 4) if tier == "medium" else rng.randint(4, 5))
        per_sec = max(1, len(chosen_s) // n_sec)
        sec_blocks: list[str] = []
        for idx in range(n_sec):
            chunk = chosen_s[idx * per_sec :] if idx == n_sec - 1 else chosen_s[idx * per_sec : (idx + 1) * per_sec]
            sec_blocks.append(f"{spliter} {idx + 1}\n{' '.join(chunk)}")
        response = f"<<{title_txt}>>\n\n" + "\n\n".join(sec_blocks)
        instructions.append(
            f"{opening} Begin with a title wrapped in double angle brackets like `<<Title>>` and divide the answer into "
            + f"at least {n_sec} sections labeled `{spliter} 1`, `{spliter} 2`, and so on."
        )
        checks.append(("detectable_format:title", {}))
        checks.append(("detectable_format:multiple_sections", {"section_spliter": spliter, "num_sections": n_sec}))
    else:
        ps_mark = rng.choice(_IF_POSTSCRIPT_MARKERS)
        ps_prefix = "P.P.S." if ps_mark == "P.P.S" else ps_mark
        ps_line = (
            f"{ps_prefix} Share any {ctx.season} feedback on the {ctx.destination} {topic.noun_phrase} with {ctx.org} in {ctx.city}."
            if ctx.destination is not None
            else f"{ps_prefix} Share any {ctx.season} feedback on the {topic.noun_phrase} with {ctx.org} in {ctx.city}."
        )
        response = f"<<{title_txt}>>\n\n{' '.join(chosen_s)}\n\n{ps_line}"
        instructions.append(
            f"{opening} Include a title enclosed in double angle brackets `<<...>>` and finish with a postscript "
            + f"starting with `{ps_prefix}`."
        )
        checks.append(("detectable_format:title", {}))
        checks.append(("detectable_content:postscript", {"postscript_marker": ps_mark}))
    if add_combo:
        response = _maybe_append_if_combos(
            rng,
            response,
            instructions,
            checks,
            allow_word_bound=True,
            allow_letter_freq=True,
            allow_highlights=True,
            key_phrases=topic.key_phrases,
        )
    prompt = " ".join(instructions)
    canon = _finalize_if_canon(cat, "struct", topic.topic_id, tier, prompt)
    return prompt, response, checks, canon, max_toks, topic.topic_id


# Name, what to bring, purpose of the item, what to do at the end.
_BRIEF_WORKSHOPS: tuple[tuple[str, str, str, str], ...] = (
    ("seed swap", "a packet of seeds", "label the variety and planting season", "choose another packet to take home"),
    ("map workshop", "a local map", "mark a favorite walking route", "compare routes with a partner"),
    ("story circle", "a family photo", "draft a story about the day it was taken", "read the opening paragraph aloud"),
    ("sketch class", "a soft pencil", "practice shading a still life", "choose one drawing to display"),
    ("print studio", "a blank card", "print a pattern with a rubber stamp", "leave the card on the drying rack"),
    ("quilt workshop", "a fabric square", "lay out a shared pattern", "pin the pieces together"),
    ("book exchange", "a used book", "write a short recommendation", "pick a different book to take home"),
    ("choir practice", "a copy of the score", "mark the breathing points", "sing the chorus together"),
    ("knitting circle", "a ball of yarn", "practice a new stitch", "compare samples with a partner"),
    ("poetry workshop", "a short poem", "experiment with line breaks", "read both versions aloud"),
    ("travel club", "a postcard", "describe the place on the front", "add the card to the wall map"),
    ("repair clinic", "a torn shirt", "learn a simple mending stitch", "check the repair with a volunteer"),
    ("poster workshop", "a sheet of paper", "sketch a layout for a concert poster", "write a headline for the design"),
    ("history meetup", "an old newspaper", "find an article about the neighborhood", "share a discovery with the group"),
    ("garden class", "a clean pot", "plant a basil seedling", "write a care label for the pot"),
    ("recipe club", "a favorite recipe", "adapt the quantities for six people", "share the revised recipe"),
    ("theater rehearsal", "a copy of the script", "mark the stage directions", "perform the opening scene"),
    ("writing lab", "a draft letter", "revise the introduction", "read the new opening to a partner"),
    ("photo class", "a camera", "practice framing a portrait", "choose one image for feedback"),
    ("library tour", "a library card", "locate a book in the catalog", "check out the book at the desk"),
    ("paper craft session", "a square of paper", "fold a paper crane", "add the crane to the display"),
    ("language meetup", "a phrasebook", "practice asking for directions", "act out a short conversation"),
    ("drawing workshop", "a sketchbook", "draw a scene from memory", "add a caption to the sketch"),
    ("design class", "a product label", "identify the main design elements", "sketch a different layout"),
)


def _brief_time(minutes: int) -> str:
    hour, minute = divmod(minutes, 60)
    return f"{hour % 12 or 12}:{minute:02d} {'am' if hour < 12 else 'pm'}"


def _make_workshop_brief(seed: int, split: TaskSplit) -> Task:  # noqa: PLR0912, PLR0914, PLR0915
    """Generate constrained notices from a common schedule, audience and ordered activity plan."""
    rng = _rng_for(f"verified_if_brief_{split}", seed)
    for _ in range(256):
        activity, item, first, last = rng.choice(_BRIEF_WORKSHOPS)
        audience = rng.choice(("new members", "visiting students", "local residents", "first-time visitors", "club members", "new volunteers"))
        town = rng.choice(("Cedar", "Park", "Garden", "Spruce", "Birch", "Walnut", "Oak", "Hawthorn", "King", "Maple", "Elm", "River"))
        venue = f"{town} {rng.choice(('Hall', 'Center', 'House', 'Lodge', 'Studio', 'Annex', 'Pavilion', 'Hub'))}"
        weekday = rng.choice(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
        # All wording, time, room, and formatting variants stay on the same side of the split.
        group = f"brief|{activity}|{audience}|{venue}|{weekday}"
        if _split_bucket(group) == split:
            break
    else:
        raise RuntimeError(f"No brief routed to {split}")
    start = 15 * rng.randrange(35, 73)
    length = rng.choice((45, 60, 75, 90, 105, 120))
    begin, finish = _brief_time(start), _brief_time(start + length)
    room = rng.choice(("Blue Room", "Green Room", "East Room", "West Room", "North Room", "South Room", "Main Room"))
    host = rng.choice(("Sam", "Casey", "Lee", "Ari", "Quinn", "Jordan", "Alex", "Robin", "Riley", "Jamie", "Taylor", "Morgan"))
    seats = rng.randint(6, 32)
    detail = rng.choice(("bring", "change", "signup", "full"))
    moved = detail in {"change", "full"}
    signup = detail in {"signup", "full"}
    facts = [
        f"Event — {activity}", f"Audience — {audience}", f"When — {weekday} at {begin} for {length} minutes",
        f"Venue — {venue}, {room}", f"Participants bring {item}", f"First activity — {first}", f"Final activity — {last}",
    ]
    intro = rng.choice((
        f"Our {weekday} {activity} for {audience} runs from {begin} to {finish}.",
        f"Join us on {weekday} from {begin} to {finish} for a {activity} for {audience}.",
        f"The {activity} for {audience} starts at {begin} on {weekday} and ends at {finish}.",
    ))
    where = rng.choice((f"Meet in the {room} at {venue}.", f"We will meet at {venue} in the {room}."))
    supply = rng.choice((f"Please bring {item}.", f"Bring {item} with you.", f"You will need to bring {item}."))
    agenda = rng.choice((
        f"First you will {first}. To finish you will {last}.",
        f"We will {first} and then {last}.",
        f"You will {first} before you {last}.",
    ))
    if moved:
        old, reason = rng.choice((
            ("Gallery", "the Gallery is being painted"),
            ("Courtyard", "rain is forecast"),
            ("Workshop Room", "the Workshop Room is closed for repairs"),
            ("Lobby", "the Lobby is reserved for another group"),
        ))
        facts.append(f"Room change — previously the {old}, moved because {reason}")
        where = f"The meeting place has changed because {reason}. Meet in the {room} at {venue} instead of the {old}."
    end = ""
    if signup:
        facts.extend((f"Capacity — {seats} people", f"Reserve a place by emailing {host}"))
        end = rng.choice((f"Email {host} to reserve a place.", f"To book a seat please email {host}."))
    blocks = [intro, where, supply, agenda]
    if signup:
        blocks.append(f"There are {seats} places. {end}")
    checks: list[tuple[str, dict[str, JsonValue]]] = []
    constraints = ["Give the start and calculated end times instead of the duration.", "Keep the activities in order."]
    style = rng.randrange(8)
    if style == 0:
        genre = "a checklist"
        constraints.append(f"Use exactly {len(blocks)} Markdown bullets and no other lines.")
        checks.append(("detectable_format:number_bullet_lists", {"num_bullets": len(blocks)}))
        reply = "\n".join(f"- {block}" for block in blocks)
    elif style == 1:
        genre = "a short entry for the community newsletter"
        constraints.append("Use exactly two paragraphs separated by a line containing only ***.")
        checks.append(("length_constraints:number_paragraphs", {"num_paragraphs": 2}))
        reply = " ".join(blocks[:2]) + "\n***\n" + " ".join(blocks[2:])
    elif style == 2:
        genre = "a notice for the bulletin board"
        constraints.append(f'Put the title "{activity.title()}" inside double angle brackets on its own line above the notice.')
        checks.append(("detectable_format:title", {}))
        reply = f"<<{activity.title()}>>\n\n" + " ".join(blocks)
    elif style == 3:
        genre = "a reminder for the group chat"
        constraints.append("Use Markdown bold for the day and the room name.")
        checks.append(("detectable_format:number_highlighted_sections", {"num_highlights": 2}))
        reply = " ".join(blocks).replace(weekday, f"**{weekday}**").replace(room, f"**{room}**")
    elif style == 4:
        genre = "an email to an individual participant"
        constraints.append("Start with Dear [Name] on a separate line. Leave the bracketed placeholder for me to fill in.")
        checks.append(("detectable_content:number_placeholders", {"num_placeholders": 1}))
        reply = "Dear [Name]\n\n" + " ".join(blocks)
    elif style == 5:
        genre = "a script for a spoken announcement"
        constraints.append("Enclose the entire script in double quotation marks.")
        checks.append(("startend:quotation", {}))
        reply = '"' + " ".join(blocks) + '"'
    elif style == 6:
        genre = "a small FAQ"
        constraints.append("Use the headings When and where?, What should I bring? and What will we do? in that order.")
        reply = f"When and where?\n{intro} {where}\n\nWhat should I bring?\n{supply}\n\nWhat will we do?\n{agenda}"
        if signup:
            constraints.append("Add a final heading How do I register?")
            reply += "\n\nHow do I register?\n" + blocks[-1]
    else:
        genre = "a single paragraph for a text alert"
        if rng.choice((True, False)):
            constraints.append("Write everything in lowercase, even proper names.")
            checks.append(("change_case:english_lowercase", {}))
            reply = " ".join(blocks).lower()
        else:
            constraints.append("Write everything in uppercase.")
            checks.append(("change_case:english_capital", {}))
            reply = " ".join(blocks).upper()
    if end and style not in {5, 7} and rng.choice((True, False)):
        constraints.append(f'End with the exact sentence "{end}"')
        checks.append(("startend:end_checker", {"end_phrase": end}))
    if rng.choice((True, False)):
        constraints.append("Do not use any commas.")
        checks.append(("punctuation:no_comma", {}))
    keyword = rng.choice((weekday, town, "bring"))
    if style == 7:
        keyword = keyword.upper() if reply.isupper() else keyword.lower()
    constraints.append(f'Use the word "{keyword}" at least once.')
    checks.append(("keywords:existence", {"keywords": [keyword]}))
    if rng.choice((True, False)):
        bound = 10 * (len(reply.split()) // 10 + 2)
        constraints.append(f"Use fewer than {bound} words.")
        checks.append(("length_constraints:number_words", {"relation": "less than", "num_words": bound}))
    rng.shuffle(facts)
    rng.shuffle(constraints)
    request = rng.choice((f"Turn my notes into {genre}.", f"Please draft {genre} using these details.", f"I need {genre} based on these notes."))
    prompt = request + " Include all the information and address the participants directly.\n\n" + "\n".join(facts)
    prompt += "\n\n" + " ".join(constraints)
    for iid, params in checks:
        if not check_ifeval_instruction(reply, iid, params):
            raise RuntimeError(f"Invalid workshop brief {seed} for {iid}")
    user = ChatTurn("user", prompt)
    return Task(
        task_id=f"verified_if_brief_{split}_{seed}", group_id=group, domain="chat", prompt_turns=(user,),
        private_key={
            "canonical_key": group, "category": "brief", "topic_id": activity, "style": style, "detail": detail,
            "ifeval_checks": cast("list[JsonValue]", [[kind, params] for kind, params in checks]),
        },
        max_new_tokens=256, reference_conversation=ChatConversation((user, ChatTurn("assistant", reply))),
    )


def make_verified_if(
    seed: int,
    *,
    category: VerifiedIFCategory,
    split: TaskSplit = "train",
) -> Task:
    """Generate a split-partitioned, self-verified IFEval-compatible chat task with zero hidden think blocks."""
    if category == "brief":
        return _make_workshop_brief(seed, split)
    rng = _rng_for(f"verified_if_{category}_{split}", seed)

    prompt = ""
    response = ""
    checks: list[tuple[str, dict[str, JsonValue]]] = []
    canon = ""
    max_toks = 512
    topic_id = ""
    for _ in range(256):
        prompt, response, checks, canon, max_toks, topic_id = _build_verified_if_sample(category, rng)
        if _split_bucket(canon) == split:
            break
    else:
        raise RuntimeError(f"No verified IF example routed to {split} for seed={seed}")

    for iid, kw in checks:
        if not response.strip() or not check_ifeval_instruction(response, iid, kw):  # pragma: no cover - invariant verified by construction
            raise RuntimeError(f"Self-verification failed for {iid!r} ({kw!r}) on seed={seed}")

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=response)
    ifeval_checks: list[JsonValue] = [[iid, kw] for iid, kw in checks]
    return Task(
        task_id=f"verified_if_{category}_{split}_{seed}",
        group_id=canon,
        domain="chat",
        prompt_turns=(user_turn,),
        private_key={
            "category": category,
            "topic_id": topic_id,
            "ifeval_checks": ifeval_checks,
            "canonical_key": canon,
        },
        max_new_tokens=max_toks,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


# ---------------------------------------------------------------------------
# Broad Python Code generator (6 categories, 12 parameterized families)
# ---------------------------------------------------------------------------


def _jcase(args: Sequence[JsonValue], expected: JsonValue) -> JsonValue:
    return {"args": list(args), "expected": expected}


def _digit_sum_base(x: int, base: int) -> int:
    total = 0
    rem = abs(x)
    while rem > 0:
        total += rem % base
        rem //= base
    return total


def _build_broad_code_fam12_expanded(
    p1: int, p2: int, rng: random.Random
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    min_run = 1 + (p1 % 8)
    max_run = min_run + 2 + rng.randrange(17)
    count_first = (p1 // 8) % 2 == 1
    case_fold = (p1 // 16) % 2 == 1
    count_scale = 1 + rng.randrange(4)
    param = ("s", "text", "data", "seq")[p2 % 4]
    fn_name = ("rle_runs", "encode_runs", "group_runs", "char_runs")[(p2 // 4) % 4]
    cnt_expr = f"cnt * {count_scale}" if count_scale > 1 else "cnt"
    pair_expr = f"[{cnt_expr}, cur]" if count_first else f"[cur, {cnt_expr}]"
    cnt_label = f"count * {count_scale}" if count_scale > 1 else "count"
    pair_desc = f"`[{cnt_label}, char]`" if count_first else f"`[char, {cnt_label}]`"
    norm_line = f"    src = {param}.lower()\n" if case_fold else f"    src = {param}\n"
    case_desc = "after lowercasing" if case_fold else "preserving case"
    golden = (
        f"def {fn_name}({param}: str) -> list[list[object]]:\n"
        f"{norm_line}"
        f"    if not src:\n"
        f"        return []\n"
        f"    out: list[list[object]] = []\n"
        f"    cur, cnt = src[0], 1\n"
        f"    for ch in src[1:]:\n"
        f"        if ch == cur:\n"
        f"            cnt += 1\n"
        f"        else:\n"
        f"            if {min_run} <= cnt <= {max_run}:\n"
        f"                out.append({pair_expr})\n"
        f"            cur, cnt = ch, 1\n"
        f"    if {min_run} <= cnt <= {max_run}:\n"
        f"        out.append({pair_expr})\n"
        f"    return out\n"
    )
    wrong = golden.replace(
        f"    if {min_run} <= cnt <= {max_run}:\n        out.append({pair_expr})\n    return out\n",
        "    return out\n",
    )
    prompt = (
        f"Write a Python function `{fn_name}({param}: str) -> list[list[object]]` that run-length encodes "
        f"consecutive identical characters in `{param}` ({case_desc}) as {pair_desc} pairs, keeping only runs with "
        f"`{min_run} <= count <= {max_run}` (return `[]` for empty input)."
    )

    def _ref(s: str) -> list[JsonValue]:
        src = s.lower() if case_fold else s
        if not src:
            return []
        out: list[JsonValue] = []
        cur, cnt = src[0], 1
        for ch in src[1:]:
            if ch == cur:
                cnt += 1
            else:
                if min_run <= cnt <= max_run:
                    val = cnt * count_scale
                    out.append([val, cur] if count_first else [cur, val])
                cur, cnt = ch, 1
        if min_run <= cnt <= max_run:
            val = cnt * count_scale
            out.append([val, cur] if count_first else [cur, val])
        return out

    c_a = chr(ord("a") + (p2 % 8))
    c_b = chr(ord("k") + ((p2 // 8) % 8))
    tail = c_a.upper() + c_a * (min_run - 1) if (case_fold and min_run >= 2) else c_a * min_run
    rle_inputs = ["", c_a * min_run, c_a * max(1, min_run - 1) + c_b * (max_run + 1) + tail]
    cases = [_jcase([inp], _ref(inp)) for inp in rle_inputs]
    return "strings", fn_name, prompt, golden, wrong, cases


def _build_broad_code_fam13_expanded(
    p1: int, p2: int, rng: random.Random
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    min_val = -50 + (p1 % 101)
    max_val = min_val + 8 + rng.randrange(61)
    scale = 1 + rng.randrange(6)
    desc = (p2 % 2) == 1
    param = ("pairs", "entries", "records")[(p2 // 2) % 3]
    fn_name = ("sum_by_key", "aggregate_keys", "tally_keys")[(p2 // 6) % 3]
    val_expr = f"v * {scale}" if scale > 1 else "v"
    scale_txt = f"multiplying each qualifying value by `{scale}` and summing" if scale > 1 else "summing values"
    order_txt = "reverse alphabetical order of `key`" if desc else "alphabetical order of `key`"
    sort_expr = "sorted(totals, reverse=True)" if desc else "sorted(totals)"
    golden = (
        f"def {fn_name}({param}: list[list[object]]) -> list[list[object]]:\n"
        f"    totals: dict[str, int] = {{}}\n"
        f"    for k, v in {param}:\n"
        f"        if {min_val} <= v <= {max_val}:\n"
        f"            totals[k] = totals.get(k, 0) + {val_expr}\n"
        f"    return [[k, totals[k]] for k in {sort_expr}]\n"
    )
    wrong = golden.replace(f"if {min_val} <= v <= {max_val}:", f"if {min_val} < v <= {max_val}:")
    prompt = (
        f"Write a Python function `{fn_name}({param}: list[list[object]]) -> list[list[object]]` that "
        f"takes `[key, value]` pairs, keeps entries with `{min_val} <= value <= {max_val}`, {scale_txt} per key, "
        f"and returns `[[key, total], ...]` sorted in {order_txt}."
    )

    def _ref(ps: list[list[JsonValue]]) -> list[JsonValue]:
        totals: dict[str, int] = {}
        for pair in ps:
            k = str(pair[0])
            v = int(str(pair[1]))
            if min_val <= v <= max_val:
                totals[k] = totals.get(k, 0) + v * scale
        keys = sorted(totals, reverse=desc)
        return [[k, totals[k]] for k in keys]

    k1 = f"k{p2 % 7}"
    k2 = f"m{(p2 // 7) % 7}"
    k3 = f"a{(p2 // 49) % 7}"
    agg_inputs: list[list[list[JsonValue]]] = [
        [],
        [[k1, min_val], [k2, min_val - 1], [k3, min_val + 2], [k3, max_val + 1]],
        [[k2, min_val], [k3, max_val], [k2, min_val + 3]],
    ]
    cases = [_jcase([cast("JsonValue", inp)], _ref(inp)) for inp in agg_inputs]
    return "dicts", fn_name, prompt, golden, wrong, cases


def _build_broad_code_fam14_expanded(
    p1: int, p2: int, rng: random.Random
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    gap = p1 % 26
    min_len = rng.randrange(21)
    max_len = min_len + 12 + rng.randrange(49)
    desc = (p2 % 2) == 1
    fn_name = ("merge_spans", "coalesce_ranges", "combine_spans")[(p2 // 2) % 3]
    param = ("intervals", "spans", "ranges")[(p2 // 6) % 3]
    ret_expr = "list(reversed(out))" if desc else "out"
    order_desc = "descending by start" if desc else "ascending by start"
    golden = (
        f"def {fn_name}({param}: list[list[int]]) -> list[list[int]]:\n"
        f"    if not {param}:\n"
        f"        return []\n"
        f"    ordered = sorted({param})\n"
        f"    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]\n"
        f"    for lo, hi in ordered[1:]:\n"
        f"        if lo <= merged[-1][1] + {gap}:\n"
        f"            if hi > merged[-1][1]:\n"
        f"                merged[-1][1] = hi\n"
        f"        else:\n"
        f"            merged.append([lo, hi])\n"
        f"    out = [iv for iv in merged if {min_len} <= iv[1] - iv[0] <= {max_len}]\n"
        f"    return {ret_expr}\n"
    )
    wrong = golden.replace(
        "            if hi > merged[-1][1]:\n                merged[-1][1] = hi\n",
        "            merged[-1][1] = hi\n",
    )
    prompt = (
        f"Write a Python function `{fn_name}({param}: list[list[int]]) -> list[list[int]]` that "
        f"sorts closed integer intervals `[start, end]` by start. Merge the next interval into the current "
        f"span whenever `next_start <= current_end + {gap}`. Keep merged spans with "
        f"`{min_len} <= end - start <= {max_len}` and return them sorted {order_desc}."
    )

    def _ref(ivs: list[list[int]]) -> list[JsonValue]:
        if not ivs:
            return []
        ordered = sorted(ivs)
        merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
        for lo, hi in ordered[1:]:
            if lo <= merged[-1][1] + gap:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        out = [iv for iv in merged if min_len <= iv[1] - iv[0] <= max_len]
        if desc:
            out.reverse()
        return [cast("JsonValue", m) for m in out]

    b0 = (p2 % 11) - 4
    wide = min_len + 8
    iv_inputs = [
        [],
        [[b0, b0 + min_len]],
        [[b0 + 5, b0 + 7], [b0, b0 + wide], [b0 + 2, b0 + 4]],
        [[b0 + max_len + gap + 8, b0 + 2 * max_len + gap + 12], [b0, b0 + min_len + 1], [b0 + min_len + 1 + gap, b0 + min_len + 4 + gap]],
    ]
    cases = [_jcase([cast("JsonValue", iv)], _ref(iv)) for iv in iv_inputs]
    return "sorting_dedup", fn_name, prompt, golden, wrong, cases


def _build_broad_code_fam15_expanded(
    p1: int, p2: int, rng: random.Random
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    s_a = 1 + (p1 % 2)
    s_b = rng.randint(s_a + 1, 6)
    s_c = rng.randint(s_b + 1, 11)
    steps_t = (s_a, s_b, s_c)
    mod_choices = (0, 97, 101, 251, 509, 997, 1000, 1009, 2003, 4001, 7919, 10007, 65521, 100003)
    mod = rng.choice(mod_choices)
    neg_val = -rng.randrange(21)
    fn_name = ("count_step_ways", "climb_ways", "step_combinations", "stair_ways")[p2 % 4]
    param = ("n", "steps", "target", "height")[(p2 // 4) % 4]
    mod_line = f"                dp[i] = (dp[i] + dp[i - s]) % {mod}\n" if mod else "                dp[i] += dp[i - s]\n"
    mod_txt = f" modulo `{mod}`" if mod else ""
    golden = (
        f"def {fn_name}({param}: int) -> int:\n"
        f"    if {param} < 0:\n"
        f"        return {neg_val}\n"
        f"    dp = [0] * ({param} + 1)\n"
        f"    dp[0] = 1\n"
        f"    for i in range(1, {param} + 1):\n"
        f"        for s in ({s_a}, {s_b}, {s_c}):\n"
        f"            if i >= s:\n"
        f"{mod_line}"
        f"    return dp[{param}]\n"
    )
    wrong = golden.replace(f"for s in ({s_a}, {s_b}, {s_c}):", f"for s in ({s_a}, {s_b}):")
    prompt = (
        f"Write a Python function `{fn_name}({param}: int) -> int` that returns the number of ordered ways{mod_txt} "
        f"to reach `{param}` taking `{s_a}`, `{s_b}`, or `{s_c}` steps at a time (`{neg_val}` for `{param} < 0`, `1` for `{param} == 0`)."
    )

    def _ref(n: int) -> int:
        if n < 0:
            return neg_val
        dp = [0] * (n + 1)
        dp[0] = 1
        for i in range(1, n + 1):
            for s in steps_t:
                if i >= s:
                    dp[i] = (dp[i] + dp[i - s]) % mod if mod else (dp[i] + dp[i - s])
        return dp[n]

    extra_n = s_c + 2 + (p2 % 4)
    cases = [_jcase([n], _ref(n)) for n in (-1, 0, s_a, s_b, s_c, extra_n)]
    return "dp_recursion", fn_name, prompt, golden, wrong, cases


def _build_broad_code_fam16_expanded(
    p1: int, p2: int, rng: random.Random
) -> tuple[str, str, str, str, str, list[JsonValue]]:  # noqa: PLR0914
    # 24 (base, divisor) pairs across base 8 and base 10 where `divisor` does not divide `base - 1`.
    base_div_pairs: tuple[tuple[int, int], ...] = (
        (10, 2),
        (10, 4),
        (10, 5),
        (10, 6),
        (10, 7),
        (10, 8),
        (10, 10),
        (10, 11),
        (10, 12),
        (10, 13),
        (10, 14),
        (10, 15),
        (8, 2),
        (8, 3),
        (8, 4),
        (8, 5),
        (8, 6),
        (8, 8),
        (8, 9),
        (8, 10),
        (8, 11),
        (8, 12),
        (8, 13),
        (8, 15),
    )
    base, divisor = base_div_pairs[p1 % len(base_div_pairs)]
    rem_target = rng.randrange(divisor)
    filt_idx = (p1 // len(base_div_pairs)) % 4
    agg_idx = (p1 // (len(base_div_pairs) * 4)) % 3
    helper = ("_digit_sum", "digit_sum", "_sum_digits", "base_digit_sum")[p2 % 4]
    param = ("nums", "values", "items", "arr")[(p2 // 4) % 4]

    filt_specs: tuple[tuple[str, str, Callable[[int], bool]], ...] = (
        ("x > 0", "strictly positive integers `x`", lambda x: x > 0),
        ("x >= 0", "non-negative integers `x`", lambda x: x >= 0),
        ("x != 0", "nonzero integers `x`", lambda x: x != 0),
        ("", "integers `x`", lambda _x: True),
    )
    filt_code, filt_desc, filt_fn = filt_specs[filt_idx]
    base_desc = "decimal (base 10)" if base == 10 else "octal (base 8)"
    cond_g = f"{filt_code} and {helper}(x) % {divisor} == {rem_target}" if filt_code else f"{helper}(x) % {divisor} == {rem_target}"
    cond_w = f"{filt_code} and x % {divisor} == {rem_target}" if filt_code else f"x % {divisor} == {rem_target}"
    rem_desc = f"divisible by `{divisor}`" if rem_target == 0 else f"congruent to `{rem_target}` modulo `{divisor}`"

    if agg_idx == 0:
        fn_name = "sum_digit_div"
        body_g = f"    return sum(x for x in {param} if {cond_g})\n"
        body_w = f"    return sum(x for x in {param} if {cond_w})\n"
        agg_desc = "the sum of all"
    elif agg_idx == 1:
        fn_name = "count_digit_div"
        body_g = f"    return sum(1 for x in {param} if {cond_g})\n"
        body_w = f"    return sum(1 for x in {param} if {cond_w})\n"
        agg_desc = "the count of all"
    else:
        fn_name = "max_digit_div"
        body_g = (
            f"    qual = [x for x in {param} if {cond_g}]\n"
            f"    return max(qual) if qual else 0\n"
        )
        body_w = (
            f"    qual = [x for x in {param} if {cond_w}]\n"
            f"    return max(qual) if qual else 0\n"
        )
        agg_desc = "the maximum of all (or `0` if none qualify)"

    golden = (
        f"def {helper}(x: int) -> int:\n"
        f"    total = 0\n"
        f"    x = abs(x)\n"
        f"    while x > 0:\n"
        f"        total += x % {base}\n"
        f"        x //= {base}\n"
        f"    return total\n\n"
        f"def {fn_name}({param}: list[int]) -> int:\n"
        f"{body_g}"
    )
    wrong = f"def {fn_name}({param}: list[int]) -> int:\n{body_w}"
    prompt = (
        f"Write a Python function `{fn_name}({param}: list[int]) -> int` (using a helper function `{helper}` "
        f"for {base_desc} digit sums of `abs(x)`) that returns {agg_desc} {filt_desc} in `{param}` "
        f"whose {base_desc} digit sum is {rem_desc}."
    )

    def _ref(xs: list[int]) -> int:
        qual = [x for x in xs if filt_fn(x) and _digit_sum_base(x, base) % divisor == rem_target]
        if agg_idx == 0:
            return sum(qual)
        if agg_idx == 1:
            return len(qual)
        return max(qual) if qual else 0

    witnesses: list[int] = []
    cand = 1
    while len(witnesses) < 2:
        if _digit_sum_base(cand, base) % divisor == rem_target and cand % divisor != rem_target:
            witnesses.append(cand)
        cand += 1
    probe_a, probe_b = witnesses[0], witnesses[1]
    mf_inputs = [
        [],
        [probe_a],
        [-probe_a, 0, divisor],
        [-probe_b, probe_a, probe_b, divisor * base + 1],
    ]
    cases = [_jcase([cast("JsonValue", xs)], _ref(xs)) for xs in mf_inputs]
    return "multi_function", fn_name, prompt, golden, wrong, cases


def _build_broad_code_fam17_expanded(
    p1: int, p2: int, rng: random.Random
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    default_val = -(1 + (p1 % 250))
    mode = (p1 // 250) % 4
    min_filter: int | None = rng.choice((None, -20, -10, -5, 0, 1, 5, 10))
    scale = 1 + rng.randrange(5)
    param = ("nums", "values", "arr", "items")[p2 % 4]
    if mode == 0:
        fn_name, need, idx_py, desc = "second_largest", 2, -2, "second-largest"
    elif mode == 1:
        fn_name, need, idx_py, desc = "second_smallest", 2, 1, "second-smallest"
    elif mode == 2:
        fn_name, need, idx_py, desc = "third_largest", 3, -3, "third-largest"
    else:
        fn_name, need, idx_py, desc = "third_smallest", 3, 2, "third-smallest"

    filt_txt = f" among elements `>= {min_filter}`" if min_filter is not None else ""
    src_expr = f"[x for x in {param} if x >= {min_filter}]" if min_filter is not None else param
    ret_expr = f"uniq[{idx_py}] * {scale}" if scale > 1 else f"uniq[{idx_py}]"
    scale_txt = f" multiplied by `{scale}`" if scale > 1 else ""
    golden = (
        f"def {fn_name}({param}: list[int]) -> int:\n"
        f"    uniq = sorted(set({src_expr}))\n"
        f"    if len(uniq) < {need}:\n"
        f"        return {default_val}\n"
        f"    return {ret_expr}\n"
    )
    wrong_ret = f"vals[{idx_py}] * {scale}" if scale > 1 else f"vals[{idx_py}]"
    wrong = (
        f"def {fn_name}({param}: list[int]) -> int:\n"
        f"    vals = sorted({src_expr})\n"
        f"    if len(vals) < {need}:\n"
        f"        return {default_val}\n"
        f"    return {wrong_ret}\n"
    )
    prompt = (
        f"Write a Python function `{fn_name}({param}: list[int]) -> int` that returns the {desc} "
        f"distinct integer in `{param}`{filt_txt}{scale_txt}, or `{default_val}` if fewer than {need} distinct qualifying values exist."
    )

    def _ref(xs: list[int]) -> int:
        filt = [x for x in xs if min_filter is None or x >= min_filter]
        u = sorted(set(filt))
        return default_val if len(u) < need else u[idx_py] * scale

    b = (max(0, min_filter) + 1) if min_filter is not None else ((p2 % 20) - 8)
    sl_inputs = [
        [],
        [b],
        [b, b, b, b],
        [b - 5, b, b, b + 2, b + 2, b + 5, b + 5, b + 9, b + 9],
        [b - 12, b + 1, b + 1, b + 4, b + 4, b + 8, b + 8],
    ]
    cases = [_jcase([cast("JsonValue", xs)], _ref(xs)) for xs in sl_inputs]
    return "boundary_loops", fn_name, prompt, golden, wrong, cases


def _first_match_solution(name: str, values: str, target: str, offset: int, missing: int) -> str:
    hit = f"lo + {offset}" if offset else "lo"
    return (
        f"def {name}({values}: list[int], {target}: int) -> int:\n"
        f"    lo, hi = 0, len({values})\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        f"        if {values}[mid] < {target}:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        f"    if lo < len({values}) and {values}[lo] == {target}:\n"
        f"        return {hit}\n"
        f"    return {missing}\n"
    )


def _build_broad_code_train_simpler(  # noqa: PLR0911, PLR0912, PLR0914, PLR0915
    family: int,
    p1: int,
    p2: int,
    rng: random.Random,
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    """Simpler train-only parameterizations (~30% of broad Python train draws) bridging eval coverage."""
    if family == 1:
        # Simple unwrapped, un-case-folded run encodings (directly strengthening compress_runs).
        min_run = 2 + (p1 % 8)
        delim = ("", ":", "-", "_", "|", "/", "#", "@", ".", "=")[p2 % 10]
        count_first = (p2 // 10) % 2 == 1
        join_sep = ("", "", " ", ",", ";")[(p1 // 8) % 5]
        fn_name = ("compress_runs", "compress_runs", "encode_runs")[(p2 // 20) % 3]
        param = ("s", "text")[(p2 // 60) % 2]
        core_desc = f"<count>{delim}<char>" if count_first else f"<char>{delim}<count>"
        fmt_desc = f"`{core_desc}`"
        fmt_py = (
            f"f'{{n}}{delim}{{{param}[i]}}'"
            if count_first
            else f"f'{{{param}[i]}}{delim}{{n}}'"
        )
        sep_desc = f" joined by `{join_sep}`" if join_sep else ""
        prompt = (
            f"Write a Python function `{fn_name}({param}: str) -> str` that groups consecutive identical characters, "
            f"encodes any maximal run of length >= {min_run} as {fmt_desc} while leaving shorter runs unchanged, "
            f"and returns all pieces{sep_desc}."
        )
        golden = (
            f"def {fn_name}({param}: str) -> str:\n"
            f"    if not {param}:\n"
            f"        return ''\n"
            f"    out: list[str] = []\n"
            f"    i = 0\n"
            f"    while i < len({param}):\n"
            f"        j = i + 1\n"
            f"        while j < len({param}) and {param}[j] == {param}[i]:\n"
            f"            j += 1\n"
            f"        n = j - i\n"
            f"        out.append({fmt_py} if n >= {min_run} else {param}[i:j])\n"
            f"        i = j\n"
            f"    return {join_sep!r}.join(out)\n"
        )
        wrong = golden.replace(f"n >= {min_run}", f"n > {min_run}")

        def _s1(s: str) -> str:
            out: list[str] = []
            i = 0
            while i < len(s):
                j = i + 1
                while j < len(s) and s[j] == s[i]:
                    j += 1
                n = j - i
                piece = (
                    (f"{n}{delim}{s[i]}" if count_first else f"{s[i]}{delim}{n}")
                    if n >= min_run
                    else s[i:j]
                )
                out.append(piece)
                i = j
            return join_sep.join(out)

        inputs = ["", "a", "a" * min_run + "b" + "c" * (min_run + 1), "x" * (min_run - 1) + "y" * min_run]
        cases = [_jcase([s], _s1(s)) for s in inputs]
        return "strings", fn_name, prompt, golden, wrong, cases

    if family == 2:
        cat, fn, pr, g_src, w_src, cs = _build_broad_code_family(2, p1, p2, rng, expanded=False)
        thresh = -25 + (p1 % 80)
        if thresh == 0:
            cs = [*cs, _jcase([cast("JsonValue", [["z", 0]])], {"z": 0})]
        return cat, fn, pr, g_src, w_src, cs

    if family == 3:
        # Min-only length filter for top_k_words (no upper length bound).
        k_val = 1 + (p1 % 10)
        min_wlen = 1 + ((p1 // 10) % 7)
        min_freq = 1 + (p2 % 5)
        exclude_ch = "qxzjvwykbfpgcdh"[(p2 // 5) % 15]
        fn_name = ("top_k_words", "top_k_words", "most_frequent_words")[(p1 // 70) % 3]
        param = ("words", "tokens")[(p2 // 75) % 2]
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[str]) -> list[str]` that lowercases words, "
            f"ignores words shorter than {min_wlen} or containing `{exclude_ch}`, keeps words appearing "
            f"at least {min_freq} times, and returns up to {k_val} words by descending frequency then alphabetically."
        )
        golden = (
            f"def {fn_name}({param}: list[str]) -> list[str]:\n"
            f"    counts: dict[str, int] = {{}}\n"
            f"    for w in {param}:\n"
            f"        lw = w.lower()\n"
            f"        if len(lw) >= {min_wlen} and '{exclude_ch}' not in lw:\n"
            f"            counts[lw] = counts.get(lw, 0) + 1\n"
            f"    ranked = sorted(((w, c) for w, c in counts.items() if c >= {min_freq}), key=lambda kv: (-kv[1], kv[0]))\n"
            f"    return [w for w, _ in ranked[:{k_val}]]\n"
        )
        wrong = golden.replace(f"len(lw) >= {min_wlen}", f"len(lw) > {min_wlen}")

        def _s3(ws: list[str]) -> list[str]:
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
            [ex_w] * (min_freq + 2) + [long_ok] * min_freq + [banned_w] * (min_freq + 3),
            [ex_w.upper()] * min_freq + ["m" * (min_wlen + 2)] * (min_freq + 1) + ["n" * (min_wlen + 1)] * min_freq,
        ]
        cases = [_jcase([cast("JsonValue", ws)], cast("JsonValue", _s3(ws))) for ws in word_cases]
        return "dicts", fn_name, prompt, golden, wrong, cases

    if family == 7:
        return _build_broad_code_family(7, 0 if p1 % 6 == 0 else p1, p2, rng, expanded=False)

    if family == 12:
        # Simple min-only RLE pairs without case folding, max_run, or count scaling.
        min_run = 1 + (p1 % 10)
        count_first = (p1 // 10) % 2 == 1
        fn_name = ("rle_runs", "encode_runs")[p2 % 2]
        param = ("s", "text", "data", "seq")[(p2 // 2) % 4]
        pair_expr = "[cnt, cur]" if count_first else "[cur, cnt]"
        pair_desc = "`[count, char]`" if count_first else "`[char, count]`"
        golden = (
            f"def {fn_name}({param}: str) -> list[list[object]]:\n"
            f"    if not {param}:\n"
            f"        return []\n"
            f"    out: list[list[object]] = []\n"
            f"    cur, cnt = {param}[0], 1\n"
            f"    for ch in {param}[1:]:\n"
            f"        if ch == cur:\n"
            f"            cnt += 1\n"
            f"        else:\n"
            f"            if cnt >= {min_run}:\n"
            f"                out.append({pair_expr})\n"
            f"            cur, cnt = ch, 1\n"
            f"    if cnt >= {min_run}:\n"
            f"        out.append({pair_expr})\n"
            f"    return out\n"
        )
        wrong = golden.replace(
            f"    if cnt >= {min_run}:\n        out.append({pair_expr})\n    return out\n",
            "    return out\n",
        )
        prompt = (
            f"Write a Python function `{fn_name}({param}: str) -> list[list[object]]` that run-length encodes "
            f"consecutive identical characters in `{param}` as {pair_desc} pairs, keeping only runs with "
            f"`count >= {min_run}` (return `[]` for empty `{param}`)."
        )

        def _s12(s: str) -> list[JsonValue]:
            if not s:
                return []
            out: list[JsonValue] = []
            cur, cnt = s[0], 1
            for ch in s[1:]:
                if ch == cur:
                    cnt += 1
                else:
                    if cnt >= min_run:
                        out.append([cnt, cur] if count_first else [cur, cnt])
                    cur, cnt = ch, 1
            if cnt >= min_run:
                out.append([cnt, cur] if count_first else [cur, cnt])
            return out

        c_a = chr(ord("a") + (p2 % 8))
        c_b = chr(ord("k") + ((p2 // 8) % 8))
        rle_inputs = ["", c_a * min_run, c_a * max(1, min_run - 1) + c_b * (min_run + 1) + c_a * min_run]
        cases = [_jcase([inp], _s12(inp)) for inp in rle_inputs]
        return "strings", fn_name, prompt, golden, wrong, cases

    if family == 13:
        # Simple min-only sum_by_key without upper bound or value scaling.
        min_val = -40 + (p1 % 120)
        desc = (p2 % 2) == 1
        param = ("pairs", "entries", "records")[(p2 // 2) % 3]
        fn_name = "sum_by_key"
        order_txt = "reverse alphabetical order of `key`" if desc else "alphabetical order of `key`"
        sort_expr = "sorted(totals, reverse=True)" if desc else "sorted(totals)"
        golden = (
            f"def {fn_name}({param}: list[list[object]]) -> list[list[object]]:\n"
            f"    totals: dict[str, int] = {{}}\n"
            f"    for k, v in {param}:\n"
            f"        if v >= {min_val}:\n"
            f"            totals[k] = totals.get(k, 0) + v\n"
            f"    return [[k, totals[k]] for k in {sort_expr}]\n"
        )
        wrong = golden.replace(f"if v >= {min_val}:", f"if v > {min_val}:")
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[list[object]]) -> list[list[object]]` that "
            f"takes `[key, value]` pairs, keeps entries with `value >= {min_val}`, sums values per key, "
            f"and returns `[[key, total], ...]` sorted in {order_txt}."
        )

        def _s13(ps: list[list[JsonValue]]) -> list[JsonValue]:
            totals: dict[str, int] = {}
            for pair in ps:
                k = str(pair[0])
                v = int(str(pair[1]))
                if v >= min_val:
                    totals[k] = totals.get(k, 0) + v
            return [[k, totals[k]] for k in sorted(totals, reverse=desc)]

        k1 = f"k{p2 % 7}"
        k2 = f"m{(p2 // 7) % 7}"
        k3 = f"a{(p2 // 49) % 7}"
        agg_inputs: list[list[list[JsonValue]]] = [
            [],
            [[k1, min_val], [k1, min_val + 4], [k2, min_val - 1], [k3, min_val + 2]],
            [[k2, min_val], [k3, min_val], [k2, min_val + 3]],
        ]
        cases = [_jcase([cast("JsonValue", inp)], _s13(inp)) for inp in agg_inputs]
        return "dicts", fn_name, prompt, golden, wrong, cases

    if family == 14:
        # Simple merge_spans without length filter, balanced ascending/descending.
        gap = 0 if (p1 % 5 == 0) else (p1 % 45)
        desc = (p2 % 2) == 1
        fn_name = ("merge_spans", "merge_intervals")[(p2 // 2) % 2]
        param = ("intervals", "spans", "ranges")[(p2 // 4) % 3]
        ret_expr = "list(reversed(merged))" if desc else "merged"
        order_desc = "descending by start" if desc else "ascending by start"
        golden = (
            f"def {fn_name}({param}: list[list[int]]) -> list[list[int]]:\n"
            f"    if not {param}:\n"
            f"        return []\n"
            f"    ordered = sorted({param})\n"
            f"    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]\n"
            f"    for lo, hi in ordered[1:]:\n"
            f"        if lo <= merged[-1][1] + {gap}:\n"
            f"            if hi > merged[-1][1]:\n"
            f"                merged[-1][1] = hi\n"
            f"        else:\n"
            f"            merged.append([lo, hi])\n"
            f"    return {ret_expr}\n"
        )
        wrong = golden.replace(
            "            if hi > merged[-1][1]:\n                merged[-1][1] = hi\n",
            "            merged[-1][1] = hi\n",
        )
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[list[int]]) -> list[list[int]]` that "
            f"sorts closed integer intervals `[start, end]` by start. Merge the next interval into the current "
            f"span whenever `next_start <= current_end + {gap}`. Return the merged spans sorted {order_desc}."
        )

        def _s14(ivs: list[list[int]]) -> list[JsonValue]:
            if not ivs:
                return []
            ordered = sorted(ivs)
            merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
            for lo, hi in ordered[1:]:
                if lo <= merged[-1][1] + gap:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            if desc:
                merged.reverse()
            return [cast("JsonValue", m) for m in merged]

        b0 = (p2 % 11) - 4
        iv_inputs = [
            [],
            [[b0, b0 + 2]],
            [[b0 + 5, b0 + 7], [b0, b0 + 10], [b0 + 2, b0 + 4]],
            [[b0 + 12 + gap, b0 + 15 + gap], [b0, b0 + 3], [b0 + 3 + gap, b0 + 6 + gap]],
        ]
        cases = [_jcase([cast("JsonValue", iv)], _s14(iv)) for iv in iv_inputs]
        return "sorting_dedup", fn_name, prompt, golden, wrong, cases

    if family == 15:
        # Simple count_step_ways without modulus and with 0 for n < 0.
        s_a = 1 + (p1 % 2)
        s_b = s_a + 1 + ((p1 // 2) % 4)
        s_c = s_b + 1 + ((p1 // 8) % 6)
        param = ("n", "steps", "target")[p2 % 3]
        fn_name = "count_step_ways"
        golden = (
            f"def {fn_name}({param}: int) -> int:\n"
            f"    if {param} < 0:\n"
            f"        return 0\n"
            f"    dp = [0] * ({param} + 1)\n"
            f"    dp[0] = 1\n"
            f"    for i in range(1, {param} + 1):\n"
            f"        for s in ({s_a}, {s_b}, {s_c}):\n"
            f"            if i >= s:\n"
            f"                dp[i] += dp[i - s]\n"
            f"    return dp[{param}]\n"
        )
        wrong = golden.replace(f"for s in ({s_a}, {s_b}, {s_c}):", f"for s in ({s_a}, {s_b}):")
        prompt = (
            f"Write a Python function `{fn_name}({param}: int) -> int` that returns the number of ordered ways "
            f"to climb `{param}` steps taking `{s_a}`, `{s_b}`, or `{s_c}` steps at a time (`0` for `{param} < 0`, `1` for `{param} == 0`)."
        )

        def _s15(n: int) -> int:
            if n < 0:
                return 0
            dp = [0] * (n + 1)
            dp[0] = 1
            for i in range(1, n + 1):
                for s in (s_a, s_b, s_c):
                    if i >= s:
                        dp[i] += dp[i - s]
            return dp[n]

        extra_n = s_c + 2 + (p2 % 4)
        cases = [_jcase([n], _s15(n)) for n in (-1, 0, s_a, s_b, s_c, extra_n)]
        return "dp_recursion", fn_name, prompt, golden, wrong, cases

    if family == 16:
        # Simpler base-10 sum_digit_div with remainder 0 (divisible by divisor).
        dec_divisors = (2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 25, 26, 28, 29, 30)
        divisor = dec_divisors[p1 % len(dec_divisors)]
        strict_pos = (p1 // len(dec_divisors)) % 4 != 3
        helper = ("_digit_sum", "digit_sum", "_sum_digits")[p2 % 3]
        param = ("nums", "values", "items")[(p2 // 3) % 3]
        fn_name = "sum_digit_div"
        filt_code = "x > 0" if strict_pos else "x >= 0"
        filt_desc = "strictly positive integers `x`" if strict_pos else "non-negative integers `x`"
        golden = (
            f"def {helper}(x: int) -> int:\n"
            f"    total = 0\n"
            f"    x = abs(x)\n"
            f"    while x > 0:\n"
            f"        total += x % 10\n"
            f"        x //= 10\n"
            f"    return total\n\n"
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    return sum(x for x in {param} if {filt_code} and {helper}(x) % {divisor} == 0)\n"
        )
        wrong = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    return sum(x for x in {param} if {filt_code} and x % {divisor} == 0)\n"
        )
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[int]) -> int` (using a helper function `{helper}` "
            f"for decimal digit sums) that returns the sum of all {filt_desc} in `{param}` whose decimal digit sum "
            f"is divisible by `{divisor}`."
        )

        def _s16(xs: list[int]) -> int:
            return sum(
                x
                for x in xs
                if ((x > 0) if strict_pos else (x >= 0)) and _digit_sum_base(x, 10) % divisor == 0
            )

        witnesses: list[int] = []
        cand = 1
        while len(witnesses) < 2:
            if _digit_sum_base(cand, 10) % divisor == 0 and cand % divisor != 0:
                witnesses.append(cand)
            cand += 1
        probe_a, probe_b = witnesses[0], witnesses[1]
        mf_inputs = [[], [probe_a], [-probe_a, 0, divisor], [-probe_b, probe_a, probe_b, divisor * 10 + 1]]
        cases = [_jcase([cast("JsonValue", xs)], _s16(xs)) for xs in mf_inputs]
        return "multi_function", fn_name, prompt, golden, wrong, cases

    if family == 17:
        # Simpler second_largest / second_smallest without min_filter or scaling.
        default_val = -(1 + (p1 % 200))
        is_smallest = (p1 // 200) % 2 == 1
        param = ("nums", "values", "arr", "items")[p2 % 4]
        fn_name = "second_smallest" if is_smallest else "second_largest"
        desc = "second-smallest" if is_smallest else "second-largest"
        idx_py = 1 if is_smallest else -2
        golden = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    uniq = sorted(set({param}))\n"
            f"    if len(uniq) < 2:\n"
            f"        return {default_val}\n"
            f"    return uniq[{idx_py}]\n"
        )
        wrong = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    if len({param}) < 2:\n"
            f"        return {default_val}\n"
            f"    return sorted({param})[{idx_py}]\n"
        )
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[int]) -> int` that returns the {desc} "
            f"distinct integer in `{param}`, or `{default_val}` if `{param}` has fewer than 2 distinct values."
        )

        def _s17(xs: list[int]) -> int:
            u = sorted(set(xs))
            return default_val if len(u) < 2 else u[idx_py]

        b = (p2 % 20) - 8
        sl_inputs = [
            [],
            [b],
            [b, b, b],
            [b, b, b + 2, b + 5, b + 5],
            [-20, -20, -9, -3, -3],
        ]
        cases = [_jcase([cast("JsonValue", xs)], _s17(xs)) for xs in sl_inputs]
        return "boundary_loops", fn_name, prompt, golden, wrong, cases

    # Families 0, 4, 5, 6, 8, 9, 10, 11 already have rich simpler parameterizations in `expanded=False`.
    return _build_broad_code_family(family, p1, p2, rng, train_simple=True)


def _build_broad_code_train_expanded(  # noqa: PLR0911, PLR0912, PLR0914, PLR0915
    family: int,
    p1: int,
    p2: int,
    rng: random.Random,
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    """Train-only mix of ~30% simpler and ~70% expanded semantic parameterizations (dev/locked stay untouched)."""
    if rng.random() < 0.30:
        return _build_broad_code_train_simpler(family, p1, p2, rng)
    if family == 12:
        return _build_broad_code_fam12_expanded(p1, p2, rng)
    if family == 13:
        return _build_broad_code_fam13_expanded(p1, p2, rng)
    if family == 14:
        return _build_broad_code_fam14_expanded(p1, p2, rng)
    if family == 15:
        return _build_broad_code_fam15_expanded(p1, p2, rng)
    if family == 16:
        return _build_broad_code_fam16_expanded(p1, p2, rng)
    if family == 17:
        return _build_broad_code_fam17_expanded(p1, p2, rng)

    if family == 0:
        min_len = 2 + (p1 % 8)
        max_len = min_len + 3 + ((p1 // 8) % 10)
        letter = "abcdefghiklmnoprstvw"[p2 % 20]
        sort_out = rng.randrange(2) == 1
        match_mode = rng.choice(("startswith", "endswith", "contains"))
        dedupe = rng.randrange(2) == 1
        fn_name = rng.choice(("filter_words", "select_words", "matching_words"))
        param = rng.choice(("text", "sentence", "raw"))
        order_txt = "sorted alphabetically" if sort_out else "in input order"
        if not dedupe:
            order_txt += " including repeated matches"
        uniq_txt = "unique " if dedupe else ""
        cond_py = (
            f"w.startswith('{letter}')"
            if match_mode == "startswith"
            else (f"w.endswith('{letter}')" if match_mode == "endswith" else f"'{letter}' in w")
        )
        cond_desc = (
            f"starting with `{letter}`"
            if match_mode == "startswith"
            else (f"ending with `{letter}`" if match_mode == "endswith" else f"containing `{letter}`")
        )
        prompt = (
            f"Write a Python function `{fn_name}({param}: str) -> list[str]` that splits `{param}` on whitespace, "
            f"strips leading/trailing `.,;:!?`, lowercases each word, and returns a list of {uniq_txt}words "
            f"{cond_desc} whose length is between {min_len} and {max_len} inclusive, {order_txt}."
        )
        ret_expr = "sorted(out)" if sort_out else "out"
        if dedupe:
            golden = (
                f"def {fn_name}({param}: str) -> list[str]:\n"
                f"    seen: set[str] = set()\n"
                f"    out: list[str] = []\n"
                f"    for raw in {param}.split():\n"
                f"        w = raw.strip('.,;:!?').lower()\n"
                f"        if {cond_py} and {min_len} <= len(w) <= {max_len} and w not in seen:\n"
                f"            seen.add(w)\n"
                f"            out.append(w)\n"
                f"    return {ret_expr}\n"
            )
        else:
            golden = (
                f"def {fn_name}({param}: str) -> list[str]:\n"
                f"    out: list[str] = []\n"
                f"    for raw in {param}.split():\n"
                f"        w = raw.strip('.,;:!?').lower()\n"
                f"        if {cond_py} and {min_len} <= len(w) <= {max_len}:\n"
                f"            out.append(w)\n"
                f"    return {ret_expr}\n"
            )
        wrong = golden.replace(f"{min_len} <= len(w)", f"{min_len} < len(w)")
        filler = "x" if letter != "x" else "y"
        exact_w = (letter + filler * (min_len - 1)) if match_mode != "endswith" else (filler * (min_len - 1) + letter)
        mid_w = (letter.upper() + "ab" + filler * (min_len - 1)) if match_mode != "endswith" else ("ab" + filler * (min_len - 1) + letter.upper())
        too_long_w = (letter + "q" * (max_len + 1)) if match_mode != "endswith" else ("q" * (max_len + 1) + letter)
        inputs = ["", f"{exact_w}. other {mid_w}! {too_long_w}", f"{letter}, {exact_w}? {exact_w.upper()};"]

        def _g0(s: str) -> list[str]:
            seen_s: set[str] = set()
            res: list[str] = []
            for raw_t in s.split():
                w = raw_t.strip(".,;:!?").lower()
                ok = w.startswith(letter) if match_mode == "startswith" else (w.endswith(letter) if match_mode == "endswith" else letter in w)
                if ok and min_len <= len(w) <= max_len:
                    if not dedupe or w not in seen_s:
                        seen_s.add(w)
                        res.append(w)
            return sorted(res) if sort_out else res

        cases = [_jcase([s], cast("JsonValue", _g0(s))) for s in inputs]
        return "strings", fn_name, prompt, golden, wrong, cases

    if family == 1:
        min_run = 2 + (p1 % 8)
        delim = ("", ":", "-", "_", "|", "/", "#", "@", ".", "=")[p2 % 10]
        count_first = rng.randrange(2) == 1
        open_b, close_b = (("", ""), ("(", ")"), ("[", "]"), ("{", "}"))[rng.randrange(4)]
        join_sep = ("", " ", ",", ";", "|")[rng.randrange(5)]
        case_fold = rng.randrange(3) == 0
        fn_name = rng.choice(("compress_runs", "encode_streaks", "pack_runs"))
        param = rng.choice(("s", "text", "raw"))
        core_desc = f"<count>{delim}<char>" if count_first else f"<char>{delim}<count>"
        fmt_desc = f"`{open_b}{core_desc}{close_b}`"
        open_esc = open_b.replace("{", "{{").replace("}", "}}")
        close_esc = close_b.replace("{", "{{").replace("}", "}}")
        fmt_py = (
            f"f'{open_esc}{{n}}{delim}{{src[i]}}{close_esc}'"
            if count_first
            else f"f'{open_esc}{{src[i]}}{delim}{{n}}{close_esc}'"
        )
        sep_desc = f" joined by `{join_sep}`" if join_sep else ""
        cf_desc = " (lowercasing first)" if case_fold else ""
        src_line = f"    src = {param}.lower()\n" if case_fold else f"    src = {param}\n"
        prompt = (
            f"Write a Python function `{fn_name}({param}: str) -> str` that groups consecutive identical characters{cf_desc}, "
            f"encodes any maximal run of length >= {min_run} as {fmt_desc} while leaving shorter runs unchanged, "
            f"and returns all pieces{sep_desc}."
        )
        golden = (
            f"def {fn_name}({param}: str) -> str:\n"
            f"{src_line}"
            f"    if not src:\n"
            f"        return ''\n"
            f"    out: list[str] = []\n"
            f"    i = 0\n"
            f"    while i < len(src):\n"
            f"        j = i + 1\n"
            f"        while j < len(src) and src[j] == src[i]:\n"
            f"            j += 1\n"
            f"        n = j - i\n"
            f"        out.append({fmt_py} if n >= {min_run} else src[i:j])\n"
            f"        i = j\n"
            f"    return {join_sep!r}.join(out)\n"
        )
        wrong = golden.replace(f"n >= {min_run}", f"n > {min_run}")

        def _g1(s: str) -> str:
            src = s.lower() if case_fold else s
            out: list[str] = []
            i = 0
            while i < len(src):
                j = i + 1
                while j < len(src) and src[j] == src[i]:
                    j += 1
                n = j - i
                piece = (
                    (f"{open_b}{n}{delim}{src[i]}{close_b}" if count_first else f"{open_b}{src[i]}{delim}{n}{close_b}")
                    if n >= min_run
                    else src[i:j]
                )
                out.append(piece)
                i = j
            return join_sep.join(out)

        inputs = ["", "a", "A" + "a" * (min_run - 1) + "b" + "c" * (min_run + 1), "x" * (min_run - 1) + "y" * min_run]
        cases = [_jcase([s], _g1(s)) for s in inputs]
        return "strings", fn_name, prompt, golden, wrong, cases

    if family == 2:
        thresh = -40 + (p1 % 100)
        scale = 1 + (p2 % 9)
        upper_cap = thresh + 10 + ((p2 // 9) % 50)
        fn_name = rng.choice(("sum_by_key", "scaled_key_totals", "bounded_key_sums"))
        param = rng.choice(("pairs", "entries", "records"))
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[list[object]]) -> dict[str, int]` where each "
            f"item is `[key, value]`, summing `value * {scale}` for integer values in `[{thresh}, {upper_cap}]` "
            f"per string key and omitting keys with no qualifying values."
        )
        golden = (
            f"def {fn_name}({param}: list[list[object]]) -> dict[str, int]:\n"
            f"    totals: dict[str, int] = {{}}\n"
            f"    for k, v in {param}:\n"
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

        # Key `'z'` has ONLY `thresh`, so `<=` vs `<` always separates even when `thresh == 0`!
        raw_ps: list[list[list[JsonValue]]] = [
            [],
            [["a", thresh], ["b", thresh - 1], ["a", thresh + 3], ["c", upper_cap + 1], ["z", thresh]],
            [["x", thresh - 2], ["y", thresh], ["y", upper_cap]],
        ]
        cases = [_jcase([cast("JsonValue", ps)], _g2(ps)) for ps in raw_ps]
        return "dicts", fn_name, prompt, golden, wrong, cases

    if family == 3:
        k_val = 1 + (p1 % 10)
        min_wlen = 1 + ((p1 // 10) % 7)
        max_wlen = min_wlen + 4 + rng.randrange(9)
        min_freq = 1 + (p2 % 5)
        exclude_ch = "qxzjvwykbfpgcdh"[rng.randrange(15)]
        fn_name = rng.choice(("top_k_words", "most_frequent_words", "rank_words"))
        param = rng.choice(("words", "tokens", "items"))
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[str]) -> list[str]` that lowercases words, "
            f"keeps words of length `[{min_wlen}, {max_wlen}]` not containing `{exclude_ch}` that appear "
            f"at least {min_freq} times, and returns up to {k_val} words by descending frequency then alphabetically."
        )
        golden = (
            f"def {fn_name}({param}: list[str]) -> list[str]:\n"
            f"    counts: dict[str, int] = {{}}\n"
            f"    for w in {param}:\n"
            f"        lw = w.lower()\n"
            f"        if {min_wlen} <= len(lw) <= {max_wlen} and '{exclude_ch}' not in lw:\n"
            f"            counts[lw] = counts.get(lw, 0) + 1\n"
            f"    ranked = sorted(((w, c) for w, c in counts.items() if c >= {min_freq}), key=lambda kv: (-kv[1], kv[0]))\n"
            f"    return [w for w, _ in ranked[:{k_val}]]\n"
        )
        wrong = golden.replace(f"{min_wlen} <= len(lw)", f"{min_wlen} < len(lw)")

        def _g3(ws: list[str]) -> list[str]:
            counts: dict[str, int] = {}
            for w in ws:
                lw = w.lower()
                if min_wlen <= len(lw) <= max_wlen and exclude_ch not in lw:
                    counts[lw] = counts.get(lw, 0) + 1
            ranked = sorted(((w, c) for w, c in counts.items() if c >= min_freq), key=lambda kv: (-kv[1], kv[0]))
            return [w for w, _ in ranked[:k_val]]

        ex_w = "a" * min_wlen
        long_ok = "m" * (min_wlen + 1)
        too_long = "e" * (max_wlen + 2)
        banned_w = exclude_ch + "m" * min_wlen
        word_cases = [
            [],
            [ex_w] * (min_freq + 2) + [long_ok] * min_freq + [banned_w] * (min_freq + 3) + [too_long] * (min_freq + 2),
            [ex_w.upper()] * min_freq + ["m" * (min_wlen + 2)] * (min_freq + 1) + ["n" * (min_wlen + 1)] * min_freq,
        ]
        cases = [_jcase([cast("JsonValue", ws)], cast("JsonValue", _g3(ws))) for ws in word_cases]
        return "dicts", fn_name, prompt, golden, wrong, cases

    if family == 4:
        win_k = 2 + (p1 % 9)
        is_min = (p1 // 9) % 2 == 1
        fallback = -150 + rng.randrange(301)
        scale = 1 + rng.randrange(5)
        fn_name = "min_window_sum" if is_min else "max_window_sum"
        param = rng.choice(("nums", "values", "arr", "seq"))
        ext_word = "minimum" if is_min else "maximum"
        cmp_op = "<" if is_min else ">"
        scale_txt = f" multiplied by `{scale}`" if scale > 1 else ""
        ret_expr = f"best * {scale}" if scale > 1 else "best"
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[int]) -> int` returning the {ext_word} sum{scale_txt} "
            f"of any contiguous subarray of length {win_k}, or `{fallback}` if `len({param}) < {win_k}`."
        )
        golden = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    if len({param}) < {win_k}:\n"
            f"        return {fallback}\n"
            f"    cur = sum({param}[:{win_k}])\n"
            f"    best = cur\n"
            f"    for i in range({win_k}, len({param})):\n"
            f"        cur += {param}[i] - {param}[i - {win_k}]\n"
            f"        if cur {cmp_op} best:\n"
            f"            best = cur\n"
            f"    return {ret_expr}\n"
        )
        wrong = golden.replace(f"len({param})):", f"len({param}) - 1):")

        def _g4(xs: list[int]) -> int:
            if len(xs) < win_k:
                return fallback
            sums = [sum(xs[i : i + win_k]) for i in range(len(xs) - win_k + 1)]
            return (min(sums) if is_min else max(sums)) * scale

        tail_edge = [50] * win_k + [-50] if is_min else [1] * win_k + [50]
        win_inputs = [[], [1] * (win_k - 1), tail_edge, [-5, -2, -3, -1, 10, 20, -4, 7]]
        cases = [_jcase([cast("JsonValue", xs)], _g4(xs)) for xs in win_inputs]
        return "sliding_window", fn_name, prompt, golden, wrong, cases

    if family == 5:
        min_val = -50 + (p2 % 101)
        strict_min = rng.randrange(2) == 1
        min_ok = min_val + 1 if strict_min else min_val
        limit = 2 * min_ok + 2 + (p1 % 100)
        fn_name = rng.choice(("count_pairs_at_most", "bounded_pair_count", "pair_sum_count"))
        param = rng.choice(("nums", "values", "arr"))
        min_op = ">" if strict_min else ">="
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[int]) -> int` returning the number of index "
            f"pairs `(i, j)` with `i < j`, both elements `{min_op} {min_val}`, and `{param}[i] + {param}[j] <= {limit}`."
        )
        golden = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    arr = sorted(x for x in {param} if x {min_op} {min_val})\n"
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
            filt = [x for x in xs if (x > min_val if strict_min else x >= min_val)]
            n = len(filt)
            return sum(1 for i in range(n) for j in range(i + 1, n) if filt[i] + filt[j] <= limit)

        p_inputs = [
            [],
            [min_ok],
            [min_val - 2, min_ok, limit - min_ok, limit - min_ok + 1],
            [min_ok, min_ok + 1, limit - min_ok - 1, limit],
        ]
        cases = [_jcase([cast("JsonValue", xs)], _g5(xs)) for xs in p_inputs]
        return "sliding_window", fn_name, prompt, golden, wrong, cases

    if family == 6:
        min_v = -60 + (p1 % 121)
        max_v = min_v + 5 + (p2 % 80)
        scale = 1 + rng.randrange(4)
        fn_name = rng.choice(("dedupe_in_range", "unique_in_bounds", "distinct_in_range"))
        param = rng.choice(("nums", "values", "items"))
        app_expr = f"x * {scale}" if scale > 1 else "x"
        scale_txt = f" multiplied by `{scale}`" if scale > 1 else ""
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[int]) -> list[int]` returning the distinct "
            f"elements in `[{min_v}, {max_v}]`{scale_txt} in order of their first appearance."
        )
        golden = (
            f"def {fn_name}({param}: list[int]) -> list[int]:\n"
            f"    seen: set[int] = set()\n"
            f"    out: list[int] = []\n"
            f"    for x in {param}:\n"
            f"        if {min_v} <= x <= {max_v} and x not in seen:\n"
            f"            seen.add(x)\n"
            f"            out.append({app_expr})\n"
            f"    return out\n"
        )
        wrong = golden.replace(f"{min_v} <= x", f"{min_v} < x")

        def _g6(xs: list[int]) -> list[int]:
            seen: set[int] = set()
            out: list[int] = []
            for x in xs:
                if min_v <= x <= max_v and x not in seen:
                    seen.add(x)
                    out.append(x * scale)
            return out

        d_inputs = [[], [min_v + 2, min_v, min_v - 1, max_v + 1, min_v + 2, min_v], [min_v - 3, min_v, max_v]]
        cases = [_jcase([cast("JsonValue", xs)], cast("JsonValue", _g6(xs))) for xs in d_inputs]
        return "sorting_dedup", fn_name, prompt, golden, wrong, cases

    if family == 7:
        gap = p1 % 81
        min_width = p2 % 41
        desc_out = rng.randrange(2) == 1
        fn_name = rng.choice(("merge_intervals", "coalesce_intervals", "union_intervals"))
        param = rng.choice(("intervals", "ranges", "spans"))
        gap_txt = "overlapping or touching" if gap == 0 else f"overlapping or separated by at most {gap}"
        order_txt = "in descending order of start" if desc_out else "in ascending order of start"
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[list[int]]) -> list[list[int]]` that "
            f"sorts `[start, end]` integer intervals, merges any {gap_txt} intervals (`cur[0] <= prev[1] + {gap}`), "
            f"keeps merged intervals with `end - start >= {min_width}`, and returns them {order_txt}."
        )
        ret_expr = "list(reversed(out))" if desc_out else "out"
        golden = (
            f"def {fn_name}({param}: list[list[int]]) -> list[list[int]]:\n"
            f"    if not {param}:\n"
            f"        return []\n"
            f"    ordered = sorted({param})\n"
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
        thresh = -100 + (p1 % 201)
        upper = thresh + 5 + (p2 % 81)
        fn_name = rng.choice(("longest_streak", "max_valid_run", "longest_in_range"))
        param = rng.choice(("nums", "values", "readings", "series"))
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[int]) -> int` returning the length of the "
            f"longest contiguous run of elements in `[{thresh}, {upper}]`."
        )
        golden = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    best = 0\n"
            f"    cur = 0\n"
            f"    for x in {param}:\n"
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
        ]
        cases = [_jcase([cast("JsonValue", xs)], _g8(xs)) for xs in s_inputs]
        return "boundary_loops", fn_name, prompt, golden, wrong, cases

    if family == 9:
        lo_v = -80 + (p1 % 161)
        hi_v = lo_v + 4 + (p2 % 71)
        scale = 1 + rng.randrange(9)
        offset = -15 + rng.randrange(31)
        fn_name = rng.choice(("clamp_and_scale", "clip_and_transform", "bound_values"))
        param = rng.choice(("nums", "values", "arr"))
        if offset == 0:
            expr_c = f"min({hi_v}, max({lo_v}, x)) * {scale}"
            expr_w = f"x * {scale}"
            off_txt = ""
        elif offset > 0:
            expr_c = f"min({hi_v}, max({lo_v}, x)) * {scale} + {offset}"
            expr_w = f"x * {scale} + {offset}"
            off_txt = f" and adds `{offset}`"
        else:
            expr_c = f"min({hi_v}, max({lo_v}, x)) * {scale} - {abs(offset)}"
            expr_w = f"x * {scale} - {abs(offset)}"
            off_txt = f" and subtracts `{abs(offset)}`"
        prompt = (
            f"Write a Python function `{fn_name}({param}: list[int]) -> list[int]` that clamps each element "
            f"to the closed interval `[{lo_v}, {hi_v}]`, multiplies the clamped value by `{scale}`{off_txt}."
        )
        golden = f"def {fn_name}({param}: list[int]) -> list[int]:\n    return [{expr_c} for x in {param}]\n"
        wrong = (
            f"def {fn_name}({param}: list[int]) -> list[int]:\n"
            f"    return [{expr_w} for x in {param} if {lo_v} <= x <= {hi_v}]\n"
        )

        def _g9(xs: list[int]) -> list[int]:
            return [min(hi_v, max(lo_v, x)) * scale + offset for x in xs]

        c_inputs = [[], [lo_v - 5, lo_v, (lo_v + hi_v) // 2, hi_v, hi_v + 5], [lo_v - 1, hi_v + 1]]
        cases = [_jcase([cast("JsonValue", xs)], cast("JsonValue", _g9(xs))) for xs in c_inputs]
        return "boundary_loops", fn_name, prompt, golden, wrong, cases

    if family == 10:
        not_found = -(1 + (p1 % 200))
        offset = p2 % 51
        fn_name = rng.choice(("find_sorted", "binary_lookup", "search_sorted"))
        arr_p = rng.choice(("nums", "arr", "values"))
        tgt_p = rng.choice(("target", "key", "goal"))
        ret_hit = f"mid + {offset}" if offset > 0 else "mid"
        wrong = (
            f"def {fn_name}({arr_p}: list[int], {tgt_p}: int) -> int:\n"
            f"    lo, hi = 0, len({arr_p}) - 1\n"
            f"    while lo < hi:\n"
            f"        mid = (lo + hi) // 2\n"
            f"        if {arr_p}[mid] == {tgt_p}:\n"
            f"            return {ret_hit}\n"
            f"        if {arr_p}[mid] < {tgt_p}:\n"
            f"            lo = mid + 1\n"
            f"        else:\n"
            f"            hi = mid - 1\n"
            f"    return {not_found}\n"
        )
        golden = _first_match_solution(fn_name, arr_p, tgt_p, offset, not_found)
        idx_desc = f"`index + {offset}` of `{tgt_p}`" if offset > 0 else f"the index of `{tgt_p}`"
        prompt = (
            f"Fix the bug in the Python function below so `{fn_name}({arr_p}: list[int], {tgt_p}: int) -> int` "
            f"returns {idx_desc} in sorted list `{arr_p}`, or `{not_found}` if not present.\n\n"
            f"```python\n{wrong}```"
        )
        base = -10 + ((p2 // 51) % 25)
        arr = [base, base + 3, base + 7, base + 12, base + 20]
        bs_cases: list[tuple[list[int], int, int]] = [
            ([], base, not_found),
            ([base], base, offset),
            (arr, arr[0], offset),
            (arr, arr[-1], len(arr) - 1 + offset),
            (arr, base + 4, not_found),
            ([base - 1, base, base, base, base + 1], base, 1 + offset),
        ]
        cases = [_jcase([cast("JsonValue", a), t], e) for a, t, e in bs_cases]
        return "debugging", fn_name, prompt, golden, wrong, cases

    # family == 11: debugging init-to-zero bug on max gain / max drop.
    floor_val = p1 % 151
    mult = 1 + (p2 % 30)
    is_gain = rng.randrange(2) == 1
    param = rng.choice(("nums", "prices", "series", "values"))
    if is_gain:
        fn_name = rng.choice(("max_gain", "best_profit", "largest_rise"))
        wrong = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    low = 0\n"
            f"    best = {floor_val}\n"
            f"    for x in {param}:\n"
            f"        if x < low:\n"
            f"            low = x\n"
            f"        elif (x - low) * {mult} > best:\n"
            f"            best = (x - low) * {mult}\n"
            f"    return best\n"
        )
        golden = (
            f"def {fn_name}({param}: list[int]) -> int:\n"
            f"    if not {param}:\n"
            f"        return {floor_val}\n"
            f"    low = {param}[0]\n"
            f"    best = {floor_val}\n"
            f"    for x in {param}[1:]:\n"
            f"        if x < low:\n"
            f"            low = x\n"
            f"        elif (x - low) * {mult} > best:\n"
            f"            best = (x - low) * {mult}\n"
            f"    return best\n"
        )
        prompt = (
            f"Fix the bug in the Python function below so `{fn_name}({param}: list[int]) -> int` returns "
            f"`max({floor_val}, max_{{i < j}} ({param}[j] - {param}[i]) * {mult})` even when all numbers are positive.\n\n"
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

        off = 5 + rng.randrange(12)
        gain_span = floor_val + 4
        mg_inputs = [[], [off], [off, off + 2, off + gain_span], [off + 10, off + 3, off + 9, off + 2]]
        cases = [_jcase([cast("JsonValue", xs)], _g11_gain(xs)) for xs in mg_inputs]
        return "debugging", fn_name, prompt, golden, wrong, cases

    fn_name = rng.choice(("max_drop", "worst_drawdown", "largest_fall"))
    wrong = (
        f"def {fn_name}({param}: list[int]) -> int:\n"
        f"    peak = 0\n"
        f"    best = {floor_val}\n"
        f"    for x in {param}:\n"
        f"        if x > peak:\n"
        f"            peak = x\n"
        f"        elif (peak - x) * {mult} > best:\n"
        f"            best = (peak - x) * {mult}\n"
        f"    return best\n"
    )
    golden = (
        f"def {fn_name}({param}: list[int]) -> int:\n"
        f"    if not {param}:\n"
        f"        return {floor_val}\n"
        f"    peak = {param}[0]\n"
        f"    best = {floor_val}\n"
        f"    for x in {param}[1:]:\n"
        f"        if x > peak:\n"
        f"            peak = x\n"
        f"        elif (peak - x) * {mult} > best:\n"
        f"            best = (peak - x) * {mult}\n"
        f"    return best\n"
    )
    prompt = (
        f"Fix the bug in the Python function below so `{fn_name}({param}: list[int]) -> int` returns "
        f"`max({floor_val}, max_{{i < j}} ({param}[i] - {param}[j]) * {mult})` even when all numbers are negative.\n\n"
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

    off = 5 + rng.randrange(12)
    drop_span = floor_val + 4
    md_inputs = [[], [-off], [-off, -off - drop_span, -off - 2], [-10 - floor_val, -2, -9 - floor_val, -1]]
    cases = [_jcase([cast("JsonValue", xs)], _g11_drop(xs)) for xs in md_inputs]
    return "debugging", fn_name, prompt, golden, wrong, cases


def _build_broad_code_family(  # noqa: PLR0912, PLR0914, PLR0915
    family: int,
    p1: int,
    p2: int,
    rng: random.Random,
    *,
    expanded: bool = False,
    train_simple: bool = False,
) -> tuple[str, str, str, str, str, list[JsonValue]]:
    """Return `(category, fn_name, prompt, golden, wrong, cases)` for one broad Python family."""
    if expanded:
        return _build_broad_code_train_expanded(family, p1, p2, rng)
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
        short_w = letter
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
        if train_simple:
            golden = _first_match_solution(fn_name, "nums", "target", offset, not_found)
            bs_cases.append(([base - 1, base, base, base, base + 1], base, 1 + offset))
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


_BROAD_CLARIFICATIONS = {
    2: "Skip pairs with a non-string key or a non-integer value. Booleans do not count as integers.",
    7: "Here `prev` is the entire current merged interval.",
    10: "Use the first matching index for duplicates.",
    11: "For fewer than two values, return the constant floor in the outer max.",
    13: "Each pair has a string key and an integer value. Use Python string ordering for the keys.",
}


def make_broad_code(
    seed: int,
    *,
    split: TaskSplit = "train",
    family: int | None = None,
    eval_v2: bool = False,
) -> Task:  # noqa: PLR0914
    """Generate a diverse split-partitioned Python coding task across 8 categories (18 families) with unit tests."""
    if family is not None and not 0 <= family < 18:
        raise ValueError(f"Broad code family must be in 0..17, got {family}")
    rng_tag = f"broad_code_{split}" if family is None else f"broad_code_{split}_f{family}"
    rng = _rng_for(rng_tag, seed)
    expanded = split == "train"
    category = ""
    fn_name = ""
    prompt = ""
    golden = ""
    wrong = ""
    cases: list[JsonValue] = []
    canon = ""
    for _ in range(512):
        fam = rng.randrange(18) if family is None else family
        p1 = rng.randint(0, 9999)
        p2 = rng.randint(0, 9999)
        category, fn_name, prompt, golden, wrong, cases = _build_broad_code_family(
            # The original 12..17 have too few distinct prompts to fill both held-out splits.
            fam, p1, p2, rng, expanded=expanded or (eval_v2 and fam >= 12), train_simple=eval_v2
        )
        p_digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).hexdigest()
        canon = f"broad_code:{category}:{fn_name}:{p_digest}"
        if _split_bucket(canon) == split:
            break
    else:  # pragma: no cover - unreachable with 512 draws
        raise RuntimeError(f"Failed to generate broad Python code task for split={split!r}, seed={seed}")

    if (split == "train" or eval_v2) and fam in _BROAD_CLARIFICATIONS:
        # Preserve the pre-clarification split key and the frozen evaluation prompts.
        question, fence, code = prompt.partition("\n\n```python")
        prompt = f"{question} {_BROAD_CLARIFICATIONS[fam]}{fence}{code}"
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


# ---------------------------------------------------------------------------
# Contract-driven Python Code generator (prose / HumanEval-docstring / MBPP-asserts)
# ---------------------------------------------------------------------------

def _format_contract_prompt(  # noqa: PLR0913
    style: ContractCodeStyle,
    *,
    fn_name: str,
    imports_src: str,
    sig_args: str,
    ret_type: str,
    prose_desc: str,
    doc_summary: str,
    cases: Sequence[JsonValue],
) -> str:
    """Format one contract-code prompt as prose (40%), HumanEval docstring (30%), or MBPP asserts (30%)."""
    if style == "prose":
        return f"{prose_desc} Return only the Python solution inside a single ```python``` block."

    preview = [cast("dict[str, JsonValue]", c) for c in cases[:3]]
    if style == "docstring":
        doctest_lines: list[str] = []
        for item in preview:
            args_list = cast("list[JsonValue]", item["args"])
            args_txt = ", ".join(repr(a) for a in args_list)
            doctest_lines.append(f"    >>> {fn_name}({args_txt})")
            doctest_lines.append(f"    {item['expected']!r}")
        imp_block = f"{imports_src}\n\n" if imports_src else ""
        stub = (
            f"{imp_block}def {fn_name}({sig_args}) -> {ret_type}:\n"
            + f'    """{doc_summary}\n\n'
            + "\n".join(doctest_lines)
            + '\n    """\n'
        )
        return (
            "Complete the following Python function. Return only valid Python code inside a single ```python``` block.\n\n"
            f"```python\n{stub}```"
        )

    assert_lines: list[str] = []
    for item in preview:
        args_list = cast("list[JsonValue]", item["args"])
        args_txt = ", ".join(repr(a) for a in args_list)
        assert_lines.append(f"assert {fn_name}({args_txt}) == {item['expected']!r}")
    return (
        f"{prose_desc}\n\n"
        + "Your code should pass these tests:\n"
        + "```python\n"
        + "\n".join(assert_lines)
        + "\n```\n\n"
        + "Return only the Python solution inside a single ```python``` block."
    )


def _contract_canon(fam: int, fn_name: str, sig_args: str, prose: str) -> str:
    digest = hashlib.blake2b(f"{fn_name}|{sig_args}|{prose}".encode("utf-8"), digest_size=8).hexdigest()
    return f"cc{fam}:{digest}"


def _build_contract_code_family_a(  # noqa: PLR0912, PLR0914, PLR0915
    fam: int,
    rng: random.Random,
    *,
    split: TaskSplit,
) -> tuple[str, str, str, str, str, str, str, str, list[JsonValue], str]:
    """Build contract-code families 0..6 (multi-arg arithmetic, math, parsing, regex, running stats, window, matrix)."""
    if fam == 0:
        # Multi-arg arithmetic / number theory: count or sum integers in [lo, hi] (or [lo, hi)) divisible by d1 or d2, excluding excl.
        d1 = rng.randint(2, 13)
        d2 = rng.randint(2, 19)
        while d2 == d1:
            d2 = rng.randint(2, 19)
        d3_cand = rng.randint(3, 17)
        excl = rng.choice((0, d1 + d2, d1 * d2, d3_cand))
        if split == "train" and excl and d1 % excl == d2 % excl == 0:
            # Otherwise every multiple of either divisor is excluded.
            excl = d1 * d2
        incl_hi = bool(rng.getrandbits(1))
        agg_mode = rng.choice(("count", "sum"))
        scale = 1 if agg_mode == "count" else rng.randint(1, 5)
        p_lo, p_hi = rng.choice((("lo", "hi"), ("start", "end"), ("low", "high")))
        fn_name = (
            rng.choice(("count_multiples", "count_divisible", "num_multiples"))
            if agg_mode == "count"
            else rng.choice(("sum_multiples", "total_divisible", "sum_matching_ints"))
        )
        sig_args = f"{p_lo}: int, {p_hi}: int"
        bound_desc = f"`{p_lo} <= x <= {p_hi}`" if incl_hi else f"`{p_lo} <= x < {p_hi}`"
        range_expr = f"range({p_lo}, {p_hi} + 1)" if incl_hi else f"range({p_lo}, {p_hi})"
        empty_cond = f"{p_lo} > {p_hi}" if incl_hi else f"{p_lo} >= {p_hi}"
        excl_txt = f", excluding multiples of `{excl}`" if excl else ""
        cond = f"(x % {d1} == 0 or x % {d2} == 0) and x % {excl} != 0" if excl else f"x % {d1} == 0 or x % {d2} == 0"
        if agg_mode == "count":
            goal_txt = "how many integers `x`"
            doc_act = "Count integers"
            acc_expr = "total += 1"
        else:
            goal_txt = f"the sum of `x * {scale}` over integers `x`" if scale > 1 else "the sum of integers `x`"
            doc_act = f"Sum x * {scale} for integers" if scale > 1 else "Sum integers"
            acc_expr = f"total += x * {scale}" if scale > 1 else "total += x"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` returning {goal_txt} "
            f"with {bound_desc} that are divisible by `{d1}` or `{d2}`{excl_txt} (return `0` if the range is empty)."
        )
        doc = f"{doc_act} satisfying {bound_desc} divisible by {d1} or {d2}{excl_txt}."
        golden = (
            f"def {fn_name}({sig_args}) -> int:\n"
            f"    if {empty_cond}:\n"
            f"        return 0\n"
            f"    total = 0\n"
            f"    for x in {range_expr}:\n"
            f"        if {cond}:\n"
            f"            {acc_expr}\n"
            f"    return total\n"
        )

        def _f0(lo_v: int, hi_v: int) -> int:
            if (lo_v > hi_v) if incl_hi else (lo_v >= hi_v):
                return 0
            stop = hi_v + 1 if incl_hi else hi_v
            vals = [x for x in range(lo_v, stop) if (x % d1 == 0 or x % d2 == 0) and (excl == 0 or x % excl != 0)]
            return len(vals) if agg_mode == "count" else sum(x * scale for x in vals)

        b = rng.randint(-6, 6)
        raw_c = [(1, 20), (b, b + 35), (10, 5), (0, d1 * d2 + 3)]
        cases = [_jcase([lo_v, hi_v], _f0(lo_v, hi_v)) for lo_v, hi_v in raw_c]
        return "multi_arg_div_count", fn_name, "", sig_args, "int", prose, doc, golden, cases, _contract_canon(0, fn_name, sig_args, prose)

    if fam == 1:
        # `import math`: bounded list GCD or LCM with configurable min/max bounds, fallback, and output scale.
        use_lcm = bool(rng.getrandbits(1))
        min_val = rng.randint(1, 35)
        max_val = min_val + rng.randint(15, 110)
        fallback = rng.choice((-1, 0, 1, 2, 10, 100))
        scale_out = rng.randint(1, 5)
        param = rng.choice(("nums", "values", "items"))
        op_name = "lcm" if use_lcm else "gcd"
        fn_name = (
            rng.choice(("list_lcm", "bounded_lcm", "range_lcm"))
            if use_lcm
            else rng.choice(("list_gcd", "bounded_gcd", "range_gcd"))
        )
        sig_args = f"{param}: list[int]"
        scale_txt = f" multiplied by `{scale_out}`" if scale_out > 1 else ""
        ret_expr = f"math.{op_name}(*qual) * {scale_out}" if scale_out > 1 else f"math.{op_name}(*qual)"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` using `math.{op_name}` to return the {op_name.upper()} "
            f"of all integers `x` in `{param}` with `{min_val} <= x <= {max_val}`{scale_txt}, or `{fallback}` if none qualify."
        )
        doc = f"Return {op_name.upper()} of ints in [{min_val}, {max_val}]{scale_txt}, or {fallback} if none."
        golden = (
            "import math\n\n"
            f"def {fn_name}({sig_args}) -> int:\n"
            f"    qual = [x for x in {param} if {min_val} <= x <= {max_val}]\n"
            "    if not qual:\n"
            f"        return {fallback}\n"
            f"    return {ret_expr}\n"
        )

        def _f1(xs: list[int]) -> int:
            qual = [x for x in xs if min_val <= x <= max_val]
            if not qual:
                return fallback
            val = math.lcm(*qual) if use_lcm else math.gcd(*qual)
            return val * scale_out

        g = rng.randint(2, 6)
        m1 = ((min_val + g - 1) // g) * g
        m2 = min(max_val, m1 + g)
        m3 = min(max_val, m1 + 2 * g)
        raw_xs = [[], [min_val - 1, max_val + 1], [m1, m2, m3], [min_val, min_val + 1, max_val + 5]]
        if split == "train":
            # Show an actual aggregate and a distinct single-value result alongside the fallback.
            single = max_val if max_val * scale_out != fallback else min_val
            raw_xs = [[], [single], raw_xs[2], raw_xs[1], raw_xs[3]]
        cases = [_jcase([cast("JsonValue", xs)], _f1(xs)) for xs in raw_xs]
        return "math_gcd_lcm", fn_name, "import math", sig_args, "int", prose, doc, golden, cases, _contract_canon(1, fn_name, sig_args, prose)

    if fam == 2:
        # String parsing / normalization: parse `k<kv_sep>v` pairs separated by `item_sep` with threshold & aggregation.
        item_sep = rng.choice((";", ",", "|", "/", "&"))
        kv_sep = rng.choice(("=", ":", "->"))
        thresh = rng.randint(-30, 60)
        cmp_op = rng.choice((">=", ">", "<="))
        agg = rng.choice(("sum", "count", "max"))
        mult = rng.randint(1, 5) if agg == "sum" else 1
        param = rng.choice(("raw", "text", "record"))
        fn_name = (
            rng.choice(("sum_kv_records", "total_kv_values", "aggregate_kv"))
            if agg == "sum"
            else (rng.choice(("count_kv_records", "count_matching_kv")) if agg == "count" else rng.choice(("max_kv_value", "peak_kv_value")))
        )
        sig_args = f"{param}: str"
        if agg == "sum":
            agg_desc = f"returns the sum of `value * {mult}`" if mult > 1 else "returns the sum of values"
            init_code = "    total = 0\n"
            upd_code = f"            total += val * {mult}\n" if mult > 1 else "            total += val\n"
            ret_code = "    return total\n"
        elif agg == "count":
            agg_desc = "returns the count of qualifying pairs"
            init_code = "    total = 0\n"
            upd_code = "            total += 1\n"
            ret_code = "    return total\n"
        else:
            agg_desc = "returns the maximum qualifying value (or `0` if none qualify)"
            init_code = "    vals: list[int] = []\n"
            upd_code = "            vals.append(val)\n"
            ret_code = "    return max(vals) if vals else 0\n"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` that splits `{param}` on `{item_sep}`, "
            f"parses each `key{kv_sep}value` token (strip spaces and skip missing separators or values rejected by `int`), "
            f"keeps integer values satisfying `value {cmp_op} {thresh}`, and {agg_desc}."
        )
        doc = (
            f"Split {param} by '{item_sep}', skipping missing '{kv_sep}' separators and values rejected by int. "
            f"Keep key{kv_sep}int pairs with value {cmp_op} {thresh}. The function {agg_desc}."
        )
        golden = (
            f"def {fn_name}({sig_args}) -> int:\n"
            f"{init_code}"
            f"    for part in {param}.split({item_sep!r}):\n"
            "        part = part.strip()\n"
            f"        if {kv_sep!r} not in part:\n"
            "            continue\n"
            f"        _, val_s = part.split({kv_sep!r}, 1)\n"
            "        try:\n"
            "            val = int(val_s.strip())\n"
            "        except ValueError:\n"
            "            continue\n"
            f"        if val {cmp_op} {thresh}:\n"
            f"{upd_code}"
            f"{ret_code}"
        )

        def _aggregate_values(*numbers: int) -> int:
            # The oracle receives known numeric inputs, independent of the generated parser.
            vals = [v for v in numbers if {">=": v >= thresh, ">": v > thresh, "<=": v <= thresh}[cmp_op]]
            if agg == "sum":
                return sum(v * mult for v in vals)
            if agg == "count":
                return len(vals)
            return max(vals) if vals else 0

        s1 = f"a{kv_sep}{thresh}{item_sep} b{kv_sep}{thresh - 3}{item_sep} c{kv_sep}{thresh + 7}"
        s2 = f"x{kv_sep}{thresh + 1}{item_sep} badtoken{item_sep} z{kv_sep}word{item_sep} y{kv_sep}{thresh - 1}"
        s3 = f"empty{kv_sep}{item_sep} a{kv_sep} +9 {item_sep} b{kv_sep} -17{item_sep} c{kv_sep}3.5"
        cases = [
            _jcase([""], 0),
            _jcase([s1], _aggregate_values(thresh, thresh - 3, thresh + 7)),
            _jcase([s2], _aggregate_values(thresh + 1, thresh - 1)),
            _jcase([s3], _aggregate_values(9, -17)),
        ]
        canon = _contract_canon(2, fn_name, sig_args, prose)
        if split == "train":
            rule = f" Split each token at the first `{kv_sep}`. The key may be empty."
            prose += rule
            doc += rule
        return "kv_string_parse", fn_name, "", sig_args, "int", prose, doc, golden, cases, canon

    if fam == 3:
        # `import re`: extract signed/unsigned integers in [lo_v, hi_v] and aggregate.
        allow_neg = bool(rng.getrandbits(1))
        lo_v = rng.randint(-25, 35) if allow_neg else rng.randint(1, 35)
        hi_v = lo_v + rng.randint(10, 90)
        agg = rng.choice(("sum", "count", "sorted_unique"))
        param = rng.choice(("text", "raw", "line"))
        pat = r"-?\d+" if allow_neg else r"\d+"
        kind_txt = "signed" if allow_neg else "unsigned"
        sig_args = f"{param}: str"
        if agg == "sum":
            fn_name = rng.choice(("sum_extracted_ints", "sum_bounded_ints", "total_regex_ints"))
            ret_t = "int"
            goal_txt = f"return the sum of extracted integers in `[{lo_v}, {hi_v}]`"
            body_l = f"    return sum(n for n in nums if {lo_v} <= n <= {hi_v})\n"
        elif agg == "count":
            fn_name = rng.choice(("count_extracted_ints", "count_bounded_ints", "num_regex_ints"))
            ret_t = "int"
            goal_txt = f"return how many extracted integers lie in `[{lo_v}, {hi_v}]`"
            body_l = f"    return sum(1 for n in nums if {lo_v} <= n <= {hi_v})\n"
        else:
            fn_name = rng.choice(("unique_extracted_ints", "sorted_bounded_ints", "extract_unique_ints"))
            ret_t = "list[int]"
            goal_txt = f"return the sorted distinct extracted integers in `[{lo_v}, {hi_v}]`"
            body_l = f"    return sorted({{n for n in nums if {lo_v} <= n <= {hi_v}}})\n"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> {ret_t}` using `re` to extract all {kind_txt} integers "
            f"from `{param}` and {goal_txt}."
        )
        doc = f"Extract all {kind_txt} integers from {param} and {goal_txt}."
        # A matched decimal can exceed Python's int(string) limit, even when
        # thousands of leading zeroes leave an in-range value. Accumulate only
        # until the magnitude cannot possibly satisfy the inclusive bounds.
        append_value = "-n if token.startswith('-') else n" if allow_neg else "n"
        golden = (
            "import re\n\n"
            f"def {fn_name}({sig_args}) -> {ret_t}:\n"
            "    nums = []\n"
            f"    for token in re.findall(r'{pat}', {param}):\n"
            "        n = 0\n"
            "        for digit in token.lstrip('-'):\n"
            "            n = 10 * n + int(digit)\n"
            f"            if n > {max(abs(lo_v), abs(hi_v))}:\n"
            "                break\n"
            "        else:\n"
            f"            nums.append({append_value})\n"
            f"{body_l}"
        )

        def _f3(s: str) -> JsonValue:
            xs = [int(m.group(0)) for m in re.finditer(pat, s) if lo_v <= int(m.group(0)) <= hi_v]
            if agg == "sum":
                return sum(xs)
            if agg == "count":
                return len(xs)
            return cast("JsonValue", sorted(set(xs)))

        raw_t = [
            "no digits here",
            f"id={lo_v - 3}, ok={lo_v}, bonus={hi_v}, over={hi_v + 9}",
            f"delta {-abs(lo_v) - 4} gain {lo_v + 5} dup {lo_v + 5} end {lo_v + 1}",
        ]
        cases = [_jcase([t], _f3(t)) for t in raw_t]
        canon = _contract_canon(3, fn_name, sig_args, prose)
        if split == "train":
            rule = " Match maximal runs of Unicode decimal digits even inside words or decimal numbers."
            rule += " Include an immediately preceding ASCII minus sign." if allow_neg else " Ignore all signs."
            prose += rule
            doc += rule
        return "regex_int_extract", fn_name, "import re", sig_args, ret_t, prose, doc, golden, cases, canon

    if fam == 4:
        # Running balance / accumulation threshold crossing with configurable comparator, per-step bias, index offset, and fallback.
        op_s = rng.choice(("<", "<=", ">", ">="))
        step_offset = rng.randint(0, 12)
        not_found = -rng.randint(1, 25)
        step_bias = rng.randint(-5, 5)
        p_st, p_ds, p_lim = rng.choice((("start", "deltas", "limit"), ("initial", "changes", "threshold"), ("balance", "steps", "target")))
        fn_name = (
            rng.choice(("first_below_limit", "crossing_index", "find_limit_breach"))
            if op_s in {"<", "<="}
            else rng.choice(("first_above_limit", "reach_threshold", "find_target_step"))
        )
        sig_args = f"{p_st}: int, {p_ds}: list[int], {p_lim}: int"
        bias_txt = (
            ""
            if step_bias == 0
            else (f" plus a fixed per-step adjustment of `+{step_bias}`" if step_bias > 0 else f" plus a fixed per-step adjustment of `{step_bias}`")
        )
        upd_line = f"        bal += d + {step_bias}\n" if step_bias > 0 else (f"        bal += d - {abs(step_bias)}\n" if step_bias < 0 else "        bal += d\n")
        ret_hit = f"idx + {step_offset}" if step_offset > 0 else "idx"
        idx_txt = f"`index + {step_offset}`" if step_offset > 0 else "0-based index"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` that applies each change in `{p_ds}`{bias_txt} "
            f"to `{p_st}` in order and returns the first {idx_txt} where the running balance is `{op_s} {p_lim}`, "
            f"or `{not_found}` if it never crosses."
        )
        doc = f"Apply {p_ds}{bias_txt} to {p_st}; return first {idx_txt} where balance {op_s} {p_lim}, else {not_found}."
        golden = (
            f"def {fn_name}({sig_args}) -> int:\n"
            f"    bal = {p_st}\n"
            f"    for idx, d in enumerate({p_ds}):\n"
            f"{upd_line}"
            f"        if bal {op_s} {p_lim}:\n"
            f"            return {ret_hit}\n"
            f"    return {not_found}\n"
        )

        def _f4(st: int, ds: list[int], lim: int) -> int:
            bal = st
            for idx, d in enumerate(ds):
                bal += d + step_bias
                hit = (
                    (bal < lim)
                    if op_s == "<"
                    else ((bal <= lim) if op_s == "<=" else ((bal > lim) if op_s == ">" else (bal >= lim)))
                )
                if hit:
                    return idx + step_offset
            return not_found

        base_s = rng.randint(5, 25)
        lim_v = rng.randint(-5, 5)
        if op_s in {"<", "<="}:
            raw_4: list[tuple[int, list[int], int]] = [
                (base_s, [], lim_v),
                (base_s, [-3 - step_bias, -(base_s - lim_v - 3) - step_bias, -2 - step_bias], lim_v),
                (base_s, [2 - step_bias, 3 - step_bias, -1 - step_bias], lim_v),
                (lim_v + 2, [-2 - step_bias, -1 - step_bias], lim_v),
            ]
        else:
            raw_4 = [
                (lim_v - 10, [], lim_v),
                (lim_v - 10, [4 - step_bias, 6 - step_bias, 3 - step_bias], lim_v),
                (lim_v - 10, [1 - step_bias, 2 - step_bias], lim_v),
                (lim_v - 2, [2 - step_bias, 1 - step_bias], lim_v),
            ]
        cases = [_jcase([st, cast("JsonValue", ds), lim], _f4(st, ds, lim)) for st, ds, lim in raw_4]
        canon = _contract_canon(4, fn_name, sig_args, prose)
        if split == "train":
            doc = (
                f"Starting at {p_st}, apply each change in {p_ds}{bias_txt}. "
                f"Test the balance after each update, using zero-based indices. "
                f"Return {idx_txt if step_offset else 'the index'} for the first update with balance {op_s} {p_lim}, "
                f"or {not_found} if none."
            )
            prose = f"Write a Python function `{fn_name}({sig_args}) -> int`. {doc}"
        return "running_balance_cross", fn_name, "", sig_args, "int", prose, doc, golden, cases, canon

    if fam == 5:
        # Rolling window stats with stride, bias, and optional lower filter.
        stat_mode = rng.choice(("max", "min", "sum", "range", "floor_avg"))
        stride = rng.randint(1, 4)
        bias = rng.randint(-10, 10)
        use_min_out = bool(rng.getrandbits(1))
        min_out = rng.randint(-25, 25) if use_min_out else None
        p_arr, p_k = rng.choice((("nums", "k"), ("values", "size"), ("arr", "win")))
        fn_name = f"rolling_{stat_mode}" if stride == 1 else f"strided_{stat_mode}"
        sig_args = f"{p_arr}: list[int], {p_k}: int"
        stat_expr = {
            "max": "max(w)",
            "min": "min(w)",
            "sum": "sum(w)",
            "range": "max(w) - min(w)",
            "floor_avg": f"sum(w) // {p_k}",
        }[stat_mode]
        stat_desc = {
            "max": "`max`",
            "min": "`min`",
            "sum": "`sum`",
            "range": "spread (`max - min`)",
            "floor_avg": f"integer floor average (`sum // {p_k}`)",
        }[stat_mode]
        val_expr = f"{stat_expr} + {bias}" if bias > 0 else (f"{stat_expr} - {abs(bias)}" if bias < 0 else stat_expr)
        bias_txt = "" if bias == 0 else (f" plus `{bias}`" if bias > 0 else f" minus `{abs(bias)}`")
        stride_txt = f" stepping by stride `{stride}`" if stride > 1 else ""
        filt_txt = f", keeping only results `>= {min_out}`" if min_out is not None else ""
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> list[int]` returning the {stat_desc}{bias_txt} "
            f"for each contiguous window of length `{p_k}`{stride_txt}{filt_txt} "
            f"(return `[]` if `{p_k} <= 0` or `{p_k} > len({p_arr})`)."
        )
        doc = f"Compute rolling {stat_mode}{bias_txt} over length-{p_k} windows (stride {stride}){filt_txt}."
        if split == "train":
            doc = (
                f"Compute the {stat_desc}{bias_txt} over length-{p_k} windows (stride {stride}){filt_txt}. "
                f"Return [] for {p_k} <= 0 or {p_k} > len({p_arr})."
            )
        append_block = (
            f"        if val >= {min_out}:\n            out.append(val)\n"
            if min_out is not None
            else "        out.append(val)\n"
        )
        golden = (
            f"def {fn_name}({sig_args}) -> list[int]:\n"
            f"    if {p_k} <= 0 or {p_k} > len({p_arr}):\n"
            "        return []\n"
            "    out: list[int] = []\n"
            f"    for i in range(0, len({p_arr}) - {p_k} + 1, {stride}):\n"
            f"        w = {p_arr}[i : i + {p_k}]\n"
            f"        val = {val_expr}\n"
            f"{append_block}"
            "    return out\n"
        )

        def _f5(xs: list[int], k: int) -> list[int]:
            if k <= 0 or k > len(xs):
                return []
            out: list[int] = []
            for i in range(0, len(xs) - k + 1, stride):
                w = xs[i : i + k]
                raw = (
                    max(w)
                    if stat_mode == "max"
                    else (min(w) if stat_mode == "min" else (sum(w) if stat_mode == "sum" else (max(w) - min(w) if stat_mode == "range" else sum(w) // k)))
                )
                val = raw + bias
                if min_out is None or val >= min_out:
                    out.append(val)
            return out

        k_v = rng.randint(2, 4)
        arr = [rng.randint(-8, 14) for _ in range(k_v + stride * 2 + 2)]
        raw_5: list[tuple[list[int], int]] = [([], 2), ([1, 2], 3), (arr, k_v), (arr, 1)]
        if split == "train":
            # Include a complete window that survives both bias and threshold.
            high = max(1, (min_out or 0) - bias)
            example = [0, high] if stat_mode == "range" else [high, high + 1]
            raw_5 = [([], 2), (example, 2), (arr, k_v), ([1, 2], 3), (arr, 1)]
        cases = [_jcase([cast("JsonValue", xs), k], cast("JsonValue", _f5(xs, k))) for xs, k in raw_5]
        return "rolling_window_stat", fn_name, "", sig_args, "list[int]", prose, doc, golden, cases, _contract_canon(5, fn_name, sig_args, prose)

    # fam == 6: Nested list / matrix transforms with scale, offset, and threshold filtering.
    mat_mode = rng.choice(("col_sums", "row_maxes", "row_mins", "row_sums", "transpose"))
    scale = rng.randint(1, 7)
    offset = rng.randint(-15, 25)
    min_cell = rng.randint(-12, 12)
    param = rng.choice(("grid", "matrix", "rows"))
    sig_args = f"{param}: list[list[int]]"
    aff_txt = (
        f"transformed as `val * {scale} + {offset}`"
        if offset > 0
        else (f"transformed as `val * {scale} - {abs(offset)}`" if offset < 0 else (f"multiplied by `{scale}`" if scale > 1 else "unchanged"))
    )

    def _aff_py(expr: str) -> str:
        base_e = f"({expr}) * {scale}" if scale > 1 else expr
        if offset > 0:
            return f"{base_e} + {offset}"
        if offset < 0:
            return f"{base_e} - {abs(offset)}"
        return base_e

    if mat_mode == "col_sums":
        fn_name = rng.choice(("column_sums", "col_totals", "sum_columns"))
        ret_t = "list[int]"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> list[int]` returning, for each column of rectangular "
            f"matrix `{param}`, the sum of entries `>= {min_cell}` in that column, {aff_txt} "
            f"(return `[]` if `{param}` or its first row is empty)."
        )
        doc = f"For each column, sum cells >= {min_cell} and return each total {aff_txt}."
        if split == "train":
            doc += f" Assume {param} is rectangular. Return [] for no rows or columns."
        golden = (
            f"def {fn_name}({sig_args}) -> list[int]:\n"
            f"    if not {param} or not {param}[0]:\n"
            "        return []\n"
            f"    cols = len({param}[0])\n"
            "    out: list[int] = []\n"
            "    for c in range(cols):\n"
            f"        s = sum(row[c] for row in {param} if row[c] >= {min_cell})\n"
            f"        out.append({_aff_py('s')})\n"
            "    return out\n"
        )
        g1 = [[rng.randint(min_cell - 4, min_cell + 10) for _ in range(3)] for _ in range(2)]
        g2 = [[rng.randint(min_cell - 2, min_cell + 9) for _ in range(2)] for _ in range(3)]
        raw_m: list[list[list[int]]] = [[], [[]], g1, g2]
        cases = [
            _jcase(
                [cast("JsonValue", g)],
                cast("JsonValue", [] if not g or not g[0] else [sum(r[c] for r in g if r[c] >= min_cell) * scale + offset for c in range(len(g[0]))]),
            )
            for g in raw_m
        ]
    elif mat_mode in {"row_maxes", "row_mins", "row_sums"}:
        op_py = "max" if mat_mode == "row_maxes" else ("min" if mat_mode == "row_mins" else "sum")
        fn_name = rng.choice(
            {
                "row_maxes": ("row_maxima", "row_peaks", "max_per_row"),
                "row_mins": ("row_minima", "row_lows", "min_per_row"),
                "row_sums": ("row_totals", "sum_rows", "row_sums"),
            }[mat_mode]
        )
        ret_t = "list[int]"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> list[int]` that filters each row of `{param}` to "
            f"entries `>= {min_cell}`, skips rows with no qualifying entries, and returns `{op_py}` of each "
            f"qualifying row {aff_txt}."
        )
        doc = f"Keep cells >= {min_cell} per row, skip empty results, and return {op_py} {aff_txt}."
        golden = (
            f"def {fn_name}({sig_args}) -> list[int]:\n"
            "    out: list[int] = []\n"
            f"    for row in {param}:\n"
            f"        qual = [x for x in row if x >= {min_cell}]\n"
            "        if qual:\n"
            f"            val = {op_py}(qual)\n"
            f"            out.append({_aff_py('val')})\n"
            "    return out\n"
        )
        g1 = [[rng.randint(min_cell - 4, min_cell + 10) for _ in range(3)] for _ in range(2)]
        g2 = [[], [min_cell - 3, min_cell - 1], [min_cell, min_cell + 6]]
        raw_m = [[], g1, g2]

        def _row_ref(g: list[list[int]]) -> list[int]:
            res: list[int] = []
            for row in g:
                q = [x for x in row if x >= min_cell]
                if q:
                    v = max(q) if op_py == "max" else (min(q) if op_py == "min" else sum(q))
                    res.append(v * scale + offset)
            return res

        cases = [_jcase([cast("JsonValue", g)], cast("JsonValue", _row_ref(g))) for g in raw_m]
    else:
        fn_name = rng.choice(("transpose_grid", "transpose_scaled", "flip_matrix"))
        ret_t = "list[list[int]]"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> list[list[int]]` returning the transpose of "
            f"rectangular matrix `{param}` with every cell clamped below at `{min_cell}` (`max(x, {min_cell})`) "
            f"and {aff_txt} (return `[]` for empty input)."
        )
        doc = f"Return transposed {param} with cells clamped to >= {min_cell} and {aff_txt}."
        if split == "train":
            doc += f" Assume {param} is rectangular. Return [] for no rows or columns."
        cell_e = _aff_py(f"max(row[c], {min_cell})")
        golden = (
            f"def {fn_name}({sig_args}) -> list[list[int]]:\n"
            f"    if not {param} or not {param}[0]:\n"
            "        return []\n"
            f"    return [[{cell_e} for row in {param}] for c in range(len({param}[0]))]\n"
        )
        g1 = [[rng.randint(min_cell - 4, min_cell + 9) for _ in range(3)] for _ in range(2)]
        g2 = [[rng.randint(min_cell - 3, min_cell + 7) for _ in range(2)] for _ in range(3)]
        raw_m = [[], g1, g2]
        cases = [
            _jcase(
                [cast("JsonValue", g)],
                cast("JsonValue", [] if not g or not g[0] else [[max(r[c], min_cell) * scale + offset for r in g] for c in range(len(g[0]))]),
            )
            for g in raw_m
        ]
    return "matrix_transform", fn_name, "", sig_args, ret_t, prose, doc, golden, cases, _contract_canon(6, fn_name, sig_args, prose)


def _build_contract_code_family_b(  # noqa: PLR0912, PLR0914, PLR0915
    fam: int,
    rng: random.Random,
    *,
    split: TaskSplit,
) -> tuple[str, str, str, str, str, str, str, str, list[JsonValue], str]:
    """Build contract-code families 7..14 (Counter, defaultdict, bisect, itertools, intervals, stack, base, intersperse)."""
    if fam == 7:
        # `from collections import Counter`: frequent items with length bound, cap, case fold, and ordering knobs.
        case_fold = bool(rng.getrandbits(1))
        min_wlen = rng.randint(1, 6)
        max_out = rng.randint(1, 10)
        count_asc = bool(rng.getrandbits(1))
        strip_p = bool(rng.getrandbits(1))
        p_it, p_mc = rng.choice((("items", "min_count"), ("words", "threshold"), ("tokens", "min_freq")))
        fn_name = rng.choice(("frequent_items", "top_repeated", "filter_frequent", "rank_frequent"))
        sig_args = f"{p_it}: list[str], {p_mc}: int"
        norm_steps: list[str] = []
        if strip_p:
            norm_steps.append("stripping `.,!?`")
        if case_fold:
            norm_steps.append("lowercasing")
        norm_txt = f" ({' and '.join(norm_steps)})" if norm_steps else ""
        ord_txt = "ascending count then alphabetically" if count_asc else "descending count then alphabetically"
        key_expr = "(kv[1], kv[0])" if count_asc else "(-kv[1], kv[0])"
        norm_expr = "x.strip('.,!?').lower()" if (strip_p and case_fold) else ("x.strip('.,!?')" if strip_p else ("x.lower()" if case_fold else "x"))
        # Preserve the existing split assignment when clarifying the rendered contract.
        split_prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> list[str]` using `collections.Counter` to normalize "
            f"each string in `{p_it}`{norm_txt}, keep strings of length `>= {min_wlen}` appearing at least "
            f"`{p_mc}` times, sort by {ord_txt}, and return up to `{max_out}` results."
        )
        if norm_steps:
            transform = "Strip leading and trailing `.,!?`" if strip_p else "Lowercase each string"
            if strip_p and case_fold:
                transform += " then lowercase each string"
            cleaning = f"[w for x in {p_it} if len(w := {norm_expr}) >= {min_wlen}]"
        else:
            transform = "Use each string unchanged, including case and punctuation"
            cleaning = f"[x for x in {p_it} if len(x) >= {min_wlen}]"
        doc = (
            f"{transform}. Count strings of length >= {min_wlen} in {p_it}. Return distinct strings with "
            f"count >= {p_mc}, sorted by {ord_txt}, limited to the first {max_out}."
        )
        prose = f"Write a Python function `{fn_name}({sig_args}) -> list[str]` using `collections.Counter`. {doc}"
        golden = (
            "from collections import Counter\n\n"
            f"def {fn_name}({sig_args}) -> list[str]:\n"
            f"    cleaned = {cleaning}\n"
            "    counts = Counter(cleaned)\n"
            f"    ranked = sorted(((k, v) for k, v in counts.items() if v >= {p_mc}), key=lambda kv: {key_expr})\n"
            f"    return [k for k, _ in ranked[:{max_out}]]\n"
        )

        def _f7(ws: list[str], mc: int) -> list[str]:
            cnts: dict[str, int] = {}
            for x in ws:
                w = x.strip(".,!?") if strip_p else x
                if case_fold:
                    w = w.lower()
                if len(w) >= min_wlen:
                    cnts[w] = cnts.get(w, 0) + 1
            ranked = sorted(((k, v) for k, v in cnts.items() if v >= mc), key=lambda kv: (kv[1], kv[0]) if count_asc else (-kv[1], kv[0]))
            return [k for k, _ in ranked[:max_out]]

        w_pool = rng.sample(("cedar", "birch", "maple", "alder", "aspen", "larch", "spruce"), 4)
        mc_v = rng.randint(2, 3)
        raw_7: list[tuple[list[str], int]] = [
            ([], mc_v),
            (["!Spruce?"] * 2 + ["spruce", "a"], 2),
            (["spruce", "SPRUCE", "spruce!", "a"], 2),
            ([w_pool[0]] * mc_v + [w_pool[1]] * (mc_v + 1) + [w_pool[2]] * mc_v + [w_pool[3]], mc_v),
        ]
        cases = [_jcase([cast("JsonValue", ws), mc], cast("JsonValue", _f7(ws, mc))) for ws, mc in raw_7]
        return "counter_freq_filter", fn_name, "from collections import Counter", sig_args, "list[str]", prose, doc, golden, cases, _contract_canon(7, fn_name, sig_args, split_prose)

    if fam == 8:
        # `from collections import defaultdict`: group normalized words by first/last char or length with range and ordering.
        min_len = rng.randint(1, 7)
        max_len = min_len + rng.randint(2, 12)
        key_mode = rng.choice(("first", "last"))
        dedupe = bool(rng.getrandbits(1))
        rev_items = bool(rng.getrandbits(1))
        upper_c = bool(rng.getrandbits(1))
        param = rng.choice(("words", "tokens", "items"))
        fn_name = (
            rng.choice(("group_by_initial", "bucket_by_first", "index_by_prefix"))
            if key_mode == "first"
            else rng.choice(("group_by_ending", "bucket_by_last", "index_by_suffix"))
        )
        sig_args = f"{param}: list[str]"
        case_w = "uppercases" if upper_c else "lowercases"
        case_m = "upper" if upper_c else "lower"
        key_desc = "first character" if key_mode == "first" else "last character"
        key_idx = "0" if key_mode == "first" else "-1"
        uniq_w = "unique " if dedupe else ""
        ord_w = "reverse-alphabetically" if rev_items else "alphabetically"
        sort_call = "sorted(v, reverse=True)" if rev_items else "sorted(v)"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> dict[str, list[str]]` using `collections.defaultdict` "
            f"that {case_w} strings in `{param}`, keeps those with length in `[{min_len}, {max_len}]`, groups {uniq_w}words "
            f"by their {key_desc}, and sorts each group's list {ord_w} (keys sorted ascending)."
        )
        doc = f"Group {uniq_w}{case_m} words of len in [{min_len}, {max_len}] by {key_desc}, sorted {ord_w}."
        if split == "train":
            doc = (
                f"Convert each word to {case_m}case. Keep lengths in [{min_len}, {max_len}] "
                f"and group {uniq_w}words by {key_desc}. "
                f"Sort each list {ord_w} and return the keys in ascending order."
            )
        if dedupe:
            golden = (
                "from collections import defaultdict\n\n"
                f"def {fn_name}({sig_args}) -> dict[str, list[str]]:\n"
                "    groups: defaultdict[str, set[str]] = defaultdict(set)\n"
                f"    for w in {param}:\n"
                f"        nw = w.{case_m}()\n"
                f"        if {min_len} <= len(nw) <= {max_len}:\n"
                f"            groups[nw[{key_idx}]].add(nw)\n"
                f"    return {{k: {sort_call} for k, v in sorted(groups.items())}}\n"
            )
        else:
            golden = (
                "from collections import defaultdict\n\n"
                f"def {fn_name}({sig_args}) -> dict[str, list[str]]:\n"
                "    groups: defaultdict[str, list[str]] = defaultdict(list)\n"
                f"    for w in {param}:\n"
                f"        nw = w.{case_m}()\n"
                f"        if {min_len} <= len(nw) <= {max_len}:\n"
                f"            groups[nw[{key_idx}]].append(nw)\n"
                f"    return {{k: {sort_call} for k, v in sorted(groups.items())}}\n"
            )

        def _f8(ws: list[str]) -> dict[str, JsonValue]:
            gs: dict[str, list[str]] = {}
            for w in ws:
                nw = w.upper() if upper_c else w.lower()
                if min_len <= len(nw) <= max_len:
                    k = nw[0] if key_mode == "first" else nw[-1]
                    gs.setdefault(k, []).append(nw)
            return {
                k: cast("JsonValue", sorted(set(v) if dedupe else v, reverse=rev_items))
                for k, v in sorted(gs.items())
            }

        raw_8 = [
            [],
            ["a", "ant", "Apple", "apricot", "ant", "bear", "birch"],
            ["Cedar", "clay", "oak", "olive", "c", "cypress"],
        ]
        cases = [_jcase([cast("JsonValue", ws)], _f8(ws)) for ws in raw_8]
        return "defaultdict_group", fn_name, "from collections import defaultdict", sig_args, "dict[str, list[str]]", prose, doc, golden, cases, _contract_canon(8, fn_name, sig_args, prose)

    if fam == 9:
        # `import bisect`: count elements in sorted list within shifted open/closed/half-open interval, scaled by weight.
        lo_inc = bool(rng.getrandbits(1))
        hi_inc = bool(rng.getrandbits(1))
        lo_shift = rng.randint(-12, 12)
        hi_shift = rng.randint(-12, 12)
        weight = rng.randint(1, 6)
        p_arr, p_lo, p_hi = rng.choice((("nums", "lo", "hi"), ("arr", "low", "high"), ("values", "left", "right")))
        fn_name = rng.choice(("count_in_sorted_range", "sorted_interval_count", "bisect_window_count"))
        sig_args = f"{p_arr}: list[int], {p_lo}: int, {p_hi}: int"
        lo_expr = f"{p_lo} + {lo_shift}" if lo_shift > 0 else (f"{p_lo} - {abs(lo_shift)}" if lo_shift < 0 else p_lo)
        hi_expr = f"{p_hi} + {hi_shift}" if hi_shift > 0 else (f"{p_hi} - {abs(hi_shift)}" if hi_shift < 0 else p_hi)
        lo_op = "<=" if lo_inc else "<"
        hi_op = "<=" if hi_inc else "<"
        b_desc = f"`({lo_expr}) {lo_op} x {hi_op} ({hi_expr})`"
        w_txt = f" multiplied by `{weight}`" if weight > 1 else ""
        left_fn = "bisect_left" if lo_inc else "bisect_right"
        right_fn = "bisect_right" if hi_inc else "bisect_left"
        ret_e = f"max(0, right_i - left_i) * {weight}" if weight > 1 else "max(0, right_i - left_i)"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` using `bisect` to count how many elements `x` "
            f"in ascending sorted `{p_arr}` satisfy {b_desc}, returning that count{w_txt}."
        )
        doc = f"Count elements in sorted {p_arr} satisfying {b_desc} using bisect{w_txt}."
        if split == "train":
            doc = f"Use bisect to count elements in ascending {p_arr} satisfying {b_desc}. Return the count{w_txt}."
        golden = (
            "import bisect\n\n"
            f"def {fn_name}({sig_args}) -> int:\n"
            f"    low_b = {lo_expr}\n"
            f"    high_b = {hi_expr}\n"
            f"    left_i = bisect.{left_fn}({p_arr}, low_b)\n"
            f"    right_i = bisect.{right_fn}({p_arr}, high_b)\n"
            f"    return {ret_e}\n"
        )

        def _f9(xs: list[int], lo_a: int, hi_a: int) -> int:
            lb = lo_a + lo_shift
            hb = hi_a + hi_shift
            cnt = sum(1 for x in xs if (lb <= x if lo_inc else lb < x) and (x <= hb if hi_inc else x < hb))
            return cnt * weight

        b0 = rng.randint(-5, 10)
        s_arr = sorted([b0, b0 + 2, b0 + 2, b0 + 5, b0 + 8, b0 + 12, b0 + 16])
        raw_9: list[tuple[list[int], int, int]] = [
            ([], b0, b0 + 5),
            (s_arr, b0 + 2 - lo_shift, b0 + 8 - hi_shift),
            (s_arr, b0 + 14 - lo_shift, b0 + 2 - hi_shift),
            (s_arr, b0 - lo_shift, b0 + 16 - hi_shift),
        ]
        cases = [_jcase([cast("JsonValue", xs), la, ha], _f9(xs, la, ha)) for xs, la, ha in raw_9]
        return "bisect_range_count", fn_name, "import bisect", sig_args, "int", prose, doc, golden, cases, _contract_canon(9, fn_name, sig_args, prose)

    if fam == 10:
        # `from itertools import combinations`: count pairs or triples among filtered elements matching relation & optional modulus.
        r_size = rng.choice((2, 3))
        op_s = rng.choice(("==", "<=", ">=", "<", ">"))
        min_elem = rng.randint(-15, 20)
        mod_check = rng.choice((0, 2, 3, 4, 5))
        p_arr, p_tgt = rng.choice((("nums", "target"), ("values", "goal"), ("items", "limit")))
        fn_name = rng.choice(("count_tuple_sums", "count_comb_sums", "matching_comb_count"))
        sig_args = f"{p_arr}: list[int], {p_tgt}: int"
        kind_w = "pairs" if r_size == 2 else "triples"
        mod_txt = f" and divisible by `{mod_check}`" if mod_check else ""
        cond_py = f"s {op_s} {p_tgt} and s % {mod_check} == 0" if mod_check else f"s {op_s} {p_tgt}"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` using `itertools.combinations` that first "
            f"keeps elements `>= {min_elem}` from `{p_arr}` and returns the number of index {kind_w} whose sum `s` "
            f"satisfies `s {op_s} {p_tgt}`{mod_txt}."
        )
        doc = f"Filter {p_arr} to >= {min_elem} and count {r_size}-combinations with sum {op_s} {p_tgt}{mod_txt}."
        if split == "train":
            doc += " Count combinations of positions, even when values repeat."
        golden = (
            "from itertools import combinations\n\n"
            f"def {fn_name}({sig_args}) -> int:\n"
            f"    filt = [x for x in {p_arr} if x >= {min_elem}]\n"
            "    total = 0\n"
            f"    for comb in combinations(filt, {r_size}):\n"
            "        s = sum(comb)\n"
            f"        if {cond_py}:\n"
            "            total += 1\n"
            "    return total\n"
        )

        def _f10(xs: list[int], tgt: int) -> int:
            filt = [x for x in xs if x >= min_elem]
            n = len(filt)
            tot = 0
            if r_size == 2:
                sums = [filt[i] + filt[j] for i in range(n) for j in range(i + 1, n)]
            else:
                sums = [filt[i] + filt[j] + filt[k] for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)]
            for s in sums:
                ok = (s == tgt) if op_s == "==" else ((s <= tgt) if op_s == "<=" else ((s >= tgt) if op_s == ">=" else ((s < tgt) if op_s == "<" else (s > tgt))))
                if ok and (mod_check == 0 or s % mod_check == 0):
                    tot += 1
            return tot

        arr = [min_elem - 3, *[rng.randint(min_elem, min_elem + 12) for _ in range(5)]]
        # Ensure the three examples shown to the model include a positive case,
        # even for strict comparisons combined with a divisibility condition.
        if mod_check:
            arr[r_size] += -sum(arr[1 : 1 + r_size]) % mod_check
        tgt_v = sum(arr[1 : 1 + r_size]) + {"<": 1, ">": -1}.get(op_s, 0)
        raw_10: list[tuple[list[int], int]] = [([], tgt_v), (arr[: r_size - 1], tgt_v), (arr, tgt_v), (arr, tgt_v + 2)]
        cases = [_jcase([cast("JsonValue", xs), t], _f10(xs, t)) for xs, t in raw_10]
        return "itertools_pair_target", fn_name, "from itertools import combinations", sig_args, "int", prose, doc, golden, cases, _contract_canon(10, fn_name, sig_args, prose)

    if fam == 11:
        # Interval covered length (closed or half-open) with merge gap tolerance, minimum span filter, and output scale.
        closed_iv = bool(rng.getrandbits(1))
        gap_tol = rng.randint(0, 8)
        min_span = rng.randint(0, 12)
        scale = rng.randint(1, 5)
        param = rng.choice(("intervals", "spans", "ranges"))
        fn_name = rng.choice(("total_covered_length", "union_span_size", "merged_coverage"))
        sig_args = f"{param}: list[list[int]]"
        iv_desc = "closed `[start, end]` integer intervals (size `end - start + 1`)" if closed_iv else "half-open `[start, end)` intervals (size `end - start`)"
        merge_lim = gap_tol + (1 if closed_iv else 0)
        size_expr = "cur_hi - cur_lo + 1" if closed_iv else "cur_hi - cur_lo"
        gap_txt = f" (merging spans separated by gap `<= {gap_tol}`)" if gap_tol > 0 else ""
        min_txt = f", counting only merged spans of size `>= {min_span}`" if min_span > 0 else ""
        scale_txt = f", multiplied by `{scale}`" if scale > 1 else ""
        ret_expr = f"total * {scale}" if scale > 1 else "total"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` returning the total covered size of the union of "
            f"{iv_desc}{gap_txt}{min_txt}{scale_txt} (return `0` for empty input)."
        )
        doc = f"Return total union size of {iv_desc}{gap_txt}{min_txt}{scale_txt}."
        # Preserve the original family identity and held-out prompt wording.
        canon = _contract_canon(11, fn_name, sig_args, prose)
        if split == "train":
            gap = "Merge overlapping or adjacent spans."
            if gap_tol:
                unit = "integer" if gap_tol == 1 else "integers"
                gap = (
                    f"Merge overlapping or adjacent spans and fill gaps of at most {gap_tol} "
                    f"missing {unit}. Include filled gaps in the length."
                )
            count = f" of size at least {min_span}" if min_span else ""
            result = f" Multiply the total by {scale}." if scale > 1 else ""
            doc = (
                f"The input contains nonempty {iv_desc}. {gap} "
                f"Sum the lengths of the resulting spans{count}.{result} Return 0 for an empty list."
            )
            prose = f"Write a Python function `{fn_name}({sig_args}) -> int`. {doc}"
        golden = (
            f"def {fn_name}({sig_args}) -> int:\n"
            f"    if not {param}:\n"
            "        return 0\n"
            f"    ordered = sorted({param})\n"
            "    total = 0\n"
            "    cur_lo, cur_hi = ordered[0][0], ordered[0][1]\n"
            "    for lo, hi in ordered[1:]:\n"
            f"        if lo <= cur_hi + {merge_lim}:\n"
            "            if hi > cur_hi:\n"
            "                cur_hi = hi\n"
            "        else:\n"
            f"            span = {size_expr}\n"
            f"            if span >= {min_span}:\n"
            "                total += span\n"
            "            cur_lo, cur_hi = lo, hi\n"
            f"    last_span = {size_expr}\n"
            f"    if last_span >= {min_span}:\n"
            "        total += last_span\n"
            f"    return {ret_expr}\n"
        )

        def _f11(ivs: list[list[int]]) -> int:
            if not ivs:
                return 0
            ordered = sorted(ivs)
            total = 0
            cur_lo, cur_hi = ordered[0][0], ordered[0][1]
            for lo, hi in ordered[1:]:
                if lo <= cur_hi + merge_lim:
                    cur_hi = max(cur_hi, hi)
                else:
                    sp = (cur_hi - cur_lo + 1) if closed_iv else (cur_hi - cur_lo)
                    if sp >= min_span:
                        total += sp
                    cur_lo, cur_hi = lo, hi
            sp = (cur_hi - cur_lo + 1) if closed_iv else (cur_hi - cur_lo)
            if sp >= min_span:
                total += sp
            return total * scale

        b0 = rng.randint(-5, 10)
        w0 = max(4, min_span + 2)
        raw_11 = [
            [],
            [[b0, b0 + w0], [b0 + 2, b0 + w0 + 4]],
            [[b0 + 30, b0 + 30 + w0], [b0, b0 + 2], [b0 + 2 + merge_lim, b0 + 2 + merge_lim + w0]],
        ]
        cases = [_jcase([cast("JsonValue", ivs)], _f11(ivs)) for ivs in raw_11]
        return "interval_covered_len", fn_name, "", sig_args, "int", prose, doc, golden, cases, canon

    if fam == 12:
        # Stack: maximum balanced bracket nesting depth with configurable bracket set, invalid code, empty code, and scale.
        br_choice = rng.randrange(4)
        br_maps: tuple[tuple[dict[str, str], str], ...] = (
            ({")": "("}, "`()`"),
            ({")": "(", "]": "["}, "`()` and `[]`"),
            ({")": "(", "]": "[", "}": "{"}, "`()`, `[]`, and `{}`"),
            ({")": "(", "]": "[", "}": "{", ">": "<"}, "`()`, `[]`, `{}`, and `<>`"),
        )
        pairs_map, br_txt = br_maps[br_choice]
        invalid_code = -rng.randint(1, 50)
        empty_code = rng.randint(0, 12)
        scale = rng.randint(1, 5)
        param = rng.choice(("s", "text", "expr"))
        fn_name = rng.choice(("max_bracket_depth", "nesting_depth", "balanced_depth"))
        sig_args = f"{param}: str"
        scale_txt = f" multiplied by `{scale}`" if scale > 1 else ""
        empty_txt = f" (`{empty_code}` if no brackets appear)" if empty_code > 0 else ""
        ret_valid = f"best * {scale}" if scale > 1 else "best"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> int` returning the maximum nesting depth{scale_txt} "
            f"of balanced {br_txt} in `{param}` (ignoring other characters){empty_txt}, or `{invalid_code}` if unbalanced."
        )
        doc = f"Return max balanced nesting depth{scale_txt} for {br_txt}{empty_txt}, or {invalid_code} if unbalanced."
        if split == "train":
            doc += " Ignore all other characters."
        pairs_lit = "{" + ", ".join(f"{k!r}: {v!r}" for k, v in pairs_map.items()) + "}"
        empty_ret = f"    if best == 0:\n        return {empty_code}\n" if empty_code > 0 else ""
        golden = (
            f"def {fn_name}({sig_args}) -> int:\n"
            f"    pairs = {pairs_lit}\n"
            "    opens = set(pairs.values())\n"
            "    stack: list[str] = []\n"
            "    best = 0\n"
            f"    for ch in {param}:\n"
            "        if ch in opens:\n"
            "            stack.append(ch)\n"
            "            if len(stack) > best:\n"
            "                best = len(stack)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack[-1] != pairs[ch]:\n"
            f"                return {invalid_code}\n"
            "            stack.pop()\n"
            "    if stack:\n"
            f"        return {invalid_code}\n"
            f"{empty_ret}"
            f"    return {ret_valid}\n"
        )

        def _f12(s: str) -> int:
            opens = set(pairs_map.values())
            st: list[str] = []
            best = 0
            for ch in s:
                if ch in opens:
                    st.append(ch)
                    best = max(best, len(st))
                elif ch in pairs_map:
                    if not st or st[-1] != pairs_map[ch]:
                        return invalid_code
                    _ = st.pop()
            if st:
                return invalid_code
            if best == 0:
                return empty_code
            return best * scale

        raw_12 = (
            ["", "(a(b)c)", "((x)((y)))", ")(", "(()"]
            if br_choice == 0
            else (
                ["", "a(b[c])e", "([)]", "(([x]))", "([]"]
                if br_choice == 1
                else (
                    ["", "a(b[c]{d})e", "([)]", "(([{x}]))", "(()"]
                    if br_choice == 2
                    else ["", "a(b[c]{<d>})e", "(<)>", "(([{<x>}]))", "<()"]
                )
            )
        )
        cases = [_jcase([s], _f12(s)) for s in raw_12]
        return "stack_bracket_depth", fn_name, "", sig_args, "int", prose, doc, golden, cases, _contract_canon(12, fn_name, sig_args, prose)

    if fam == 13:
        # Base conversion with arbitrary base 2..16, case, zero-padding width, optional prefix, and negative handling.
        base = rng.randint(2, 16)
        lower_c = bool(rng.getrandbits(1))
        min_width = rng.randint(1, 8)
        prefix = rng.choice(("", "0x", "b:", "#", "v_"))
        signed_neg = bool(rng.getrandbits(1))
        param = rng.choice(("n", "num", "value"))
        fn_name = rng.choice((f"to_base_{base}", f"format_base_{base}", f"encode_base_{base}"))
        sig_args = f"{param}: int"
        alpha = "0123456789abcdef" if lower_c else "0123456789ABCDEF"
        case_w = "lowercase" if lower_c else "uppercase"
        pad_txt = f", left-padded with `'0'` to at least `{min_width}` digits" if min_width > 1 else ""
        pref_txt = f" prefixed with `{prefix}`" if prefix else ""
        neg_txt = "with a leading `-` for negative inputs" if signed_neg else "using `abs(n)` for negative inputs"
        prose = (
            f"Write a Python function `{fn_name}({sig_args}) -> str` converting an integer `{param}` to its "
            f"{case_w} base-{base} string representation{pad_txt}{pref_txt}, {neg_txt}."
        )
        doc = f"Convert integer {param} to {case_w} base-{base}{pad_txt}{pref_txt} ({neg_txt})."
        pad_line = f"    digits = ''.join(reversed(out)).rjust({min_width}, '0')\n" if min_width > 1 else "    digits = ''.join(reversed(out))\n"
        sign_line = f"    sign = '-' if {param} < 0 else ''\n" if signed_neg else "    sign = ''\n"
        golden = (
            f"def {fn_name}({sig_args}) -> str:\n"
            f"    alphabet = {alpha!r}\n"
            f"{sign_line}"
            f"    rem = abs({param})\n"
            "    if rem == 0:\n"
            "        out = ['0']\n"
            "    else:\n"
            "        out = []\n"
            "        while rem > 0:\n"
            f"            out.append(alphabet[rem % {base}])\n"
            f"            rem //= {base}\n"
            f"{pad_line}"
            f"    return f'{{sign}}{prefix}{{digits}}'\n"
        )

        def _f13_base(n: int) -> str:
            sign = "-" if (signed_neg and n < 0) else ""
            rem = abs(n)
            if rem == 0:
                out: list[str] = ["0"]
            else:
                out = []
                while rem > 0:
                    out.append(alpha[rem % base])
                    rem //= base
            digits = "".join(reversed(out)).rjust(min_width, "0") if min_width > 1 else "".join(reversed(out))
            return f"{sign}{prefix}{digits}"

        v1 = rng.randint(base, base * 4)
        v2 = rng.randint(base * 5, base * 18)
        cases = [_jcase([n], _f13_base(n)) for n in (0, -v1, base - 1, v1, v2)]
        canon = _contract_canon(13, fn_name, sig_args, prose)
        if split == "train" and not signed_neg:
            prose = prose.replace("abs(n)", f"abs({param})")
            doc = doc.replace("abs(n)", f"abs({param})")
        return "base_convert", fn_name, "", sig_args, "str", prose, doc, golden, cases, canon

    # fam == 14: Two-sequence / filtered intersperse with repeat count, end wrapping, min filter, and element scaling.
    repeat_sep = rng.randint(1, 4)
    wrap_ends = bool(rng.getrandbits(1))
    min_keep = rng.randint(-20, 20)
    elem_scale = rng.randint(1, 4)
    p_arr, p_sep = rng.choice((("nums", "sep"), ("values", "delim"), ("items", "pad")))
    fn_name = rng.choice(("intersperse_value", "insert_separators", "weave_delimiter"))
    sig_args = f"{p_arr}: list[int], {p_sep}: int"
    rep_txt = f"`{repeat_sep}` copies of `{p_sep}`" if repeat_sep > 1 else f"`{p_sep}`"
    wrap_txt = f" and wraps the start and end with `{p_sep}` when non-empty" if wrap_ends else ""
    scale_txt = f" (multiplying each kept element by `{elem_scale}`)" if elem_scale > 1 else ""
    prose = (
        f"Write a Python function `{fn_name}({sig_args}) -> list[int]` that keeps elements `>= {min_keep}` from "
        f"`{p_arr}`{scale_txt}, inserts {rep_txt} between every two consecutive kept elements{wrap_txt}, "
        "and returns `[]` if no elements qualify."
    )
    doc = f"Keep elements >= {min_keep}{scale_txt}, insert {rep_txt} between adjacent items{wrap_txt}."
    if split == "train":
        doc = (
            f"Keep elements >= {min_keep}{scale_txt}. Insert {rep_txt} between adjacent kept items. "
            + (f"Put one `{p_sep}` at each end of a nonempty result. " if wrap_ends else "")
            + "Return [] if none qualify."
        )
    filt_e = f"[x * {elem_scale} for x in {p_arr} if x >= {min_keep}]" if elem_scale > 1 else f"[x for x in {p_arr} if x >= {min_keep}]"
    wrap_open = f"    out: list[int] = [{p_sep}, kept[0]]\n" if wrap_ends else "    out: list[int] = [kept[0]]\n"
    wrap_close = f"    out.append({p_sep})\n    return out\n" if wrap_ends else "    return out\n"
    sep_ins = f"        out.extend([{p_sep}] * {repeat_sep})\n" if repeat_sep > 1 else f"        out.append({p_sep})\n"
    golden = (
        f"def {fn_name}({sig_args}) -> list[int]:\n"
        f"    kept = {filt_e}\n"
        "    if not kept:\n"
        "        return []\n"
        f"{wrap_open}"
        "    for x in kept[1:]:\n"
        f"{sep_ins}"
        "        out.append(x)\n"
        f"{wrap_close}"
    )

    def _f14_inter(xs: list[int], sep: int) -> list[int]:
        kept = [x * elem_scale for x in xs if x >= min_keep]
        if not kept:
            return []
        out = [sep, kept[0]] if wrap_ends else [kept[0]]
        for x in kept[1:]:
            out.extend([sep] * repeat_sep)
            out.append(x)
        if wrap_ends:
            out.append(sep)
        return out

    sep_v = rng.randint(-5, 9)
    a1 = [min_keep - 3, min_keep, min_keep + 2, min_keep + 5]
    raw_14: list[tuple[list[int], int]] = [([], sep_v), ([min_keep - 1], sep_v), ([min_keep], sep_v), (a1, sep_v)]
    cases = [_jcase([cast("JsonValue", xs), sp], cast("JsonValue", _f14_inter(xs, sp))) for xs, sp in raw_14]
    return "two_seq_intersperse", fn_name, "", sig_args, "list[int]", prose, doc, golden, cases, _contract_canon(14, fn_name, sig_args, prose)


def make_contract_code(  # noqa: PLR0914
    seed: int,
    *,
    style: ContractCodeStyle,
    split: TaskSplit = "train",
) -> Task:
    """Generate a contract-driven Python coding task as prose, a HumanEval docstring, or MBPP asserts."""
    rng = _rng_for(f"contract_code_{style}_{split}", seed)

    family_name = ""
    fn_name = ""
    imports_src = ""
    sig_args = ""
    ret_type = ""
    prose_desc = ""
    doc_summary = ""
    golden = ""
    cases: list[JsonValue] = []
    canon = ""
    for _ in range(256):
        fam = rng.randrange(15)
        (
            family_name,
            fn_name,
            imports_src,
            sig_args,
            ret_type,
            prose_desc,
            doc_summary,
            golden,
            cases,
            canon,
        ) = (
            _build_contract_code_family_a(fam, rng, split=split)
            if fam < 7
            else _build_contract_code_family_b(fam, rng, split=split)
        )
        if _split_bucket(canon) == split:
            break
    else:
        raise RuntimeError(f"No contract code example routed to {split} for seed={seed}")

    if split == "train" and family_name in {"counter_freq_filter", "defaultdict_group"}:
        order_rule = " Use Python string order for all string comparisons."
        prose_desc += order_rule
        doc_summary += order_rule
    if split == "train" and family_name in {"counter_freq_filter", "two_seq_intersperse"}:
        # Put the multi-item example among those visible in the prompt.
        cases[2], cases[3] = cases[3], cases[2]
    prompt = _format_contract_prompt(
        style,
        fn_name=fn_name,
        imports_src=imports_src,
        sig_args=sig_args,
        ret_type=ret_type,
        prose_desc=prose_desc,
        doc_summary=doc_summary,
        cases=cases,
    )
    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=f"```python\n{golden}```")
    return Task(
        task_id=f"contract_code_{family_name}_{style}_{split}_{seed}",
        group_id=canon,
        domain="code",
        prompt_turns=(user_turn,),
        private_key={
            "language": "python",
            "code_kind": "contract",
            "style": style,
            "family": family_name,
            "function_name": fn_name,
            "cases": cases,
            "golden_solution": golden,
            "canonical_key": canon,
        },
        max_new_tokens=384,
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


def _build_python_tool_family(  # noqa: PLR0912, PLR0914, PLR0915
    family: int,
    rng: random.Random,
    *,
    keep_set_idx: int | None = None,
    debug_snippet_variant: int | None = None,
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
        keep_str, keep_desc = (
            _PYTOOL_KEEP_SETS[keep_set_idx]
            if keep_set_idx is not None
            else rng.choice(_PYTOOL_KEEP_SETS)
        )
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
        if not debug_snippet_variant:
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
        if debug_snippet_variant == 1:
            mult = rng.randint(2, 9)
            add = rng.randint(1, 15)
            rem = hi % mod
            ans = sum(i * mult + add for i in range(lo, hi + 1) if i % mod == rem)
            shown_bug = (
                "total = 0\n"
                f"for i in range({lo}, {hi}):\n"
                f"    if i % {mod} == {rem}:\n"
                f"        total += i * {mult} + {add}\n"
                "print(total)\n"
            )
            prompt = (
                f"The snippet below is meant to compute `sum(i * {mult} + {add} for i in range({lo}, {hi} + 1) if i % {mod} == {rem})` "
                "inclusive of both endpoints, but has an off-by-one bug:\n"
                f"```python\n{shown_bug}```\n"
                "Fix and run it with the `run_python` tool, then place the final integer inside \\boxed{...}."
            )
            golden = shown_bug.replace(f"range({lo}, {hi})", f"range({lo}, {hi} + 1)")
            buggy = shown_bug.replace(f"range({lo}, {hi})", f"range({lo}, {hi} + 1, 0)")
            return "debug_snippet_py", prompt, ans, golden, buggy, "ValueError: range() arg 3 must not be zero"
        if debug_snippet_variant == 2:
            # Lower-endpoint off-by-one bug (`range(lo + 1, hi + 1)` omits `lo`).
            rem = lo % mod
            ans = sum(i * i for i in range(lo, hi + 1) if i % mod == rem)
            shown_bug = (
                "total = 0\n"
                f"for i in range({lo + 1}, {hi} + 1):\n"
                f"    if i % {mod} == {rem}:\n"
                "        total += i * i\n"
                "print(total)\n"
            )
            prompt = (
                f"The snippet below is meant to compute `sum(i * i for i in range({lo}, {hi} + 1) if i % {mod} == {rem})` "
                "inclusive of both endpoints, but skips the lower endpoint:\n"
                f"```python\n{shown_bug}```\n"
                "Fix and run it with the `run_python` tool, then place the final integer inside \\boxed{...}."
            )
            golden = shown_bug.replace(f"range({lo + 1}, {hi} + 1)", f"range({lo}, {hi} + 1)")
            buggy = golden.replace(f"range({lo}, {hi} + 1)", f"range({lo}, {hi} + 1, 0)")
            return "debug_snippet_py", prompt, ans, golden, buggy, "ValueError: range() arg 3 must not be zero"
        # debug_snippet_variant == 3: wrong term accumulated (`total += i` instead of `total += i * i`).
        rem = hi % mod
        ans = sum(i * i for i in range(lo, hi + 1) if i % mod == rem)
        shown_bug = (
            "total = 0\n"
            f"for i in range({lo}, {hi} + 1):\n"
            f"    if i % {mod} == {rem}:\n"
            "        total += i\n"
            "print(total)\n"
        )
        prompt = (
            f"The snippet below is meant to compute `sum(i * i for i in range({lo}, {hi} + 1) if i % {mod} == {rem})` "
            "inclusive of both endpoints, but adds `i` instead of `i * i`:\n"
            f"```python\n{shown_bug}```\n"
            "Fix and run it with the `run_python` tool, then place the final integer inside \\boxed{...}."
        )
        golden = shown_bug.replace("total += i\n", "total += i * i\n")
        buggy = golden.replace(f"range({lo}, {hi} + 1)", f"range({lo}, {hi} + 1, 0)")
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
    """Drop the closing parenthesis of the final `print(...)` line to produce a realistic SyntaxError."""
    line = code.count("\n")
    return code.removesuffix(")\n") + "\n", f"SyntaxError: '(' was never closed (<script>, line {line})"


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
    stratum_idx: int | None = None,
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
        if stratum_idx is not None:
            fam = stratum_idx % 8
            keep_idx: int | None = (stratum_idx // 8) % len(_PYTOOL_KEEP_SETS) if fam == 3 else None
            dbg_var: int | None = (stratum_idx // 8) % 4 if fam == 6 else None
        else:
            fam = rng.randrange(8)
            keep_idx = None
            dbg_var = None
        family_name, prompt, ans, golden, buggy, buggy_err = _build_python_tool_family(
            fam, rng, keep_set_idx=keep_idx, debug_snippet_variant=dbg_var
        )
        p_digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).hexdigest()
        canon = f"pytool:{family_name}:{p_digest}"
        if _split_bucket(canon) == split:
            break
    else:  # pragma: no cover - unreachable with 512 draws
        raise RuntimeError(f"Failed to generate python tool task for split={split!r}, seed={seed}")

    if split == "train" and family_name == "string_transform":
        # Clarify the index after routing on the frozen prompt. Both wordings
        # must describe the same underlying task on the same side of the split.
        prompt = prompt.replace(
            "using 0-based index `idx` over characters that are",
            "where `idx` is the character’s 0-based index in the original string, summing only characters that are",
        )

    sys_turn = ChatTurn(
        role="system",
        content=(
            "Use `run_python` to execute Python 3 code in an isolated sandbox. Print the resulting integer on its own final line, "
            "then write the final answer inside \\boxed{...}."
        ),
        tools=(PYTHON_TOOL_DECLARATION,),
    )
    user_turn = ChatTurn(role="user", content=prompt)
    debug_prob = 0.18 if split == "train" else 0.30
    use_debug = (rng.random() < debug_prob) if include_debug_turn is None else include_debug_turn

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


__all__ = [
    "PYTHON_TOOL_DECLARATION",
    "ArithmeticDifficulty",
    "ContractCodeStyle",
    "GroundedVariant",
    "PrimitiveMathOp",
    "Task",
    "TaskDomain",
    "TaskSplit",
    "ToolWorldState",
    "VerifiedIFCategory",
    "advance",
    "expected_next_call",
    "make_broad_code",
    "make_code",
    "make_compositional_chat",
    "make_contract_code",
    "make_format_only_chat",
    "make_grounded",
    "make_math",
    "make_primitive_math",
    "make_python_tool_task",
    "make_tool_world",
    "make_tool_world_reference_conversation",
    "make_unique_broad_code_panel",
    "make_unique_math_panel",
    "make_unique_python_tool_panel",
    "make_verified_if",
    "make_word_problem",
    "render_add_steps",
    "render_cmp_steps",
    "render_div_steps",
    "render_gcd_steps",
    "render_mul_steps",
    "render_reduce_fraction_steps",
    "render_sub_steps",
    "task_prompt_fingerprint",
    "verify_compositional_chat",
]
