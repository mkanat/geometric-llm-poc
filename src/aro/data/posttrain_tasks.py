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
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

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

type TaskDomain = Literal["math", "code", "tools", "grounded"]
type GroundedVariant = Literal["normal", "swapped", "missing", "reordered"]
type TaskSplit = Literal["train", "dev", "locked"]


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


def make_math(  # noqa: PLR0914
    seed: int,
    level: int = 1,
    *,
    request_think: bool = False,
    split: TaskSplit = "train",
) -> Task:
    """Generate a deterministic split-partitioned math task with an exact canonical answer key."""
    if level not in {1, 2, 3}:
        raise ValueError(f"level must be 1, 2, or 3; got {level}")
    rng = _rng_for(f"math_l{level}_{split}", seed)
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
        a, b, c = 12, 7, 15
        for _ in range(256):
            a = rng.randint(12, 195)
            b = rng.randint(7, 95)
            c = rng.randint(15, 250)
            lo_f, hi_f = (a, b) if a <= b else (b, a)
            canon = f"math1:{lo_f}:{hi_f}:{c}"
            if _split_bucket(canon) == split:
                break
        ans = a * b - c
        prompt = f"Compute {a} * {b} - {c}.{think_instr}"
        think_body = f"{a} * {b} = {a * b}. Subtracting {c} gives {ans}."
        answer_str = str(ans)
        sol_text = f"The result is \\boxed{{{answer_str}}}."
        answer_format = "integer"
    elif level == 2:
        n1, d1, n2, d2 = 1, 2, 1, 3
        f1 = Fraction(n1, d1)
        f2 = Fraction(n2, d2)
        for _ in range(256):
            n1, d1 = rng.randint(1, 19), rng.randint(2, 15)
            n2, d2 = rng.randint(1, 19), rng.randint(2, 15)
            f1 = Fraction(n1, d1)
            f2 = Fraction(n2, d2)
            p1, p2 = (f1, f2) if f1 <= f2 else (f2, f1)
            canon = f"math2:{p1.numerator}/{p1.denominator}+{p2.numerator}/{p2.denominator}"
            if _split_bucket(canon) == split:
                break
        frac = f1 + f2
        prompt = f"Express {n1}/{d1} + {n2}/{d2} as a reduced fraction or integer.{think_instr}"
        answer_str = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
        think_body = f"Common denominator {d1 * d2}: ({n1 * d2} + {n2 * d1})/{d1 * d2} reduces to {answer_str}."
        sol_text = f"The reduced value is \\boxed{{{answer_str}}}."
        answer_format = "reduced_rational"
    else:
        a, x, b = 2, 1, 3
        for _ in range(256):
            a = rng.randint(2, 19)
            x = rng.randint(-25, 35)
            b = rng.randint(-40, 40)
            g_lin = math.gcd(a, abs(b))
            canon = f"math3:{a // g_lin}:{b // g_lin}:{x}"
            if _split_bucket(canon) == split:
                break
        rhs = a * x + b
        sign = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        prompt = f"Solve for x: {a}x {sign} = {rhs}.{think_instr}"
        answer_str = str(x)
        think_body = f"{a}x = {rhs - b}, so x = {rhs - b} / {a} = {x}."
        sol_text = f"Therefore x = \\boxed{{{answer_str}}}."
        answer_format = "integer"

    user_turn = ChatTurn(role="user", content=prompt)
    asst_turn = ChatTurn(role="assistant", content=sol_text, think=think_body if request_think else None)
    return Task(
        task_id=f"math_l{level}_{split}_{seed}",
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
        max_new_tokens=256 if request_think else 128,
        reference_conversation=ChatConversation(turns=(user_turn, asst_turn)),
    )


def make_unique_math_panel(
    ns_base: int,
    seed: int,
    count: int,
    *,
    split: TaskSplit,
) -> list[Task]:
    """Generate `count` deterministic math tasks with strictly unique `canonical_key` values."""
    tasks: list[Task] = []
    seen_canon: set[str] = set()
    for i in range(count):
        level = (i % 3) + 1
        base_seed = ns_base + seed * 10_000 + i
        chosen: Task | None = None
        for attempt in range(256):
            cand = make_math(base_seed + attempt * 10_000_000, level=level, split=split)
            canon = str(cand.private_key["canonical_key"])
            if canon not in seen_canon:
                seen_canon.add(canon)
                chosen = cand
                break
        if chosen is None:
            raise ValueError(f"Exhausted unique math candidates at split={split!r}, index={i}")
        tasks.append(chosen)
    return tasks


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


def make_grounded(  # noqa: PLR0914, PLR0915
    seed: int,
    tok: Tokenizer,
    budget: int,
    *,
    variant: GroundedVariant = "normal",
    split: TaskSplit = "train",
) -> Task:
    """Generate a split-partitioned multi-document grounding task (strictly zero EOD in prompt)."""
    if budget < 256:
        raise ValueError(f"Grounding budget must be >= 256 tokens, got {budget}")
    rng = _rng_for(f"grounded_{split}", seed)
    lead = _GROUNDED_NAMES[0]
    distractor_lead = _GROUNDED_NAMES[1]
    project = _GROUNDED_PROJECTS[0]
    city_a, city_b = _GROUNDED_CITIES[0], _GROUNDED_CITIES[1]
    base_cost = 120
    swap_cost = 150
    units = 3
    canon = ""
    for _ in range(256):
        lead = rng.choice(_GROUNDED_NAMES)
        distractor_lead = rng.choice([n for n in _GROUNDED_NAMES if n != lead])
        project = rng.choice(_GROUNDED_PROJECTS)
        city_a, city_b = rng.sample(_GROUNDED_CITIES, 2)
        base_cost = rng.randint(120, 980)
        swap_cost = base_cost + rng.randint(15, 115)
        units = rng.randint(3, 19)
        canon = f"grounded:{lead}:{project}:{city_a}:{base_cost}:{units}"
        if _split_bucket(canon) == split:
            break
    active_cost = swap_cost if variant == "swapped" else base_cost
    # Sample foil price INDEPENDENTLY (never an offset from base_cost!) and reject accidental equality.
    foil_cost = rng.randint(120, 1100)
    while foil_cost in {base_cost, swap_cost}:
        foil_cost = rng.randint(120, 1100)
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
    asst_turn = ChatTurn(role="assistant", content=ref_json)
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
        max_new_tokens=96,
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


def make_tool_world(  # noqa: PLR0914
    seed: int,
    turns: int = 4,
    *,
    split: TaskSplit = "train",
    tok: Tokenizer | None = None,
    context_budget: int = 0,
) -> ToolWorldState:
    """Construct a split-partitioned stateful 4-to-8 turn warehouse recovery tool world."""
    if not 4 <= turns <= 8:
        raise ValueError(f"Tool world turns must be in 4..8, got {turns}")
    rng = _rng_for(f"tool_world_{turns}_{split}", seed)
    warehouses_pool = ["west", "central", "east", "north", "south", "pacific"]
    sku = "SKU-100"
    quantity = 4
    unit_price = 8
    primary = "west"
    backup = "east"
    extra_offline: tuple[str, ...] = ()
    handling_fee = 10
    ship_per_unit = 2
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
        quantity = rng.randint(4, 25)
        unit_price = rng.randint(8, 45)
        picked = rng.sample(warehouses_pool, 2 + n_extra_offline)
        primary = picked[0]
        extra_offline = tuple(picked[1 : 1 + n_extra_offline])
        backup = picked[-1]
        handling_fee = rng.randint(10, 45)
        ship_per_unit = rng.randint(2, 9)
        tariff_fee = rng.randint(5, 25) if turns >= 6 else 0
        carrier_fee = rng.randint(4, 20) if turns >= 7 else 0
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
    turns.append(
        ChatTurn(
            role="assistant",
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
