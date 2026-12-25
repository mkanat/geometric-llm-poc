"""Split-specific stopping, formatting and Python contract pairs for preference training and evaluation."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aro.data.posttrain_sources import verify_python_code_tests_batch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aro.data.posttrain_tasks import TaskSplit

# One training update takes these 30 hard negatives and two retention examples.
HARD_MIX = (
    *("inline", "lines") * 5,
    "outputs",
    "paragraphs",
    "prefix",
    "minimum",
    "outputs",
    "paragraphs",
    "prefix",
    "maximum",
    "kv",
    "stars",
    "kv",
    "stars",
    "kv",
    "stars",
    "rename",
    "missing",
    "rename",
    "extra",
    "rename",
    "missing",
)
TARGETED_SOURCE_COUNTS = {
    **{
        f"local_verified_{kind}": 64 * count
        for kind, count in Counter(HARD_MIX).items()
    },
    **{f"local_verified_{kind}": 32 for kind in ("code", "math", "tools", "grounded")},
}
_TOPICS = {
    "train": (
        "orchard",
        "museum",
        "harbor",
        "market",
        "library",
        "station",
        "bakery",
        "clinic",
    ),
    "dev": ("observatory", "workshop", "aquarium", "theater"),
    "locked": ("garden", "gallery", "lighthouse", "studio"),
}
_FIELDS = ("Team", "Region", "Owner", "Status", "Route", "Budget")
_VALUES = (
    ("Finch", "Robin", "Sparrow", "Lark"),
    ("North", "East", "West", "South"),
    ("Ari", "Nora", "Jules", "Leon"),
    ("Ready", "Paused", "Closed", "Open"),
    ("Blue", "Silver", "Gold", "Green"),
    ("Low", "Medium", "High", "Fixed"),
)


@dataclass(frozen=True, slots=True)
class Contrast:
    """A single checked change under a shared user turn."""

    kind: str
    prompt: str
    chosen: str
    rejected: str
    tests: tuple[str, ...] = ()


def _contract(  # noqa: PLR0914
    kind: str, rng: random.Random, topic: str, serial: int, split: TaskSplit
) -> Contrast:
    """Show calls without a signature. Keep the function body fixed between candidates."""
    suffix = rng.choice(("report", "check", "measure", "record"))
    name = f"{topic}_{suffix}_{serial}"
    other = f"{topic}_{rng.choice(('score', 'count', 'index', 'total'))}_{serial}"
    if rng.getrandbits(1):
        name, other = other, name
    bound = rng.randint(2, 89)
    op = rng.choice((">", "<", ">=", "<="))
    count = rng.getrandbits(1)
    action = "count" if count else "sum"
    expr = "1" if count else "x"
    size = kind == "missing" or (kind == "rename" and rng.getrandbits(1))
    params = "values, size" if size else "values"
    bad_params = {"missing": "values", "extra": "values, size"}.get(kind, params)
    bad_name = other if kind == "rename" else name
    body = f"    return sum({expr} for x in values if x {op} {bound})\n"
    cases: list[str] = []
    for n in (4, 3, 6, 0, 1):
        xs = [bound + rng.randint(-5, 5) for _ in range(n)]
        if n:
            xs[-1] = bound
        kept = [
            x
            for x in xs
            if {">": x > bound, "<": x < bound, ">=": x >= bound, "<=": x <= bound}[op]
        ]
        args = f"{xs}, {n}" if size else str(xs)
        cases.append(f"assert {name}({args}) == {len(kept) if count else sum(kept)}")
    request = {
        "train": "Write one Python function that passes these tests.",
        "dev": "Supply a Python implementation compatible with the calls below.",
        "locked": "Return only a Python function for these examples.",
    }[split]
    prompt = f"{request} Return the {action} of list entries x where x {op} {bound}. If supplied, size is the list length.\n"
    prompt += "\n".join(cases[:3])

    def _answer(fn: str, arg_list: str) -> str:
        return f"```python\ndef {fn}({arg_list}):\n{body}```"

    return Contrast(
        kind, prompt, _answer(name, params), _answer(bad_name, bad_params), tuple(cases)
    )


def verify_contract_contrasts(rows: Sequence[Contrast]) -> None:
    """Run positives and require the exact missing-name or call-arity failure from negatives."""
    checks: list[tuple[str, Sequence[str]]] = []
    for row in rows:
        if not row.tests:
            continue
        good, bad = (
            s.removeprefix("```python\n").removesuffix("```")
            for s in (row.chosen, row.rejected)
        )
        error = "NameError" if row.kind == "rename" else "TypeError"
        negative_tests = [
            f"try:\n    {test}\nexcept {error}:\n    pass\nelse:\n    raise AssertionError"
            for test in row.tests
        ]
        checks.extend(((good, row.tests), (bad, negative_tests)))
    for start in range(0, len(checks), 64):
        batch = checks[start : start + 64]
        if verify_python_code_tests_batch(batch) != [True] * len(batch):
            raise ValueError(
                "Python preference contract or expected mutation failure did not verify"
            )


def make_contrast(  # noqa: PLR0911, PLR0914
    kind: str,
    seed: int,
    index: int,
    *,
    split: TaskSplit,
    variant: int = 0,
) -> Contrast:
    """Generate independently seeded problems from disjoint topic pools."""
    rng = random.Random(f"targeted-v1:{split}:{seed}:{kind}:{index}")  # noqa: S311
    topic = rng.choice(_TOPICS[split])
    serial = rng.randrange(10000, 99999)
    if kind in {"rename", "missing", "extra"}:
        return _contract(kind, rng, topic, serial, split)
    label = f"{topic.title()}-{serial}"
    request = {
        "train": "Prepare a notice for",
        "dev": "Draft a bulletin about",
        "locked": "Write an update for",
    }[split]
    context = f"{request} {label}. "
    day = rng.choice(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"))
    hour = rng.randint(8, 18)
    minutes = rng.randint(5, 30)
    first, second = {
        "train": (
            f"{label} opens on {day} at {hour}:00.",
            f"Please arrive {minutes} minutes early.",
        ),
        "dev": (
            f"On {day}, {label} will close at {hour}:00.",
            f"Last entry is {minutes} minutes before closing.",
        ),
        "locked": (
            f"The {label} tour starts at {hour}:00 on {day}.",
            f"Allow {minutes} minutes for check-in.",
        ),
    }[split]
    if kind in {"inline", "lines", "outputs"} and variant % 2:
        first += {
            "train": " Visitors should bring their confirmation and check in with staff at the main entrance. A volunteer will show each group where to leave bags and coats.",
            "dev": " Please collect your belongings from the lockers before leaving. Ask the front desk for help if you are missing a key or have lost an item.",
            "locked": " Guides will meet participants at the west gate and hand out maps. The route includes a short walk outside, so please dress for the weather.",
        }[split]
    if kind in {"inline", "lines"}:
        good = f"{first} {second}"
        if kind == "lines":
            good = f"{first}\n{second}"
            bad = good + "\n" + second
        else:
            bad = good + " " + " ".join(second.split()[-2:] * 2)
        return Contrast(
            kind,
            f"Copy the following notice exactly once, with no additions.\n{good}",
            good,
            bad,
        )
    if kind in {"outputs", "paragraphs"}:
        divider = rng.choice(("***", "---", "###", "==="))
        noun = "responses" if kind == "outputs" else "paragraphs"
        prompt = f"{context}Return exactly two {noun}, copying the two lines below in order. Separate them with {divider} on its own line.\n{first}\n{second}"
        good = f"{first}\n{divider}\n{second}"
        bad = first if kind == "outputs" else good.replace(divider, divider[:-1])
        return Contrast(kind, prompt, good, bad)
    if kind == "prefix":
        prefix, wrong = (
            (label, label.lower()) if variant % 2 else (label.lower(), label)
        )
        prompt = f"{request} {prefix}. Copy the identifier exactly at the start, followed by a space and this message verbatim.\n{second}"
        return Contrast(kind, prompt, f"{prefix} {second}", f"{wrong} {second}")
    if kind in {"minimum", "maximum"}:
        # A complete notice remains grammatical with or without the optional timing adverb.
        short = f"{first} {second} Registration is open for all visitors."
        long = short.replace(
            "Registration is",
            f"Registration is {rng.choice(('now', 'currently', 'also'))}",
        )
        bound = "at least" if kind == "minimum" else "at most"
        good, bad = (long, short) if kind == "minimum" else (short, long)
        prompt = f"{context}Use {bound} {len(good.split())} whitespace-separated words. Include these facts and mention that registration is open to everyone.\n{first} {second}"
        return Contrast(kind, prompt, good, bad)
    if kind == "kv":
        facts = [f"Record: {label}"]
        facts.extend(
            f"{_FIELDS[i]}: {rng.choice(_VALUES[i])}" for i in rng.sample(range(6), 3)
        )
        prompt = f"Return only four key-value lines in this order, one per line, without a header or blank lines.\n{', '.join(facts)}"
        good = "\n".join(facts)
        return Contrast(kind, prompt, good, good.replace("\n", "\n\n", 1))
    if kind != "stars":
        raise ValueError(f"Unknown preference kind {kind}")
    n = 2 + variant % 4
    facts = [
        f"{_FIELDS[i]} is {rng.choice(_VALUES[i])}" for i in rng.sample(range(6), n)
    ]
    prompt = f"Start with {label} alone on line one. Give exactly {n} '* ' bullets, one for each fact in order.\n{'; '.join(facts)}"
    good = label + "".join(f"\n* {fact}" for fact in facts)
    bad = good.rsplit("\n", 1)[0] if variant % 8 < 4 else good + f"\n* {facts[-1]}"
    return Contrast(kind, prompt, good, bad)


def preference_panel(seed: int, split: TaskSplit, count: int) -> tuple[Contrast, ...]:
    """Return a stable, prefix-preserving held-out roster with unique problem IDs."""
    if split == "train":
        raise ValueError("Preference evaluation requires a held-out split")
    kinds = tuple(dict.fromkeys(HARD_MIX))
    rows = tuple(
        make_contrast(
            kinds[i % len(kinds)], seed, i, split=split, variant=i // len(kinds)
        )
        for i in range(count)
    )
    if count <= 0 or len({row.prompt for row in rows}) != count:
        raise ValueError("Duplicate held-out preference prompt")
    return rows
