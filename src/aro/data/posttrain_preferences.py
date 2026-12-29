"""Split-specific stopping, formatting and Python contract pairs for preference training and evaluation."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from aro.data.chat_format import ChatTurn
from aro.data.posttrain_sources import verify_python_code_tests_batch
from aro.data.posttrain_tasks import Task

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from aro.data.chat_format import JsonValue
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
    "extra",
    "missing",
)
_CONTRACTS = frozenset({"rename", "missing", "extra"})
_ADVERBS = ("now", "currently", "also")


def _negative(kind: str, variant: int, *, training: bool) -> str:
    """Cycle by accepted example. Cross response length with the type of error."""
    if kind in _CONTRACTS:
        if not training:
            return f"{kind}_body" if variant % 2 else kind
        suffix = ("", "_body", "", "_scalar", "", "_body", "", "_range")
        return kind + suffix[variant % len(suffix)]
    if kind == "stars":
        # Every bullet count sees each mode. Plain echoes omit the header and list markers.
        modes = ("stars", "stars_extra", "stars_plain", "stars_header", "stars_fact", "stars_fact")
        mode = modes[(variant + variant // 4) % len(modes)]
        return "stars_suffix" if training and mode == "stars" and (variant // 24) % 2 else mode
    if kind == "kv":
        if training and variant % 8 == 7:
            return "kv_suffix"
        return ("kv", "kv_joined", "kv_header", "kv_missing")[variant % 4]
    if kind in {"minimum", "maximum"}:
        return (kind, f"{kind}_time", kind, f"{kind}_registration")[variant % 4]
    if kind == "outputs":
        # On half the repeated-response negatives, continue the first line instead.
        # Both short and long notices see each error. Preserve the frozen dev roster.
        if training and variant % 16 in {11, 14}:
            return "outputs_prose"
        return (
            "outputs", "outputs_divider", "outputs_gaps", "outputs_extra",
            "outputs_gap_end", "outputs_joined", "outputs_extra", "outputs_gaps",
        )[variant % 8]
    if kind == "paragraphs":
        return (
            "paragraphs", "paragraphs_wide", "paragraphs_cut", "paragraphs_extra",
            "paragraphs_prose", "paragraphs_joined", "paragraphs_cut", "paragraphs_extra",
        )[variant % 8]
    if kind == "prefix":
        return (
            "prefix", "prefix", "prefix_missing", "prefix_extra",
            "prefix", "prefix", "prefix_extra", "prefix_missing",
        )[variant % 8]
    if kind in {"inline", "lines"} and variant % 4 >= 2:
        return f"{kind}_cut"
    return kind


def targeted_source(kind: str, variant: int) -> str:
    """Expose the realized failure mode in the release manifest."""
    return f"local_verified_{_negative(kind, variant, training=True)}"


TARGETED_SOURCE_COUNTS = {
    **Counter(
        targeted_source(kind, variant)
        for kind, count in Counter(HARD_MIX).items()
        for variant in range(64 * count)
    ),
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
    function: str = ""
    takes_size: bool = False
    examples: tuple[tuple[tuple[int, ...], int], ...] = ()
    body_mutation: str = ""

    @property
    def tests(self) -> tuple[str, ...]:
        """Render authored tests from the same typed calls used in the sandbox."""
        return tuple(
            f"assert {self.function}({list(xs)}{f', {len(xs)}' if self.takes_size else ''}) == {expected}"
            for xs, expected in self.examples
        )


def _contract(  # noqa: PLR0913, PLR0914
    kind: str, rng: random.Random, topic: str, serial: int, split: TaskSplit, *, body_mutation: str
) -> Contrast:
    """Test either the call contract or a count/sum swap, changing exactly one."""
    suffix = rng.choice(("report", "check", "measure", "record"))
    name = f"{topic}_{suffix}_{serial}"
    other = f"{topic}_{rng.choice(('score', 'count', 'index', 'total'))}_{serial}"
    if rng.getrandbits(1):
        name, other = other, name
    bound = rng.randint(2, 89)
    op = rng.choice((">", "<", ">=", "<="))
    count = rng.getrandbits(1)
    action = "count" if count else "sum"
    size = kind == "missing" or (kind == "rename" and rng.getrandbits(1))
    params = "values, size" if size else "values"
    bad_params = {"missing": "values", "extra": "values, size"}.get(kind, params)
    bad_name = other if kind == "rename" else name
    examples: list[tuple[tuple[int, ...], int]] = []
    inputs = [[bound + rng.randint(-5, 5) for _ in range(n)] for n in (4, 3, 6)]
    for xs in inputs:
        xs[-1] = bound
    # The final hidden input separates count and sum for every bound and comparator,
    # even when the visible examples have no qualifying elements.
    inputs.extend((
        [],
        [bound],
        [bound - 1, bound, bound + 1, bound - 1, bound + 1],
        [0, -17, 0, bound, -1, bound + 7, bound + 7],
        [rng.randint(-100, 2 * bound) for _ in range(17)],
        [-7, bound + 7],
    ))
    for xs in inputs:
        kept = [
            x
            for x in xs
            if {">": x > bound, "<": x < bound, ">=": x >= bound, "<=": x <= bound}[op]
        ]
        examples.append((tuple(xs), len(kept) if count else sum(kept)))
    request = {
        "train": "Write one Python function that passes these tests.",
        "dev": "Supply a Python implementation compatible with the calls below.",
        "locked": "Return only a Python function for these examples.",
    }[split]
    prompt = f"{request} Return the {action} of list entries x where x {op} {bound}. If supplied, size is the list length.\n"
    # Include valid indexing on both sides. A range loop alone must not predict the label.
    indexed = split == "train" and bool(rng.getrandbits(1))

    def _answer(fn: str, arg_list: str, mutation: str = "") -> str:
        use_index = indexed or mutation == "range"
        loop = "i in range(len(values))" if use_index else "x in values"
        value = "values[i]" if use_index else "x"
        if mutation == "range":
            value = "i"
        test = "values" if mutation == "scalar" else value
        term = "1" if bool(count) != (mutation == "body") else value
        body = f"    return sum({term} for {loop} if {test} {op} {bound})\n"
        return f"```python\ndef {fn}({arg_list}):\n{body}```"

    row = Contrast(
        kind, prompt, _answer(name, params),
        _answer(name, params, body_mutation) if body_mutation else _answer(bad_name, bad_params),
        name, bool(size), tuple(examples), body_mutation=body_mutation,
    )
    return replace(row, prompt=prompt + "\n".join(row.tests[:3]))


type ContractVerifier = Callable[[Sequence[tuple[str, Sequence[str]]]], list[bool | None]]


def verify_contract_contrasts(rows: Sequence[Contrast], *, verify_python: ContractVerifier | None = None) -> None:
    """Run positives and require the intended failure from each authored negative."""
    checks: list[tuple[str, Sequence[str]]] = []
    for row in rows:
        if not row.tests:
            _ = _text_controls(row)
            continue
        good, bad = (
            s.removeprefix("```python\n").removesuffix("```")
            for s in (row.chosen, row.rejected)
        )
        error = "NameError" if row.kind == "rename" else "TypeError"
        if row.body_mutation:
            error = "TypeError" if row.body_mutation == "scalar" else "AssertionError"
        negative_tests = [
            f"try:\n    {test}\nexcept {error}:\n    pass\nelse:\n    raise AssertionError"
            for test in (row.tests[-1:] if row.body_mutation else row.tests)
        ]
        checks.extend(((good, row.tests), (bad, negative_tests)))
    verdicts = verify_python(checks) if verify_python is not None else [
        result for start in range(0, len(checks), 64)
        for result in verify_python_code_tests_batch(checks[start : start + 64])
    ]
    if verdicts != [True] * len(checks):
        raise ValueError("Python preference contract or expected mutation failure did not verify")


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
    negative = _negative(kind, variant, training=split == "train")
    if kind in _CONTRACTS:
        return _contract(kind, rng, topic, serial, split, body_mutation=negative.partition("_")[2])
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
        if negative.endswith("_cut"):
            bad = first
        return Contrast(
            kind,
            f"Copy the following notice exactly once, with no additions.\n{good}",
            good,
            bad,
        )
    if kind in {"outputs", "paragraphs"}:
        divider = rng.choice(("***", "---", "###", "==="))
        noun = "responses" if kind == "outputs" else "paragraphs"
        prompt = (
            f"{context}Return exactly two {noun}, copying the two lines below in order. "
            f"Separate them with {divider} on its own line. Use exactly three lines with no blank lines or extra text.\n"
            f"{first}\n{second}"
        )
        good = f"{first}\n{divider}\n{second}"
        bad = first if kind == "outputs" else good.replace(divider, divider[:-1])
        if negative in {"outputs_divider", "paragraphs_cut"}:
            bad = f"{first}\n{divider}"
        elif negative == "outputs_gap_end":
            bad = f"{first}\n\n{divider}"
        elif negative == "outputs_gaps":
            bad = f"{first}\n\n{divider}\n\n{second}"
        elif negative.endswith("_joined"):
            bad = f"{first}\n{second}"
        elif negative == "outputs_prose":
            addition = rng.choice((
                "We look forward to seeing you there. Contact us for more details about the event.",
                f"The information desk can help you plan your visit on {day}. Ask about upcoming events.",
                "There is plenty of parking near the entrance. We hope you have a pleasant visit.",
            ))
            bad = f"{first} {addition}"
        elif negative == "paragraphs_prose":
            bad = f"{first} We look forward to seeing you there. Contact us for more details about the event."
        elif negative.endswith("_extra"):
            bad = f"{good}\n{divider}\n{second}"
        elif negative == "paragraphs_wide":
            bad = good.replace(divider, divider + divider[0])
        return Contrast(kind, prompt, good, bad)
    if kind == "prefix":
        prefix, wrong = (
            (label, label.lower()) if variant % 2 else (label.lower(), label)
        )
        prompt = f"{request} {prefix}. Copy the identifier exactly at the start, followed by a space and this message verbatim.\n{second}"
        bad = second if negative == "prefix_missing" else f"{wrong} {second}"
        if negative == "prefix_extra":
            bad = f"{prefix} {prefix} {second}"
        return Contrast(kind, prompt, f"{prefix} {second}", bad)
    if kind in {"minimum", "maximum"}:
        # A complete notice remains grammatical with or without the optional timing adverb.
        short = f"{first} {second} Registration is open for all visitors."
        long = short.replace(
            "Registration is",
            f"Registration is {rng.choice(_ADVERBS)}",
        )
        bound = "at least" if kind == "minimum" else "at most"
        good, bad = (long, short) if kind == "minimum" else (short, long)
        if negative.endswith("_time"):
            bad = good.replace(f"{hour}:00", f"{hour + 1}:00")
        elif negative.endswith("_registration"):
            bad = good.replace("open for all visitors.", "closed to all visitors.")
        prompt = (
            f"{context}Use {bound} {len(good.split())} whitespace-separated words. "
            "Copy the two sentences below in order. End with 'Registration is open for all visitors.' "
            "You may insert one of 'now', 'currently' or 'also' before 'open'. Include nothing else.\n"
            f"{first} {second}"
        )
        return Contrast(kind, prompt, good, bad)
    if kind == "kv":
        facts = [f"Record: {label}"]
        facts.extend(
            f"{_FIELDS[i]}: {rng.choice(_VALUES[i])}" for i in rng.sample(range(6), 3)
        )
        prompt = f"Copy the four key-value fields verbatim in this order, one per line, without commas, a header or blank lines.\n{', '.join(facts)}"
        good = "\n".join(facts)
        bad = {
            "kv": good.replace("\n", "\n\n", 1),
            "kv_joined": ", ".join(facts),
            "kv_header": f"Details:\n{good}",
            "kv_missing": "\n".join(facts[:-1]),
            "kv_suffix": "\n".join(facts[1:]),
        }[negative]
        return Contrast(kind, prompt, good, bad)
    if kind != "stars":
        raise ValueError(f"Unknown preference kind {kind}")
    n = 2 + variant % 4
    facts = [
        f"{_FIELDS[i]} is {rng.choice(_VALUES[i])}" for i in rng.sample(range(6), n)
    ]
    prompt = f"Start with {label} alone on line one. Give exactly {n} '* ' bullets, copying each fact verbatim in order without the semicolons. Include nothing else.\n{'; '.join(facts)}"
    good = label + "".join(f"\n* {fact}" for fact in facts)
    bad = {
        "stars": good.rsplit("\n", 1)[0],
        "stars_extra": good + f"\n* {facts[-1]}",
        "stars_fact": good.replace(facts[-1], facts[0]),
        "stars_plain": "; ".join(facts),
        "stars_suffix": good.partition("\n")[2],
        "stars_header": f"Summary:\n{good}",
    }[negative]
    return Contrast(kind, prompt, good, bad)


def _text_controls(row: Contrast) -> tuple[tuple[str, ...], int | None]:
    """Derive acceptable answers from the instruction, independently of label direction."""
    instruction, fields = row.prompt.split("\n", maxsplit=1)
    bound = None
    answers: tuple[str, ...]
    if row.kind in {"minimum", "maximum"}:
        bound = int(instruction.split(" whitespace-separated")[0].split()[-1])
        answers = tuple(
            f"{fields} Registration is {word}open for all visitors."
            for word in ("", *(f"{w} " for w in _ADVERBS))
        )
        answers = tuple(
            ans for ans in answers
            if (len(ans.split()) >= bound if row.kind == "minimum" else len(ans.split()) <= bound)
        )
    elif row.kind in {"inline", "lines"}:
        answers = (fields,)
    elif row.kind in {"outputs", "paragraphs"}:
        separator = instruction.split("Separate them with ")[1].split()[0]
        answers = (fields.replace("\n", f"\n{separator}\n"),)
    elif row.kind == "prefix":
        label = instruction.split(". Copy the identifier")[0].split()[-1]
        answers = (f"{label} {fields}",)
    elif row.kind == "kv":
        answers = (fields.replace(", ", "\n"),)
    elif row.kind == "stars":
        label = instruction.split(" alone on line")[0].split()[-1]
        answers = (label + "".join(f"\n* {fact}" for fact in fields.split("; ")),)
    else:
        raise ValueError(f"Unknown text contrast {row.kind}")
    if row.chosen not in answers or row.rejected in answers:
        raise ValueError(f"Invalid preference controls for {row.kind}")
    return answers, bound


def preference_generation_task(row: Contrast, case_id: str, max_new_tokens: int) -> Task:
    """Bind the public prompt to private answer checks without feeding either branch to generation."""
    key: dict[str, JsonValue] = {"preference_kind": row.kind}
    if row.function:
        key["function_name"] = row.function
        cases: list[JsonValue] = []
        for xs, expected in row.examples:
            args: list[JsonValue] = [list(xs)]
            if row.takes_size:
                args.append(len(xs))
            cases.append({"args": args, "expected": expected})
        key["cases"] = cases
    else:
        answers, bound = _text_controls(row)
        if bound is not None:
            key["word_bound"] = bound
        key["answers"] = list(answers)
    return Task(
        task_id=f"{case_id}_generation",
        group_id=case_id,
        domain="code" if row.function else "chat",
        prompt_turns=(ChatTurn("user", row.prompt),),
        private_key=key,
        max_new_tokens=max_new_tokens,
    )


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
