"""One source of held-out generation tasks for evaluation and training exclusions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from aro.data.posttrain_chat_eval import make_chat_eval
from aro.data.posttrain_code_eval import make_code_eval
from aro.data.posttrain_data import normalize_fingerprint
from aro.data.posttrain_quant_eval import make_grounded_eval, make_math_eval
from aro.data.posttrain_ranking_eval import make_ranking_eval
from aro.data.posttrain_tasks import task_prompt_fingerprint
from aro.data.posttrain_tool_eval import make_python_eval, make_warehouse_eval

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tokenizers import Tokenizer

    from aro.data.posttrain_tasks import GroundedVariant, Task, ToolWorldState

type PanelSplit = Literal["dev", "locked"]
type GenerationDomain = Literal["math", "code", "tools", "chat", "code_broad", "chat_broad", "python_tool", "grounding"]

PANEL_VERSION = "capabilities_v2"
# Include sources of the hidden controls in both dispatch and score cache identities.
PANEL_SOURCES = (
    "data/posttrain_eval_tasks.py", "data/posttrain_chat_eval.py", "data/posttrain_code_eval.py",
    "data/posttrain_quant_eval.py", "data/posttrain_ranking_eval.py", "data/posttrain_tool_eval.py",
    "data/posttrain_contract_probes.py", "data/posttrain_python_probes.py", "data/posttrain_preferences.py",
)
# Keep one unchanged ledger in every pair. Rotate the intervention across context budgets.
_GROUNDING_CHANGES: tuple[GroundedVariant, ...] = ("swapped", "missing", "reordered", "missing")


@dataclass(frozen=True, slots=True)
class HeldOutTask:
    """An instruction and its verifier, with optional world state or evidence budget."""

    domain: GenerationDomain
    task: Task
    world: ToolWorldState | None = None
    context_budget: int = 0


def task_fingerprints(task: Task) -> set[str]:
    """Cover the full prompt, the sequence of user requests and each turn in isolation."""
    users = [t.content for t in task.prompt_turns if t.role == "user"]
    if not users:
        raise ValueError("Missing user request in held-out task")
    return {task_prompt_fingerprint(task), normalize_fingerprint("\n".join(users)), *map(normalize_fingerprint, users)}


def generation_tasks(  # noqa: PLR0913
    tok: Tokenizer,
    *,
    split: PanelSplit,
    seed: int,
    count: int,
    long_context: bool,
    grounded_cases: int | None = None,
    expanded: bool = True,
) -> Iterator[HeldOutTask]:
    """Generate a prefix-stable panel. Changes to a problem's evidence stay in one group."""
    if split not in {"dev", "locked"} or count < 1:
        raise ValueError("Expected a nonempty held-out panel")
    ns = 5_000_000 if split == "dev" else 9_000_000
    math = make_math_eval(ns, seed, count, split=split)
    code = make_code_eval(ns + 100_000, seed, count, split=split, broad=False)
    broad_code = make_code_eval(ns + 500_000, seed, count, split=split, broad=True) if expanded else []
    python = make_python_eval(ns + 700_000, seed, count, split=split) if expanded else []
    for i in range(count):
        yield HeldOutTask("math", math[i])
        yield HeldOutTask("code", code[i])
        turns, context = ((4, 0), (4, 0), (6, 3072), (8, 5632))[i % 4] if long_context else (4, 0)
        warehouse, world = make_warehouse_eval(seed, i, split=split, turns=turns, tok=tok, context_budget=context)
        yield HeldOutTask("tools", warehouse, world=world)
        yield HeldOutTask("chat", make_chat_eval(seed, i, split=split, broad=False))
        if expanded:
            yield HeldOutTask("code_broad", broad_code[i])
            yield HeldOutTask("chat_broad", make_chat_eval(seed, i, split=split, broad=True))
            yield HeldOutTask("python_tool", python[i])

    if grounded_cases is None:
        grounded_cases = count * 2 if split == "locked" else count
    for i in range(grounded_cases):
        pair = i // 2
        budget = (256, 256, 4096, 7168)[pair % 4] if long_context else 256
        change = _GROUNDING_CHANGES[(pair + pair // 4) % len(_GROUNDING_CHANGES)]
        variant: GroundedVariant = "normal" if i % 2 == 0 else change
        task = make_grounded_eval(ns + 200_000 + seed * 10_000 + pair, tok, budget, variant=variant, split=split)
        yield HeldOutTask("grounding", task, context_budget=budget)


def panel_exclusions(tok: Tokenizer, *, seed: int, count: int, include_long: bool) -> set[str]:
    """Reserve the exact prompts used for scoring, including the short and extended schedules."""
    if count == 0:
        return set()
    fingerprints: set[str] = set()
    for split in ("dev", "locked"):
        for long_context in ((False, True) if include_long else (False,)):
            for row in generation_tasks(tok, seed=seed, count=count, split=split, long_context=long_context):
                fingerprints.update(task_fingerprints(row.task))
        # Short answers such as individual integers are not unique to a ranking problem.
        fingerprints.update(normalize_fingerprint(make_ranking_eval(seed, i, split=split).prompt) for i in range(count))
    return fingerprints
