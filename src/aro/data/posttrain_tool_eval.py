"""Evaluation-only warehouse quotes and sandbox calculations for SFT v2."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from aro.data.posttrain_tasks import (
    _make_unique_panel,  # pyright: ignore[reportPrivateUsage]
    make_python_tool_task,
    make_tool_world,
)

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.data.posttrain_tasks import Task, ToolWorldState

type _Split = Literal["dev", "locked"]

_ROUTES = {4: "fallback", 5: "extended_fallback", 6: "tariff", 7: "carrier", 8: "extended_carrier"}
_REQUESTS = (
    "Please quote {qty} units of {sku}. Our budget is {budget} credits.",
    "Can we afford {qty} units of {sku} with {budget} credits? I need a quote either way.",
    "I have {budget} credits for {sku}. What would {qty} units cost delivered?",
    "Prepare a shipping estimate including the goods. SKU is {sku}, quantity {qty}, spending cap {budget} credits.",
    "For a budget review, price {sku} at a quantity of {qty} against a limit of {budget} credits.",
)


def make_warehouse_eval(  # noqa: PLR0913
    seed: int,
    index: int,
    *,
    split: _Split,
    turns: int,
    tok: Tokenizer,
    context_budget: int,
) -> tuple[Task, ToolWorldState]:
    """Rotate short routes and cross each route with budget margins and request styles."""
    # The four- and five-call cases share declarations. The inventory and
    # next_fallback observations determine when the model can request shipping.
    calls = 4 + index % 4 if turns == 4 else turns
    world = make_tool_world(
        (5_300_000 if split == "dev" else 9_300_000) + seed * 10_000 + index,
        turns=calls,
        split=split,
        tok=tok,
        context_budget=context_budget,
    )
    # Preserve the split-routed operational facts. Use independent cycles of
    # six margins and five phrasings per route, with three passes per six.
    block, slot = divmod(index, 4)
    wide = abs(world.budget_limit - world.expected_final_total)
    margin = (0, -1, 1, -wide, wide, -wide)[(block + slot) % 6]
    world = replace(
        world,
        quote_only=True,
        budget_limit=world.expected_final_total + margin,
        within_budget=margin >= 0,
    )
    task = world.to_task()
    system, user = task.prompt_turns
    request = _REQUESTS[(block + slot) % len(_REQUESTS)].format(
        qty=world.quantity, sku=world.sku, budget=world.budget_limit,
    )
    tariff = " Check the tariff before shipping." if calls >= 6 else ""
    carrier = " Verify the carrier after the quote." if calls >= 7 else ""
    instructions = (
        "Look up inventory first. Check the primary warehouse, then follow next_fallback until online."
        f"{tariff} Get a shipment quote.{carrier} Use one tool per turn. Include the item cost, "
        "shipping and all fees, counting handling once. A total equal to the limit is within budget."
    )
    catalog = f"{world.catalog_context}\n\n" if world.catalog_context else ""
    output = 'Reply with JSON {"total_cost": <int>, "within_budget": <bool>, "warehouse": <str>}.'
    return replace(
        task,
        group_id=world.canonical_key,
        prompt_turns=(replace(system, content=instructions), replace(user, content=f"{catalog}{request} {output}")),
        private_key={**task.private_key, "family": _ROUTES[calls], "budget_margin": margin},
    ), world


def _python_case(seed: int, index: int, split: _Split) -> Task:
    # Mix fresh calculations with a failed draft supplied by the user. This
    # does not consume a model call or count as verified sandbox evidence.
    repair = index % 8 != 6 and (index // 8 + index % 8) % 3 == 1
    task = make_python_tool_task(seed, split=split, stratum_idx=index, include_debug_turn=repair)
    system, user = task.prompt_turns
    family = task.private_key["family"]
    prompt = user.content.replace(
        "using 0-based index `idx` over characters that are",
        "where `idx` is the character's 0-based index in the original string, summing only characters that are",
    )
    reference = task.reference_conversation
    if reference is None:  # pragma: no cover - generator contract
        raise ValueError("Python task has no reference script")
    variant = "debug_snippet" if family == "debug_snippet_py" else "solve"
    if repair:
        draft = reference.turns[2].tool_calls[0].arguments["code"]
        prompt += f"\nMy script failed. Please fix it and run the correction.\n```python\n{draft}```"
        variant = "repair"
    turns = (system, replace(user, content=prompt))
    return replace(
        task,
        prompt_turns=turns,
        private_key={**task.private_key, "variant": variant},
        reference_conversation=replace(reference, turns=(*turns, *reference.turns[2:])),
    )


def make_python_eval(ns_base: int, seed: int, count: int, *, split: _Split) -> list[Task]:
    """Cross eight split-routed calculation families with script repair and indexing variants."""
    return _make_unique_panel(
        ns_base,
        seed,
        count,
        lambda candidate, index: _python_case(candidate, index, split),
        split=split,
        max_attempts=512,
        label="python_tool_v2",
    )
