"""Behavioral controls for the evaluation-only tool panels."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.chat_format import (
    IM_END_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    ParsedAssistantTurn,
    ToolCall,
    canonical_json,
    encode_literal,
)
from aro.data.posttrain_tasks import advance, task_prompt_fingerprint
from aro.data.posttrain_tool_eval import make_python_eval, make_warehouse_eval
from aro.train.posttrain_rewards import verify_math, verify_tool_turn
from aro.train.posttrain_rollouts import (
    PythonToolState,
    step_python_tool_turn,
    step_tool_world_turn,
)
from aro.train.posttrain_sandbox import SubprocessSandboxBackend, execute_python_script
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return train_tiny_tokenizer(["warehouse shipment quote", "run_python", "lookup_inventory"])


def _bytes(tok: Tokenizer) -> list[bytes]:
    return [tok.decode([i], skip_special_tokens=False).encode() for i in range(tok.get_vocab_size())]


def _call(tok: Tokenizer, call: ToolCall) -> tuple[int, ...]:
    return (TOOL_CALL_OPEN_ID, *encode_literal(tok, canonical_json(call.to_wire_dict())), TOOL_CALL_CLOSE_ID, IM_END_ID)


def test_warehouse_routes_cross_margins_and_request_styles(tok: Tokenizer) -> None:
    seen: set[str] = set()
    for split in ("dev", "locked"):
        cases = [make_warehouse_eval(42, i, split=split, turns=4, tok=tok, context_budget=0) for i in range(120)]
        assert len({task_prompt_fingerprint(t) for t, _ in cases}) == len(cases)
        for task, world in cases:
            assert task.group_id == world.canonical_key
            assert task.group_id not in seen
            seen.add(task.group_id)
            assert world.max_turns == len(world.required_call_sequence())
            assert world.quote_only
            assert "Order" not in task.prompt_turns[-1].content
            assert task.private_key["within_budget"] == (world.expected_final_total <= world.budget_limit)
        for calls in range(4, 8):
            route = [(t, w) for t, w in cases if w.max_turns == calls]
            assert len(route) == 30
            assert sum(w.within_budget for _, w in route) == 15
            for margin in (-1, 0, 1):
                requests = {
                    re.sub(r"\d+", "#", t.prompt_turns[-1].content)
                    for t, w in route if w.budget_limit - w.expected_final_total == margin
                }
                assert len(requests) == 5


@pytest.mark.parametrize(("turns", "context"), [(6, 3072), (8, 5632)])
def test_long_routes_keep_their_catalog(tok: Tokenizer, turns: int, context: int) -> None:
    task, world = make_warehouse_eval(42, 7, split="dev", turns=turns, tok=tok, context_budget=context)
    assert world.max_turns == turns
    assert world.catalog_context
    assert task.prompt_turns[-1].content.startswith(world.catalog_context)
    assert len(encode_literal(tok, world.catalog_context)) >= int(0.59 * context)


@pytest.mark.parametrize("index", range(4))
def test_warehouse_evidence_and_final_answer(tok: Tokenizer, index: int) -> None:
    task, world = make_warehouse_eval(42, index, split="dev", turns=4, tok=tok, context_budget=0)
    table = _bytes(tok)
    observations: dict[str, JsonValue] = {}

    def query(name: str, **args: JsonValue) -> dict[str, JsonValue]:
        nonlocal world
        call = ToolCall(f"c{len(world.used_call_ids)}", name, args)
        updated, host, error = step_tool_world_turn(world, _call(tok, call), table, tok)
        assert host
        assert error is None
        world, response = advance(world, [call])
        assert world == updated
        data = response.tool_responses[0].content
        assert isinstance(data, dict)
        observations.update(data)
        return data

    inventory = query("lookup_inventory", sku=world.sku)
    location = query("check_warehouse", warehouse=inventory["primary_warehouse"])
    # A guessed shipment before following the fallback must leave the state unchanged.
    skip = ToolCall("skip", "quote_shipment", {"warehouse": inventory["backup_warehouse"], "quantity": world.quantity})
    assert step_tool_world_turn(world, _call(tok, skip), table, tok) == (world, None, "call_mismatch")
    while location["status"] == "offline":
        location = query("check_warehouse", warehouse=location["next_fallback"])
    depot = location["warehouse"]
    tools = {d.name for d in task.prompt_turns[0].tools}
    if "check_tariff" in tools:
        _ = query("check_tariff", sku=world.sku, warehouse=depot)
    _ = query("quote_shipment", warehouse=depot, quantity=world.quantity)
    if "verify_carrier" in tools:
        _ = query("verify_carrier", warehouse=depot, quantity=world.quantity)
    total = world.quantity * int(str(inventory["unit_price"])) + sum(
        int(str(observations.get(k, 0))) for k in ("handling_fee", "shipping_cost", "tariff_fee", "carrier_fee")
    )
    key = task.private_key

    def passed(cost: int, wh: JsonValue, *, fits: bool, completed: tuple[str, ...] = world.transitions_done) -> bool:
        answer = json.dumps({"total_cost": cost, "warehouse": wh, "within_budget": fits})
        return verify_tool_turn(
            ParsedAssistantTurn(None, answer, (), "im_end"),
            world.tools,
            required_transitions=cast("list[str]", key["required_transitions"]),
            completed_transitions=completed,
            expected_final_json={
                "total_cost": key["expected_total"], "warehouse": key["expected_warehouse"], "within_budget": key["within_budget"],
            },
        ).passed

    fits = total <= world.budget_limit
    assert passed(total, depot, fits=fits)
    assert not passed(total, depot, fits=fits, completed=world.transitions_done[:-1])
    assert not passed(total + 1, depot, fits=fits)
    assert not passed(total, inventory["primary_warehouse"], fits=fits)
    assert not passed(total, depot, fits=not fits)


def test_python_panel_is_prefix_stable_and_split_disjoint() -> None:
    seen: set[str] = set()
    for split in ("dev", "locked"):
        base = 5_700_000 if split == "dev" else 9_700_000
        cases = make_python_eval(base, 42, 128, split=split)
        assert cases[:16] == make_python_eval(base, 42, 16, split=split)
        counts = Counter(str(t.private_key["family"]) for t in cases)
        assert len(counts) == 8
        assert set(counts.values()) == {16}
        assert len({task_prompt_fingerprint(t) for t in cases}) == len(cases)
        for task in cases:
            assert task.group_id == task.private_key["canonical_key"]
            assert task.group_id not in seen
            seen.add(task.group_id)
            prompt = task.prompt_turns[-1].content
            if task.private_key["family"] == "string_transform":
                assert "0-based index in the original string" in prompt
            assert task.reference_conversation is not None
            assert task.reference_conversation.turns[:2] == task.prompt_turns
        for family in counts:
            variants = {str(t.private_key["variant"]) for t in cases if t.private_key["family"] == family}
            assert variants == ({"debug_snippet"} if family == "debug_snippet_py" else {"solve", "repair"})


def test_python_debug_snippets_change_answer() -> None:
    backend = SubprocessSandboxBackend()
    for task in make_python_eval(5_700_000, 42, 32, split="dev")[6::8]:
        prompt = task.prompt_turns[-1].content
        buggy = prompt.split("```python\n")[1].split("```")[0]
        before = execute_python_script(buggy, backend=backend)
        after = execute_python_script(str(task.private_key["reference_code"]), backend=backend)
        assert before.ok
        assert after.ok
        assert before.stdout != after.stdout
        assert after.stdout.strip() == task.private_key["expected_answer"]


def test_python_repair_requires_verified_output_and_correct_final_answer(tok: Tokenizer) -> None:
    task = make_python_eval(5_700_000, 42, 2, split="dev")[1]
    assert task.private_key["variant"] == "repair"
    draft = task.prompt_turns[-1].content.split("```python\n")[1].split("```")[0]
    state = PythonToolState(str(task.private_key["expected_answer"]))
    backend = SubprocessSandboxBackend()
    table = _bytes(tok)
    answer = rf"\boxed{{{state.expected_answer}}}"
    final = (*encode_literal(tok, answer), IM_END_ID)

    def submit(turn: tuple[int, ...]) -> tuple[tuple[int, ...] | None, str | None]:
        return step_python_tool_turn(turn, table, tok, backend=backend, state=state)

    assert submit(final) == (None, "missing_python_tool_call")
    for i, script in enumerate((draft, "print(-1)", task.private_key["reference_code"])):
        host, error = submit(_call(tok, ToolCall(f"p{i}", "run_python", {"code": script})))
        assert host
        assert error is None
        assert state.verified == (i == 2)
        if not state.verified:
            assert submit(final) == (None, "unverified_python_result")
    assert submit(final) == (None, None)
    assert verify_math(answer, state.expected_answer, answer_format="integer").passed
    assert not verify_math(r"\boxed{-1}", state.expected_answer, answer_format="integer").passed
