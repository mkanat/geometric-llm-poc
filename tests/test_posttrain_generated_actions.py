"""Test the independent generated action checks against live templates and deliberate faults."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from aro.data.chat_format import canonical_json
from aro.data.posttrain_tasks import (
    make_grounded,
    make_python_tool_task,
    make_tool_world,
    make_tool_world_reference_conversation,
)
from tests.sft_actions import (
    check_action_conversation,
    documents,
    fields,
    integer,
    message_json,
    text_value,
    values_list,
)
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from aro.data.chat_format import ChatConversation
    from aro.data.posttrain_tasks import GroundedVariant
    from tests.sft_actions import Fields


def _messages(conversation: ChatConversation | None) -> list[Fields]:
    assert conversation is not None
    messages: list[Fields] = []
    for turn in conversation.turns:
        if turn.role == "tool":
            (reply,) = turn.tool_responses
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": reply.id,
                    "name": reply.name,
                    "content": canonical_json(reply.content),
                }
            )
            continue
        message: Fields = {"role": turn.role, "content": turn.content}
        if turn.think is not None:
            message["reasoning"] = turn.think
        if turn.tool_calls:
            message["tool_calls"] = [call.to_wire_dict() for call in turn.tool_calls]
        if turn.tools:
            message["tools"] = [deepcopy(tool.to_wire_dict()) for tool in turn.tools]
        messages.append(message)
    return messages


@pytest.mark.parametrize("turns", [4, 5, 6, 7, 8])
def test_generated_warehouse_traces_and_budget_boundary(turns: int) -> None:
    tokenizer = train_tiny_tokenizer(
        ["Auxiliary item routed via depot in the catalog."]
    )
    world = make_tool_world(
        173, turns=turns, tok=tokenizer, context_budget=1024 if turns == 8 else 0
    )
    cost = world.expected_final_total
    for budget in (0, cost - 1, cost, cost + 1):
        updated = replace(world, budget_limit=budget, within_budget=cost <= budget)
        messages = _messages(make_tool_world_reference_conversation(updated))
        assert check_action_conversation(messages) == f"warehouse_{turns}"


def test_generated_easy_warehouse_budgets_are_nonnegative() -> None:
    for seed in range(300):
        world = make_tool_world(seed, train_easy=True)
        messages = _messages(make_tool_world_reference_conversation(world))
        assert check_action_conversation(messages) == "warehouse_4"


def test_generated_python_action_families() -> None:
    observed = {
        check_action_conversation(
            _messages(
                make_python_tool_task(
                    73 + stratum,
                    stratum_idx=stratum,
                    include_debug_turn=False,
                ).reference_conversation
            )
        )
        for stratum in range(32)
    }
    assert observed == {
        "python_modular_sum",
        "python_orders",
        "python_primes",
        "python_checksum",
        "python_profit",
        "python_records",
        "python_snippet",
        "python_evidence",
    }


@pytest.mark.parametrize("variant", ["normal", "reordered", "swapped", "missing"])
def test_generated_grounded_active_evidence(variant: GroundedVariant) -> None:
    tokenizer = train_tiny_tokenizer(
        ["Project assigned to a lead; current unit cost in credits."]
    )
    for budget in (256, 1024):
        task = make_grounded(31, tokenizer, budget, variant=variant)
        label = "grounded_abstain" if variant == "missing" else "grounded_supported"
        assert (
            check_action_conversation(_messages(task.reference_conversation)) == label
        )


@pytest.mark.parametrize(
    ("target", "error"),
    [
        ("request", "Request asks for order placement"),
        ("schema", "Unexpected declared argument schema"),
        ("call_link", "Invalid call linkage"),
        ("arg_type", "Invalid argument type"),
        ("fallback", "Wrong fallback"),
        ("quote", "Quote disagrees"),
        ("budget_bool", "JSON boolean"),
        ("budget_negative", "Negative procurement budget"),
    ],
)
def test_warehouse_rejects_invalid_actions_and_observations(
    target: str, error: str
) -> None:
    world = make_tool_world(371)
    if target == "budget_negative":
        world = replace(world, budget_limit=-1, within_budget=False)
    messages = _messages(make_tool_world_reference_conversation(world))
    if target == "request":
        request = text_value(messages[1]["content"])
        messages[1]["content"] = "Order " + request.removeprefix("We need a quote for ")
    elif target == "schema":
        declaration = fields(values_list(messages[0]["tools"])[0])
        params = fields(fields(declaration["function"])["parameters"])
        params["properties"] = {"sku": {"type": "integer"}}
    elif target == "call_link":
        messages[5]["tool_call_id"] = messages[3]["tool_call_id"]
    elif target == "arg_type":
        call = fields(values_list(messages[-3]["tool_calls"])[0])
        fields(call["arguments"])["quantity"] = True
    elif target == "fallback":
        payload = message_json(messages[5])
        payload["next_fallback"] = payload["warehouse"]
        messages[5]["content"] = canonical_json(payload)
    elif target == "quote":
        payload = message_json(messages[-2])
        payload["handling_fee"] = integer(payload["handling_fee"]) + 1
        messages[-2]["content"] = canonical_json(payload)
    elif target == "budget_bool":
        payload = message_json(messages[-1])
        payload["within_budget"] = int(bool(payload["within_budget"]))
        messages[-1]["content"] = canonical_json(payload)
    with pytest.raises(AssertionError, match=error):
        _ = check_action_conversation(messages)


def test_python_rejects_correct_result_with_unrelated_action() -> None:
    task = make_python_tool_task(11, stratum_idx=0, include_debug_turn=False)
    messages = _messages(task.reference_conversation)
    assert check_action_conversation(messages) == "python_modular_sum"
    call = fields(values_list(messages[2]["tool_calls"])[0])
    stdout = text_value(message_json(messages[3])["stdout"]).strip()
    fields(call["arguments"])["code"] = f"print({stdout})\n"
    with pytest.raises(AssertionError, match="Wrong arguments"):
        _ = check_action_conversation(messages)


def test_python_rejects_ambiguous_checksum_index() -> None:
    task = make_python_tool_task(17, stratum_idx=3, include_debug_turn=False)
    messages = _messages(task.reference_conversation)
    assert check_action_conversation(messages) == "python_checksum"
    prompt = text_value(messages[1]["content"])
    messages[1]["content"] = prompt.replace(
        "where `idx` is the character\u2019s 0-based index in the original string, summing only",
        "using 0-based index `idx` over",
    )
    with pytest.raises(AssertionError, match="Checksum index is ambiguous"):
        _ = check_action_conversation(messages)


@pytest.mark.parametrize(
    "target", ["superseded_evidence", "duplicate_evidence", "work"]
)
def test_grounded_rejects_unsupported_claims_with_correct_total(target: str) -> None:
    tokenizer = train_tiny_tokenizer(
        ["Project assigned to a lead; current unit cost in credits."]
    )
    task = make_grounded(31, tokenizer, 256)
    messages = _messages(task.reference_conversation)
    assert check_action_conversation(messages) == "grounded_supported"
    if target.endswith("evidence"):
        answer = message_json(messages[-1])
        evidence = values_list(answer["evidence_ids"])
        if target == "superseded_evidence":
            docs = documents(text_value(messages[0]["content"]).split("\n\n")[0])
            (legacy,) = (
                key for key, value in docs.items() if value.startswith("Legacy memo:")
            )
            evidence[0] = legacy
        else:
            evidence[0] = evidence[1]
        messages[-1]["content"] = canonical_json(answer)
        error = "Illegal or missing evidence citation"
    else:
        text = text_value(messages[-1]["reasoning"])
        messages[-1]["reasoning"] = text.replace(" units at ", " pallets at ")
        error = "Unverified price in reasoning"
    with pytest.raises(AssertionError, match=error):
        _ = check_action_conversation(messages)
