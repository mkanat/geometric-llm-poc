"""Reconstruct the wire and supervised positions from the exact messages shown to readers."""

from __future__ import annotations

import hashlib
import json
import struct
from typing import TYPE_CHECKING, cast

from aro.data import chat_format as chat

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tokenizers import Tokenizer

type _Message = Mapping[str, object]


def _declaration(raw: dict[str, object]) -> chat.ToolDeclaration:
    assert raw.keys() == {"type", "function"}
    assert raw["type"] == "function"
    fields = cast("dict[str, object]", raw["function"])
    assert fields.keys() == {"name", "description", "parameters"}
    return chat.ToolDeclaration(
        cast("str", fields["name"]),
        cast("str", fields["description"]),
        cast("dict[str, chat.JsonValue]", fields["parameters"]),
    )


def _call(raw: dict[str, object]) -> chat.ToolCall:
    assert raw.keys() == {"id", "name", "arguments"}
    return chat.ToolCall(
        cast("str", raw["id"]),
        cast("str", raw["name"]),
        cast("dict[str, chat.JsonValue]", raw["arguments"]),
    )


def _turn(message: _Message) -> chat.ChatTurn:
    content = message["content"]
    assert isinstance(content, str)
    role = cast("chat.ChatRole", message["role"])
    keys = {"role", "content"}
    if role == "system":
        keys.add("tools")
    if role == "assistant":
        keys.update(("reasoning", "tool_calls"))
    assert message.keys() <= keys
    tools = cast("list[dict[str, object]]", message.get("tools", []))
    calls = cast("list[dict[str, object]]", message.get("tool_calls", []))
    if calls:
        assert content == ""
    return chat.ChatTurn(
        role, content, think=cast("str | None", message.get("reasoning")),
        tools=tuple(_declaration(d) for d in tools),
        tool_calls=tuple(_call(c) for c in calls),
    )


def _observation(message: _Message) -> chat.ToolResponse:
    assert message.keys() == {"role", "name", "tool_call_id", "content"}
    text = cast("str", message["content"])
    value = cast("chat.JsonValue", json.loads(text))
    assert chat.canonical_json(value) == text
    return chat.ToolResponse(cast("str", message["tool_call_id"]), cast("str", message["name"]), value)


def reader_wire(messages: Sequence[_Message], tokenizer: Tokenizer) -> tuple[int, str]:
    """Compare against build-time hashes without regenerating any answers or running actions."""
    if not __debug__:
        raise RuntimeError("Wire checks require Python assertions")
    turns: list[chat.ChatTurn] = []
    observations: list[chat.ToolResponse] = []
    for message in messages:
        # A single host turn can expand into several reader envelopes.
        if message["role"] == "tool":
            observations.append(_observation(message))
            continue
        if observations:
            turns.append(chat.ChatTurn("tool", tool_responses=tuple(observations)))
            observations.clear()
        turns.append(_turn(message))
    if not turns or observations:
        raise ValueError("Incomplete reader record")
    conversation = chat.ChatConversation(tuple(turns), call_only=bool(turns[-1].tool_calls))
    rendered = chat.render_training_record(tokenizer, conversation)
    ids = rendered.record.body_ids
    mask = bytes(rendered.assistant_action_mask)
    return sum(mask), hashlib.sha256(struct.pack(f"<{len(ids)}H", *ids) + mask).hexdigest()
