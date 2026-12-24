"""Typed Tokenizer v5 wire protocol, literal encoding, PSM FIM, and structured dataset adapters.

Implements the exact v5 control vocabulary (`0..31`), strict literal encoding (rejecting any
control-ID leakage `< 32`), canonical JSON + bounded AST parsing, token-ID-exact conversation
rendering & generation-prefix parity, ID-level assistant output parsing, PSM Fill-in-the-Middle
construction, and fail-closed dataset adapters for SmolTalk2, OpenThoughts3, and Synth-APIGen.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tokenizers import Tokenizer

FORMATTER_VERSION = "aro_chat_v5.1"

# Exact v5 Qwen-style pre-tokenizer regex with ` ?\p{N}` (eliminates standalone space tokens
# before numbers while keeping single-digit splitting and Python `_name` / `.method` merges).
V5_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"| ?\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

EOD_ID = 0
IM_START_ID = 1
IM_END_ID = 2
PAD_ID = 3
FIM_PREFIX_ID = 4
FIM_SUFFIX_ID = 5
FIM_MIDDLE_ID = 6
TOOLS_OPEN_ID = 8
TOOLS_CLOSE_ID = 9
TOOL_CALL_OPEN_ID = 10
TOOL_CALL_CLOSE_ID = 11
TOOL_RESP_OPEN_ID = 12
TOOL_RESP_CLOSE_ID = 13
THINK_OPEN_ID = 14
THINK_CLOSE_ID = 15
NUM_V5_SPECIAL_TOKENS = 32

V5_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|pad|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|fim_pad|>",
    "<|tools|>",
    "<|/tools|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|/tool_response|>",
    "<|think|>",
    "<|/think|>",
    *(f"<|reserved_{idx}|>" for idx in range(16, NUM_V5_SPECIAL_TOKENS)),
)

type ChatRole = Literal["system", "user", "assistant", "tool"]
type StructuredKind = Literal["chat", "reasoning", "tool_loop", "tool_call_only", "fim_psm"]
type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]

_ALLOWED_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
_THINK_TAG_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TOOL_RESP_TAG_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
_TOOLS_XML_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
_MAX_LITERAL_BYTES = 131_072


_MAX_JSON_DEPTH = 32


def _ensure_utf8_str(s: str) -> None:
    try:
        _ = s.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError("Unpaired UTF-16 surrogate not permitted in canonical JSON") from exc


def _validate_json_value(val: object, *, _depth: int = 0) -> None:
    if _depth > _MAX_JSON_DEPTH:
        raise ValueError("Canonical JSON nesting depth exceeded")
    if val is None or isinstance(val, (bool, int)):
        return
    if isinstance(val, str):
        _ensure_utf8_str(val)
        return
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("Non-finite float not permitted in canonical JSON")
        return
    if isinstance(val, list):
        for item in cast("list[object]", val):
            _validate_json_value(item, _depth=_depth + 1)
        return
    if isinstance(val, dict):
        for k, v in cast("dict[object, object]", val).items():
            if not isinstance(k, str):
                raise ValueError("Canonical JSON object keys must be strings")
            _ensure_utf8_str(k)
            _validate_json_value(v, _depth=_depth + 1)
        return
    raise ValueError(f"Unsupported value type for canonical JSON: {type(val).__name__}")


def _dumps_canonical_validated(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_json(value: object) -> str:
    """Serialize `value` into deterministic compact UTF-8 JSON with sorted keys and finite numbers."""
    _validate_json_value(value)
    return _dumps_canonical_validated(value)


def safe_parse_json_or_py_literal(
    raw: str,
    *,
    allow_python_literal: bool = True,
    max_bytes: int = _MAX_LITERAL_BYTES,
) -> JsonValue:
    """Parse strict JSON first, falling back to `ast.literal_eval` for Python-formatted literals."""
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Empty structured payload")
    if len(stripped.encode("utf-8")) > max_bytes:
        raise ValueError("Structured payload exceeds byte limit")
    try:
        parsed = cast(
            "object",
            json.loads(
                stripped,
                parse_constant=lambda c: (_ for _ in ()).throw(
                    ValueError(f"Invalid JSON constant {c}")
                ),
            ),
        )
        _validate_json_value(parsed)
        return cast("JsonValue", parsed)
    except ValueError:
        if not allow_python_literal:
            raise
    try:
        lit = cast("object", ast.literal_eval(stripped))
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError(f"Malformed structured payload: {exc}") from exc
    _validate_json_value(lit)
    return cast("JsonValue", lit)


def encode_literal(
    tok: Tokenizer,
    text: str,
    *,
    num_special_tokens: int = NUM_V5_SPECIAL_TOKENS,
) -> tuple[int, ...]:
    """Encode literal text strictly as ordinary token IDs (`>= num_special_tokens`)."""
    if not tok.encode_special_tokens:
        raise ValueError(
            "Tokenizer has encode_special_tokens=False; load via load_verified_tokenizer()"
        )
    if not text:
        return ()
    ids = tok.encode(text, add_special_tokens=False).ids
    for tid in ids:
        if tid < num_special_tokens:
            raise ValueError(
                f"Literal encoding leaked control token ID {tid} (< {num_special_tokens})"
            )
    return tuple(ids)


@dataclass(frozen=True, slots=True)
class ToolDeclaration:
    """Canonical function/tool schema declaration inside a system turn."""

    name: str
    description: str
    parameters: dict[str, JsonValue]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Tool name must be non-empty")
        _ensure_utf8_str(self.name)
        _ensure_utf8_str(self.description)
        _validate_json_value(self.parameters)

    def to_wire_dict(self) -> dict[str, JsonValue]:
        """Return canonical OpenAI/Qwen-compatible function schema dict."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Canonical assistant tool invocation."""

    id: str
    name: str
    arguments: dict[str, JsonValue]

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("ToolCall id and name must be non-empty")
        _ensure_utf8_str(self.id)
        _ensure_utf8_str(self.name)
        _validate_json_value(self.arguments)

    def to_wire_dict(self) -> dict[str, JsonValue]:
        """Return canonical tool-call dict."""
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass(frozen=True, slots=True)
class ToolResponse:
    """Canonical host tool execution result matched to a prior `ToolCall`."""

    id: str
    name: str
    content: JsonValue

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("ToolResponse id and name must be non-empty")
        _ensure_utf8_str(self.id)
        _ensure_utf8_str(self.name)
        _validate_json_value(self.content)

    def to_wire_dict(self) -> dict[str, JsonValue]:
        """Return canonical tool-response dict."""
        return {"id": self.id, "name": self.name, "content": self.content}


@dataclass(frozen=True, slots=True)
class ChatTurn:
    """One validated turn in the v5 wire protocol."""

    role: ChatRole
    content: str = ""
    think: str | None = None
    tools: tuple[ToolDeclaration, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_responses: tuple[ToolResponse, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in _ALLOWED_ROLES:
            raise ValueError(f"Unsupported role {self.role!r}")
        if self.think is not None:
            if self.role != "assistant":
                raise ValueError("Only assistant turns may carry a think trace")
            if not self.think.strip():
                raise ValueError("Empty speculative think blocks are forbidden")
        if self.tools and self.role != "system":
            raise ValueError("Tool declarations are only permitted in the system turn")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("Tool calls are only permitted in assistant turns")
        if self.tool_responses and self.role != "tool":
            raise ValueError("Tool responses are only permitted in tool turns")
        if self.role == "system" and not self.content.strip() and not self.tools:
            raise ValueError("System turn must carry text or tool declarations")
        if self.role == "user" and not self.content.strip():
            raise ValueError("User turn must have non-empty content")
        if self.role == "assistant":
            has_answer = bool(self.content.strip())
            has_calls = bool(self.tool_calls)
            if has_answer == has_calls:
                raise ValueError("Assistant turn must carry either text answer OR tool calls")
        if self.role == "tool" and (not self.tool_responses or self.content):
            raise ValueError("Tool turn must carry tool_responses and no free-form content")


@dataclass(frozen=True, slots=True)
class ChatConversation:
    """Validated multi-turn conversation ready for exact token-ID rendering."""

    turns: tuple[ChatTurn, ...]
    call_only: bool = False

    def __post_init__(self) -> None:
        if not self.turns:
            raise ValueError("Conversation must have at least one turn")
        idx = 0
        declared_tools: dict[str, ToolDeclaration] = {}
        if self.turns[0].role == "system":
            for decl in self.turns[0].tools:
                if decl.name in declared_tools:
                    raise ValueError(f"Duplicate tool declaration {decl.name!r}")
                declared_tools[decl.name] = decl
            idx = 1
        if idx >= len(self.turns) or self.turns[idx].role != "user":
            raise ValueError("First non-system turn must be 'user'")
        pending_calls: tuple[ToolCall, ...] = ()
        saw_assistant = False
        while idx < len(self.turns):
            turn = self.turns[idx]
            if turn.role == "system":
                raise ValueError("System turn may appear at most once at position 0")
            if pending_calls:
                if turn.role != "tool":
                    raise ValueError("Assistant tool calls must be immediately followed by a tool turn")
                if len(turn.tool_responses) != len(pending_calls):
                    raise ValueError("Tool response count must match preceding tool calls")
                for call, resp in zip(pending_calls, turn.tool_responses, strict=True):
                    if call.id != resp.id or call.name != resp.name:
                        raise ValueError(
                            f"Tool response ({resp.id}, {resp.name}) does not match call ({call.id}, {call.name})"
                        )
                pending_calls = ()
                idx += 1
                if idx >= len(self.turns) or self.turns[idx].role != "assistant":
                    raise ValueError("Tool turn must be followed by an assistant turn")
                continue
            if turn.role == "tool":
                raise ValueError("Unexpected tool turn without preceding assistant tool calls")
            if turn.role == "assistant":
                saw_assistant = True
                if turn.tool_calls:
                    if not declared_tools:
                        raise ValueError("Tool calls require tool schemas in the system turn")
                    for call in turn.tool_calls:
                        if call.name not in declared_tools:
                            raise ValueError(f"Undeclared tool call {call.name!r}")
                    pending_calls = turn.tool_calls
            idx += 1
        if not saw_assistant:
            raise ValueError("Conversation must include at least one assistant turn")
        if self.call_only:
            if not pending_calls:
                raise ValueError("call_only conversation must end on assistant tool calls")
        elif pending_calls or self.turns[-1].role != "assistant":
            raise ValueError("Closed conversation must end on a final assistant text answer")


@dataclass(frozen=True, slots=True)
class EncodedStructuredRecord:
    """Rendered token IDs (WITHOUT closing EOD) plus per-position role/control masks."""

    body_ids: tuple[int, ...]
    control_mask: tuple[bool, ...]
    assistant_payload_mask: tuple[bool, ...]
    kind: StructuredKind

    @property
    def total_labels_with_eod(self) -> int:
        """Exact label length once the packer appends the single closing EOD (`0`)."""
        return len(self.body_ids) + 1


@dataclass(frozen=True, slots=True)
class TrainingRecord:
    """Rendered conversation plus generation-aligned assistant action mask and spans."""

    record: EncodedStructuredRecord
    assistant_action_mask: tuple[bool, ...]
    assistant_spans: tuple[tuple[int, int], ...]


def _render_turn(
    tok: Tokenizer, turn: ChatTurn
) -> tuple[list[int], list[bool], list[bool], tuple[int, int] | None]:
    ids: list[int] = [IM_START_ID]
    ctrl: list[bool] = [True]
    asst: list[bool] = [False]

    def _emit_lit(s: str, *, is_asst_payload: bool = False) -> None:
        lit = encode_literal(tok, s)
        ids.extend(lit)
        ctrl.extend([False] * len(lit))
        asst.extend([is_asst_payload] * len(lit))

    def _emit_ctrl(cid: int) -> None:
        ids.append(cid)
        ctrl.append(True)
        asst.append(False)

    _emit_lit(f"{turn.role}\n")
    span_start: int | None = None
    if turn.role == "system":
        if turn.content:
            _emit_lit(turn.content)
        if turn.tools:
            if turn.content:
                _emit_lit("\n")
            _emit_ctrl(TOOLS_OPEN_ID)
            _emit_lit(_dumps_canonical_validated([t.to_wire_dict() for t in turn.tools]))
            _emit_ctrl(TOOLS_CLOSE_ID)
    elif turn.role == "user":
        _emit_lit(turn.content)
    elif turn.role == "assistant":
        span_start = len(ids)
        if turn.think is not None:
            _emit_ctrl(THINK_OPEN_ID)
            _emit_lit(turn.think, is_asst_payload=True)
            _emit_ctrl(THINK_CLOSE_ID)
        if turn.tool_calls:
            for call in turn.tool_calls:
                _emit_ctrl(TOOL_CALL_OPEN_ID)
                _emit_lit(_dumps_canonical_validated(call.to_wire_dict()), is_asst_payload=True)
                _emit_ctrl(TOOL_CALL_CLOSE_ID)
        else:
            _emit_lit(turn.content, is_asst_payload=True)
    else:
        for resp in turn.tool_responses:
            _emit_ctrl(TOOL_RESP_OPEN_ID)
            _emit_lit(_dumps_canonical_validated(resp.to_wire_dict()))
            _emit_ctrl(TOOL_RESP_CLOSE_ID)
    _emit_ctrl(IM_END_ID)
    span = None if span_start is None else (span_start, len(ids))
    return ids, ctrl, asst, span


def _render_turn_ids(tok: Tokenizer, turn: ChatTurn) -> list[int]:
    ids: list[int] = [IM_START_ID, *encode_literal(tok, f"{turn.role}\n")]
    if turn.role == "system":
        if turn.content:
            ids.extend(encode_literal(tok, turn.content))
        if turn.tools:
            if turn.content:
                ids.extend(encode_literal(tok, "\n"))
            ids.append(TOOLS_OPEN_ID)
            ids.extend(
                encode_literal(tok, _dumps_canonical_validated([t.to_wire_dict() for t in turn.tools]))
            )
            ids.append(TOOLS_CLOSE_ID)
    elif turn.role == "user":
        ids.extend(encode_literal(tok, turn.content))
    elif turn.role == "assistant":
        if turn.think is not None:
            ids.append(THINK_OPEN_ID)
            ids.extend(encode_literal(tok, turn.think))
            ids.append(THINK_CLOSE_ID)
        if turn.tool_calls:
            for call in turn.tool_calls:
                ids.append(TOOL_CALL_OPEN_ID)
                ids.extend(encode_literal(tok, _dumps_canonical_validated(call.to_wire_dict())))
                ids.append(TOOL_CALL_CLOSE_ID)
        else:
            ids.extend(encode_literal(tok, turn.content))
    else:
        for resp in turn.tool_responses:
            ids.append(TOOL_RESP_OPEN_ID)
            ids.extend(encode_literal(tok, _dumps_canonical_validated(resp.to_wire_dict())))
            ids.append(TOOL_RESP_CLOSE_ID)
    ids.append(IM_END_ID)
    return ids


def classify_conversation(conv: ChatConversation) -> StructuredKind:
    """Assign an exclusive v5 capability class to a validated conversation."""
    if conv.call_only:
        return "tool_call_only"
    if any(t.tool_calls for t in conv.turns):
        return "tool_loop"
    if any(t.think is not None for t in conv.turns):
        return "reasoning"
    return "chat"


def render_training_record(tok: Tokenizer, conv: ChatConversation) -> TrainingRecord:
    """Render `conv` with both existing eval masks and generation-aligned assistant action spans."""
    sep = encode_literal(tok, "\n")
    all_ids: list[int] = []
    all_ctrl: list[bool] = []
    all_asst: list[bool] = []
    all_action: list[bool] = []
    spans: list[tuple[int, int]] = []
    for idx, turn in enumerate(conv.turns):
        if idx > 0:
            all_ids.extend(sep)
            all_ctrl.extend([False] * len(sep))
            all_asst.extend([False] * len(sep))
            all_action.extend([False] * len(sep))
        base = len(all_ids)
        t_ids, t_ctrl, t_asst, t_span = _render_turn(tok, turn)
        all_ids.extend(t_ids)
        all_ctrl.extend(t_ctrl)
        all_asst.extend(t_asst)
        if t_span is not None:
            all_action.extend([False] * t_span[0])
            all_action.extend([True] * (t_span[1] - t_span[0]))
            spans.append((base + t_span[0], base + t_span[1]))
        else:
            all_action.extend([False] * len(t_ids))
    record = EncodedStructuredRecord(
        body_ids=tuple(all_ids),
        control_mask=tuple(all_ctrl),
        assistant_payload_mask=tuple(all_asst),
        kind=classify_conversation(conv),
    )
    return TrainingRecord(
        record=record,
        assistant_action_mask=tuple(all_action),
        assistant_spans=tuple(spans),
    )


def render_conversation(tok: Tokenizer, conv: ChatConversation) -> EncodedStructuredRecord:
    """Render `conv` into exact token IDs (without closing EOD) and exact role/control masks."""
    sep = encode_literal(tok, "\n")
    all_ids: list[int] = []
    all_ctrl: list[bool] = []
    all_asst: list[bool] = []
    for idx, turn in enumerate(conv.turns):
        if idx > 0:
            all_ids.extend(sep)
            all_ctrl.extend([False] * len(sep))
            all_asst.extend([False] * len(sep))
        t_ids, t_ctrl, t_asst, _ = _render_turn(tok, turn)
        all_ids.extend(t_ids)
        all_ctrl.extend(t_ctrl)
        all_asst.extend(t_asst)
    return EncodedStructuredRecord(
        body_ids=tuple(all_ids),
        control_mask=tuple(all_ctrl),
        assistant_payload_mask=tuple(all_asst),
        kind=classify_conversation(conv),
    )


def render_tool_continuation(tok: Tokenizer, turn: ChatTurn) -> tuple[int, ...]:
    """Render exact separator + host tool turn + separator + next assistant header."""
    if turn.role != "tool":
        raise ValueError(f"render_tool_continuation requires role='tool', got {turn.role!r}")
    sep = encode_literal(tok, "\n")
    t_ids = _render_turn_ids(tok, turn)
    return (*sep, *t_ids, *sep, IM_START_ID, *encode_literal(tok, "assistant\n"))


def render_generation_prefix(tok: Tokenizer, turns: Sequence[ChatTurn]) -> tuple[int, ...]:
    """Render prompt turns + assistant header with exact token-ID prefix parity to training."""
    if not turns:
        raise ValueError("Generation prefix requires at least one turn")
    sep = encode_literal(tok, "\n")
    out: list[int] = []
    for idx, turn in enumerate(turns):
        if idx > 0:
            out.extend(sep)
        out.extend(_render_turn_ids(tok, turn))
    out.extend(sep)
    out.append(IM_START_ID)
    out.extend(encode_literal(tok, "assistant\n"))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class ParsedAssistantTurn:
    """Structured result decoded strictly from integer token IDs of one assistant turn."""

    think: str | None
    content: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: Literal["im_end", "eod_error", "max_tokens", "invalid_control"]
    hidden_tokens: int = 0
    visible_tokens: int = 0


def _decode_ids(ids: Sequence[int], byte_table: Sequence[bytes]) -> str:
    raw = b"".join(byte_table[int(tid)] for tid in ids)
    return raw.decode("utf-8", errors="strict")


def _parse_strict_unique_json(raw: str) -> JsonValue:
    stripped = raw.strip()
    if not stripped or len(stripped.encode("utf-8")) > _MAX_LITERAL_BYTES:
        raise ValueError("Empty or oversized strict JSON payload")

    def _no_dups(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r}")
            out[k] = v
        return out

    try:
        parsed = cast(
            "object",
            json.loads(
                stripped,
                object_pairs_hook=_no_dups,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {c}")),
            ),
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc
    _validate_json_value(parsed)
    return cast("JsonValue", parsed)


_STRICT_CALL_ENVELOPE_KEYS: frozenset[str] = frozenset({"id", "name", "arguments"})


def parse_assistant_turn_ids(  # noqa: PLR0911, PLR0912
    generated_ids: Sequence[int],
    byte_table: Sequence[bytes],
) -> ParsedAssistantTurn:
    """Parse one generated assistant turn strictly by integer control IDs (never string regex)."""
    pos = 0
    n = len(generated_ids)
    think_text: str | None = None
    hidden_tokens = 0
    if pos < n and generated_ids[pos] == THINK_OPEN_ID:
        pos += 1
        start = pos
        while pos < n and generated_ids[pos] >= NUM_V5_SPECIAL_TOKENS:
            pos += 1
        hidden_tokens = pos - start
        if pos >= n or generated_ids[pos] != THINK_CLOSE_ID:
            return ParsedAssistantTurn(
                None,
                "",
                (),
                "invalid_control" if pos < n else "max_tokens",
                hidden_tokens=hidden_tokens,
            )
        try:
            think_text = _decode_ids(generated_ids[start:pos], byte_table)
        except UnicodeDecodeError:
            return ParsedAssistantTurn(None, "", (), "invalid_control", hidden_tokens=hidden_tokens)
        if not think_text.strip():
            return ParsedAssistantTurn(None, "", (), "invalid_control", hidden_tokens=hidden_tokens)
        pos += 1

    calls: list[ToolCall] = []
    seen_call_ids: set[str] = set()
    if pos < n and generated_ids[pos] == TOOL_CALL_OPEN_ID:
        while pos < n and generated_ids[pos] == TOOL_CALL_OPEN_ID:
            pos += 1
            start = pos
            while pos < n and generated_ids[pos] >= NUM_V5_SPECIAL_TOKENS:
                pos += 1
            if pos >= n or generated_ids[pos] != TOOL_CALL_CLOSE_ID:
                return ParsedAssistantTurn(
                    think_text,
                    "",
                    (),
                    "invalid_control" if pos < n else "max_tokens",
                    hidden_tokens=hidden_tokens,
                )
            try:
                raw_call = _decode_ids(generated_ids[start:pos], byte_table)
                parsed = _parse_strict_unique_json(raw_call)
                if not isinstance(parsed, dict):
                    return ParsedAssistantTurn(think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens)
                if frozenset(parsed.keys()) != _STRICT_CALL_ENVELOPE_KEYS:
                    return ParsedAssistantTurn(think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens)
                cid = parsed.get("id")
                name = parsed.get("name")
                args = parsed.get("arguments")
                if not isinstance(cid, str) or not isinstance(name, str) or not isinstance(args, dict):
                    return ParsedAssistantTurn(think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens)
                if cid in seen_call_ids:
                    return ParsedAssistantTurn(think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens)
                seen_call_ids.add(cid)
                calls.append(ToolCall(id=cid, name=name, arguments=args))
            except (ValueError, UnicodeDecodeError, RecursionError):
                return ParsedAssistantTurn(think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens)
            pos += 1
        if pos >= n:
            return ParsedAssistantTurn(think_text, "", (), "max_tokens", hidden_tokens=hidden_tokens)
        if generated_ids[pos] == IM_END_ID:
            if pos + 1 != n:
                return ParsedAssistantTurn(think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens)
            return ParsedAssistantTurn(think_text, "", tuple(calls), "im_end", hidden_tokens=hidden_tokens)
        if generated_ids[pos] == EOD_ID:
            return ParsedAssistantTurn(think_text, "", (), "eod_error", hidden_tokens=hidden_tokens)
        return ParsedAssistantTurn(think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens)

    start = pos
    while pos < n and generated_ids[pos] >= NUM_V5_SPECIAL_TOKENS:
        pos += 1
    visible_tokens = pos - start
    try:
        content = _decode_ids(generated_ids[start:pos], byte_table)
    except UnicodeDecodeError:
        return ParsedAssistantTurn(
            think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens, visible_tokens=visible_tokens
        )
    if pos >= n:
        stop: Literal["im_end", "eod_error", "max_tokens", "invalid_control"] = "max_tokens"
    elif generated_ids[pos] == IM_END_ID:
        if pos + 1 != n or not content.strip():
            return ParsedAssistantTurn(
                think_text, "", (), "invalid_control", hidden_tokens=hidden_tokens, visible_tokens=visible_tokens
            )
        stop = "im_end"
    elif generated_ids[pos] == EOD_ID:
        stop = "eod_error"
    else:
        stop = "invalid_control"
    return ParsedAssistantTurn(
        think_text, content, (), stop, hidden_tokens=hidden_tokens, visible_tokens=visible_tokens
    )


# ---------------------------------------------------------------------------
# Deterministic PSM Fill-in-the-Middle (FIM) builder
# ---------------------------------------------------------------------------


def _hash_u64(key: str, seed: int, attempt: int) -> int:
    digest = hashlib.blake2b(f"{seed}:{attempt}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def build_psm_fim_example(
    tok: Tokenizer,
    code_text: str,
    parent_key: str,
    *,
    min_total_labels: int = 128,
    max_total_labels: int = 512,
    min_side_tokens: int = 16,
    min_middle_tokens: int = 8,
    max_attempts: int = 8,
    seed: int = 42,
) -> EncodedStructuredRecord | None:
    """Build one PSM FIM example `[4] T(P) [5] T(S) [6] T(M)` (packer adds `[0]`).

    Uses deterministic hash-seeded cut selection (50% line boundaries, 50% Unicode-scalar
    boundaries), validates exact byte roundtrip `P + M + S == excerpt`, and returns `None` if no
    valid cut lands in `[min_total_labels, max_total_labels]`.
    """
    if not code_text or "\x00" in code_text:
        return None
    n_chars = len(code_text)
    if n_chars < 64:
        return None

    # Vary target excerpt length per attempt so both dense (2 chars/tok) and verbose (5 chars/tok)
    # Python files cleanly land inside `[min_total_labels, max_total_labels]`.
    min_excerpt_chars = max(64, min_total_labels * 2)
    max_excerpt_chars = max(min_excerpt_chars + 64, max_total_labels * 4)
    for attempt in range(max_attempts):
        h0 = _hash_u64(f"{parent_key}:window", seed, attempt)
        span_chars = min_excerpt_chars + (h0 % (max_excerpt_chars - min_excerpt_chars + 1))
        if n_chars <= span_chars:
            excerpt = code_text
        else:
            max_start = n_chars - span_chars
            start_c = (h0 >> 17) % (max_start + 1)
            # Snap start forward to a line start when possible.
            nl = code_text.find("\n", start_c, min(n_chars, start_c + 256))
            if nl != -1 and nl + 64 < n_chars:
                start_c = nl + 1
            excerpt = code_text[start_c : start_c + span_chars]
        e_len = len(excerpt)
        h1 = _hash_u64(f"{parent_key}:cut1", seed, attempt)
        h2 = _hash_u64(f"{parent_key}:cut2", seed, attempt)
        eb: list[int] | None = None
        if (h0 & 1) == 0:
            cand_eb = [0]
            for idx, ch in enumerate(excerpt):
                if ch == "\n":
                    cand_eb.append(idx + 1)
            if cand_eb[-1] != e_len:
                cand_eb.append(e_len)
            if len(cand_eb) >= 4:
                eb = cand_eb
        if eb is not None:
            i1 = 1 + (h1 % (len(eb) - 2))
            i2 = 1 + (h2 % (len(eb) - 2))
            if i1 == i2:
                i2 = min(len(eb) - 2, i1 + 1) if i1 < len(eb) - 2 else i1 - 1
            c1, c2 = (eb[min(i1, i2)], eb[max(i1, i2)])
        else:
            c1 = 1 + (h1 % (e_len - 2))
            c2 = 1 + (h2 % (e_len - 2))
            if c1 == c2:
                c2 = min(e_len - 1, c1 + 1)
            if c1 > c2:
                c1, c2 = c2, c1
        prefix, middle, suffix = excerpt[:c1], excerpt[c1:c2], excerpt[c2:]
        p_ids = encode_literal(tok, prefix)
        s_ids = encode_literal(tok, suffix)
        m_ids = encode_literal(tok, middle)
        if len(p_ids) < min_side_tokens or len(s_ids) < min_side_tokens or len(m_ids) < min_middle_tokens:
            continue
        # 4 controls: FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE, plus closing EOD appended by packer.
        total_labels = len(p_ids) + len(s_ids) + len(m_ids) + 4
        if not (min_total_labels <= total_labels <= max_total_labels):
            continue
        body_ids = (FIM_PREFIX_ID, *p_ids, FIM_SUFFIX_ID, *s_ids, FIM_MIDDLE_ID, *m_ids)
        ctrl_mask = (
            True,
            *([False] * len(p_ids)),
            True,
            *([False] * len(s_ids)),
            True,
            *([False] * len(m_ids)),
        )
        mid_mask = (
            False,
            *([False] * len(p_ids)),
            False,
            *([False] * len(s_ids)),
            False,
            *([True] * len(m_ids)),
        )
        return EncodedStructuredRecord(
            body_ids=body_ids,
            control_mask=ctrl_mask,
            assistant_payload_mask=mid_mask,
            kind="fim_psm",
        )
    return None


# ---------------------------------------------------------------------------
# Fail-closed dataset adapters (SmolTalk2, OpenThoughts3, Synth-APIGen)
# ---------------------------------------------------------------------------


def _parse_tool_decl(obj: object) -> ToolDeclaration:
    if not isinstance(obj, dict):
        raise ValueError("Tool schema must be a JSON object")
    d = cast("dict[str, object]", obj)
    fn_obj = d.get("function") if d.get("type") == "function" and isinstance(d.get("function"), dict) else d
    fn = cast("dict[str, object]", fn_obj)
    name = fn.get("name")
    desc = fn.get("description", "")
    params = fn.get("parameters", {"type": "object", "properties": {}})
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Tool schema missing string name")
    if not isinstance(desc, str):
        raise ValueError("Tool schema description must be string")
    if isinstance(params, str):
        parsed_p = safe_parse_json_or_py_literal(params)
        if not isinstance(parsed_p, dict):
            raise ValueError("Tool parameters string did not parse to dict")
        params_dict = parsed_p
    elif isinstance(params, dict):
        params_dict = cast("dict[str, JsonValue]", params)
    else:
        raise ValueError("Tool parameters must be dict")
    return ToolDeclaration(name=name.strip(), description=desc, parameters=params_dict)


def _extract_tools_from_raw(raw_tools: object) -> tuple[ToolDeclaration, ...]:
    if raw_tools is None or raw_tools == "" or raw_tools == []:
        return ()
    items: list[object] = []
    if isinstance(raw_tools, list):
        for elem in cast("list[object]", raw_tools):
            if isinstance(elem, str) and elem.strip():
                items.extend(_parse_tools_string(elem))
            elif isinstance(elem, dict):
                items.append(cast("object", elem))
            else:
                raise ValueError("Unsupported element in tool list")
    elif isinstance(raw_tools, str):
        items.extend(_parse_tools_string(raw_tools))
    else:
        raise ValueError(f"Unsupported tools container {type(raw_tools).__name__}")
    out: list[ToolDeclaration] = []
    seen: set[str] = set()
    for item in items:
        decl = _parse_tool_decl(item)
        if decl.name in seen:
            raise ValueError(f"Duplicate tool declaration {decl.name!r}")
        seen.add(decl.name)
        out.append(decl)
    return tuple(out)


def _parse_tools_string(text: str) -> list[object]:
    stripped = text.strip()
    if not stripped:
        return []
    # Skip empty `<tools></tools>` mentions inside instruction prose before the actual tool block.
    non_empty = [m.group(1).strip() for m in _TOOLS_XML_RE.finditer(stripped) if m.group(1).strip()]
    body = non_empty[0] if non_empty else stripped
    try:
        parsed = safe_parse_json_or_py_literal(body)
        if isinstance(parsed, list):
            return cast("list[object]", parsed)
        if isinstance(parsed, dict):
            return [parsed]
        raise ValueError("Tool schema string must parse to object or list")
    except ValueError:
        # Smolagents emits newline-delimited JSON tool objects.
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if len(lines) <= 1:
            raise
        return [safe_parse_json_or_py_literal(ln) for ln in lines]


def _extract_optional_upstream_id(d: Mapping[str, object]) -> str | None:
    """Return validated non-empty upstream call/response ID, rejecting conflicting aliases."""
    found: str | None = None
    for key in ("id", "call_id", "tool_call_id", "tool_use_id"):
        if key in d and d[key] is not None:
            val = d[key]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Invalid empty/non-string upstream {key!r}")
            norm = val.strip()
            if found is not None and found != norm:
                raise ValueError(f"Conflicting upstream IDs in envelope: {found!r} vs {norm!r}")
            found = norm
    return found


def _extract_optional_tool_name(d: Mapping[str, object]) -> str | None:
    """Return validated non-empty tool name if supplied in `d`, raising on invalid non-None values."""
    if "name" not in d or d["name"] is None:
        return None
    val = d["name"]
    if not isinstance(val, str) or not val.strip():
        raise ValueError("Invalid empty/non-string tool name")
    return val.strip()


def _parse_call_object(obj: object, call_idx: int) -> tuple[ToolCall, str | None]:
    if not isinstance(obj, dict):
        raise ValueError("Tool call must be a dict")
    d = cast("dict[str, object]", obj)
    upstream_id = _extract_optional_upstream_id(d)
    name = d.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Tool call missing name")
    raw_args = d.get("arguments", {})
    if isinstance(raw_args, str):
        parsed_a = safe_parse_json_or_py_literal(raw_args)
        if not isinstance(parsed_a, dict):
            raise ValueError("Tool call arguments string must parse to dict")
        args_dict = parsed_a
    elif isinstance(raw_args, dict):
        args_dict = cast("dict[str, JsonValue]", raw_args)
    else:
        raise ValueError("Tool call arguments must be dict")
    return ToolCall(id=f"c{call_idx}", name=name.strip(), arguments=args_dict), upstream_id


def _split_think(text: str) -> tuple[str | None, str]:
    m = _THINK_TAG_RE.match(text)
    if m is None:
        return None, text
    think_body = m.group(1).strip()
    rest = m.group(2)
    return (think_body if think_body else None), rest


def adapt_smoltalk2_row(  # noqa: PLR0912, PLR0915
    row: Mapping[str, object],
    *,
    first_exchange_only: bool = False,
    require_think: bool = False,
    forbid_think: bool = False,
    require_closed_tool_loop: bool = False,
    allow_call_only: bool = False,
    translate_smolagents_final_answer: bool = False,
) -> ChatConversation | None:
    """Adapt one SmolTalk2 SFT row into a strict `ChatConversation`, or return `None` to quarantine."""
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None
    msgs = cast("list[Mapping[str, object]]", raw_msgs)
    kwargs = row.get("chat_template_kwargs")
    kw_map: Mapping[str, object] = (
        cast("Mapping[str, object]", kwargs) if isinstance(kwargs, dict) else {}
    )

    sys_parts: list[str] = []
    custom_inst = kw_map.get("custom_instructions")
    if isinstance(custom_inst, str) and custom_inst.strip():
        sys_parts.append(custom_inst.strip())

    raw_xml_tools = kw_map.get("xml_tools")
    raw_py_tools = kw_map.get("python_tools")
    if raw_py_tools not in (None, "", []):
        # Reject unsupported Python-code tool calling schemas cleanly.
        return None
    try:
        tools = _extract_tools_from_raw(raw_xml_tools)
    except ValueError:
        return None

    if translate_smolagents_final_answer:
        tools = tuple(t for t in tools if t.name != "final_answer")

    turns: list[ChatTurn] = []
    call_counter = 0
    seen_upstream_call_ids: set[str] = set()
    pending_calls: list[tuple[ToolCall, str | None]] = []
    pending_tool_resps: dict[int, ToolResponse] = {}
    saw_real_tool_loop = False
    saw_think = False

    def _flush_tool_resps() -> bool:
        nonlocal pending_calls, pending_tool_resps, saw_real_tool_loop
        if not pending_tool_resps:
            return True
        if len(pending_tool_resps) != len(pending_calls):
            return False
        ordered = tuple(pending_tool_resps[i] for i in range(len(pending_calls)))
        turns.append(ChatTurn(role="tool", tool_responses=ordered))
        saw_real_tool_loop = True
        pending_calls = []
        pending_tool_resps = {}
        return True

    for msg in msgs:
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        if role == "system":
            if turns:
                return None
            # Strip embedded <tools>...</tools> from system message if tools are also provided.
            clean_sys = _TOOLS_XML_RE.sub("", content).strip()
            if not tools:
                xml_matches = [m.group(0) for m in _TOOLS_XML_RE.finditer(content) if m.group(1).strip()]
                if xml_matches:
                    try:
                        tools = _extract_tools_from_raw(xml_matches[0])
                        if translate_smolagents_final_answer:
                            tools = tuple(t for t in tools if t.name != "final_answer")
                    except ValueError:
                        return None
            if clean_sys and clean_sys not in sys_parts:
                sys_parts.append(clean_sys)
            continue

        if not turns and (sys_parts or tools):
            turns.append(ChatTurn(role="system", content="\n".join(sys_parts), tools=tools))

        if role == "user":
            if not _flush_tool_resps():
                return None
            if pending_calls:
                return None
            if not content.strip():
                return None
            turns.append(ChatTurn(role="user", content=content))
            continue

        if role == "tool":
            if not pending_calls:
                return None
            try:
                msg_upstream_id = _extract_optional_upstream_id(msg)
                msg_tool_name = _extract_optional_tool_name(msg)
            except ValueError:
                return None
            resp_matches = cast("list[str]", _TOOL_RESP_TAG_RE.findall(content))
            if resp_matches:
                # Reject unexpected prose outside matched <tool_response> blocks.
                if _TOOL_RESP_TAG_RE.sub("", content).strip():
                    return None
                raw_resps = resp_matches
            else:
                if "<tool_response>" in content or "</tool_response>" in content:
                    return None
                raw_resps = [content]
            if (msg_upstream_id is not None or msg_tool_name is not None) and len(raw_resps) != 1:
                return None
            for raw_r in raw_resps:
                if len(pending_tool_resps) >= len(pending_calls):
                    return None
                try:
                    parsed_r = safe_parse_json_or_py_literal(raw_r)
                except ValueError:
                    parsed_r = raw_r.strip()
                env_id: str | None = msg_upstream_id
                env_name: str | None = msg_tool_name
                if isinstance(parsed_r, dict):
                    try:
                        dict_id = _extract_optional_upstream_id(parsed_r)
                        dict_name = _extract_optional_tool_name(parsed_r)
                    except ValueError:
                        return None
                    if dict_id is not None:
                        if env_id is not None and env_id != dict_id:
                            return None
                        env_id = dict_id
                    if dict_name is not None:
                        if env_name is not None and env_name != dict_name:
                            return None
                        env_name = dict_name
                matched_idx: int | None = None
                if env_id is not None:
                    # Strict upstream ID matching: reject mismatched or unknown IDs.
                    for idx_c, (_tc, up_id) in enumerate(pending_calls):
                        if idx_c not in pending_tool_resps and up_id == env_id:
                            matched_idx = idx_c
                            break
                    if matched_idx is None:
                        return None
                else:
                    # Positional matching ONLY when unambiguous (no upstream ID on pending call or single call).
                    next_unmatched = next(
                        i for i in range(len(pending_calls)) if i not in pending_tool_resps
                    )
                    _, cand_up_id = pending_calls[next_unmatched]
                    if cand_up_id is not None and len(pending_calls) > 1:
                        return None
                    matched_idx = next_unmatched
                matched_call = pending_calls[matched_idx][0]
                if env_name is not None and env_name != matched_call.name:
                    return None
                if (
                    isinstance(parsed_r, dict)
                    and "content" in parsed_r
                    and set(parsed_r.keys()) <= {"id", "call_id", "tool_call_id", "tool_use_id", "name", "content"}
                ):
                    parsed_r = parsed_r["content"]
                pending_tool_resps[matched_idx] = ToolResponse(
                    id=matched_call.id, name=matched_call.name, content=parsed_r
                )
            continue

        if role == "assistant":
            if not _flush_tool_resps():
                return None
            if pending_calls:
                return None
            think_text, body = _split_think(content)
            if think_text is not None:
                saw_think = True
                if forbid_think:
                    return None
            call_matches = cast("list[str]", _TOOL_CALL_TAG_RE.findall(body))
            if call_matches:
                # Reject prose mixed outside <tool_call>...</tool_call> tags.
                if _TOOL_CALL_TAG_RE.sub("", body).strip():
                    return None
                parsed_calls_with_ids: list[tuple[ToolCall, str | None]] = []
                for raw_c in call_matches:
                    try:
                        obj = safe_parse_json_or_py_literal(raw_c)
                        tc, up_id = _parse_call_object(obj, call_counter)
                        if up_id is not None:
                            if up_id in seen_upstream_call_ids:
                                return None
                            seen_upstream_call_ids.add(up_id)
                        parsed_calls_with_ids.append((tc, up_id))
                        call_counter += 1
                    except ValueError:
                        return None
                parsed_calls = [tc for tc, _ in parsed_calls_with_ids]
                if (
                    translate_smolagents_final_answer
                    and len(parsed_calls) == 1
                    and parsed_calls[0].name == "final_answer"
                ):
                    if "answer" not in parsed_calls[0].arguments:
                        return None
                    ans_val = parsed_calls[0].arguments["answer"]
                    if ans_val is None:
                        return None
                    ans_str = ans_val if isinstance(ans_val, str) else _dumps_canonical_validated(ans_val)
                    if not ans_str.strip():
                        return None
                    turns.append(ChatTurn(role="assistant", content=ans_str, think=think_text))
                else:
                    if translate_smolagents_final_answer and any(
                        c.name == "final_answer" for c in parsed_calls
                    ):
                        return None
                    turns.append(
                        ChatTurn(role="assistant", think=think_text, tool_calls=tuple(parsed_calls))
                    )
                    pending_calls = parsed_calls_with_ids
            else:
                if "<tool_call>" in body or "</tool_call>" in body:
                    return None
                clean_body = body.strip()
                if not clean_body:
                    return None
                turns.append(ChatTurn(role="assistant", content=clean_body, think=think_text))
            if first_exchange_only and not pending_calls:
                break
            continue

        return None

    if not _flush_tool_resps():
        return None
    if require_think and not saw_think:
        return None
    is_call_only = bool(allow_call_only and pending_calls)
    if require_closed_tool_loop and not saw_real_tool_loop and not is_call_only:
        return None
    try:
        return ChatConversation(turns=tuple(turns), call_only=is_call_only)
    except ValueError:
        return None


def adapt_openthoughts_row(row: Mapping[str, object]) -> ChatConversation | None:
    """Adapt one OpenThoughts3 reasoning row (`conversations` or `messages`) with verified `<think>`."""
    raw_msgs = row.get("messages") or row.get("conversations")
    if not isinstance(raw_msgs, list):
        return None
    msg_list = cast("list[Mapping[str, object]]", raw_msgs)
    if len(msg_list) < 2:
        return None
    norm_msgs: list[dict[str, object]] = []
    for item in msg_list:
        role = item.get("role") or item.get("from")
        val = item.get("content") if "content" in item else item.get("value")
        if not isinstance(role, str) or not isinstance(val, str):
            return None
        mapped = {"human": "user", "gpt": "assistant"}.get(role, role)
        norm_msgs.append({"role": mapped, "content": val})
    return adapt_smoltalk2_row({"messages": norm_msgs}, require_think=True)


def adapt_synth_apigen_row(row: Mapping[str, object]) -> ChatConversation | None:
    """Adapt one `argilla/Synth-APIGen-v0.1` call-prediction row (`call_only=True`)."""
    query = row.get("query")
    raw_tools = row.get("tools")
    raw_answers = row.get("answers")
    if not isinstance(query, str) or not query.strip():
        return None
    try:
        tools = _extract_tools_from_raw(raw_tools)
        if not tools:
            return None
        if isinstance(raw_answers, str):
            parsed_ans = safe_parse_json_or_py_literal(raw_answers)
        elif isinstance(raw_answers, list):
            _validate_json_value(cast("object", raw_answers))
            parsed_ans = cast("JsonValue", raw_answers)
        else:
            return None
        if not isinstance(parsed_ans, list) or not parsed_ans:
            return None
        calls_list: list[ToolCall] = []
        seen_apigen_ids: set[str] = set()
        for idx, obj in enumerate(parsed_ans):
            tc, up_id = _parse_call_object(obj, idx)
            if up_id is not None:
                if up_id in seen_apigen_ids:
                    return None
                seen_apigen_ids.add(up_id)
            calls_list.append(tc)
        calls = tuple(calls_list)
        return ChatConversation(
            turns=(
                ChatTurn(role="system", tools=tools),
                ChatTurn(role="user", content=query.strip()),
                ChatTurn(role="assistant", tool_calls=calls),
            ),
            call_only=True,
        )
    except ValueError:
        return None
