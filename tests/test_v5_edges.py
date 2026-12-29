"""Edge-case and error-contract tests for v5 chat format, local fixtures, and window-aware packer."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from aro.data.chat_format import (
    EOD_ID,
    FIM_MIDDLE_ID,
    FIM_PREFIX_ID,
    FIM_SUFFIX_ID,
    IM_END_ID,
    IM_START_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    TOOLS_OPEN_ID,
    V5_SPECIAL_TOKENS,
    ChatConversation,
    ChatTurn,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
    adapt_openthoughts_row,
    adapt_smoltalk2_row,
    adapt_synth_apigen_row,
    build_psm_fim_example,
    canonical_json,
    classify_conversation,
    encode_literal,
    parse_assistant_turn_ids,
    render_conversation,
    render_generation_prefix,
    safe_parse_json_or_py_literal,
)
from aro.data.local_tool_fixtures import generate_local_tool_loops
from aro.data.scaling_corpus import load_verified_tokenizer, token_id_byte_table
from aro.data.sota_corpus import train_sota_byte_bpe
from aro.data.v5_packer import (
    AtomicPlacement,
    LengthIndexedFillerPool,
    PackableRecord,
    allocate_integer_quotas,
    schedule_atomic_updates_with_report,
    verify_atomic_block_invariants,
)
from tests.tiny_corpus import pack_block

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from aro.data.chat_format import ChatRole, EncodedStructuredRecord
    from aro.data.v5_packer import PackedBlockResult

ONE_LINE_CODE = "x = [" + ", ".join(str(i) for i in range(120)) + "]"
OPENTHOUGHTS_REPLY = "<think>t</think>y"
TOOL_F: dict[str, object] = {"name": "f", "description": "d", "parameters": {}}


def _tiny_tok(tmp_path: Path) -> tuple[Tokenizer, tuple[bytes, ...]]:
    texts = [
        "system\nuser\nassistant\ntool\nHello world 2026 def foo(x): return x + 1\n",
        '{"arguments":{"x":1},"id":"c0","name":"foo"}\n',
    ] * 25
    rep = train_sota_byte_bpe(
        texts,
        tmp_path,
        vocab_size=400,
        max_utf8_bytes=32_000,
        special_tokens=V5_SPECIAL_TOKENS,
    )
    tok = load_verified_tokenizer(tmp_path / "tokenizer.json", expected_sha256=rep.tokenizer_sha256)
    return tok, token_id_byte_table(tok)


T_DECL = ToolDeclaration("f", "d", {"type": "object"})
T_CALL = ToolCall("c0", "f", {})
T_RESP = ToolResponse("c0", "f", {"ok": True})
SYSTEM_TURN = ChatTurn(role="system", tools=(T_DECL,))
USER_TURN = ChatTurn(role="user", content="hi")
CALL_TURN = ChatTurn(role="assistant", tool_calls=(T_CALL,))
TOOL_TURN = ChatTurn(role="tool", tool_responses=(T_RESP,))
ANSWER_TURN = ChatTurn(role="assistant", content="done")


@pytest.fixture(scope="module")
def tok_and_table(tmp_path_factory: pytest.TempPathFactory) -> tuple[Tokenizer, tuple[bytes, ...]]:
    return _tiny_tok(tmp_path_factory.mktemp("tiny_tok"))


def test_canonical_json_rejects_non_string_keys() -> None:
    assert canonical_json({"1": "a"}) == '{"1":"a"}'
    with pytest.raises(ValueError, match="strings"):
        _ = canonical_json({1: "a"})


def test_literal_parser_rejects_unary_minus_on_a_string() -> None:
    assert safe_parse_json_or_py_literal("-( 1 )") == -1
    with pytest.raises(ValueError, match="Malformed structured payload"):
        _ = safe_parse_json_or_py_literal("-( 'a' )")


@pytest.mark.parametrize("word_id", [len(V5_SPECIAL_TOKENS) - 1, len(V5_SPECIAL_TOKENS)])
def test_encode_literal_rejects_text_that_encodes_to_a_control_id(word_id: int) -> None:
    tok = Tokenizer(WordLevel({"hello": word_id}, unk_token="hello"))  # noqa: S106
    tok.encode_special_tokens = True
    if word_id >= len(V5_SPECIAL_TOKENS):
        assert tuple(encode_literal(tok, "hello")) == (word_id,)
        return
    with pytest.raises(ValueError, match="leaked control"):
        _ = encode_literal(tok, "hello")


@pytest.mark.parametrize(
    ("build", "match"),
    [
        pytest.param(lambda: ToolDeclaration(name=" ", description="d", parameters={}), "non-empty", id="blank-tool-name"),
        pytest.param(lambda: ToolCall(id="", name="f", arguments={}), "non-empty", id="empty-call-id"),
        pytest.param(lambda: ToolResponse(id="c0", name="", content=1), "non-empty", id="empty-response-name"),
        pytest.param(lambda: ChatTurn(role=cast("ChatRole", cast("object", "admin")), content="x"), "Unsupported role", id="unknown-role"),
        pytest.param(lambda: ChatTurn(role="user", content="x", think="t"), "Only assistant", id="user-think"),
        pytest.param(lambda: ChatTurn(role="user", content="x", tools=(T_DECL,)), "system turn", id="user-tools"),
        pytest.param(lambda: ChatTurn(role="user", content="x", tool_calls=(T_CALL,)), "assistant turns", id="user-tool-calls"),
        pytest.param(lambda: ChatTurn(role="user", content="x", tool_responses=(T_RESP,)), "tool turns", id="user-tool-responses"),
        pytest.param(lambda: ChatTurn(role="system", content=" "), "System turn", id="blank-system"),
        pytest.param(lambda: ChatTurn(role="user", content=" "), "User turn", id="blank-user"),
        pytest.param(lambda: ChatTurn(role="tool", content="bad", tool_responses=(T_RESP,)), "Tool turn", id="tool-with-text"),
    ],
)
def test_chat_dataclasses_reject_invalid_fields(build: Callable[[], object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _ = build()


@pytest.mark.parametrize(
    ("turns", "call_only"),
    [
        pytest.param((USER_TURN, ANSWER_TURN), False, id="chat"),
        pytest.param((SYSTEM_TURN, USER_TURN, CALL_TURN, TOOL_TURN, ANSWER_TURN), False, id="tool-loop"),
        pytest.param((SYSTEM_TURN, USER_TURN, CALL_TURN), True, id="call-only"),
    ],
)
def test_conversation_accepts_well_formed_turn_sequences(turns: tuple[ChatTurn, ...], call_only: bool) -> None:  # noqa: FBT001
    assert ChatConversation(turns=turns, call_only=call_only).turns == turns


@pytest.mark.parametrize(
    ("turns", "call_only", "match"),
    [
        pytest.param((), False, "at least one turn", id="no-turns"),
        pytest.param((ANSWER_TURN,), False, "First non-system", id="chat-without-user"),
        pytest.param((USER_TURN,), False, "at least one assistant", id="chat-without-assistant"),
        pytest.param((USER_TURN, ChatTurn(role="system", content="late"), ANSWER_TURN), False, "at most once", id="chat-late-system"),
        pytest.param((USER_TURN, TOOL_TURN, ANSWER_TURN), False, "Unexpected tool", id="chat-with-uncalled-tool-turn"),
        pytest.param((USER_TURN, ANSWER_TURN), True, "call_only", id="chat-marked-call-only"),
        pytest.param(
            (ChatTurn(role="system", tools=(T_DECL, T_DECL)), USER_TURN, CALL_TURN, TOOL_TURN, ANSWER_TURN),
            False, "Duplicate tool", id="loop-duplicate-tool-declaration",
        ),
        pytest.param(
            (ChatTurn(role="system", tools=(ToolDeclaration("g", "d", {"type": "object"}),)), USER_TURN, CALL_TURN, TOOL_TURN, ANSWER_TURN),
            False, "Undeclared tool", id="loop-undeclared-tool",
        ),
        pytest.param((SYSTEM_TURN, USER_TURN, CALL_TURN, ANSWER_TURN), False, "immediately followed", id="loop-without-tool-turn"),
        pytest.param(
            (SYSTEM_TURN, USER_TURN, CALL_TURN, ChatTurn(role="tool", tool_responses=(T_RESP, T_RESP)), ANSWER_TURN),
            False, "count must match", id="loop-extra-response",
        ),
        pytest.param(
            (SYSTEM_TURN, USER_TURN, CALL_TURN, ChatTurn(role="tool", tool_responses=(ToolResponse("c9", "f", {"ok": True}),)), ANSWER_TURN),
            False, "does not match", id="loop-response-id-mismatch",
        ),
        pytest.param((SYSTEM_TURN, USER_TURN, CALL_TURN, TOOL_TURN), False, "followed by an assistant", id="loop-without-answer"),
        pytest.param((SYSTEM_TURN, USER_TURN, CALL_TURN), False, "final assistant text", id="call-not-marked-call-only"),
    ],
)
def test_conversation_rejects_malformed_turn_sequences(turns: tuple[ChatTurn, ...], call_only: bool, match: str) -> None:  # noqa: FBT001
    with pytest.raises(ValueError, match=match):
        _ = ChatConversation(turns=turns, call_only=call_only)


def test_tools_only_system_turn_renders_without_content_separator(tok_and_table: tuple[Tokenizer, tuple[bytes, ...]]) -> None:
    tok, _ = tok_and_table
    conv = ChatConversation(turns=(SYSTEM_TURN, USER_TURN, ANSWER_TURN))
    assert classify_conversation(conv) == "chat"
    sys_header = (IM_START_ID, *encode_literal(tok, "system\n"))
    assert render_conversation(tok, conv).body_ids[: len(sys_header) + 1] == (*sys_header, TOOLS_OPEN_ID)


def test_generation_prefix_requires_a_turn(tok_and_table: tuple[Tokenizer, tuple[bytes, ...]]) -> None:
    with pytest.raises(ValueError, match="at least one turn"):
        _ = render_generation_prefix(tok_and_table[0], ())


@pytest.mark.parametrize(
    ("payload", "tail", "stop_reason"),
    [
        pytest.param('{"arguments":{},"id":"c0","name":"f"}', (IM_END_ID,), "im_end", id="closed-turn"),
        pytest.param('{"arguments":{},"id":"c0","name":"f"}', (), "max_tokens", id="unterminated-turn"),
        pytest.param('{"arguments":{},"id":"c0","name":"f"}', (EOD_ID,), "eod_error", id="eod-instead-of-im-end"),
        pytest.param('{"arguments":{},"id":"c0","name":"f"}', (THINK_CLOSE_ID,), "invalid_control", id="stray-think-close"),
        pytest.param("[1,2]", (IM_END_ID,), "invalid_control", id="payload-not-an-object"),
        pytest.param('{"arguments":{},"id":1,"name":"f"}', (IM_END_ID,), "invalid_control", id="non-string-call-id"),
    ],
)
def test_parser_stop_reason_after_a_tool_call(
    tok_and_table: tuple[Tokenizer, tuple[bytes, ...]], payload: str, tail: tuple[int, ...], stop_reason: str
) -> None:
    tok, byte_table = tok_and_table
    ids = (TOOL_CALL_OPEN_ID, *encode_literal(tok, payload), TOOL_CALL_CLOSE_ID, *tail)
    assert parse_assistant_turn_ids(ids, byte_table).stop_reason == stop_reason


@pytest.mark.parametrize("open_id", [THINK_OPEN_ID, TOOL_CALL_OPEN_ID])
def test_parser_stop_reason_inside_an_open_block(tok_and_table: tuple[Tokenizer, tuple[bytes, ...]], open_id: int) -> None:
    tok, byte_table = tok_and_table
    body = encode_literal(tok, "{}")
    assert parse_assistant_turn_ids((open_id, *body), byte_table).stop_reason == "max_tokens"
    assert parse_assistant_turn_ids((open_id, *body, TOOLS_OPEN_ID), byte_table).stop_reason == "invalid_control"


def _assert_fim_excerpt(
    fim: EncodedStructuredRecord | None,
    code: str,
    byte_table: tuple[bytes, ...],
    *,
    min_labels: int,
    max_labels: int,
) -> None:
    assert fim is not None
    assert min_labels <= fim.total_labels_with_eod <= max_labels
    assert fim.body_ids[0] == FIM_PREFIX_ID
    suf_idx = fim.body_ids.index(FIM_SUFFIX_ID)
    mid_idx = fim.body_ids.index(FIM_MIDDLE_ID)

    def _text(ids: tuple[int, ...]) -> str:
        return b"".join(byte_table[i] for i in ids).decode("utf-8")

    prefix = _text(fim.body_ids[1:suf_idx])
    suffix = _text(fim.body_ids[suf_idx + 1 : mid_idx])
    middle = _text(fim.body_ids[mid_idx + 1 :])
    assert prefix
    assert suffix
    assert middle
    assert prefix + middle + suffix in code


def test_fim_example_is_a_bounded_contiguous_excerpt(tok_and_table: tuple[Tokenizer, tuple[bytes, ...]]) -> None:
    tok, byte_table = tok_and_table
    many_lines = "".join(f"def fn_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(400))
    fim_lines = build_psm_fim_example(tok, many_lines, "big.py", min_total_labels=64, max_total_labels=512)
    _assert_fim_excerpt(fim_lines, many_lines, byte_table, min_labels=64, max_labels=512)
    # Code with no newline can only be cut at character boundaries.
    fim_chars = build_psm_fim_example(tok, ONE_LINE_CODE, "one.py", min_total_labels=32, max_total_labels=512)
    _assert_fim_excerpt(fim_chars, ONE_LINE_CODE, byte_table, min_labels=32, max_labels=512)


@pytest.mark.parametrize(
    ("code", "min_labels", "max_labels"),
    [
        pytest.param("", 32, 512, id="empty"),
        pytest.param("short\n", 32, 512, id="too-short"),
        pytest.param(ONE_LINE_CODE + "\x00", 32, 512, id="nul-byte"),
        pytest.param(ONE_LINE_CODE, 10_000, 20_000, id="fewer-labels-than-minimum"),
    ],
)
def test_fim_example_rejects_unusable_code(
    tok_and_table: tuple[Tokenizer, tuple[bytes, ...]], code: str, min_labels: int, max_labels: int
) -> None:
    tok, _ = tok_and_table
    assert build_psm_fim_example(tok, code, "one.py", min_total_labels=min_labels, max_total_labels=max_labels) is None


def _smoltalk_row(*messages: tuple[object, object], **kwargs: object) -> dict[str, object]:
    row: dict[str, object] = {"messages": [{"role": role, "content": content} for role, content in messages]}
    if kwargs:
        row["chat_template_kwargs"] = kwargs
    return row


def test_smoltalk2_accepts_plain_chat_and_tool_declarations() -> None:
    plain = adapt_smoltalk2_row(_smoltalk_row(("user", "q"), ("assistant", "a")))
    assert plain is not None
    assert [(t.role, t.content) for t in plain.turns] == [("user", "q"), ("assistant", "a")]
    declared = adapt_smoltalk2_row(_smoltalk_row(("user", "q"), ("assistant", "a"), xml_tools=[TOOL_F]))
    assert declared is not None
    assert [d.name for d in declared.turns[0].tools] == ["f"]


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"python_tools": ["x"]}, id="python-tools"),
        pytest.param({"xml_tools": 123}, id="tools-not-a-list"),
        pytest.param({"xml_tools": ["not json"]}, id="tool-not-json"),
        pytest.param({"xml_tools": [123]}, id="tool-not-an-object"),
        pytest.param({"xml_tools": [TOOL_F, TOOL_F]}, id="duplicate-tool"),
        pytest.param({"xml_tools": [{**TOOL_F, "parameters": "bad"}]}, id="parameters-not-json"),
        pytest.param({"xml_tools": [{**TOOL_F, "parameters": 5}]}, id="parameters-not-an-object"),
        pytest.param({"xml_tools": [{**TOOL_F, "description": 5}]}, id="description-not-a-string"),
    ],
)
def test_smoltalk2_rejects_bad_tool_declarations(kwargs: dict[str, object]) -> None:
    assert adapt_smoltalk2_row(_smoltalk_row(("user", "q"), ("assistant", "a"), **kwargs)) is None


@pytest.mark.parametrize(
    "row",
    [
        pytest.param({}, id="no-messages"),
        pytest.param({"messages": "not_a_list"}, id="messages-not-a-list"),
        pytest.param(_smoltalk_row(("user", "q")), id="no-assistant"),
        pytest.param(_smoltalk_row(("user", 123), ("assistant", "a")), id="non-string-content"),
        pytest.param(_smoltalk_row(("unknown", "q"), ("assistant", "a")), id="unknown-role"),
        pytest.param(_smoltalk_row(("user", "   "), ("assistant", "a")), id="blank-user"),
        pytest.param(_smoltalk_row(("user", "q"), ("assistant", "   ")), id="blank-assistant"),
        pytest.param(_smoltalk_row(("tool", "q"), ("assistant", "a")), id="leading-tool-turn"),
        pytest.param(_smoltalk_row(("user", "q"), ("system", "late"), ("assistant", "a")), id="late-system"),
        pytest.param(_smoltalk_row(("user", "q"), ("assistant", "a <tool_call>")), id="unclosed-tool-call"),
    ],
)
def test_smoltalk2_rejects_malformed_messages(row: dict[str, object]) -> None:
    assert adapt_smoltalk2_row(row) is None


def test_smoltalk2_embedded_tools_first_exchange_and_think_filters() -> None:
    system = 'Help.<tools>{"type":"function","function":{"name":"f","description":"d","parameters":"{\\"type\\":\\"object\\"}"}}</tools>'
    row = _smoltalk_row(
        ("system", system), ("user", "q1"), ("assistant", "<think>t</think>a1"), ("user", "q2"), ("assistant", "a2")
    )
    full = adapt_smoltalk2_row(row)
    assert full is not None
    assert len(full.turns) == 5
    first = adapt_smoltalk2_row(row, first_exchange_only=True, require_think=True)
    assert first is not None
    assert first.turns == full.turns[:3]
    assert first.turns[0].tools == (ToolDeclaration("f", "d", {"type": "object"}),)
    assert (first.turns[2].think, first.turns[2].content) == ("t", "a1")
    assert adapt_smoltalk2_row(row, forbid_think=True) is None
    assert adapt_smoltalk2_row(_smoltalk_row(("user", "q"), ("assistant", "a")), require_think=True) is None
    bad_tools = _smoltalk_row(("system", "Help.<tools>bad json</tools>"), ("user", "q1"), ("assistant", "a1"))
    assert adapt_smoltalk2_row(bad_tools) is None


CALL_F = "<tool_call>{'name': 'f', 'arguments': {}}</tool_call>"


def test_smoltalk2_tool_loop_assigns_matching_call_and_response_ids() -> None:
    conv = adapt_smoltalk2_row(
        _smoltalk_row(
            ("user", "q"), ("assistant", CALL_F), ("tool", "<tool_response>1</tool_response>"), ("assistant", "done"),
            xml_tools=[TOOL_F],
        )
    )
    assert conv is not None
    assert [t.role for t in conv.turns] == ["system", "user", "assistant", "tool", "assistant"]
    (call,) = conv.turns[2].tool_calls
    assert (call.name, call.arguments) == ("f", {})
    assert conv.turns[3].tool_responses == (ToolResponse(call.id, "f", 1),)


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(
            (("user", "q"), ("assistant", CALL_F), ("user", "skipped tool"), ("assistant", "done")), id="user-turn-instead-of-response"
        ),
        pytest.param((("user", "q"), ("assistant", CALL_F), ("assistant", "done")), id="missing-response"),
        pytest.param(
            (
                ("user", "q"), ("assistant", CALL_F),
                ("tool", "<tool_response>1</tool_response><tool_response>2</tool_response>"), ("assistant", "done"),
            ),
            id="two-responses-for-one-call",
        ),
        pytest.param(
            (
                ("user", "q"), ("assistant", "<tool_call>not json</tool_call>"),
                ("tool", "<tool_response>1</tool_response>"), ("assistant", "done"),
            ),
            id="call-not-json",
        ),
        pytest.param(
            (
                ("user", "q"), ("assistant", CALL_F),
                ("tool", "prose <tool_response>1</tool_response>"), ("assistant", "done"),
            ),
            id="prose-around-response",
        ),
    ],
)
def test_smoltalk2_rejects_broken_tool_loops(messages: tuple[tuple[object, object], ...]) -> None:
    assert adapt_smoltalk2_row(_smoltalk_row(*messages, xml_tools=[TOOL_F])) is None


def test_smolagents_final_answer_becomes_assistant_text() -> None:
    def _adapt(content: str) -> ChatConversation | None:
        return adapt_smoltalk2_row(
            _smoltalk_row(("user", "q"), ("assistant", content), xml_tools=[TOOL_F, {**TOOL_F, "name": "final_answer"}]),
            translate_smolagents_final_answer=True,
        )

    final = "<tool_call>{'name': 'final_answer', 'arguments': {'answer': 'x'}}</tool_call>"
    conv = _adapt(final)
    assert conv is not None
    assert (conv.turns[-1].content, conv.turns[-1].tool_calls) == ("x", ())
    assert _adapt(final.replace("'x'", "'   '")) is None
    assert _adapt(CALL_F + final) is None


def _openthoughts_row(first_from: object, *values: str) -> dict[str, object]:
    speakers: list[object] = [first_from, "gpt"]
    return {"conversations": [{"from": who, "value": val} for who, val in zip(speakers, values, strict=False)]}


def test_openthoughts_row_needs_a_human_and_a_reply() -> None:
    accepted = adapt_openthoughts_row(_openthoughts_row("human", "x", OPENTHOUGHTS_REPLY))
    assert accepted is not None
    assert [t.role for t in accepted.turns] == ["user", "assistant"]
    assert adapt_openthoughts_row({}) is None
    assert adapt_openthoughts_row(_openthoughts_row("human", "x")) is None
    assert adapt_openthoughts_row(_openthoughts_row(1, "x", OPENTHOUGHTS_REPLY)) is None


APIGEN_CALL: dict[str, object] = {"id": "c1", "name": "f", "arguments": '{"a": 1}'}


def test_synth_apigen_row_becomes_a_call_only_conversation() -> None:
    conv = adapt_synth_apigen_row({"query": "q", "tools": [TOOL_F], "answers": [APIGEN_CALL]})
    assert conv is not None
    assert conv.call_only
    assert [(c.name, c.arguments) for c in conv.turns[-1].tool_calls] == [("f", {"a": 1})]


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"query": None}, id="no-query"),
        pytest.param({"tools": []}, id="no-tools"),
        pytest.param({"answers": []}, id="no-answers"),
        pytest.param({"answers": 123}, id="answers-not-a-list"),
        pytest.param({"answers": '{"not": "a list"}'}, id="answers-json-not-a-list"),
        pytest.param({"answers": [{**APIGEN_CALL, "arguments": 5}]}, id="arguments-not-an-object"),
        pytest.param({"answers": [APIGEN_CALL, APIGEN_CALL]}, id="duplicate-call-id"),
    ],
)
def test_synth_apigen_rejects_malformed_rows(override: dict[str, object]) -> None:
    assert adapt_synth_apigen_row({"query": "q", "tools": [TOOL_F], "answers": [APIGEN_CALL], **override}) is None


def test_local_tool_loops_honours_count() -> None:
    assert list(generate_local_tool_loops(count=0)) == []
    assert len(list(generate_local_tool_loops(count=3))) == 3


@pytest.mark.parametrize(
    ("total", "ppm", "match"),
    [
        pytest.param(0, {"a": 1_000_000}, "positive", id="zero-total"),
        pytest.param(10, {"a": 500_000}, "1_000_000", id="ppm-does-not-sum-to-a-million"),
        pytest.param(10, {"a": -1, "b": 1_000_001}, "Negative", id="negative-ppm"),
    ],
)
def test_integer_quotas_reject_invalid_inputs(total: int, ppm: dict[str, int], match: str) -> None:
    assert allocate_integer_quotas(10, {"a": 1_000_000}) == {"a": 10}
    with pytest.raises(ValueError, match=match):
        _ = allocate_integer_quotas(total, ppm)


def test_filler_pool_fills_a_gap_only_with_an_exact_subset() -> None:
    pool = LengthIndexedFillerPool(
        [
            PackableRecord("raw", "r3a", (40, 41), atomic=False),
            PackableRecord("raw", "r3b", (40, 41), atomic=False),
            PackableRecord("raw", "r5a", (40, 41, 42, 43), atomic=False),
        ]
    )
    assert pool.pop_exact(0) == []
    assert not pool.can_exact_fill(-1)
    assert not pool.can_exact_fill(2)
    assert not pool.can_exact_fill(9000)
    with pytest.raises(RuntimeError, match="No exact filler"):
        _ = pool.pop_exact(7)
    assert pool.total_docs == 3
    # 11 needs all three docs: no single doc or pair sums to it.
    assert {r.parent_id for r in pool.pop_exact(11)} == {"r3a", "r3b", "r5a"}
    assert pool.total_docs == 0


def _block_ids(**overrides: int) -> NDArray[np.uint16]:
    """Two streams of two 4-label updates, with documents ending at labels 3, 8 and 16."""
    arr = np.full(17, 40, dtype="<u2")
    arr[[0, 3, 8, 16]] = EOD_ID
    for name, value in overrides.items():
        arr[int(name.removeprefix("at_"))] = value
    return arr


@pytest.mark.parametrize(
    ("arr", "placement", "match"),
    [
        pytest.param(_block_ids()[:10], (1, 3), "stored IDs", id="truncated-block"),
        pytest.param(_block_ids(at_0=5), (1, 3), "EOD seed", id="missing-seed"),
        pytest.param(_block_ids(at_16=5), (1, 3), "Stream 1 must end on EOD", id="last-stream-open"),
        pytest.param(_block_ids(at_8=5), (1, 3), "Stream 0", id="first-stream-open"),
        pytest.param(_block_ids(), (15, 4), "out of block bounds", id="record-past-block-end"),
        pytest.param(_block_ids(at_3=42), (1, 3), "does not end on EOD", id="record-without-eod"),
        pytest.param(_block_ids(), (4, 5), "crosses", id="record-crosses-update"),
    ],
)
def test_block_invariant_verifier_rejects_each_violation(arr: NDArray[np.uint16], placement: tuple[int, int], match: str) -> None:
    def _verify(ids: NDArray[np.uint16], pos: int, label_len: int) -> None:
        verify_atomic_block_invariants(
            ids, updates=2, streams=2, seq_len=4, placements=[AtomicPlacement(0, 0, 0, pos, label_len, "c", "p", "chat")]
        )

    _verify(_block_ids(), 1, 3)
    with pytest.raises(ValueError, match=match):
        _verify(arr, *placement)


def _byte_lengths() -> NDArray[np.uint16]:
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    return blens


def _short_fillers() -> list[PackableRecord]:
    return [
        PackableRecord("filler", f"f_{k}_{j}", np.full(k - 1, 50, dtype="<u2"), atomic=False)
        for k in range(2, 9)
        for j in range(16)
    ]


def _atomic(name: str, label_len: int) -> PackableRecord:
    return PackableRecord("chat", name, (40,) * (label_len - 1), atomic=True, kind="chat")


def _pack(
    root: Path,
    *,
    updates: int,
    atomic: Mapping[int, Sequence[PackableRecord]],
    raw: Sequence[PackableRecord] = (),
    fillers: Sequence[PackableRecord] = (),
) -> PackedBlockResult:
    return pack_block(
        root_dir=root, subdir="edge", block_id=0, updates=updates, streams=1, seq_len=8,
        atomic_by_update=atomic, raw_stream=raw, filler_records=fillers, byte_lengths=_byte_lengths(),
        tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
        provenance="p", deduplication="d",
    )


def test_pack_places_adjacent_partial_atomics_and_fills_around_them(tmp_path: Path) -> None:
    body = np.full(5, 40, dtype="<u2")
    atomic = {u: [PackableRecord("chat", f"a{u}", body, atomic=True, kind="chat")] for u in (0, 1)}
    res = _pack(tmp_path, updates=4, atomic=atomic, fillers=_short_fillers())
    assert res.record.token_count == 33
    assert res.targets_by_source == {"chat": 12, "filler": 20}
    assert [(p.update_idx, p.parent_id, p.label_len) for p in res.placements] == [(0, "a0", 6), (1, "a1", 6)]
    for p in res.placements:
        first_update = (p.global_label_pos - 1) // 8
        last_update = (p.global_label_pos + p.label_len - 2) // 8
        assert first_update == last_update == p.update_idx


def test_pack_skips_an_oversized_raw_doc_and_uses_the_exact_fit(tmp_path: Path) -> None:
    raw = [
        PackableRecord("raw", "too_big", (50,) * 40, atomic=False),
        PackableRecord("raw", "exact", (50,) * 31, atomic=False),
    ]
    res = _pack(tmp_path, updates=4, atomic={}, raw=raw, fillers=_short_fillers())
    assert res.record.token_count == 33
    assert res.record.num_docs == 1
    assert res.targets_by_source == {"raw": 32}


@pytest.mark.parametrize(
    ("updates", "atomic", "with_fillers", "expected"),
    [
        pytest.param(0, {}, True, (ValueError, "positive"), id="no-updates"),
        pytest.param(3, {5: [_atomic("p0", 3)]}, True, (ValueError, "outside"), id="update-outside-block"),
        pytest.param(
            3, {0: [PackableRecord("chat", "p0", (40, 40), atomic=False)]}, True, (ValueError, "atomic=True"), id="non-atomic-record"
        ),
        pytest.param(3, {0: [_atomic("p0", 10)]}, True, (ValueError, "label_len"), id="record-longer-than-seq-len"),
        pytest.param(3, {0: [_atomic("p0", 3), _atomic("p1", 3)]}, True, (ValueError, "> 1 streams"), id="more-records-than-streams"),
        pytest.param(3, {2: [_atomic("p0", 3)]}, False, (RuntimeError, "Last-update partial"), id="last-update-without-closer"),
        pytest.param(
            3, {0: [_atomic("p0", 7)], 1: [_atomic("p1", 3)]}, True, (RuntimeError, "gap conflict"), id="one-label-gap"
        ),
    ],
)
def test_pack_rejects_invalid_atomic_schedules(
    tmp_path: Path,
    updates: int,
    atomic: dict[int, list[PackableRecord]],
    with_fillers: bool,  # noqa: FBT001
    expected: tuple[type[Exception], str],
) -> None:
    with pytest.raises(expected[0], match=expected[1]):
        _ = _pack(tmp_path, updates=updates, atomic=atomic, fillers=_short_fillers() if with_fillers else ())


@pytest.mark.parametrize("atomic", [{0: [_atomic("p0", 3)]}, {2: [_atomic("p0", 3)]}, {0: [_atomic("p0", 6)], 1: [_atomic("p1", 3)]}])
def test_pack_accepts_the_valid_counterparts_of_the_rejected_schedules(
    tmp_path: Path, atomic: dict[int, list[PackableRecord]]
) -> None:
    res = _pack(tmp_path, updates=3, atomic=atomic, fillers=_short_fillers())
    assert {(p.update_idx, p.parent_id) for p in res.placements} == {(u, r.parent_id) for u, recs in atomic.items() for r in recs}


def test_scheduler_rejects_phases_without_room() -> None:
    def _schedule(count: int, total_updates: int) -> dict[int, list[PackableRecord]]:
        recs = {"c": [_atomic(f"p{i}", 3) for i in range(count)]}
        return dict(schedule_atomic_updates_with_report(recs, total_updates=total_updates, streams=1, seq_len=8)[0])

    assert _schedule(0, 4) == {}
    # A partial record may use any update except the last one.
    assert sorted(_schedule(2, 3)) == [0, 1]
    with pytest.raises(RuntimeError, match="overflow"):
        _ = _schedule(3, 3)
    with pytest.raises(RuntimeError, match="No safe non-boundary update"):
        _ = _schedule(1, 1)
    with pytest.raises(ValueError, match=">= 1"):
        _ = _schedule(1, 0)
