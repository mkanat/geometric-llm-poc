"""Edge-case and error-contract tests for v5 chat format, local fixtures, and window-aware packer."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from aro.data import local_tool_fixtures as ltf
from aro.data import v5_packer as vp
from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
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
    PackableRecord,
    allocate_integer_quotas,
    pack_v5_block,
    schedule_atomic_updates,
    verify_atomic_block_invariants,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tokenizers import Tokenizer

    from aro.data.chat_format import ChatRole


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
        pretokenizer_style="v5_qwen",
    )
    tok = load_verified_tokenizer(tmp_path / "tokenizer.json", expected_sha256=rep.tokenizer_sha256)
    return tok, token_id_byte_table(tok)


def test_chat_format_json_ast_and_dataclass_validation_edges(tmp_path: Path) -> None:  # noqa: PLR0915
    tok, byte_table = _tiny_tok(tmp_path)

    # Canonical JSON non-string key & invalid constant checks.
    with pytest.raises(ValueError, match="strings"):
        _ = canonical_json({1: "a"})
    with pytest.raises(ValueError, match="Invalid JSON"):
        _ = safe_parse_json_or_py_literal("NaN", allow_python_literal=False)
    with pytest.raises(ValueError, match="Malformed structured payload"):
        _ = safe_parse_json_or_py_literal("-( 'a' )")

    # Literal leak guard when num_special_tokens exceeds an ordinary token ID.
    with pytest.raises(ValueError, match="leaked control"):
        _ = encode_literal(tok, "hello", num_special_tokens=10_000)

    # Dataclass validation edges.
    with pytest.raises(ValueError, match="non-empty"):
        _ = ToolDeclaration(name=" ", description="", parameters={})
    with pytest.raises(ValueError, match="non-empty"):
        _ = ToolCall(id="", name="f", arguments={})
    with pytest.raises(ValueError, match="non-empty"):
        _ = ToolResponse(id="c0", name="", content=1)

    t_decl = ToolDeclaration("f", "d", {"type": "object"})
    t_call = ToolCall("c0", "f", {})
    t_resp = ToolResponse("c0", "f", {"ok": True})
    with pytest.raises(ValueError, match="Unsupported role"):
        _ = ChatTurn(role=cast("ChatRole", cast("object", "admin")), content="x")
    with pytest.raises(ValueError, match="Only assistant"):
        _ = ChatTurn(role="user", content="x", think="t")
    with pytest.raises(ValueError, match="system turn"):
        _ = ChatTurn(role="user", content="x", tools=(t_decl,))
    with pytest.raises(ValueError, match="assistant turns"):
        _ = ChatTurn(role="user", content="x", tool_calls=(t_call,))
    with pytest.raises(ValueError, match="tool turns"):
        _ = ChatTurn(role="user", content="x", tool_responses=(t_resp,))
    with pytest.raises(ValueError, match="System turn"):
        _ = ChatTurn(role="system", content=" ")
    with pytest.raises(ValueError, match="User turn"):
        _ = ChatTurn(role="user", content=" ")
    with pytest.raises(ValueError, match="Tool turn"):
        _ = ChatTurn(role="tool", content="bad", tool_responses=(t_resp,))

    # Conversation state machine validation edges.
    with pytest.raises(ValueError, match="at least one turn"):
        _ = ChatConversation(turns=())
    with pytest.raises(ValueError, match="Duplicate tool"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="system", tools=(t_decl, t_decl)),
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", content="ok"),
            )
        )
    with pytest.raises(ValueError, match="First non-system"):
        _ = ChatConversation(turns=(ChatTurn(role="assistant", content="hi"),))
    with pytest.raises(ValueError, match="at most once"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="system", content="late"),
            )
        )
    with pytest.raises(ValueError, match="immediately followed"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="system", tools=(t_decl,)),
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", tool_calls=(t_call,)),
                ChatTurn(role="assistant", content="skip tool"),
            )
        )
    with pytest.raises(ValueError, match="count must match"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="system", tools=(t_decl,)),
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", tool_calls=(t_call,)),
                ChatTurn(role="tool", tool_responses=(t_resp, t_resp)),
                ChatTurn(role="assistant", content="done"),
            )
        )
    with pytest.raises(ValueError, match="does not match"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="system", tools=(t_decl,)),
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", tool_calls=(t_call,)),
                ChatTurn(role="tool", tool_responses=(ToolResponse("c9", "f", 1),)),
                ChatTurn(role="assistant", content="done"),
            )
        )
    with pytest.raises(ValueError, match="followed by an assistant"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="system", tools=(t_decl,)),
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", tool_calls=(t_call,)),
                ChatTurn(role="tool", tool_responses=(t_resp,)),
            )
        )
    with pytest.raises(ValueError, match="Unexpected tool"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="tool", tool_responses=(t_resp,)),
            )
        )
    with pytest.raises(ValueError, match="Undeclared tool"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="system", tools=(t_decl,)),
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", tool_calls=(ToolCall("c0", "other", {}),)),
            ),
            call_only=True,
        )
    with pytest.raises(ValueError, match="at least one assistant"):
        _ = ChatConversation(turns=(ChatTurn(role="user", content="hi"),))
    with pytest.raises(ValueError, match="call_only"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", content="plain"),
            ),
            call_only=True,
        )
    with pytest.raises(ValueError, match="final assistant text"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="system", tools=(t_decl,)),
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", tool_calls=(t_call,)),
            )
        )

    # Plain chat classification & rendering with no system text (tools only).
    plain_conv = ChatConversation(
        turns=(
            ChatTurn(role="system", tools=(t_decl,)),
            ChatTurn(role="user", content="hi"),
            ChatTurn(role="assistant", content="hello"),
        )
    )
    assert classify_conversation(plain_conv) == "chat"
    _ = render_conversation(tok, plain_conv)
    with pytest.raises(ValueError, match="at least one turn"):
        _ = render_generation_prefix(tok, ())

    # ID parser edge branches.
    assert parse_assistant_turn_ids((THINK_OPEN_ID, TOOLS_OPEN_ID), byte_table).stop_reason == "invalid_control"
    assert parse_assistant_turn_ids((TOOL_CALL_OPEN_ID, *encode_literal(tok, "{}")), byte_table).stop_reason == "max_tokens"
    assert parse_assistant_turn_ids((TOOL_CALL_OPEN_ID, TOOLS_OPEN_ID), byte_table).stop_reason == "invalid_control"
    assert (
        parse_assistant_turn_ids(
            (TOOL_CALL_OPEN_ID, *encode_literal(tok, "[1,2]"), TOOL_CALL_CLOSE_ID, IM_END_ID),
            byte_table,
        ).stop_reason
        == "invalid_control"
    )
    assert (
        parse_assistant_turn_ids(
            (TOOL_CALL_OPEN_ID, *encode_literal(tok, '{"id":1,"name":"f","arguments":{}}'), TOOL_CALL_CLOSE_ID, IM_END_ID),
            byte_table,
        ).stop_reason
        == "invalid_control"
    )
    good_call_ids = (
        TOOL_CALL_OPEN_ID,
        *encode_literal(tok, '{"arguments":{},"id":"c0","name":"f"}'),
        TOOL_CALL_CLOSE_ID,
    )
    assert parse_assistant_turn_ids(good_call_ids, byte_table).stop_reason == "max_tokens"
    assert parse_assistant_turn_ids((*good_call_ids, EOD_ID), byte_table).stop_reason == "eod_error"
    assert parse_assistant_turn_ids((*good_call_ids, THINK_CLOSE_ID), byte_table).stop_reason == "invalid_control"


def test_fim_and_dataset_adapter_and_local_fixture_edges(tmp_path: Path) -> None:  # noqa: PLR0915
    tok, _ = _tiny_tok(tmp_path)
    # FIM edge cases: empty/NUL/too short/long excerpt/no-newline char cut/impossible bounds.
    assert build_psm_fim_example(tok, "", "k") is None
    assert build_psm_fim_example(tok, "short\n", "k") is None
    assert build_psm_fim_example(tok, "a" * 100 + "\x00", "k") is None
    long_code = "".join(f"def fn_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(400))
    fim_long = build_psm_fim_example(tok, long_code, "big.py", min_total_labels=64, max_total_labels=512)
    assert fim_long is not None
    # Single-line code forces character-boundary cut path.
    oneline = "x = [" + ", ".join(str(i) for i in range(120)) + "]"
    fim_char = build_psm_fim_example(tok, oneline, "one.py", min_total_labels=32, max_total_labels=512)
    assert fim_char is not None
    assert build_psm_fim_example(tok, oneline, "one.py", min_total_labels=10_000, max_total_labels=20_000) is None

    # Adapter edge & quarantine paths.
    assert adapt_smoltalk2_row({}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"python_tools": ["x"]}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"xml_tools": 123}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"xml_tools": ["not json"]}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"xml_tools": [{"name": "a"}, {"name": "a"}]}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"xml_tools": [{"name": "a", "parameters": "bad"}]}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"xml_tools": [{"name": "a", "parameters": 5}]}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"xml_tools": [{"name": "a", "description": 5}]}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"xml_tools": [123]}}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": 123}]}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "unknown", "content": "x"}]}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "   "}]}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "tool", "content": "x"}]}) is None
    # Embedded system <tools>, first_exchange_only, forbid_think, malformed <tool_call>.
    embedded_sys: dict[str, object] = {
        "messages": [
            {"role": "system", "content": 'Help.<tools>{"type":"function","function":{"name":"f","description":"d","parameters":"{\\"type\\":\\"object\\"}"}}</tools>'},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "<think>t</think>a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ]
    }
    conv_fe = adapt_smoltalk2_row(embedded_sys, first_exchange_only=True, require_think=True)
    assert conv_fe is not None
    assert len(conv_fe.turns) == 3
    assert adapt_smoltalk2_row(embedded_sys, forbid_think=True) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}, require_think=True) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "broken <tool_call>"}]}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "   "}]}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "q"}, {"role": "system", "content": "late"}]}) is None

    # OpenThoughts & Synth-APIGen rejection paths.
    assert adapt_openthoughts_row({}) is None
    assert adapt_openthoughts_row({"conversations": [{"from": "human", "value": "only one"}]}) is None
    assert adapt_openthoughts_row({"conversations": [{"from": 1, "value": "x"}, {"from": "gpt", "value": "y"}]}) is None
    assert adapt_synth_apigen_row({}) is None
    assert adapt_synth_apigen_row({"query": "q", "tools": [], "answers": []}) is None
    empty_params: dict[str, object] = {}
    tool_f: list[dict[str, object]] = [{"name": "f", "description": "d", "parameters": empty_params}]
    assert adapt_synth_apigen_row({"query": "q", "tools": tool_f, "answers": 123}) is None
    assert (
        adapt_synth_apigen_row({"query": "q", "tools": tool_f, "answers": [{"name": "f", "arguments": '{"a": 1}'}]})
        is not None
    )
    assert adapt_synth_apigen_row({"query": "q", "tools": tool_f, "answers": [{"name": "f", "arguments": 5}]}) is None

    # Additional adapter edge branches: tool response mismatch, bad tool_call JSON, bad system tools.
    assert adapt_smoltalk2_row(
        {
            "messages": [
                {"role": "system", "content": "<tools>bad json</tools>"},
                {"role": "user", "content": "q"},
            ]
        }
    ) is None
    assert adapt_smoltalk2_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<tool_call>{'name': 'f', 'arguments': {}}</tool_call>"},
                {"role": "user", "content": "skipped tool"},
            ],
            "chat_template_kwargs": {"xml_tools": tool_f},
        }
    ) is None
    assert adapt_smoltalk2_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<tool_call>{'name': 'f', 'arguments': {}}</tool_call>"},
                {"role": "tool", "content": "<tool_response>1</tool_response><tool_response>2</tool_response>"},
                {"role": "assistant", "content": "done"},
            ],
            "chat_template_kwargs": {"xml_tools": tool_f},
        }
    ) is None
    assert adapt_smoltalk2_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<tool_call>not json</tool_call>"},
            ],
            "chat_template_kwargs": {"xml_tools": tool_f},
        }
    ) is None
    assert adapt_smoltalk2_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<tool_call>{'name': 'f', 'arguments': {}}</tool_call><tool_call>{'name': 'final_answer', 'arguments': {'answer': 'x'}}</tool_call>"},
            ],
            "chat_template_kwargs": {"xml_tools": tool_f},
        },
        translate_smolagents_final_answer=True,
    ) is None
    tool_fa: list[dict[str, object]] = [{"name": "final_answer", "description": "d", "parameters": empty_params}]
    assert adapt_smoltalk2_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<tool_call>{'name': 'final_answer', 'arguments': {'answer': '   '}}</tool_call>"},
            ],
            "chat_template_kwargs": {"xml_tools": tool_fa},
        },
        translate_smolagents_final_answer=True,
    ) is None
    assert adapt_smoltalk2_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<tool_call>{'name': 'f', 'arguments': {}}</tool_call>"},
                {"role": "assistant", "content": "missing tool"},
            ],
            "chat_template_kwargs": {"xml_tools": tool_f},
        }
    ) is None
    assert adapt_synth_apigen_row(
        {
            "query": "q",
            "tools": tool_f,
            "answers": '{"not": "a list"}',
        }
    ) is None

    # Local fixture error helpers & zero count.
    assert "error" in ltf._exec_convert(1.0, "xx", "yy")  # pyright: ignore[reportPrivateUsage]
    assert "error" in ltf._exec_calendar("1999-01-01")  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(TypeError, match="numeric"):
        _ = ltf._as_float("bad")  # pyright: ignore[reportPrivateUsage]
    bad_bool = True
    with pytest.raises(TypeError, match="int"):
        _ = ltf._as_int(bad_bool)  # pyright: ignore[reportPrivateUsage]
    assert list(generate_local_tool_loops(count=0)) == []


def test_v5_packer_dp_error_and_edge_branches(tmp_path: Path) -> None:  # noqa: PLR0915
    # Quota validation errors.
    with pytest.raises(ValueError, match="positive"):
        _ = allocate_integer_quotas(0, {"a": 1_000_000})
    with pytest.raises(ValueError, match="1_000_000"):
        _ = allocate_integer_quotas(10, {"a": 500_000})
    with pytest.raises(ValueError, match="Negative"):
        _ = allocate_integer_quotas(10, {"a": -1, "b": 1_000_001})

    # Filler pool: atomic rejection, len<=1 skip, 0/negative gap, 3-sum DP, unfillable gap.
    with pytest.raises(ValueError, match="non-atomic"):
        _ = vp.LengthIndexedFillerPool([PackableRecord("c", "p", (40,), atomic=True)])
    pool = vp.LengthIndexedFillerPool(
        [
            PackableRecord("raw", "empty", (), atomic=False),
            PackableRecord("raw", "r3a", (40, 41), atomic=False),
            PackableRecord("raw", "r3b", (40, 41), atomic=False),
            PackableRecord("raw", "r5a", (40, 41, 42, 43), atomic=False),
        ]
    )
    assert pool.pop_exact(0) == []
    assert not pool.can_exact_fill(-1)
    assert not pool.can_exact_fill(2)
    assert not pool.can_exact_fill(9000)
    # 3 + 3 + 5 = 11 exercises bounded DP beyond 1-sum and 2-sum!
    picked = pool.pop_exact(11)
    assert sum(r.label_len for r in picked) == 11
    with pytest.raises(RuntimeError, match="No exact filler"):
        _ = pool.pop_exact(7)

    # Invariant verifier error branches.
    arr = np.zeros(17, dtype="<u2")
    with pytest.raises(ValueError, match="stored IDs"):
        verify_atomic_block_invariants(arr[:10], updates=2, streams=2, seq_len=4, placements=[])
    arr_bad_seed = arr.copy()
    arr_bad_seed[0] = 5
    with pytest.raises(ValueError, match="EOD seed"):
        verify_atomic_block_invariants(arr_bad_seed, updates=2, streams=2, seq_len=4, placements=[])
    arr_bad_end = arr.copy()
    arr_bad_end[-1] = 5
    with pytest.raises(ValueError, match="end on real EOD"):
        verify_atomic_block_invariants(arr_bad_end, updates=2, streams=2, seq_len=4, placements=[])
    arr_bad_stream = arr.copy()
    arr_bad_stream[8] = 5
    with pytest.raises(ValueError, match="Stream 0"):
        verify_atomic_block_invariants(arr_bad_stream, updates=2, streams=2, seq_len=4, placements=[])
    with pytest.raises(ValueError, match="out of block bounds"):
        verify_atomic_block_invariants(
            arr,
            updates=2,
            streams=2,
            seq_len=4,
            placements=[AtomicPlacement(0, 0, 0, 15, 4, "c", "p", "chat")],
        )
    arr_non_eod_end = arr.copy()
    arr_non_eod_end[3] = 42
    with pytest.raises(ValueError, match="does not end on EOD"):
        verify_atomic_block_invariants(
            arr_non_eod_end,
            updates=2,
            streams=2,
            seq_len=4,
            placements=[AtomicPlacement(0, 0, 0, 1, 3, "c", "p", "chat")],
        )
    arr_cross = arr.copy()
    arr_cross[3] = 0
    arr_cross[6] = 0
    with pytest.raises(ValueError, match="crosses"):
        verify_atomic_block_invariants(
            arr_cross,
            updates=2,
            streams=2,
            seq_len=4,
            placements=[AtomicPlacement(0, 0, 0, 4, 3, "c", "p", "chat")],
        )

    # Packer edges: numpy body_ids, exhausted raw stream fallback, adjacent-slot fallback, errors.
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    fillers = [
        PackableRecord("raw", f"f_{k}_{j}", np.full(k - 1, 50, dtype="<u2"), atomic=False)
        for k in range(2, 9)
        for j in range(16)
    ]
    # Pack with empty raw_stream (exercises greedy filler fallback) AND adjacent partial updates.
    res = pack_v5_block(
        root_dir=tmp_path,
        subdir="edge",
        block_id=0,
        updates=4,
        streams=1,
        seq_len=8,
        atomic_by_update={
            0: [PackableRecord("chat", "a0", np.full(5, 40, dtype="<u2"), atomic=True, kind="chat")],
            1: [PackableRecord("chat", "a1", np.full(5, 41, dtype="<u2"), atomic=True, kind="chat")],
        },
        raw_stream=[],
        filler_records=fillers,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r",
        provenance="p",
        deduplication="d",
    )
    assert res.stored_ids == 33
    assert len(res.placements) == 2

    # Pack with deferred oversized raw doc + exact raw hit.
    res2 = pack_v5_block(
        root_dir=tmp_path,
        subdir="edge2",
        block_id=0,
        updates=4,
        streams=1,
        seq_len=8,
        atomic_by_update={},
        raw_stream=[
            PackableRecord("raw", "too_big", (50,) * 40, atomic=False),
            PackableRecord("raw", "exact", (50,) * 31, atomic=False),
        ],
        filler_records=fillers,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r",
        provenance="p",
        deduplication="d",
    )
    assert res2.stored_ids == 33

    # Validation error paths in pack_v5_block & schedule_atomic_updates.
    with pytest.raises(ValueError, match="positive"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=0, streams=1, seq_len=8,
            atomic_by_update={}, raw_stream=[], filler_records=[], byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
    with pytest.raises(ValueError, match="outside"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=2, streams=1, seq_len=8,
            atomic_by_update={5: []}, raw_stream=[], filler_records=[], byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
    with pytest.raises(ValueError, match="atomic=True"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=2, streams=1, seq_len=8,
            atomic_by_update={0: [PackableRecord("r", "p", (40, 41), atomic=False)]},
            raw_stream=[], filler_records=[], byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
    with pytest.raises(ValueError, match="label_len"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=2, streams=1, seq_len=8,
            atomic_by_update={0: [PackableRecord("c", "p", (40,) * 9, atomic=True)]},
            raw_stream=[], filler_records=[], byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
    with pytest.raises(RuntimeError, match="Last-update partial"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=2, streams=1, seq_len=8,
            atomic_by_update={1: [PackableRecord("c", "p", (40, 41), atomic=True)]},
            raw_stream=[], filler_records=[], byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
    with pytest.raises(ValueError, match=">= 1"):
        _ = schedule_atomic_updates({}, total_updates=0, streams=1)
    with pytest.raises(RuntimeError, match="No safe non-boundary update"):
        _ = schedule_atomic_updates(
            {"c": [PackableRecord("c", "p", (40, 41), atomic=True)]},
            total_updates=1,
            streams=1,
            seq_len=8,
        )
    with pytest.raises(ValueError, match="must be 1 or 2"):
        _ = schedule_atomic_updates(
            {"c": [PackableRecord("c", "p", (40, 41), atomic=True)]},
            total_updates=4,
            streams=1,
            max_uses_by_source={"c": 3},
        )
    assert schedule_atomic_updates({"empty": []}, total_updates=4, streams=1) == {}
    with pytest.raises(RuntimeError, match="overflow"):
        _ = schedule_atomic_updates(
            {"c": [PackableRecord("c", f"p{i}", (40, 41), atomic=True) for i in range(5)]},
            total_updates=3,
            streams=1,
        )
    # Too many atomic recs for streams, atomic record in raw stream, unresolvable gap conflict.
    with pytest.raises(ValueError, match="> 1 streams"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=2, streams=1, seq_len=8,
            atomic_by_update={
                0: [
                    PackableRecord("c", "p0", (40, 41), atomic=True),
                    PackableRecord("c", "p1", (40, 41), atomic=True),
                ]
            },
            raw_stream=[], filler_records=[], byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
    with pytest.raises(ValueError, match="atomic structured"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=4, streams=1, seq_len=8,
            atomic_by_update={},
            raw_stream=[PackableRecord("c", "bad_raw", (40, 41), atomic=True)],
            filler_records=fillers, byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
    with pytest.raises(RuntimeError, match="gap conflict"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="e", block_id=0, updates=3, streams=1, seq_len=8,
            atomic_by_update={
                0: [PackableRecord("c", "p0", (40, 41, 42, 43, 44, 45), atomic=True)],  # gap=1 unfillable
                1: [PackableRecord("c", "p1", (40, 41), atomic=True)],
            },
            raw_stream=[], filler_records=fillers, byte_lengths=blens,
            tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
            provenance="p", deduplication="d",
        )
