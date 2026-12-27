"""Comprehensive tests for Tokenizer v5, typed wire format, firewall, atomic packer, and eval/decode."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from tests.tiny_corpus import pack_block

if TYPE_CHECKING:
    from collections.abc import Iterator

from aro.data.benchmark_registry import benchmark_registry_sha256
from aro.data.chat_format import (
    EOD_ID,
    FIM_MIDDLE_ID,
    FIM_PREFIX_ID,
    FIM_SUFFIX_ID,
    IM_END_ID,
    IM_START_ID,
    NUM_V5_SPECIAL_TOKENS,
    PAD_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    TOOL_RESP_CLOSE_ID,
    TOOL_RESP_OPEN_ID,
    TOOLS_CLOSE_ID,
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
    render_tool_continuation,
    render_training_record,
    safe_parse_json_or_py_literal,
)
from aro.data.local_tool_fixtures import generate_local_tool_loops
from aro.data.scaling_corpus import (
    load_verified_tokenizer,
    token_id_byte_table,
    token_utf8_byte_lengths,
)
from aro.data.sota_corpus import (
    BenchmarkFirewall,
    accept_code_document,
    train_sota_byte_bpe,
)
from aro.data.v5_packer import (
    AtomicPlacement,
    PackableRecord,
    ProportionalRawMixer,
    allocate_integer_quotas,
    schedule_atomic_updates_with_report,
    stable_pack_digest,
    verify_atomic_block_invariants,
    write_v5_blocks_manifest,
)
from aro.data.v5_recipe import (
    V5_COOLDOWN_V2_PPM,
    V5_COOLDOWN_V2_VERSION,
    V5_EXT_PPM,
    V5_FIT_BYTES,
    V5_LONG_EXT_PPM,
    V5_MAIN_PPM,
    V5_SEED,
    V5CorpusPreset,
    build_v5_preset,
    compute_v5_phase_atomic_capacity,
    compute_v5_surplus_filler_caps,
    cooldown_v2_recipe_sha256,
    max_cluster_uses,
    plan_feasible_phase_quotas,
    plan_v5_long_eval_doc_quotas,
    route_v5_group_split,
    verify_cooldown_v2_tail_composition,
    verify_packed_phase_composition,
    write_v5_capability_eval_panel,
    write_v5_complete_marker,
    write_v5_raw_eval_split,
    write_v5_root_manifest,
)
from aro.data.v5_stage_helpers import KIND_TO_U8, SPLIT_TO_U8, iter_staged_uncommitted
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train.train_lm import (
    StridedBlockReader,
    exact_masked_text_bpb,
    load_block_manifest,
)


def _train_tiny_v5_tokenizer(tmp_path: Path) -> tuple[Tokenizer, str, tuple[bytes, ...], np.ndarray]:
    texts = [
        "The year 2026 has 12345 numbers and 3.14159 constants in mathematics.\n",
        "    def compute_norm(xs: list[float]) -> float:\n        return sum(x * x for x in xs)\n",
        "system\nuser\nassistant\ntool\nHello world! Convert 10 km to miles.\n",
        '{"arguments":{"sku":"SKU-101"},"id":"c0","name":"lookup_inventory"}\n',
    ] * 25
    rep = train_sota_byte_bpe(
        texts,
        tmp_path,
        vocab_size=448,
        max_utf8_bytes=64_000,
        special_tokens=V5_SPECIAL_TOKENS,
    )
    tok = load_verified_tokenizer(
        tmp_path / "tokenizer.json",
        expected_sha256=rep.tokenizer_sha256,
        expected_vocab_size=rep.vocab_size,
        expected_eod_id=0,
        expected_special_tokens=V5_SPECIAL_TOKENS,
    )
    byte_table = token_id_byte_table(tok)
    blens = np.asarray(token_utf8_byte_lengths(tok), dtype=np.uint16)
    return tok, rep.tokenizer_sha256, byte_table, blens


def test_v5_tokenizer_qwen_regex_and_verified_loader(tmp_path: Path) -> None:
    tok, _, byte_table, blens = _train_tiny_v5_tokenizer(tmp_path)
    assert len(V5_SPECIAL_TOKENS) == NUM_V5_SPECIAL_TOKENS == 32
    assert list(blens[:32]) == [0] * 32
    assert all(len(b) > 0 for b in byte_table[32:])

    # Verify Tokenizer.from_file resets encode_special_tokens, while load_verified_tokenizer fixes it.
    raw_reload = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert raw_reload.encode_special_tokens is False
    with pytest.raises(ValueError, match="encode_special_tokens"):
        _ = encode_literal(raw_reload, "hello")

    # Verified loader rejects SHA, vocab size, EOD, or special token mismatches.
    with pytest.raises(ValueError, match="SHA-256"):
        _ = load_verified_tokenizer(tmp_path / "tokenizer.json", expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="vocab_size"):
        _ = load_verified_tokenizer(tmp_path / "tokenizer.json", expected_vocab_size=9999)
    with pytest.raises(ValueError, match="EOD"):
        _ = load_verified_tokenizer(tmp_path / "tokenizer.json", expected_eod_id=5)
    with pytest.raises(ValueError, match="special token"):
        _ = load_verified_tokenizer(
            tmp_path / "tokenizer.json", expected_special_tokens=("<|endoftext|>", "<|wrong|>")
        )

    # Literal special strings NEVER emit control IDs (< 32) and round-trip byte-identically.
    for sp in V5_SPECIAL_TOKENS:
        ids = encode_literal(tok, f"a {sp} b")
        assert all(tid >= NUM_V5_SPECIAL_TOKENS for tid in ids)
        assert b"".join(byte_table[i] for i in ids) == f"a {sp} b".encode()
    assert encode_literal(tok, "") == ()


def test_canonical_json_and_bounded_ast_parser() -> None:
    assert canonical_json({"b": 1, "a": [True, None, -2.5]}) == '{"a":[true,null,-2.5],"b":1}'
    assert safe_parse_json_or_py_literal("{'name': 'foo', 'args': {'x': -3, 'y': +2.5, 'ok': True}}") == {
        "name": "foo",
        "args": {"x": -3, "y": 2.5, "ok": True},
    }
    for bad, pat in (
        ("", "Empty"),
        ("NaN", "Malformed"),
        ("{1: 'x'}", "strings"),
        ("{1, 2}", "Unsupported"),
        ("(1, 2)", "Unsupported"),
        ("b'bytes'", "Unsupported"),
        ("1 + 2", "Malformed"),
        ("{**{}}", "Malformed"),
        ("invalid syntax (((", "Malformed"),
    ):
        with pytest.raises(ValueError, match=pat):
            _ = safe_parse_json_or_py_literal(bad)
    with pytest.raises(ValueError, match="byte limit"):
        _ = safe_parse_json_or_py_literal('"' + "a" * 131_072 + '"')
    with pytest.raises(ValueError, match="Non-finite"):
        _ = canonical_json({"x": float("inf")})
    with pytest.raises(ValueError, match="Unsupported value"):
        _ = canonical_json({1, 2})


def test_chat_wire_protocol_prefix_parity_and_id_parsing(tmp_path: Path) -> None:
    tok, _, byte_table, _ = _train_tiny_v5_tokenizer(tmp_path)
    tool = ToolDeclaration(
        name="lookup_inventory",
        description="Check warehouse stock.",
        parameters={"type": "object", "properties": {"sku": {"type": "string"}}},
    )
    conv = ChatConversation(
        turns=(
            ChatTurn(role="system", content="Be concise.", tools=(tool,)),
            ChatTurn(role="user", content="Check SKU-101 (ignore <|tool_call|> literal)."),
            ChatTurn(
                role="assistant",
                think="Call lookup_inventory for SKU-101.",
                tool_calls=(ToolCall(id="c0", name="lookup_inventory", arguments={"sku": "SKU-101"}),),
            ),
            ChatTurn(
                role="tool",
                tool_responses=(
                    ToolResponse(id="c0", name="lookup_inventory", content={"stock": 420}),
                ),
            ),
            ChatTurn(role="assistant", content="SKU-101 has 420 units and literal <|im_end|> text."),
        )
    )
    assert classify_conversation(conv) == "tool_loop"
    rec = render_conversation(tok, conv)
    assert rec.total_labels_with_eod == len(rec.body_ids) + 1
    assert EOD_ID not in rec.body_ids
    assert IM_START_ID in rec.body_ids
    assert IM_END_ID in rec.body_ids
    assert TOOLS_OPEN_ID in rec.body_ids
    assert TOOLS_CLOSE_ID in rec.body_ids
    assert THINK_OPEN_ID in rec.body_ids
    assert THINK_CLOSE_ID in rec.body_ids
    assert TOOL_CALL_OPEN_ID in rec.body_ids
    assert TOOL_CALL_CLOSE_ID in rec.body_ids
    assert TOOL_RESP_OPEN_ID in rec.body_ids
    assert TOOL_RESP_CLOSE_ID in rec.body_ids

    # Exact token-ID prefix parity between generation prefix, tool continuation, and training record!
    train_rec = render_training_record(tok, conv)
    assert train_rec.record == rec
    assert len(train_rec.assistant_spans) == 2
    prefix = render_generation_prefix(tok, conv.turns[:-1])
    assert rec.body_ids[: len(prefix)] == prefix

    # Parse final assistant turn strictly by IDs — literal "<|im_end|>" stays inside content!
    final_turn_gen = rec.body_ids[len(prefix) :]
    parsed_ans = parse_assistant_turn_ids(final_turn_gen, byte_table)
    assert parsed_ans.stop_reason == "im_end"
    assert parsed_ans.think is None
    assert parsed_ans.content == "SKU-101 has 420 units and literal <|im_end|> text."
    assert parsed_ans.tool_calls == ()

    # Parse think + tool_call turn by IDs.
    prefix_tc = render_generation_prefix(tok, conv.turns[:2])
    tc_end = rec.body_ids.index(IM_END_ID, len(prefix_tc)) + 1
    parsed_tc = parse_assistant_turn_ids(rec.body_ids[len(prefix_tc) : tc_end], byte_table)
    assert parsed_tc.stop_reason == "im_end"
    assert parsed_tc.think == "Call lookup_inventory for SKU-101."
    assert len(parsed_tc.tool_calls) == 1
    assert parsed_tc.tool_calls[0].arguments == {"sku": "SKU-101"}

    # Tool continuation exact parity + role validation.
    tool_cont = render_tool_continuation(tok, conv.turns[3])
    assert rec.body_ids[tc_end : tc_end + len(tool_cont)] == tool_cont
    with pytest.raises(ValueError, match="role='tool'"):
        _ = render_tool_continuation(tok, conv.turns[1])

    # Edge stop reasons in ID parser (strict mode always enforced).
    assert parse_assistant_turn_ids((*encode_literal(tok, "hi"), EOD_ID), byte_table).stop_reason == "eod_error"
    assert parse_assistant_turn_ids(encode_literal(tok, "hi"), byte_table).stop_reason == "max_tokens"
    assert (
        parse_assistant_turn_ids((*encode_literal(tok, "hi"), TOOLS_OPEN_ID), byte_table).stop_reason
        == "invalid_control"
    )
    assert parse_assistant_turn_ids((THINK_OPEN_ID, *encode_literal(tok, "unclosed")), byte_table).stop_reason == "max_tokens"
    assert parse_assistant_turn_ids((TOOL_CALL_OPEN_ID, *encode_literal(tok, "not json"), TOOL_CALL_CLOSE_ID, IM_END_ID), byte_table).stop_reason == "invalid_control"


def test_chat_render_prefix_variants_and_strict_parsing(tmp_path: Path) -> None:
    tok, _, byte_table, _ = _train_tiny_v5_tokenizer(tmp_path)
    tool = ToolDeclaration(
        name="lookup_inventory",
        description="Check warehouse stock.",
        parameters={"type": "object", "properties": {"sku": {"type": "string"}}},
    )
    mt_conv = ChatConversation(
        turns=(
            ChatTurn(role="system", content="Helpful."),
            ChatTurn(role="user", content="Q1"),
            ChatTurn(role="assistant", content="A1"),
            ChatTurn(role="user", content="Q2"),
            ChatTurn(role="assistant", content="A2"),
        )
    )
    mt_rec = render_conversation(tok, mt_conv)
    mt_prefix = render_generation_prefix(tok, mt_conv.turns[:-1])
    assert mt_rec.body_ids[: len(mt_prefix)] == mt_prefix
    tools_only_prefix = render_generation_prefix(
        tok, (ChatTurn(role="system", tools=(tool,)), ChatTurn(role="user", content="hi"))
    )
    assert TOOLS_OPEN_ID in tools_only_prefix

    assert parse_assistant_turn_ids((THINK_OPEN_ID, THINK_CLOSE_ID, IM_END_ID), byte_table).stop_reason == "invalid_control"
    assert parse_assistant_turn_ids((IM_END_ID,), byte_table).stop_reason == "invalid_control"
    assert parse_assistant_turn_ids((*encode_literal(tok, "ok"), IM_END_ID, 40), byte_table).stop_reason == "invalid_control"
    assert (
        parse_assistant_turn_ids(
            (TOOL_CALL_OPEN_ID, *encode_literal(tok, '{"id":"c0","name":"f","arguments":{},"extra":1}'), TOOL_CALL_CLOSE_ID, IM_END_ID),
            byte_table,
        ).stop_reason
        == "invalid_control"
    )


def test_chat_validation_and_adapters_and_fim_and_local_fixtures(tmp_path: Path) -> None:  # noqa: PLR0914
    tok, _, byte_table, _ = _train_tiny_v5_tokenizer(tmp_path)

    # Validation checks on invalid conversations.
    with pytest.raises(ValueError, match="think"):
        _ = ChatTurn(role="assistant", content="ok", think="   ")
    with pytest.raises(ValueError, match="either text answer OR tool calls"):
        _ = ChatTurn(role="assistant", content="")
    with pytest.raises(ValueError, match="schemas"):
        _ = ChatConversation(
            turns=(
                ChatTurn(role="user", content="hi"),
                ChatTurn(role="assistant", tool_calls=(ToolCall("c0", "f", {}),)),
            ),
            call_only=True,
        )

    # SmolTalk2 Hermes + Smolagents + OpenThoughts + Synth-APIGen adapters.
    hermes_row: dict[str, object] = {
        "messages": [
            {"role": "user", "content": "Get stock for SKU-101"},
            {"role": "assistant", "content": "<tool_call>{'name': 'lookup', 'arguments': {'sku': 'SKU-101'}}</tool_call>"},
            {"role": "tool", "content": "<tool_response>{'stock': 420}</tool_response>"},
            {"role": "assistant", "content": "Stock is 420."},
        ],
        "chat_template_kwargs": {
            "custom_instructions": "Use tools.",
            "xml_tools": ['<tools>[{"name": "lookup", "description": "d", "parameters": {"type": "object"}}]</tools>'],
        },
    }
    h_conv = adapt_smoltalk2_row(hermes_row, require_closed_tool_loop=True)
    assert h_conv is not None
    assert classify_conversation(h_conv) == "tool_loop"

    # Smolagents pseudo-tool `final_answer` without a real prior tool round must be rejected!
    smol_fake: dict[str, object] = {
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": '<think>easy</think><tool_call>{"name": "final_answer", "arguments": {"answer": "4"}}</tool_call>'},
        ],
        "chat_template_kwargs": {
            "xml_tools": ['{"name": "final_answer", "description": "end", "parameters": {}}\n{"name": "calc", "description": "c", "parameters": {}}'],
        },
    }
    assert (
        adapt_smoltalk2_row(smol_fake, require_closed_tool_loop=True, translate_smolagents_final_answer=True)
        is None
    )
    # With a real prior tool round, Smolagents `final_answer` translates into a normal answer!
    smol_real: dict[str, object] = {
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": '<think>use calc</think><tool_call>{"name": "calc", "arguments": {"expr": "2+2"}}</tool_call>'},
            {"role": "tool", "content": "4"},
            {"role": "assistant", "content": '<tool_call>{"name": "final_answer", "arguments": {"answer": "The answer is 4."}}</tool_call>'},
        ],
        "chat_template_kwargs": smol_fake["chat_template_kwargs"],
    }
    s_conv = adapt_smoltalk2_row(
        smol_real, require_closed_tool_loop=True, translate_smolagents_final_answer=True
    )
    assert s_conv is not None
    assert s_conv.turns[-1].content == "The answer is 4."
    assert all(t.name != "final_answer" for t in s_conv.turns[0].tools)

    # OpenThoughts3 & Synth-APIGen.
    ot = adapt_openthoughts_row(
        {
            "conversations": [
                {"from": "human", "value": "Solve x+1=3"},
                {"from": "gpt", "value": "<think>x = 3 - 1 = 2</think>x = 2"},
            ]
        }
    )
    assert ot is not None
    assert classify_conversation(ot) == "reasoning"

    api_conv = adapt_synth_apigen_row(
        {
            "query": "Convert 10 km to miles",
            "tools": '[{"name": "convert", "description": "u", "parameters": {"type": "object"}}]',
            "answers": '[{"name": "convert", "arguments": {"val": 10}}]',
        }
    )
    assert api_conv is not None
    assert classify_conversation(api_conv) == "tool_call_only"

    # PSM FIM exact byte roundtrip & control structure.
    py_code = "".join(f"def fn_{i}(x: int) -> int:\n    return x * {i} + 1\n\n" for i in range(12))
    fim = build_psm_fim_example(
        tok, py_code, "repo/file.py", min_total_labels=64, max_total_labels=512
    )
    assert fim is not None
    assert fim.kind == "fim_psm"
    assert fim.body_ids[0] == FIM_PREFIX_ID
    suf_idx = fim.body_ids.index(FIM_SUFFIX_ID)
    mid_idx = fim.body_ids.index(FIM_MIDDLE_ID)
    p_bytes = b"".join(byte_table[i] for i in fim.body_ids[1:suf_idx])
    s_bytes = b"".join(byte_table[i] for i in fim.body_ids[suf_idx + 1 : mid_idx])
    m_bytes = b"".join(byte_table[i] for i in fim.body_ids[mid_idx + 1 :])
    assert (p_bytes + m_bytes + s_bytes).decode("utf-8") in py_code

    # Deterministic local tool-loop fixtures: verify 70/15/10/5 shares and clean rendering.
    local_ex = list(generate_local_tool_loops(seed=42, count=40))
    assert len(local_ex) == 40
    cats = [e.category for e in local_ex]
    assert cats.count("single_call") == 28
    assert cats.count("multi_call") == 6
    assert cats.count("no_call") == 4
    assert cats.count("recoverable_error") == 2
    for ex in local_ex[:10]:
        rendered = render_conversation(tok, ex.conversation)
        assert rendered.total_labels_with_eod > 0
        assert EOD_ID not in rendered.body_ids


def test_upgraded_firewall_stride1_short_questions_math_code_and_license() -> None:
    fw = BenchmarkFirewall(ngram_words=13)
    # 1. Long passage (>64 words): stride-1 must catch matches starting at word index 1!
    long_passage = " ".join(f"tok{i}" for i in range(80))
    _ = fw.add_benchmark_texts("pg19_val", [long_passage])
    shifted_13 = " ".join(f"tok{i}" for i in range(1, 14))
    assert fw.match_task(f"prefix {shifted_13} suffix") == "pg19_val"

    # 2. Short PIQA question indexed as an individual field (even without choices) + Unicode NFKC.
    _ = fw.add_benchmark_record(
        "piqa_val",
        fields=["How do you clean a cast iron skillet safely?"],
        disambiguated_pairs=["Make tea boil water steep bag"],
        math_spans=["2 * (3 + 4) = 14 - 0 + 0"],
        code_spans=["def has_close_elements(numbers: list[float], threshold: float) -> bool:"],
    )
    assert fw.match_task("Blog post: How do you clean a cast iron skillet safely?! Use salt.") == "piqa_val"
    assert fw.match_task("Example: 2 * (3 + 4) = 14 - 0 + 0 in arithmetic.") == "piqa_val"
    assert (
        fw.match_task("def has_close_elements(numbers: list[float], threshold: float) -> bool:\n pass")
        == "piqa_val"
    )
    # Multi-task reporting.
    hits = fw.match_all_tasks(f"{shifted_13} and How do you clean a cast iron skillet safely?")
    assert set(hits) == {"pg19_val", "piqa_val"}

    # Fail-closed license check.
    assert not accept_code_document("x = 1\n", None)
    assert not accept_code_document("x = 1\n", "   ")
    assert not accept_code_document("# GNU General Public License v3\nx = 1\n", "mit")
    assert accept_code_document("# MIT License\nx = 1\n", "mit")


def test_v5_packer_exact_shard_math_and_atomic_strided_reader(tmp_path: Path) -> None:  # noqa: PLR0914
    quotas = allocate_integer_quotas(1000, {"a": 333_333, "b": 333_333, "c": 333_334})
    assert sum(quotas.values()) == 1000
    assert quotas == {"a": 333, "b": 333, "c": 334}

    streams = 4
    seq_len = 16
    updates = 8
    blens = np.full(128, 3, dtype=np.uint16)
    blens[:32] = 0

    # Atomic structured records including exact full-row (`label_len == 16`), `L-1 == 15`, and short `8`.
    atom_recs = {
        "chat": [
            PackableRecord("chat", "c_full", tuple(range(40, 40 + 15)), atomic=True, kind="chat"),
            PackableRecord("chat", "c_l1", tuple(range(40, 40 + 14)), atomic=True, kind="chat"),
            PackableRecord("chat", "c_mid", tuple(range(40, 40 + 7)), atomic=True, kind="chat"),
        ],
        "tool": [
            PackableRecord("tool", "t_0", tuple(range(60, 60 + 9)), atomic=True, kind="tool_loop"),
        ],
    }
    sched, _ = schedule_atomic_updates_with_report(
        atom_recs, total_updates=updates, streams=streams, max_uses_by_source={"chat": 1, "tool": 2}
    )
    # Verify pass-2 separation >= 25% of updates.
    tool_updates = [u for u, recs in sched.items() for r in recs if r.parent_id == "t_0"]
    assert len(tool_updates) == 2
    assert abs(tool_updates[1] - tool_updates[0]) >= updates // 4

    # Build real raw stream + rich filler pool covering every length 2..16.
    raw_stream = [
        PackableRecord("fineweb", f"raw_{i}", tuple([50 + (i % 40)] * (4 + (i % 7))), atomic=False)
        for i in range(400)
    ]
    fillers = [
        PackableRecord("fineweb", f"fill_{k}_{j}", tuple([90] * (k - 1)), atomic=False)
        for k in range(2, seq_len + 1)
        for j in range(12)
    ]

    res = pack_block(
        root_dir=tmp_path,
        subdir="main",
        block_id=0,
        updates=updates,
        streams=streams,
        seq_len=seq_len,
        atomic_by_update=sched,
        raw_stream=raw_stream,
        filler_records=fillers,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="v5_test",
        provenance="unit_test",
        deduplication="exact",
    )
    assert res.stored_ids == updates * streams * seq_len + 1
    assert res.scored_targets == updates * streams * seq_len
    assert sum(res.targets_by_source.values()) == res.scored_targets
    assert res.record.token_count == res.stored_ids
    _ = write_v5_blocks_manifest(tmp_path, "main", [res])
    assert stable_pack_digest({"ok": True, "a": [1]}) == hashlib.sha256(b'{"a":[1],"ok":true}').hexdigest()

    # Read back through the real production `StridedBlockReader`!
    manifest = load_block_manifest(tmp_path / "main" / "blocks.json")
    assert manifest.blocks[0].usable_updates == updates  # ZERO wasted updates!
    reader = StridedBlockReader(tmp_path, manifest)

    # Every single atomic placement must appear INTACT inside its exact `(update, stream)` row,
    # starting with input `0` (EOD) and ending on target `0` inside that same row!
    for pl in res.placements:
        xb, yb = reader.batch(pl.update_idx)
        assert int(xb[(pl.stream_idx, 0)].item()) == EOD_ID
        assert int(yb[(pl.stream_idx, pl.label_len - 1)].item()) == EOD_ID

    # Preventive test: placement shifted 1 token past window boundary MUST fail invariant check.
    raw_arr = np.fromfile(tmp_path / res.record.filename, dtype="<u2")
    bad_pl = AtomicPlacement(
        block_id=0,
        update_idx=0,
        stream_idx=0,
        global_label_pos=seq_len,  # spans [seq_len, seq_len+3] across row boundary
        label_len=4,
        source="chat",
        parent_id="bad",
        kind="chat",
    )
    with pytest.raises(ValueError, match=r"not preceded by EOD|crosses"):
        verify_atomic_block_invariants(
            raw_arr, updates=updates, streams=streams, seq_len=seq_len, placements=[bad_pl]
        )


def test_exact_masked_text_bpb_and_constrained_decoding() -> None:
    cfg = AROLMConfig(
        vocab_size=64,
        max_seq_len=32,
        num_channels=4,
        spatial_dim=3,
        n_layers=1,
        n_heads=2,
        scalar_dim=8,
        scalar_mult=2,
        eod_token_id=0,
    )
    model = AROLanguageModel(cfg)
    # Data: EOD=0, control=1 (zero bytes), ordinary tokens 32..63 (2 bytes each).
    blens = [0] * 32 + [2] * 32
    data = torch.tensor(
        [0, 35, 36, 1, 37, 0, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48], dtype=torch.uint16
    )
    metrics = exact_masked_text_bpb(
        model,
        data,
        blens,
        n_batches=1,
        batch_size=2,
        seq_len=8,
        excluded_ids=tuple(range(32)),
    )
    # Out of 16 shifted targets `data[1:17]`, two are controls (`1` and `0`), so 14 raw targets (28 bytes).
    assert metrics.scored_targets == 14
    assert metrics.scored_utf8_bytes == 28
    assert metrics.bpb == pytest.approx(metrics.mean_nll * 14.0 / (math.log(2.0) * 28.0), rel=1e-6)

    # Constrained decoding: forbid inactive controls + stop on IM_END (or first chosen token).
    inactive_control_ids = frozenset({PAD_ID, 7, *range(16, NUM_V5_SPECIAL_TOKENS)})
    sess = StaticInferenceSession(model)
    prompt = torch.tensor([[32, 33, 34], [35, 36, 37]], dtype=torch.long)
    out_cached = sess.generate(
        prompt,
        max_new_tokens=6,
        temperature=0.0,
        forbidden_token_ids=sorted(inactive_control_ids),
    )
    out_rolling = sess.generate_rolling(
        prompt,
        max_new_tokens=6,
        temperature=0.0,
        forbidden_token_ids=sorted(inactive_control_ids),
    )
    assert torch.equal(out_cached, out_rolling)
    for row_idx in range(out_cached.shape[0]):
        for col_idx in range(3, out_cached.shape[1]):
            assert int(out_cached[(row_idx, col_idx)].item()) not in inactive_control_ids

    # Early stop test: stopping on the greedy first token must terminate after 1 step.
    first_toks = sorted({int(out_cached[(r, 3)].item()) for r in range(out_cached.shape[0])})
    stopped = sess.generate(
        prompt,
        max_new_tokens=8,
        temperature=0.0,
        forbidden_token_ids=sorted(inactive_control_ids),
        stop_token_ids=first_toks,
    )
    stopped_roll = sess.generate_rolling(
        prompt,
        max_new_tokens=8,
        temperature=0.0,
        forbidden_token_ids=sorted(inactive_control_ids),
        stop_token_ids=first_toks,
    )
    assert stopped.shape == (2, 4)
    assert torch.equal(stopped, stopped_roll)


def test_v5_recipe_quotas_routing_eval_writers_and_root_manifest(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    smoke = build_v5_preset("smoke_v5")
    full = build_v5_preset("sota_v5_21b")
    assert smoke.main_targets == 40 * 65_536
    assert smoke.ext_targets == 16 * 65_536
    assert smoke.long_ext_targets == 4 * 65_536
    assert full.main_targets == 18_874_368_000
    assert full.ext_targets == 2_097_152_000
    assert full.long_ext_targets == 524_288_000
    assert sum(V5_FIT_BYTES.values()) == 1_000_000_000
    assert sum(V5_MAIN_PPM.values()) == 1_000_000
    assert sum(V5_EXT_PPM.values()) == 1_000_000
    assert len(full.recipe_sha256()) == 64
    assert max_cluster_uses("hermes") == 2
    assert max_cluster_uses("fineweb") == 1

    # Global deterministic split routing covers all buckets.
    raw_splits = {route_v5_group_split(f"raw_{i}", is_capability=False) for i in range(600)}
    cap_splits = {route_v5_group_split(f"cap_{i}", is_capability=True) for i in range(400)}
    assert raw_splits == {"train", "dev", "final", "long"}
    assert cap_splits == {"train", "dev", "final"}

    # Feasible quota planning: sufficient supply succeeds; shortage within class redirects;
    # <80% capability class fulfillment or zero closed tool loops fails closed.
    rich_supply = dict.fromkeys(V5_MAIN_PPM, 20_000_000_000)
    plan = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, rich_supply)
    assert sum(plan.feasible_targets.values()) == 1_000_000
    assert plan.deviations == {}

    # Shortage in `everyday` reassigns inside `chat` (`magpie`) cleanly.
    short_everyday = {**rich_supply, "everyday": 0}
    plan2 = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, short_everyday)
    assert sum(plan2.feasible_targets.values()) == 1_000_000
    assert plan2.feasible_targets["everyday"] == 0
    assert plan2.deviations["magpie"] == 10

    # Shortage below 80% in a capability class MUST block release.
    bad_chat = {**rich_supply, "magpie": 0, "persona_if": 0, "everyday": 0}
    with pytest.raises(ValueError, match="fulfilled only"):
        _ = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, bad_chat)

    # Raw shortfall redirects 60:40 to fineweb/dclm cleanly, and fails if web lacks headroom.
    short_raw = {**rich_supply, "cosmopedia": 50_000}
    plan_redir = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, short_raw)
    assert sum(plan_redir.feasible_targets.values()) == 1_000_000
    assert plan_redir.deviations["fineweb"] == 30_000
    assert plan_redir.deviations["dclm"] == 20_000
    with pytest.raises(ValueError, match="web supply insufficient"):
        _ = plan_feasible_phase_quotas(
            "main", 1_000_000, V5_MAIN_PPM, {**short_raw, "fineweb": 476_700, "dclm": 317_800}
        )
    # Preset validation edge checks.
    with pytest.raises(ValueError, match="vocab_size"):
        _ = V5CorpusPreset("bad", 1024, 8, 4, 2, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10, 8, 8)
    with pytest.raises(ValueError, match="update_tokens"):
        _ = V5CorpusPreset("bad", 49_152, 8, 4, 2, 8, 512, 2048, 8192, 1024, 100, 100, 1, 10, 1000, 10, 8, 8)
    with pytest.raises(ValueError, match="positive"):
        _ = V5CorpusPreset("bad", 49_152, 0, 4, 2, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10, 8, 8)
    with pytest.raises(ValueError, match="divisible"):
        _ = V5CorpusPreset("bad", 49_152, 8, 4, 2, 8, 500, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10, 8, 8)
    with pytest.raises(ValueError, match="min_labels"):
        _ = write_v5_raw_eval_split(tmp_path / "x.bin", [], min_labels=0, byte_lengths=np.zeros(64, dtype=np.uint16))

    # Zero closed tool loops MUST block release even if call-only has supply.
    no_closed_loops = {**rich_supply, "local_loops": 0, "synth_apigen": 10_000_000}
    with pytest.raises(ValueError, match="zero closed-loop tool"):
        _ = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, no_closed_loops)

    # Raw-only eval split writer closes at whole documents with initial EOD seed.
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    stats = write_v5_raw_eval_split(
        tmp_path / "eval" / "dev.bin",
        [[40, 41, 42], [], [50, 51, 52, 53]],
        min_labels=7,
        byte_lengths=blens,
    )
    assert stats.num_docs == 2
    assert stats.num_tokens == 1 + 4 + 5  # seed + (3+1) + (4+1)
    assert stats.num_utf8_bytes == 14
    with pytest.raises(RuntimeError, match="underfilled"):
        _ = write_v5_raw_eval_split(
            tmp_path / "eval" / "short.bin", [[40, 41]], min_labels=100, byte_lengths=blens
        )

    # Structured capability eval panel + immutable root manifest.
    tok, _, _, _ = _train_tiny_v5_tokenizer(tmp_path / "tok")
    conv = ChatConversation(
        turns=(ChatTurn(role="user", content="hi"), ChatTurn(role="assistant", content="hello"))
    )
    rec = render_conversation(tok, conv)
    cap_meta = write_v5_capability_eval_panel(
        tmp_path / "eval" / "dev_capability.jsonl", [("magpie", "p0", rec)]
    )
    assert cap_meta["count"] == 1
    root_fields: dict[str, object] = {"recipe_sha256": smoke.recipe_sha256(), "tokenizer_sha256": "a" * 64}
    root_sha = write_v5_root_manifest(tmp_path, root_fields)
    _ = write_v5_complete_marker(tmp_path, root_fields, root_sha)
    assert root_sha == stable_pack_digest(root_fields)
    written_manifest = cast("dict[str, object]", json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")))
    assert written_manifest == {**root_fields, "manifest_root_sha256": root_sha}
    complete = cast("dict[str, object]", json.loads((tmp_path / "COMPLETE.json").read_text(encoding="utf-8")))
    assert complete["manifest_root_sha256"] == root_sha
    assert complete["recipe_sha256"] == smoke.recipe_sha256()
    assert complete["tokenizer_sha256"] == "a" * 64


def test_v5_long_eval_quotas_use_long_capable_sources_only() -> None:
    """Long-eval quotas cover preset.long_eval_docs using only long-capable raw sources."""
    for preset_name in ("smoke_v5", "sota_v5_21b"):
        preset = build_v5_preset(preset_name)
        quotas = plan_v5_long_eval_doc_quotas(preset)
        assert sum(quotas.values()) >= preset.long_eval_docs
        assert set(quotas.keys()) <= {"fineweb", "dclm", "code"}
        assert quotas.get("cosmopedia", 0) == 0
        assert quotas.get("finemath", 0) == 0


def test_v5_atomic_capacity_donates_shortfall_without_starving_other_classes() -> None:
    """Shortfall in one tool source donates to siblings without starving other classes on tight blocks."""
    smoke = build_v5_preset("smoke_v5")

    # 1. Extension: smolagents quota (52) < min record len -> donates headroom to hermes/local_loops.
    ext_req = allocate_integer_quotas(smoke.ext_targets, V5_EXT_PPM)
    ext_pools: dict[str, list[PackableRecord]] = {
        "code_psm": [PackableRecord("code_psm", f"cp{i}", (40,) * 999, atomic=True, kind="fim_psm") for i in range(20)],
        "magpie": [PackableRecord("magpie", f"m{i}", (41,) * 999, atomic=True, kind="chat") for i in range(25)],
        "persona_if": [PackableRecord("persona_if", f"p{i}", (42,) * 999, atomic=True, kind="chat") for i in range(10)],
        "system_think": [PackableRecord("system_think", f"st{i}", (43,) * 999, atomic=True, kind="reasoning") for i in range(15)],
        "multiturn_think": [PackableRecord("multiturn_think", f"mt{i}", (44,) * 999, atomic=True, kind="reasoning") for i in range(10)],
        "openthoughts": [PackableRecord("openthoughts", f"ot{i}", (45,) * 999, atomic=True, kind="reasoning") for i in range(10)],
        "hermes": [PackableRecord("hermes", f"h{i}", (46,) * 699, atomic=True, kind="tool_loop") for i in range(10)],
        "smolagents": [PackableRecord("smolagents", f"sm{i}", (47,) * 699, atomic=True, kind="tool_loop") for i in range(5)],
        "local_loops": [PackableRecord("local_loops", f"ll{i}", (48,) * 399, atomic=True, kind="tool_loop") for i in range(10)],
    }
    ext_cap = compute_v5_phase_atomic_capacity(smoke, "extension", ext_req, ext_pools)
    ext_supply = {**dict.fromkeys(V5_EXT_PPM, 10_000_000), **ext_cap}
    ext_plan = plan_feasible_phase_quotas(
        "extension",
        smoke.ext_targets,
        V5_EXT_PPM,
        ext_supply,
        min_class_fulfillment=0.80,
    )
    assert ext_plan.feasible_targets["smolagents"] == 0
    assert ext_plan.class_fulfillment["tools"] >= 0.80

    # 2. Tight 4-update long_extension (24 safe slots): short local_loops must not starve magpie (`chat`).
    le_req = allocate_integer_quotas(smoke.long_ext_targets, V5_LONG_EXT_PPM)
    le_pools: dict[str, list[PackableRecord]] = {
        "code_psm": [PackableRecord("code_psm", f"cp{i}", (40,) * 2999, atomic=True, kind="fim_psm") for i in range(5)],
        "hermes": [PackableRecord("hermes", f"h{i}", (41,) * 2499, atomic=True, kind="tool_loop") for i in range(4)],
        "local_loops": [PackableRecord("local_loops", f"ll{i}", (42,) * 299, atomic=True, kind="tool_loop") for i in range(40)],
        "magpie": [PackableRecord("magpie", f"m{i}", (43,) * 2499, atomic=True, kind="chat") for i in range(3)],
        "multiturn_think": [PackableRecord("multiturn_think", f"mt{i}", (44,) * 2999, atomic=True, kind="reasoning") for i in range(4)],
        "openthoughts": [PackableRecord("openthoughts", f"ot{i}", (45,) * 3999, atomic=True, kind="reasoning") for i in range(6)],
        "smolagents": [PackableRecord("smolagents", f"sm{i}", (46,) * 2499, atomic=True, kind="tool_loop") for i in range(4)],
        "system_think": [PackableRecord("system_think", f"st{i}", (47,) * 2999, atomic=True, kind="reasoning") for i in range(4)],
    }
    le_cap = compute_v5_phase_atomic_capacity(smoke, "long_extension", le_req, le_pools)
    assert le_cap["magpie"] > 0
    le_supply = {**dict.fromkeys(V5_LONG_EXT_PPM, 10_000_000), **le_cap}
    le_plan = plan_feasible_phase_quotas(
        "long_extension",
        smoke.long_ext_targets,
        V5_LONG_EXT_PPM,
        le_supply,
        min_class_fulfillment=0.50,
    )
    assert le_plan.class_fulfillment["chat"] >= 0.50
    assert le_plan.class_fulfillment["tools"] >= 0.50


def test_v5_extension_packing_preserves_long_raw_and_pg19_mix(tmp_path: Path) -> None:
    """Realistic L=2,048 extension packing (4k-12k long raw + 12k PG-19 + short raw + atomic) meets targets."""
    updates, streams, seq_len = 8, 16, 2048  # 262,144 targets, 16,384-token streams like smoke_v5 ext
    ppm = {
        "long_fineweb": 360_000,
        "long_dclm": 240_000,
        "pg19": 150_000,
        "long_code": 40_000,
        "fineweb": 100_000,
        "dclm": 70_000,
        "local_loops": 40_000,
    }
    plan = plan_feasible_phase_quotas(
        "extension", updates * streams * seq_len, ppm, dict.fromkeys(ppm, 10_000_000)
    )
    rng = np.random.default_rng(7)
    raw_iters = {
        "long_fineweb": iter(
            PackableRecord("long_fineweb", f"lfw{i}", (40,) * int(rng.integers(4150, 12280)), atomic=False)
            for i in range(60)
        ),
        "long_dclm": iter(
            PackableRecord("long_dclm", f"ldc{i}", (41,) * int(rng.integers(4150, 12280)), atomic=False)
            for i in range(40)
        ),
        "pg19": iter(
            PackableRecord("pg19", f"pg{i}", (42,) * 12287, atomic=False)
            for i in range(12)
        ),
        "long_code": iter(
            PackableRecord("long_code", f"lcd{i}", (43,) * int(rng.integers(4150, 10500)), atomic=False)
            for i in range(10)
        ),
        "fineweb": iter(
            PackableRecord("fineweb", f"fw{i}", (44,) * int(rng.integers(550, 3200)), atomic=False)
            for i in range(80)
        ),
        "dclm": iter(
            PackableRecord("dclm", f"dc{i}", (45,) * int(rng.integers(550, 3200)), atomic=False)
            for i in range(60)
        ),
    }
    sched, _ = schedule_atomic_updates_with_report(
        {
            "local_loops": [
                PackableRecord("local_loops", f"ll{i}", (50,) * 999, atomic=True, kind="tool_loop")
                for i in range(20)
            ]
        },
        total_updates=updates,
        streams=streams,
        updates_per_block=updates,
        seq_len=seq_len,
        budget_by_source={"local_loops": plan.feasible_targets["local_loops"]},
        seed=42,
    )
    filler_docs = [
        PackableRecord(
            "fineweb" if (k % 2 == 0) else "dclm",
            f"fl_{k}_{c}",
            (60,) * (k - 1),
            atomic=False,
        )
        for k in range(65, 1025, 11)
        for c in range(4)
    ] + [
        PackableRecord(
            "fineweb" if (k % 2 == 0) else "dclm", f"fl1_{k}", (61,) * (k - 1), atomic=False
        )
        for k in range(65, 256)
    ]
    mixer = ProportionalRawMixer(
        {k: plan.feasible_targets[k] for k in raw_iters},
        raw_iters,
        allow_exhaustion_tolerance=0.05,
    )
    blens = np.full(128, 2, dtype="<u2")
    blens[:32] = 0
    res = pack_block(
        root_dir=tmp_path,
        subdir="ext_real",
        block_id=0,
        updates=updates,
        streams=streams,
        seq_len=seq_len,
        atomic_by_update=sched,
        raw_stream=mixer,
        filler_records=filler_docs,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r",
        provenance="p",
        deduplication="d",
        on_commit=mixer.record_committed,
    )
    mixer.verify_final_exhaustion()
    comp = verify_packed_phase_composition(
        plan,
        res.targets_by_source,
        res.placements,
        min_long_raw_fulfillment=0.80,
        max_raw_abs_share_drift=0.05,
        allowed_filler_sources=frozenset({"fineweb", "dclm"}),
    )
    lr_val = comp["actual_long_raw_fulfillment"]
    assert isinstance(lr_val, float)
    assert lr_val >= 0.80
    verify_atomic_block_invariants(
        np.fromfile(tmp_path / res.record.filename, dtype="<u2"),
        streams=streams,
        updates=updates,
        seq_len=seq_len,
        placements=res.placements,
    )


def test_v5_long_extension_packing_fills_adjacent_atomic_gaps_with_long_raw(tmp_path: Path) -> None:
    """L=8,192 block with adjacent partial atomic gaps packs long raw docs rather than 100% filler."""
    updates, streams, seq_len = 4, 8, 8192  # exact smoke_v5 long_extension geometry
    ppm = {
        "long_fineweb": 420_000,
        "long_dclm": 240_000,
        "pg19": 160_000,
        "local_loops": 180_000,
    }
    plan = plan_feasible_phase_quotas(
        "long_extension", updates * streams * seq_len, ppm, dict.fromkeys(ppm, 10_000_000)
    )
    rng = np.random.default_rng(11)
    raw_iters = {
        "long_fineweb": iter(
            PackableRecord("long_fineweb", f"lfw{i}", (40,) * int(rng.integers(4200, 12000)), atomic=False)
            for i in range(50)
        ),
        "long_dclm": iter(
            PackableRecord("long_dclm", f"ldc{i}", (41,) * int(rng.integers(4200, 12000)), atomic=False)
            for i in range(40)
        ),
        "pg19": iter(
            PackableRecord("pg19", f"pg{i}", (42,) * 12287, atomic=False)
            for i in range(10)
        ),
    }
    sched, _ = schedule_atomic_updates_with_report(
        {
            "local_loops": [
                PackableRecord("local_loops", f"ll{i}", (50,) * 2799, atomic=True, kind="tool_loop")
                for i in range(20)
            ]
        },
        total_updates=updates,
        streams=streams,
        updates_per_block=updates,
        seq_len=seq_len,
        budget_by_source={"local_loops": plan.feasible_targets["local_loops"]},
        seed=42,
    )
    filler_docs = [
        PackableRecord("fineweb", f"fl_{k}_{c}", (60,) * (k - 1), atomic=False)
        for k in range(65, 1025, 9)
        for c in range(6)
    ] + [
        PackableRecord("fineweb", f"fl1_{k}", (61,) * (k - 1), atomic=False)
        for k in range(65, 260)
    ]
    mixer = ProportionalRawMixer(
        {k: plan.feasible_targets[k] for k in raw_iters},
        raw_iters,
        allow_exhaustion_tolerance=0.05,
    )
    blens = np.full(128, 2, dtype="<u2")
    blens[:32] = 0
    res = pack_block(
        root_dir=tmp_path,
        subdir="le_real",
        block_id=0,
        updates=updates,
        streams=streams,
        seq_len=seq_len,
        atomic_by_update=sched,
        raw_stream=mixer,
        filler_records=filler_docs,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r",
        provenance="p",
        deduplication="d",
        on_commit=mixer.record_committed,
    )
    mixer.verify_final_exhaustion()
    long_got = sum(res.targets_by_source.get(k, 0) for k in ("long_fineweb", "long_dclm", "pg19"))
    assert long_got / sum(plan.requested_targets[k] for k in ("long_fineweb", "long_dclm", "pg19")) >= 0.70
    assert len(res.placements) == sum(len(v) for v in sched.values())

    # Without closable filler, adjacent partial gap > 1024 fails cleanly during reservation.
    with pytest.raises(RuntimeError, match="without gap conflict"):
        _ = pack_block(
            root_dir=tmp_path,
            subdir="le_fail",
            block_id=0,
            updates=3,
            streams=1,
            seq_len=2048,
            atomic_by_update={
                0: [PackableRecord("local_loops", "a0", (50,) * 599, atomic=True, kind="tool_loop")],
                1: [PackableRecord("local_loops", "a1", (51,) * 599, atomic=True, kind="tool_loop")],
            },
            raw_stream=[PackableRecord("long_fineweb", "r0", (40,) * 899, atomic=False)],
            filler_records=[],
            byte_lengths=blens,
            tokenizer_sha256="a" * 64,
            byte_table_sha256="b" * 64,
            source_revision="r",
            provenance="p",
            deduplication="d",
        )


def test_v5_surplus_filler_caps_scale_with_phase_without_eating_quotas() -> None:
    """Surplus filler caps scale with phase size while never cutting into requested quotas."""
    smoke = build_v5_preset("smoke_v5")
    full = build_v5_preset("sota_v5_21b")

    smoke_caps = compute_v5_surplus_filler_caps(
        smoke,
        "extension",
        avail_by_source={"fineweb": 1_500_000, "dclm": 1_000_000, "cosmopedia": 300_000, "finemath": 100_000},
        requested_by_source={"fineweb": 100_000, "dclm": 60_000, "cosmopedia": 300_000, "finemath": 120_000},
        eligible_filler_by_source={"fineweb": 900_000, "dclm": 700_000, "cosmopedia": 200_000, "finemath": 90_000},
    )
    assert smoke_caps["fineweb"] >= 65_536
    assert smoke_caps["dclm"] >= 65_536
    assert smoke_caps["cosmopedia"] == 0
    assert smoke_caps["finemath"] == 0

    full_caps = compute_v5_surplus_filler_caps(
        full,
        "extension",
        avail_by_source={"fineweb": 2_000_000_000, "dclm": 1_000_000_000, "cosmopedia": 200_000_000, "finemath": 100_000_000},
        requested_by_source={"fineweb": 200_000_000, "dclm": 120_000_000, "cosmopedia": 42_000_000, "finemath": 21_000_000},
        eligible_filler_by_source={"fineweb": 1_500_000_000, "dclm": 800_000_000, "cosmopedia": 150_000_000, "finemath": 80_000_000},
    )
    assert full_caps["fineweb"] > smoke_caps["fineweb"]
    assert full_caps["fineweb"] <= 2_000_000_000 // 8


def test_v5_staged_iterator_close_releases_tokens_mmap_fd(tmp_path: Path) -> None:
    """Closing an unexhausted staged iterator immediately releases its tokens.u16 file descriptor."""
    sdir = tmp_path / "shard_000"
    sdir.mkdir()
    n_docs, doc_len = 10, 64
    toks = np.full(n_docs * doc_len, 42, dtype="<u2")
    tok_file = sdir / "tokens.u16"
    toks.tofile(tok_file)
    np.full(n_docs, doc_len, dtype="<u4").tofile(sdir / "lengths.u32")
    _ = (sdir / "digests.bin").write_bytes(b"".join(i.to_bytes(16, "big") for i in range(n_docs)))
    _ = (sdir / "group_digests.bin").write_bytes(b"".join((100 + i).to_bytes(16, "big") for i in range(n_docs)))
    _ = (sdir / "rendered_digests.bin").write_bytes(b"".join((200 + i).to_bytes(16, "big") for i in range(n_docs)))
    _ = (sdir / "splits.u8").write_bytes(bytes([SPLIT_TO_U8["train"]] * n_docs))
    _ = (sdir / "kinds.u8").write_bytes(bytes([KIND_TO_U8["raw"]] * n_docs))

    it = iter_staged_uncommitted(
        [sdir],
        "fineweb",
        blocked_content=set(),
        blocked_groups=set(),
        record_meta_out={},
        blocked_rendered=set(),
        reserved_content=set(),
        reserved_groups=set(),
    )
    _ = next(it)
    _ = next(it)

    def _has_open_fd(target: Path) -> bool:
        fd_dir = Path("/proc/self/fd")
        if not fd_dir.is_dir():
            return False
        resolved = target.resolve()
        for entry in fd_dir.iterdir():
            with contextlib.suppress(OSError):
                if entry.readlink() == resolved:
                    return True
        return False

    assert _has_open_fd(tok_file)
    it.close()
    assert not _has_open_fd(tok_file)


def test_smoltalk2_hermes_empty_tools_prose_and_call_only() -> None:
    """Adapter skips empty `<tools></tools>` prose mentions and supports optional call-only tool rows."""
    tools_prose = (
        "You are provided with function signatures within <tools></tools> XML tags. "
        "Here are the available tools:<tools> "
        '[{"type": "function", "function": {"name": "get_price", "description": "Price lookup", '
        '"parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}}}}]'
        " </tools>"
    )
    closed_msgs: list[dict[str, str]] = [
        {"role": "user", "content": "Check AAPL"},
        {"role": "assistant", "content": '<tool_call>\n{"name": "get_price", "arguments": {"symbol": "AAPL"}}\n</tool_call>'},
        {"role": "tool", "content": '<tool_response>\n{"price": 150}\n</tool_response>'},
        {"role": "assistant", "content": "AAPL is $150."},
    ]
    closed_row: dict[str, object] = {
        "chat_template_kwargs": {"xml_tools": [tools_prose], "python_tools": []},
        "messages": closed_msgs,
    }
    closed = adapt_smoltalk2_row(closed_row, require_closed_tool_loop=True)
    assert closed is not None
    assert not closed.call_only
    assert closed.turns[0].tools[0].name == "get_price"

    # Same empty `<tools></tools>` prose inside a system message (without `chat_template_kwargs`).
    sys_row: dict[str, object] = {"messages": [{"role": "system", "content": tools_prose}, *closed_msgs]}
    sys_closed = adapt_smoltalk2_row(sys_row, require_closed_tool_loop=True)
    assert sys_closed is not None
    assert sys_closed.turns[0].tools[0].name == "get_price"

    # Call-only row: rejected by default, accepted when `allow_call_only=True`; plain chat still rejected.
    call_only_row: dict[str, object] = {
        "chat_template_kwargs": {"xml_tools": [tools_prose], "python_tools": []},
        "messages": [
            {"role": "user", "content": "Check AAPL"},
            {"role": "assistant", "content": '<tool_call>\n{"name": "get_price", "arguments": {"symbol": "AAPL"}}\n</tool_call>'},
        ],
    }
    assert adapt_smoltalk2_row(call_only_row, require_closed_tool_loop=True) is None
    co = adapt_smoltalk2_row(call_only_row, require_closed_tool_loop=True, allow_call_only=True)
    assert co is not None
    assert co.call_only
    assert classify_conversation(co) == "tool_call_only"

    plain_chat: dict[str, object] = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
    }
    assert adapt_smoltalk2_row(plain_chat, require_closed_tool_loop=True, allow_call_only=True) is None


def test_v5_packer_bundles_short_atomic_records_and_preserves_long_raw_share(tmp_path: Path) -> None:
    """Short atomic records bin-pack into `seq_len` windows so long raw streams stay uninterrupted."""
    updates, streams, seq_len = 24, 8, 256
    # 4 short atomic records per update (total 240 <= 256 per bundle -> 1 preferred lane instead of 4!).
    atomic_by_u = {
        u: [
            PackableRecord("chat", f"c_{u}_{j}", tuple([40] * 59), atomic=True, kind="chat")
            for j in range(4)
        ]
        for u in range(updates - 1)
    }

    def _raw_iter(src: str, doc_len: int) -> Iterator[PackableRecord]:
        i = 0
        while True:
            yield PackableRecord(src, f"{src}_{i}", tuple([50] * (doc_len - 1)), atomic=False)
            i += 1

    total_targets = updates * streams * seq_len
    raw_targets = {"long_fineweb": int(total_targets * 0.75), "fineweb": int(total_targets * 0.13)}
    mixer = ProportionalRawMixer(
        raw_targets,
        {"long_fineweb": _raw_iter("long_fineweb", 512), "fineweb": _raw_iter("fineweb", 64)},
        allow_exhaustion_tolerance=0.10,
    )
    fillers = [
        PackableRecord("fineweb", f"f_{k}_{j}", tuple([60] * (k - 1)), atomic=False)
        for k in range(16, 129)
        for j in range(4)
    ]
    blens = np.full(128, 3, dtype=np.uint16)
    blens[:32] = 0
    res = pack_block(
        root_dir=tmp_path,
        subdir="extension",
        block_id=0,
        updates=updates,
        streams=streams,
        seq_len=seq_len,
        atomic_by_update=atomic_by_u,
        raw_stream=mixer,
        filler_records=fillers,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="c" * 64,
        provenance="test",
        deduplication="test",
        on_commit=mixer.record_committed,
    )
    assert len(res.placements) == (updates - 1) * 4
    # Multiple atomic records packed into the same `(stream, update)` window preserve >90% long-raw share!
    assert len({(pl.stream_idx, pl.update_idx) for pl in res.placements}) == updates - 1
    used_streams = {pl.stream_idx for pl in res.placements}
    assert len(used_streams) < streams // 2
    assert res.targets_by_source["long_fineweb"] >= int(raw_targets["long_fineweb"] * 0.90)


def test_v5_scheduler_full_pass2_replay_preserves_quarter_phase_separation() -> None:
    """A `max_uses=2` source needing Pass-2 replay achieves 100% Pass-2 placement with >=25% separation."""
    recs = [
        PackableRecord("hermes", f"h_{i}", tuple([40] * 199), atomic=True, kind="tool_loop")
        for i in range(40)
    ]
    total_updates = 200
    sched, rep = schedule_atomic_updates_with_report(
        {"hermes": recs},
        total_updates=total_updates,
        streams=8,
        updates_per_block=100,
        seq_len=512,
        budget_by_source={"hermes": 40 * 200 * 2},
        max_uses_by_source={"hermes": 2},
        seed=42,
    )
    assert rep.unique_labels_by_source["hermes"] == 40 * 200
    assert rep.replay_labels_by_source["hermes"] == 40 * 200
    by_parent: dict[str, list[int]] = {}
    for u, u_recs in sched.items():
        for r in u_recs:
            by_parent.setdefault(r.parent_id, []).append(u)
    assert len(by_parent) == 40
    for us in by_parent.values():
        us_s = sorted(us)
        assert len(us_s) == 2
        assert us_s[1] - us_s[0] >= total_updates // 4


def test_cooldown_v2_recipe_b01_invariance_tail_verifier_and_builder_helpers(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Verify b01 hash invariance, Cooldown V2 recipe/tail checks, frozen-eval exclusions, and Stage 3 job specs."""
    from dataclasses import asdict  # noqa: PLC0415

    from aro.data.scaling_corpus import LongDocumentRecord, atomic_write_json  # noqa: PLC0415
    from aro.data.sota_corpus import ExactDocDeduplicator  # noqa: PLC0415
    from aro.data.v5_stage_helpers import rendered_token_ids_digest  # noqa: PLC0415
    from tools.modal_build_corpus import (  # noqa: PLC0415
        _build_frozen_eval_exclusion_digests,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        build_cooldown_v2_stage3_jobs,
    )

    # 1. Verified `b01` hashes MUST stay byte-identical.
    full = build_v5_preset("sota_v5_21b")
    assert full.recipe_sha256() == "19bfd16739f593d4d51ff681edf69782bf1eab69f88a6fc44162d8eebe9f7a70"
    assert benchmark_registry_sha256() == "099a0fa13a42f4033d8015a20a5b2d8cef673da79b1180ddb22ba9b876088b66"

    # 2. Cooldown V2 mixture sums to 1,000,000, excludes PG-19, plans cleanly, and binds parent root.
    assert V5_COOLDOWN_V2_VERSION == "v5_cd2_1"
    assert sum(V5_COOLDOWN_V2_PPM.values()) == 1_000_000
    assert "pg19" not in V5_COOLDOWN_V2_PPM
    assert V5_COOLDOWN_V2_PPM["code_ltr"] == 45_000
    cd2_plan = plan_feasible_phase_quotas(
        "extension", full.ext_targets, V5_COOLDOWN_V2_PPM, dict.fromkeys(V5_COOLDOWN_V2_PPM, 10_000_000_000)
    )
    assert sum(cd2_plan.feasible_targets.values()) == full.ext_targets
    b01_root = "8b8671d7fd5beb4611ca4384c1e6a2f34e0884fc59525ddc8f58bbc04d9d38ac"
    r1 = cooldown_v2_recipe_sha256(full, b01_root)
    r2 = cooldown_v2_recipe_sha256(full, "1" * 64)
    assert len(r1) == 64
    assert r1 != r2
    assert r1 != full.recipe_sha256()

    # 3. Tail composition verifier passes balanced 8-block release and catches b01 starvation/drift.
    def _make_cd2_blocks(
        overrides: dict[int, dict[str, int]] | None = None,
    ) -> list[dict[str, object]]:
        out_blks: list[dict[str, object]] = []
        for b in range(8):
            tbs = {
                "long_fineweb": 256_769_000,
                "system_think": 3_145_000,
                "multiturn_think": 1_443_000,
                "openthoughts": 787_000,
            }
            if overrides and b in overrides:
                tbs.update(overrides[b])
            out_blks.append({"block_id": b, "scored_targets": 262_144_000, "targets_by_source": tbs})
        return out_blks

    tail_rep = verify_cooldown_v2_tail_composition(_make_cd2_blocks())
    assert tail_rep["tail_blocks"] == 2
    assert tail_rep["tail_relative_drift"] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="zero exposure for funded reasoning source 'system_think'"):
        _ = verify_cooldown_v2_tail_composition(_make_cd2_blocks({7: {"system_think": 0}}))

    with pytest.raises(ValueError, match="Final-quarter reasoning share drifted"):
        _ = verify_cooldown_v2_tail_composition(
            _make_cd2_blocks(
                {
                    6: {"system_think": 100_000, "multiturn_think": 100_000},
                    7: {"system_think": 100_000, "multiturn_think": 100_000},
                }
            )
        )

    # 4. Frozen-eval exclusion digest builder covers dev.bin, final.bin, long_docs.json, and capability JSONLs.
    tok, _, _, blens = _train_tiny_v5_tokenizer(tmp_path / "tok")
    eval_dir = tmp_path / "eval"
    dev_text = "The year 2026 has 12345 numbers and 3.14159 constants in mathematics.\n"
    dev_ids = tok.encode(dev_text, add_special_tokens=False).ids
    fin_ids = tok.encode("    def compute_norm(xs: list[float]) -> float:\n", add_special_tokens=False).ids
    _ = write_v5_raw_eval_split(eval_dir / "dev.bin", [dev_ids], min_labels=len(dev_ids), byte_lengths=blens)
    _ = write_v5_raw_eval_split(eval_dir / "final.bin", [fin_ids], min_labels=len(fin_ids), byte_lengths=blens)
    long_ids = tuple([40, 41, 42, 43] * 8)
    _ = atomic_write_json(
        eval_dir / "long_docs.json",
        [asdict(LongDocumentRecord(0, len(long_ids), 64, long_ids))],
    )
    cap_conv = ChatConversation(
        turns=(ChatTurn(role="user", content="Hello world!"), ChatTurn(role="assistant", content="Hi there."))
    )
    cap_rec = render_conversation(tok, cap_conv)
    fim_hex = "ab" * 16
    _ = write_v5_capability_eval_panel(eval_dir / "dev_capability.jsonl", [("magpie", "p0", cap_rec)])
    _ = write_v5_capability_eval_panel(eval_dir / "final_capability.jsonl", [("code_psm", fim_hex, cap_rec)])

    f_content, f_tokens, f_long_pfx, pfx_len = _build_frozen_eval_exclusion_digests(eval_dir, tok)
    assert f_long_pfx == {rendered_token_ids_digest(long_ids)}
    assert f_tokens == {
        rendered_token_ids_digest(dev_ids),
        rendered_token_ids_digest(fin_ids),
        rendered_token_ids_digest(cap_rec.body_ids),
        *f_long_pfx,
    }
    assert pfx_len == len(long_ids)
    fin_text = "    def compute_norm(xs: list[float]) -> float:\n"
    assert f_content == {
        *(ExactDocDeduplicator.content_digest(t, preserve_code_format=p) for t in (dev_text, fin_text) for p in (False, True)),
        bytes.fromhex(fim_hex),
    }

    # 5. Stage 3 Cooldown V2 job specs preserve holdout seed 42, shuffle seed 42+1009, and exact selectors.
    raw_jobs, cap_jobs = build_cooldown_v2_stage3_jobs(
        full,
        run_dir_rel="scaling_v5/sota_v5_21b/cd2_01",
        build_spec_sha256="s" * 64,
        stage3_upstream={"tokenizer_sha256": "t" * 64},
        frozen_long_prefix_len=2080,
    )
    raw_sources = {str(j["source"]) for j in raw_jobs}
    assert raw_sources == {"fineweb", "dclm", "code", "cosmopedia", "finemath"}
    assert "pg19" not in raw_sources
    assert sum(1 for j in raw_jobs if j["source"] == "fineweb") == 10
    assert sum(1 for j in raw_jobs if j["source"] == "code") == 10
    assert sum(1 for j in cap_jobs if j["source"] == "openthoughts") == 6
    for j in (*raw_jobs, *cap_jobs):
        assert j["seed"] == V5_SEED
        assert j["file_order_seed"] == V5_SEED + 1009
        assert j["cooldown_v2"] is True
    fw_job = next(j for j in raw_jobs if j["source"] == "fineweb")
    assert fw_job["fineweb_min_int_score"] == 3
    assert int(str(fw_job["target_high_score_tokens"])) >= int(str(fw_job["target_short_train_tokens"])) // 2
    code_job = next(j for j in raw_jobs if j["source"] == "code")
    assert code_job["python_only_short_code"] is True
    assert int(str(code_job["target_fim_main_tokens"])) > 0
    assert int(str(code_job["target_fim_ext_tokens"])) > int(str(code_job["target_fim_main_tokens"]))
    cosmo_job = next(j for j in raw_jobs if j["source"] == "cosmopedia")
    assert cosmo_job["cosmopedia_formats"] == ["textbook", "textbook_unconditionned_topic"]
    assert all(j["max_cap_label_len"] == 2048 for j in cap_jobs)


def test_cooldown_v2_p0_1_parent_firewall_index_and_main_blocks_verification(tmp_path: Path) -> None:  # noqa: PLR0914
    """P0-1: Stage 0 validates root `firewall_index.json` (not nested binary index) and `main/blocks.json`."""
    from dataclasses import asdict  # noqa: PLC0415

    from aro.data.scaling_corpus import (  # noqa: PLC0415
        LongDocumentRecord,
        atomic_write_json,
        sha256_file,
    )
    from aro.data.sota_corpus import BenchmarkFirewall  # noqa: PLC0415
    from aro.data.v5_recipe import (  # noqa: PLC0415
        write_v5_capability_eval_panel,
        write_v5_complete_marker,
        write_v5_raw_eval_split,
        write_v5_root_manifest,
    )
    from tools.modal_build_corpus import (  # noqa: PLC0415
        _verify_cd2_parent_artifacts,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    )

    parent_dir = tmp_path / "b01"
    parent_dir.mkdir()
    tok, tok_sha, _, blens = _train_tiny_v5_tokenizer(parent_dir)
    bt_sha = sha256_file(parent_dir / "token_byte_lengths.bin")

    # Build a real binary firewall whose nested firewall_bin/firewall_index.json DIFFERS from root firewall_index.json!
    fw = BenchmarkFirewall(ngram_words=13)
    _ = fw.add_benchmark_texts("dummy", ["alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"])
    _ = fw.save_binary(parent_dir / "firewall_bin")
    fw.close()
    root_fw_sha = atomic_write_json(
        parent_dir / "firewall_index.json",
        {"schema": "root_firewall_summary_v1", "tasks": {"dummy": 1}},
    )
    nested_fw_sha = sha256_file(parent_dir / "firewall_bin" / "firewall_index.json")
    assert root_fw_sha != nested_fw_sha

    raw_docs_m = [PackableRecord("fineweb", f"m{i}", tuple([40] * 63), atomic=False) for i in range(64)]
    main_res = pack_block(
        root_dir=parent_dir,
        subdir="main",
        block_id=0,
        updates=2,
        streams=2,
        seq_len=64,
        atomic_by_update={},
        raw_stream=raw_docs_m,
        filler_records=[],
        byte_lengths=blens,
        tokenizer_sha256=tok_sha,
        byte_table_sha256=bt_sha,
        source_revision="r" * 64,
        provenance="main",
        deduplication="dedup",
    )
    main_blocks_sha = write_v5_blocks_manifest(parent_dir, "main", [main_res])

    raw_docs_e = [PackableRecord("long_fineweb", f"e{i}", tuple([41] * 63), atomic=False) for i in range(64)]
    ext_res = pack_block(
        root_dir=parent_dir,
        subdir="extension",
        block_id=0,
        updates=2,
        streams=2,
        seq_len=64,
        atomic_by_update={},
        raw_stream=raw_docs_e,
        filler_records=[],
        byte_lengths=blens,
        tokenizer_sha256=tok_sha,
        byte_table_sha256=bt_sha,
        source_revision="r" * 64,
        provenance="ext",
        deduplication="dedup",
    )
    ext_blocks_sha = write_v5_blocks_manifest(parent_dir, "extension", [ext_res])

    dev_ids = tok.encode("Educational science text for dev split evaluation.\n", add_special_tokens=False).ids
    fin_ids = tok.encode("Educational math text for final split evaluation.\n", add_special_tokens=False).ids
    dev_stats = write_v5_raw_eval_split(parent_dir / "eval" / "dev.bin", [dev_ids], min_labels=len(dev_ids), byte_lengths=blens)
    fin_stats = write_v5_raw_eval_split(parent_dir / "eval" / "final.bin", [fin_ids], min_labels=len(fin_ids), byte_lengths=blens)
    cap_rec = render_conversation(
        tok,
        ChatConversation(
            turns=(ChatTurn(role="user", content="Hi"), ChatTurn(role="assistant", content="Hello!"))
        ),
    )
    _ = write_v5_capability_eval_panel(parent_dir / "eval" / "dev_capability.jsonl", [("magpie", "magpie_0", cap_rec)])
    _ = write_v5_capability_eval_panel(parent_dir / "eval" / "final_capability.jsonl", [("magpie", "magpie_1", cap_rec)])
    long_docs_sha = atomic_write_json(
        parent_dir / "eval" / "long_docs.json",
        [asdict(LongDocumentRecord(0, 8, 16, (40,) * 8))],
    )

    parent_fields: dict[str, object] = {
        "schema": "sota_v5",
        "preset_name": "smoke_v5",
        "seed": V5_SEED,
        "recipe_sha256": "1" * 64,
        "tokenizer_sha256": tok_sha,
        "byte_table_sha256": bt_sha,
        "firewall_index_sha256": root_fw_sha,
        "eod_token_id": EOD_ID,
        "vocab_size": tok.get_vocab_size(),
        "main_blocks_sha256": main_blocks_sha,
        "extension_blocks_sha256": ext_blocks_sha,
        "main_tokens": main_res.scored_targets,
        "extension_tokens": ext_res.scored_targets,
        "extension_utf8_bytes": ext_res.record.utf8_bytes,
        "long_eval_docs": 1,
        "long_docs_sha256": long_docs_sha,
        "dev_stats": {
            "filename": dev_stats.filename,
            "num_tokens": dev_stats.num_tokens,
            "num_utf8_bytes": dev_stats.num_utf8_bytes,
            "num_docs": dev_stats.num_docs,
            "sha256": dev_stats.sha256,
        },
        "final_stats": {
            "filename": fin_stats.filename,
            "num_tokens": fin_stats.num_tokens,
            "num_utf8_bytes": fin_stats.num_utf8_bytes,
            "num_docs": fin_stats.num_docs,
            "sha256": fin_stats.sha256,
        },
    }
    parent_root = write_v5_root_manifest(parent_dir, parent_fields)
    _ = write_v5_complete_marker(parent_dir, parent_fields, parent_root)

    # Must succeed even though parent_dir/firewall_bin/firewall_index.json has a different SHA-256!
    parent_raw, verified_fw_path, verified_main_sha = _verify_cd2_parent_artifacts(parent_dir)
    assert verified_fw_path == parent_dir / "firewall_index.json"
    assert verified_main_sha == main_blocks_sha
    assert str(parent_raw["firewall_index_sha256"]) == root_fw_sha

    # Tampering main/blocks.json must be caught!
    orig_main_blocks = (parent_dir / "main" / "blocks.json").read_bytes()
    _ = (parent_dir / "main" / "blocks.json").write_bytes(orig_main_blocks + b" ")
    with pytest.raises(RuntimeError, match=r"main/blocks\.json missing or mismatched"):
        _ = _verify_cd2_parent_artifacts(parent_dir)
    _ = (parent_dir / "main" / "blocks.json").write_bytes(orig_main_blocks)

    # Tampering root firewall_index.json must be caught!
    _ = (parent_dir / "firewall_index.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"firewall_index\.json missing or mismatched"):
        _ = _verify_cd2_parent_artifacts(parent_dir)


def test_cooldown_v2_p0_2_magpie_first_exchange_exclusion_and_routing(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """P0-2: V2 multi-turn Magpie sharing a b01 first-exchange frozen eval or holdout route is excluded."""
    from dataclasses import asdict  # noqa: PLC0415

    from aro.data.chat_format import adapt_smoltalk2_row  # noqa: PLC0415
    from aro.data.scaling_corpus import LongDocumentRecord, atomic_write_json  # noqa: PLC0415
    from aro.data.v5_stage_helpers import (  # noqa: PLC0415
        canonical_cap_cluster_key,
        conv_firewall_text,
        rendered_conv_digest,
        rendered_token_ids_digest,
    )
    from tools.modal_build_corpus import (  # noqa: PLC0415
        _build_frozen_eval_exclusion_digests,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        _extract_first_exchange_body_ids,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        _system_turn_prefix,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        evaluate_magpie_cd2_row,
    )

    tok, _, _, blens = _train_tiny_v5_tokenizer(tmp_path / "tok")
    sys_pfx = _system_turn_prefix(tok)

    def _find_row_with_splits(
        *,
        want_full_split: str,
        want_first_split: str,
        with_system: bool,
        cap_bucket_sz: int = 1_000,
    ) -> dict[str, object]:
        for i in range(5_000):
            msgs: list[dict[str, str]] = []
            if with_system:
                msgs.append({"role": "system", "content": f"You are assistant number {i}."})
            msgs.extend(
                [
                    {"role": "user", "content": f"Explain prime factorization example {i}."},
                    {"role": "assistant", "content": f"Example {i} factors cleanly into primes."},
                    {"role": "user", "content": f"Give a second follow-up example for {i}."},
                    {"role": "assistant", "content": f"Sure, another factor example for {i} is 6 = 2 * 3."},
                ]
            )
            row: dict[str, object] = {"messages": msgs}
            c_full = adapt_smoltalk2_row(row, first_exchange_only=False, forbid_think=True)
            c_first = adapt_smoltalk2_row(row, first_exchange_only=True, forbid_think=True)
            assert c_full is not None
            assert c_first is not None
            _, g_full = canonical_cap_cluster_key(
                source="magpie", raw_identity_text=conv_firewall_text(c_full)
            )
            r_first = rendered_conv_digest(c_first)
            sp_full = route_v5_group_split(
                g_full, is_capability=True, seed=V5_SEED, cap_holdout_bucket_size=cap_bucket_sz
            )
            sp_first = route_v5_group_split(
                r_first, is_capability=True, seed=V5_SEED, cap_holdout_bucket_size=cap_bucket_sz
            )
            if sp_full == want_full_split and sp_first == want_first_split:
                return row
        raise AssertionError("Failed to find matching routing example")

    # 1. Multi-turn Magpie rows (with and without system turn) whose first exchange is in frozen b01 eval.
    frozen_row_nosys = _find_row_with_splits(want_full_split="train", want_first_split="train", with_system=False)
    frozen_row_sys = _find_row_with_splits(want_full_split="train", want_first_split="train", with_system=True)
    clean_row = _find_row_with_splits(want_full_split="train", want_first_split="train", with_system=False)
    # Make clean_row distinct from frozen_row_nosys.
    clean_msgs = list(cast("list[dict[str, str]]", clean_row["messages"]))
    for offset in range(1, 500):
        cand_row: dict[str, object] = {
            "messages": [
                {"role": "user", "content": f"Distinct clean math prompt {offset}."},
                {"role": "assistant", "content": f"Clean answer {offset}."},
                {"role": "user", "content": f"Follow up {offset}."},
                {"role": "assistant", "content": f"Second clean answer {offset}."},
            ]
        }
        c_full = adapt_smoltalk2_row(cand_row, first_exchange_only=False, forbid_think=True)
        c_first = adapt_smoltalk2_row(cand_row, first_exchange_only=True, forbid_think=True)
        assert c_full is not None
        assert c_first is not None
        _, g_f = canonical_cap_cluster_key(source="magpie", raw_identity_text=conv_firewall_text(c_full))
        r_1 = rendered_conv_digest(c_first)
        if (
            route_v5_group_split(g_f, is_capability=True, seed=V5_SEED, cap_holdout_bucket_size=1_000) == "train"
            and route_v5_group_split(r_1, is_capability=True, seed=V5_SEED, cap_holdout_bucket_size=1_000) == "train"
        ):
            clean_row = cand_row
            break
    assert clean_msgs

    c_first_nosys = adapt_smoltalk2_row(frozen_row_nosys, first_exchange_only=True, forbid_think=True)
    c_first_sys = adapt_smoltalk2_row(frozen_row_sys, first_exchange_only=True, forbid_think=True)
    assert c_first_nosys is not None
    assert c_first_sys is not None
    rec_first_nosys = render_conversation(tok, c_first_nosys)
    rec_first_sys = render_conversation(tok, c_first_sys)

    eval_dir = tmp_path / "eval"
    dummy_ids = tok.encode("Plain raw evaluation document text.\n", add_special_tokens=False).ids
    _ = write_v5_raw_eval_split(eval_dir / "dev.bin", [dummy_ids], min_labels=len(dummy_ids), byte_lengths=blens)
    _ = write_v5_raw_eval_split(eval_dir / "final.bin", [dummy_ids], min_labels=len(dummy_ids), byte_lengths=blens)
    _ = atomic_write_json(eval_dir / "long_docs.json", [asdict(LongDocumentRecord(0, 8, 16, (40,) * 8))])
    # Non-hex parent_id like real b01 (`magpie_21969`)!
    _ = write_v5_capability_eval_panel(
        eval_dir / "dev_capability.jsonl", [("magpie", "magpie_21969", rec_first_nosys)]
    )
    _ = write_v5_capability_eval_panel(
        eval_dir / "final_capability.jsonl", [("magpie", "magpie_42001", rec_first_sys)]
    )

    f_content, f_tokens, _, _ = _build_frozen_eval_exclusion_digests(eval_dir, tok)
    assert {rendered_token_ids_digest(rec_first_nosys.body_ids), rendered_token_ids_digest(rec_first_sys.body_ids)} <= f_tokens

    # Both multi-turn V2 Magpie rows MUST be excluded because their first exchange is in frozen eval!
    dec_nosys = evaluate_magpie_cd2_row(
        frozen_row_nosys,
        tok=tok,
        cap_bucket_sz=1_000,
        frozen_content=f_content,
        frozen_tokens=f_tokens,
        system_turn_prefix=sys_pfx,
    )
    assert dec_nosys is not None
    assert dec_nosys.accepted is False

    dec_sys = evaluate_magpie_cd2_row(
        frozen_row_sys,
        tok=tok,
        cap_bucket_sz=1_000,
        frozen_content=f_content,
        frozen_tokens=f_tokens,
        system_turn_prefix=sys_pfx,
    )
    assert dec_sys is not None
    assert dec_sys.accepted is False

    # Stage 4 token-level prefix extraction matches exact first-exchange body_ids for both!
    c_full_nosys = adapt_smoltalk2_row(frozen_row_nosys, first_exchange_only=False, forbid_think=True)
    c_full_sys = adapt_smoltalk2_row(frozen_row_sys, first_exchange_only=False, forbid_think=True)
    assert c_full_nosys is not None
    assert c_full_sys is not None
    pfx_nosys = _extract_first_exchange_body_ids(
        render_conversation(tok, c_full_nosys).body_ids, system_turn_prefix=sys_pfx
    )
    pfx_sys = _extract_first_exchange_body_ids(
        render_conversation(tok, c_full_sys).body_ids, system_turn_prefix=sys_pfx
    )
    assert pfx_nosys is not None
    assert pfx_sys is not None
    assert np.array_equal(pfx_nosys, rec_first_nosys.body_ids)
    assert np.array_equal(pfx_sys, rec_first_sys.body_ids)

    # 2. Holdout routing: full routes to train, first exchange routes to dev -> MUST be excluded!
    holdout_first_row = _find_row_with_splits(want_full_split="train", want_first_split="dev", with_system=False)
    dec_holdout = evaluate_magpie_cd2_row(
        holdout_first_row,
        tok=tok,
        cap_bucket_sz=1_000,
        frozen_content=set(),
        frozen_tokens=set(),
        system_turn_prefix=sys_pfx,
    )
    assert dec_holdout is not None
    assert dec_holdout.accepted is False
    assert dec_holdout.routed_holdout is True

    # 3. Clean multi-turn Magpie row (both renderings route to train, neither in frozen eval) -> accepted full!
    dec_clean = evaluate_magpie_cd2_row(
        clean_row,
        tok=tok,
        cap_bucket_sz=1_000,
        frozen_content=f_content,
        frozen_tokens=f_tokens,
        system_turn_prefix=sys_pfx,
    )
    assert dec_clean is not None
    assert dec_clean.accepted is True
    assert dec_clean.record is not None
    assert len(dec_clean.record.body_ids) > len(
        cast(
            "np.ndarray",
            _extract_first_exchange_body_ids(dec_clean.record.body_ids, system_turn_prefix=sys_pfx),
        )
    )


def test_cooldown_v2_p1_1_historical_main_exposure_reconstruction_and_caps(tmp_path: Path) -> None:  # noqa: PLR0914
    """P1-1: Reconstruct historical main exposures so max_uses=1 gets 0 and max_uses=2 gets <=1 in V2."""
    from aro.data.chat_format import adapt_smoltalk2_row  # noqa: PLC0415
    from aro.data.v5_recipe import verify_global_parent_exposures  # noqa: PLC0415
    from tools.modal_build_corpus import (  # noqa: PLC0415
        _system_turn_prefix,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        reconstruct_parent_main_exposures,
    )

    parent_dir = tmp_path / "b01"
    tok, _, _, blens = _train_tiny_v5_tokenizer(tmp_path / "tok")
    sys_pfx = _system_turn_prefix(tok)

    # Construct real rendered records: synth_apigen (max_uses=1), system_think (max_uses=2), magpie (max_uses=2).
    apigen_seen_rec = render_conversation(
        tok,
        ChatConversation(
            turns=(
                ChatTurn(role="user", content="Call weather tool for Boston."),
                ChatTurn(role="assistant", content="Calling weather for Boston now."),
            )
        ),
    )
    apigen_fresh_rec = render_conversation(
        tok,
        ChatConversation(
            turns=(
                ChatTurn(role="user", content="Call stock tool for AAPL."),
                ChatTurn(role="assistant", content="Calling stock lookup for AAPL."),
            )
        ),
    )
    think_seen_rec = render_conversation(
        tok,
        ChatConversation(
            turns=(
                ChatTurn(role="user", content="Compute 17 * 23."),
                ChatTurn(role="assistant", think="17 * 20 = 340 and 17 * 3 = 51.", content="391"),
            )
        ),
    )
    think_fresh_rec = render_conversation(
        tok,
        ChatConversation(
            turns=(
                ChatTurn(role="user", content="Compute 19 * 21."),
                ChatTurn(role="assistant", think="20^2 - 1 = 399.", content="399"),
            )
        ),
    )
    magpie_row: dict[str, object] = {
        "messages": [
            {"role": "user", "content": "What is a prime number?"},
            {"role": "assistant", "content": "A prime number has exactly two positive divisors."},
            {"role": "user", "content": "Name the smallest one."},
            {"role": "assistant", "content": "The smallest prime number is 2."},
        ]
    }
    magpie_first = adapt_smoltalk2_row(magpie_row, first_exchange_only=True, forbid_think=True)
    magpie_full = adapt_smoltalk2_row(magpie_row, first_exchange_only=False, forbid_think=True)
    assert magpie_first is not None
    assert magpie_full is not None
    magpie_first_rec = render_conversation(tok, magpie_first)
    magpie_full_rec = render_conversation(tok, magpie_full)

    # Pack synthetic parent `main/train-00000.bin` containing seen apigen, seen system_think, and magpie first-exchange.
    main_atomics = {
        0: [
            PackableRecord("synth_apigen", "api_seen", apigen_seen_rec.body_ids, atomic=True, kind="tool_call_only"),
            PackableRecord("system_think", "think_seen", think_seen_rec.body_ids, atomic=True, kind="reasoning"),
        ],
        1: [
            PackableRecord("magpie", "mag_seen", magpie_first_rec.body_ids, atomic=True, kind="chat"),
        ],
    }
    fillers = [
        PackableRecord("fineweb", f"f_{k}_{j}", tuple([45] * (k - 1)), atomic=False)
        for k in range(2, 256)
        for j in range(4)
    ]
    raw_docs = [PackableRecord("fineweb", f"r_{i}", tuple([50] * 63), atomic=False) for i in range(64)]
    main_res = pack_block(
        root_dir=parent_dir,
        subdir="main",
        block_id=0,
        updates=4,
        streams=4,
        seq_len=256,
        atomic_by_update=main_atomics,
        raw_stream=raw_docs,
        filler_records=fillers,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r" * 64,
        provenance="main",
        deduplication="dedup",
    )
    main_blocks_sha = write_v5_blocks_manifest(parent_dir, "main", [main_res])

    # Cooldown V2 candidate pools (including multi-turn magpie matching the main first-exchange!).
    v2_candidates = {
        "synth_apigen": [
            PackableRecord("synth_apigen", "api_seen_v2", apigen_seen_rec.body_ids, atomic=True, kind="tool_call_only"),
            PackableRecord("synth_apigen", "api_fresh_v2", apigen_fresh_rec.body_ids, atomic=True, kind="tool_call_only"),
        ],
        "system_think": [
            PackableRecord("system_think", "think_seen_v2", think_seen_rec.body_ids, atomic=True, kind="reasoning"),
            PackableRecord("system_think", "think_fresh_v2", think_fresh_rec.body_ids, atomic=True, kind="reasoning"),
        ],
        "magpie": [
            PackableRecord("magpie", "mag_seen_v2", magpie_full_rec.body_ids, atomic=True, kind="chat"),
        ],
    }

    historical = reconstruct_parent_main_exposures(
        parent_dir,
        v2_candidates,
        expected_main_blocks_sha256=main_blocks_sha,
        system_turn_prefix=sys_pfx,
    )
    assert historical == {
        ("synth_apigen", "api_seen_v2"): 1,
        ("system_think", "think_seen_v2"): 1,
        ("magpie", "mag_seen_v2"): 1,
    }

    # Schedule V2 with large budgets so Pass-2 replay would occur if unconstrained.
    ledger = dict(historical)
    sched, sched_rep = schedule_atomic_updates_with_report(
        v2_candidates,
        total_updates=16,
        streams=4,
        updates_per_block=8,
        seq_len=256,
        budget_by_source={"synth_apigen": 10_000, "system_think": 10_000, "magpie": 10_000},
        max_uses_by_source={"synth_apigen": 1, "system_think": 2, "magpie": 2},
        global_parent_uses=ledger,
        seed=V5_SEED,
    )
    placed_counts: dict[tuple[str, str], int] = {}
    for recs_u in sched.values():
        for r in recs_u:
            placed_counts[(r.source, r.parent_id)] = placed_counts.get((r.source, r.parent_id), 0) + 1

    # synth_apigen (max_uses=1) already in main MUST get 0 additional uses!
    assert placed_counts.get(("synth_apigen", "api_seen_v2"), 0) == 0
    assert placed_counts.get(("synth_apigen", "api_fresh_v2"), 0) == 1
    # system_think & magpie (max_uses=2) already in main get at most 1 additional use (counted as replay)!
    assert placed_counts.get(("system_think", "think_seen_v2"), 0) == 1
    assert placed_counts.get(("system_think", "think_fresh_v2"), 0) == 2
    assert placed_counts.get(("magpie", "mag_seen_v2"), 0) == 1
    assert sched_rep.replay_labels_by_source["magpie"] == len(magpie_full_rec.body_ids) + 1
    assert sched_rep.unique_labels_by_source["magpie"] == 0

    # Pack V2 extension block with historical seen_atomic_parents and verify global exposures.
    v2_dir = tmp_path / "cd2_01"
    v2_fillers = [
        PackableRecord("fineweb", f"vf_{k}_{j}", tuple([46] * (k - 1)), atomic=False)
        for k in range(2, 256)
        for j in range(6)
    ]
    v2_raw = [PackableRecord("fineweb", f"vr_{i}", tuple([51] * 63), atomic=False) for i in range(256)]
    ext_res = pack_block(
        root_dir=v2_dir,
        subdir="extension",
        block_id=0,
        updates=16,
        streams=4,
        seq_len=256,
        atomic_by_update=sched,
        raw_stream=v2_raw,
        filler_records=v2_fillers,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r" * 64,
        provenance="cd2",
        deduplication="dedup",
        seen_atomic_parents=set(historical.keys()),
    )
    # Replay targets include the 1st V2 use of historically seen parents + 2nd V2 use of fresh system_think.
    expected_replay = (
        (len(think_seen_rec.body_ids) + 1)
        + (len(think_fresh_rec.body_ids) + 1)
        + (len(magpie_full_rec.body_ids) + 1)
    )
    assert ext_res.replay_targets == expected_replay

    max_global = verify_global_parent_exposures({"extension": ext_res.placements}, prior_parent_uses=historical)
    assert max_global == {"magpie": 2, "synth_apigen": 1, "system_think": 2}

    # Global verifier MUST reject violating max_uses=1 across main + extension!
    bad_apigen_pl = AtomicPlacement(0, 0, 0, 1, 10, "synth_apigen", "api_seen_v2", "tool_call_only")
    with pytest.raises(ValueError, match="Global parent exposure cap violated"):
        _ = verify_global_parent_exposures(
            {"extension": (*ext_res.placements, bad_apigen_pl)},
            prior_parent_uses=historical,
        )


def test_cooldown_v2_p1_1_fim_parent_alias_reconstruction(tmp_path: Path) -> None:  # noqa: PLR0914
    """P1-1: CD2 FIM excerpt (seed=1051) detects historical b01 main FIM parent (seed=42) via saved alias."""
    from aro.data.chat_format import build_psm_fim_example  # noqa: PLC0415
    from aro.data.scaling_corpus import atomic_write_json  # noqa: PLC0415
    from tools.modal_build_corpus import (  # noqa: PLC0415
        build_cd2_fim_main_alias,
        load_cd2_fim_main_aliases,
        reconstruct_parent_main_exposures,
    )

    tok, _, _, blens = _train_tiny_v5_tokenizer(tmp_path / "tok")
    raw_docs = [PackableRecord("fineweb", f"r_{i}", tuple([50] * 63), atomic=False) for i in range(64)]

    code_text = "\n".join(
        f"def compute_item_{i}(x: int, y: int) -> int:\n    return (x + {i}) * (y + {i + 1})"
        for i in range(40)
    )
    fim_pid = "ab" * 16
    b01_fim = build_psm_fim_example(
        tok, code_text, fim_pid, min_total_labels=128, max_total_labels=512, seed=V5_SEED
    )
    cd2_fim = build_psm_fim_example(
        tok, code_text, fim_pid, min_total_labels=513, max_total_labels=2048, seed=V5_SEED + 1009
    )
    assert b01_fim is not None
    assert cd2_fim is not None
    assert b01_fim.body_ids != cd2_fim.body_ids

    fim_parent_dir = tmp_path / "parent_fim"
    fim_main_res = pack_block(
        root_dir=fim_parent_dir,
        subdir="main",
        block_id=0,
        updates=4,
        streams=4,
        seq_len=512,
        atomic_by_update={
            0: [PackableRecord("code_psm", fim_pid, b01_fim.body_ids, atomic=True, kind="fim_psm")]
        },
        raw_stream=raw_docs,
        filler_records=[
            PackableRecord("fineweb", f"ff_{k}_{j}", tuple([45] * (k - 1)), atomic=False)
            for k in range(2, 512)
            for j in range(4)
        ],
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r" * 64,
        provenance="main",
        deduplication="dedup",
    )
    fim_main_sha = write_v5_blocks_manifest(fim_parent_dir, "main", [fim_main_res])
    alias = build_cd2_fim_main_alias(tok, code_text, fim_pid, seed=V5_SEED)
    assert alias is not None
    code_stage_dir = tmp_path / "code_shard_000"
    _ = atomic_write_json(code_stage_dir / "cd2_fim_main_aliases.json", [alias], indent=0)
    loaded_aliases = load_cd2_fim_main_aliases([code_stage_dir])

    cd2_fim_candidates = {
        "code_psm": [PackableRecord("code_psm", fim_pid, cd2_fim.body_ids, atomic=True, kind="fim_psm")]
    }
    assert (
        reconstruct_parent_main_exposures(
            fim_parent_dir, cd2_fim_candidates, expected_main_blocks_sha256=fim_main_sha
        )
        == {}
    )
    fim_hist = reconstruct_parent_main_exposures(
        fim_parent_dir,
        cd2_fim_candidates,
        expected_main_blocks_sha256=fim_main_sha,
        extra_parent_spans=loaded_aliases,
    )
    assert fim_hist == {("code_psm", fim_pid): 1}


def test_cooldown_v2_p2_final_1000_updates_verifier_and_stage3_retries() -> None:
    """P2: Verify final-1000-updates chat/reasoning/tools certification and Stage 3 retries=0."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    from tools import modal_build_corpus as mbc  # noqa: PLC0415

    # 1. Stage 3 Modal functions must declare retries=0 (no expensive deterministic ingestion retries).
    #    Modal exposes no retry policy on the Function object, so read the decorator keywords.
    mbc_tree = ast.parse(inspect.getsource(mbc))
    fn_defs = {n.name: n for n in ast.walk(mbc_tree) if isinstance(n, ast.FunctionDef)}
    for fn_name in ("stage3_ingest_raw_shard", "stage3_ingest_capability_source"):
        retry_kws = [
            kw
            for dec in fn_defs[fn_name].decorator_list
            if isinstance(dec, ast.Call)
            for kw in dec.keywords
            if kw.arg is not None and "retries" in kw.arg
        ]
        assert [(kw.arg, ast.literal_eval(kw.value)) for kw in retry_kws] == [("retries", 0)]

    # 2. verify_cooldown_v2_tail_composition certifies final 1,000 reader updates for chat, reasoning, tools.
    blocks_ok: list[dict[str, object]] = [
        {
            "block_id": b,
            "scored_targets": 262_144_000,
            "targets_by_source": {
                "long_fineweb": 250_000_000,
                "magpie": 4_000_000,
                "system_think": 3_145_000,
                "multiturn_think": 1_443_000,
                "openthoughts": 787_000,
                "hermes": 655_000,
            },
        }
        for b in range(8)
    ]
    balanced_updates = [
        {"long_fineweb": 62_900, "magpie": 1_114, "system_think": 1_344, "hermes": 178}
        for _ in range(2_000)
    ]
    rep = verify_cooldown_v2_tail_composition(blocks_ok, update_targets_by_source=balanced_updates)
    assert rep["final_updates_window"] == 1_000
    final_shares = cast("dict[str, dict[str, object]]", rep["final_updates_capability_shares"])
    assert set(final_shares.keys()) == {"chat", "reasoning", "tools"}
    for cls_name in ("chat", "reasoning", "tools"):
        assert float(str(final_shares[cls_name]["relative_drift"])) == pytest.approx(0.0)

    # Zero tools in the final 1,000 updates MUST fail!
    starved_tools = [
        {"long_fineweb": 62_900, "magpie": 1_114, "system_think": 1_344, "hermes": 178 if u < 1_000 else 0}
        for u in range(2_000)
    ]
    with pytest.raises(ValueError, match="Final 1000 reader updates have zero exposure for capability class 'tools'"):
        _ = verify_cooldown_v2_tail_composition(blocks_ok, update_targets_by_source=starved_tools)

    # Severe drift in chat during final 1,000 updates MUST fail!
    drifted_chat = [
        {"long_fineweb": 62_900, "magpie": 1_600 if u < 1_000 else 600, "system_think": 1_344, "hermes": 178}
        for u in range(2_000)
    ]
    with pytest.raises(ValueError, match="Final 1000 reader updates 'chat' share drifted"):
        _ = verify_cooldown_v2_tail_composition(blocks_ok, update_targets_by_source=drifted_chat)
