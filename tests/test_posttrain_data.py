"""Tests for post-training wire masks, dataset adapters, tasks, EOD-isolated packing, and verification."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    PAD_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    V5_SPECIAL_TOKENS,
    ChatConversation,
    ChatTurn,
    ToolCall,
    ToolDeclaration,
    ToolResponse,
    parse_assistant_turn_ids,
    render_generation_prefix,
    render_tool_continuation,
    render_training_record,
)
from aro.data.posttrain_data import (
    PostTrainBuildRecipe,
    PostTrainManifest,
    PostTrainRow,
    build_shards,
    normalize_fingerprint,
    pack_preference_pair,
    pack_windows,
    plan_bucket_schedule,
    publish_complete_marker,
    read_batch,
    read_pref_batch,
    verify_build,
)
from aro.data.posttrain_sources import (
    POSTTRAIN_SOURCES,
    QuarantineCounter,
    SourceSpec,
    adapt_code,
    adapt_math,
    adapt_pair,
)
from aro.data.posttrain_tasks import (
    advance,
    make_code,
    make_grounded,
    make_math,
    make_tool_world,
    make_tool_world_reference_conversation,
)
from aro.data.scaling_corpus import token_id_byte_table

if TYPE_CHECKING:
    from pathlib import Path


def _tiny_v5_tokenizer() -> Tokenizer:
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    trainer = BpeTrainer(
        vocab_size=384,
        min_frequency=1,
        special_tokens=list(V5_SPECIAL_TOKENS),
        initial_alphabet=ByteLevel.alphabet(),
    )
    corpus = [
        "system\nuser\nassistant\ntool\nCompute 12 * 7 - 5. Write the final answer inside \\boxed{79}.",
        "Project Aurora is assigned to lead Nadia Okafor at hub Seattle. DOC-01 DOC-02",
        "def solve(nums: list[int]) -> int: return sum(x for x in nums if x > 3)",
        '{"id":"c0","name":"lookup_inventory","arguments":{"sku":"SKU-101"}}',
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.encode_special_tokens = True
    return tok


def _byte_table(tok: Tokenizer) -> list[bytes]:
    return [tok.decode([i], skip_special_tokens=False).encode("utf-8") for i in range(tok.get_vocab_size())]


def test_training_record_action_mask_prefix_and_strict_parser() -> None:  # noqa: PLR0914
    """Action mask starts right after generation prefix, includes all generated controls, and strict parser rejects malformed calls."""
    tok = _tiny_v5_tokenizer()
    decl = ToolDeclaration("lookup", "Look up item", {"type": "object", "properties": {"k": {"type": "string"}}})
    conv = ChatConversation(
        turns=(
            ChatTurn(role="system", content="Be exact.", tools=(decl,)),
            ChatTurn(role="user", content="Find SKU."),
            ChatTurn(role="assistant", think="Need tool.", tool_calls=(ToolCall("c0", "lookup", {"k": "a"}),)),
            ChatTurn(role="tool", tool_responses=(ToolResponse("c0", "lookup", {"v": 42}),)),
            ChatTurn(role="assistant", content="Value is 42."),
        )
    )
    tr = render_training_record(tok, conv)
    prefix0 = render_generation_prefix(tok, conv.turns[:2])
    assert tr.record.body_ids[: len(prefix0)] == prefix0
    assert tr.assistant_spans[0][0] == len(prefix0)
    span0 = tr.record.body_ids[tr.assistant_spans[0][0] : tr.assistant_spans[0][1]]
    assert span0[0] == THINK_OPEN_ID
    assert THINK_CLOSE_ID in span0
    assert TOOL_CALL_OPEN_ID in span0
    assert TOOL_CALL_CLOSE_ID in span0
    assert span0[-1] == IM_END_ID
    assert all(tr.assistant_action_mask[i] for i in range(*tr.assistant_spans[0]))
    assert not any(tr.assistant_action_mask[: len(prefix0)])
    # Existing eval payload mask still excludes controls.
    assert not tr.record.assistant_payload_mask[tr.assistant_spans[0][0]]
    assert not tr.record.assistant_payload_mask[tr.assistant_spans[0][1] - 1]

    # Exact tool continuation matches rendered multi-turn conversation token-for-token.
    cont = render_tool_continuation(tok, conv.turns[3])
    after_turn0 = tr.assistant_spans[0][1]
    assert tr.record.body_ids[after_turn0 : after_turn0 + len(cont)] == cont
    assert after_turn0 + len(cont) == tr.assistant_spans[1][0]
    with pytest.raises(ValueError, match="role='tool'"):
        _ = render_tool_continuation(tok, conv.turns[1])

    # Strict parser rejects duplicate JSON keys, extra envelope fields, trailing IDs, empty content/think.
    bt = _byte_table(tok)
    dup_ids = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"c0","id":"c1","name":"lookup","arguments":{}}', add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    assert parse_assistant_turn_ids(dup_ids, bt).stop_reason == "invalid_control"
    extra_ids = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"c0","name":"lookup","arguments":{},"extra":1}', add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    assert parse_assistant_turn_ids(extra_ids, bt).stop_reason == "invalid_control"
    good_call_ids = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"c0","name":"lookup","arguments":{}}', add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    assert parse_assistant_turn_ids(good_call_ids, bt).stop_reason == "im_end"
    assert parse_assistant_turn_ids([*good_call_ids, 40], bt).stop_reason == "invalid_control"
    assert parse_assistant_turn_ids([THINK_OPEN_ID, THINK_CLOSE_ID, IM_END_ID], bt).stop_reason == "invalid_control"
    assert parse_assistant_turn_ids([IM_END_ID], bt).stop_reason == "invalid_control"
    # Unpaired UTF-16 surrogate and deeply nested JSON fail closed inside strict parser (Round 3 #19).
    surr_call = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"\\ud800","name":"lookup","arguments":{}}', add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    assert parse_assistant_turn_ids(surr_call, bt).stop_reason == "invalid_control"
    deep_call = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"c0","name":"lookup","arguments":' + '{"a":' * 36 + "1" + "}" * 36 + "}", add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    assert parse_assistant_turn_ids(deep_call, bt).stop_reason == "invalid_control"
    # True byte-level decoding round-trips multi-byte UTF-8 (`東京`) and rejects lone invalid byte 0xC3!
    true_bt = token_id_byte_table(tok)
    tokyo_ids = tok.encode("東京", add_special_tokens=False).ids
    parsed_utf8 = parse_assistant_turn_ids([*tokyo_ids, IM_END_ID], true_bt)
    assert parsed_utf8.stop_reason == "im_end"
    assert parsed_utf8.content == "東京"
    lone_c3_id = next(i for i, b in enumerate(true_bt) if b == b"\xc3")
    assert parse_assistant_turn_ids([lone_c3_id, IM_END_ID], true_bt).stop_reason == "invalid_control"
    bad_bt = [*bt, b"\xff\xfe"]
    bad_tid = len(bt)
    assert parse_assistant_turn_ids([bad_tid, IM_END_ID], bad_bt).stop_reason == "invalid_control"
    assert parse_assistant_turn_ids([THINK_OPEN_ID, bad_tid, THINK_CLOSE_ID, IM_END_ID], bad_bt).stop_reason == "invalid_control"


def test_source_adapters_and_quarantine() -> None:  # noqa: PLR0915
    """Pinned sources enforce 40-hex SHAs; math/code/pair adapters verify and quarantine cleanly."""
    assert len(POSTTRAIN_SOURCES) >= 10
    with pytest.raises(ValueError, match="40-hex"):
        _ = SourceSpec("bad", "math", "org/repo", None, "train", "short", "MIT")

    mc = QuarantineCounter()
    assert adapt_math({"problem": "1+1", "generated_solution": "Answer: \\boxed{2}", "expected_answer": "2"}, counter=mc) is not None
    assert adapt_math({"problem": "1+1", "generated_solution": "Final Answer: \\boxed{\\frac{6}{3}}", "expected_answer": "\\frac{6}{3}"}, counter=mc) is not None
    assert adapt_math({"problem": "1+1", "generated_solution": "Final Answer: 2.", "expected_answer": "\\(2\\)"}, counter=mc) is not None
    assert adapt_math({"problem": "1+1", "generated_solution": "\\boxed{1,2}", "expected_answer": "12"}, counter=mc) is None
    assert adapt_math({"problem": "1+1", "generated_solution": "\\boxed{4} \\boxed{5}", "expected_answer": "5"}, counter=mc) is None
    assert adapt_math({"problem": "1+1", "generated_solution": "\\boxed{12", "expected_answer": "12"}, counter=mc) is None
    assert adapt_math({"problem": "1+1", "generated_solution": "\\boxed{12}. Final answer: 13", "expected_answer": "12"}, counter=mc) is None
    assert adapt_math({"problem": "1+1", "generated_solution": "Final answer: 99 or \\boxed{12}", "expected_answer": "12"}, counter=mc) is None
    assert adapt_math({"problem": "1+1", "generated_solution": "Final Answer: 5\n\\boxed{12}", "expected_answer": "12"}, counter=mc) is None
    assert adapt_math({"problem": "1+1", "generated_solution": "No answer", "expected_answer": "2"}, counter=mc) is None
    assert adapt_math({"problem": "", "generated_solution": "x", "expected_answer": "1"}, counter=mc) is None
    assert (
        adapt_math(
            {"problem": "1+1", "generated_solution": "\\boxed{2}", "expected_answer": "2", "majority_vote_only": True},
            for_rl=True,
            counter=mc,
        )
        is None
    )
    assert mc.accepted == 3
    assert mc.reasons["majority_vote_quarantined_from_rl"] == 1

    cc = QuarantineCounter()
    py_res = adapt_code({"problem": "Sum", "solution": "```python\ndef f(): return 1\n```"}, counter=cc)
    assert py_res is not None
    assert py_res[1] == "python"
    sql_res = adapt_code({"input": "Select", "output": "SELECT 1;", "language": "sql"}, counter=cc)
    assert sql_res is not None
    assert sql_res[1] == "sql"
    # OpenCodeInstruct requires passing Python test evidence (Round 3 #13)!
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": 0.0}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": True}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": "bad"}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": []}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": ["fail"]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [{"passed": False}]}, source_name="opencodeinstruct", counter=cc) is None
    # Round 4 P2-2: failed status dicts & out-of-range test scores MUST be rejected!
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [{"status": "failed"}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [{"unknown_key": "ok"}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [{"passed": True, "status": "failed"}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [{"result": False}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [{"verdict": 123}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [["nested"]]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [True, 1, {"result": True}]}, source_name="opencodeinstruct", counter=cc) is not None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": 2.5}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "test_results": [{"status": "passed"}]}, source_name="opencodeinstruct", counter=cc) is not None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_list": [], "average_test_score": 1.0}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```javascript\nfunction f(){return 1}\n```", "average_test_score": 1.0}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```"}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": 1.0, "test_results": ["pass"]}, source_name="opencodeinstruct", counter=cc) is not None
    assert adapt_code({"problem": "Sum", "solution": "plain text"}, counter=cc) is None
    assert adapt_code({"problem": "", "solution": "x"}, counter=cc) is None

    pc = QuarantineCounter()
    uf = adapt_pair(
        {
            "pair_id": "uf1",
            "score_chosen": 5.0,
            "score_rejected": 2.0,
            "chosen": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there!"}],
            "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bad reply!"}],
        },
        source="ultrafeedback",
        counter=pc,
    )
    assert uf is not None
    assert uf.score_gap == pytest.approx(3.0)
    # UltraFeedback without scores MUST be rejected (Finding #24), and generated pair IDs are deterministic SHA-256!
    assert (
        adapt_pair(
            {
                "chosen": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
                "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bad!"}],
            },
            source="ultrafeedback",
            counter=pc,
        )
        is None
    )
    orca = adapt_pair(
        {"system": "Helpful", "question": "2+2?", "chosen": "Four.", "rejected": "Five."},
        source="orca",
        counter=pc,
    )
    orca_again = adapt_pair(
        {"system": "Helpful", "question": "2+2?", "chosen": "Four.", "rejected": "Five."},
        source="orca",
    )
    assert orca is not None
    assert orca_again is not None
    assert orca.pair_id == orca_again.pair_id
    # Token-length ratio includes think content when `tok` is supplied.
    tok_p = _tiny_v5_tokenizer()
    assert (
        adapt_pair(
            {
                "chosen": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "<think>" + "word " * 60 + "</think>Ok"},
                ],
                "rejected": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "<think>t</think>Ok"},
                ],
            },
            source="orca",
            tok=tok_p,
        )
        is None
    )
    assert adapt_pair({"score_chosen": float("nan"), "score_rejected": 1.0, "question": "q", "chosen": "a", "rejected": "b"}, source="ultrafeedback", counter=pc) is None
    assert adapt_pair({"score_chosen": 3.0, "score_rejected": 2.0, "question": "q", "chosen": "a", "rejected": "b"}, counter=pc) is None
    assert adapt_pair({"question": "q", "chosen": "same", "rejected": "same"}, counter=pc) is None
    assert adapt_pair({"question": "q", "chosen": "x" * 100, "rejected": "y"}, counter=pc) is None
    assert adapt_pair({"chosen": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "1"}], "rejected": [{"role": "user", "content": "B"}, {"role": "assistant", "content": "2"}]}, counter=pc) is None
    assert adapt_pair({"chosen": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "<think>t</think>1"}], "rejected": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "2"}]}, counter=pc) is None
    assert adapt_pair({"bad": 1}, counter=pc) is None


def test_task_generators_and_tool_world_simulator() -> None:  # noqa: PLR0914, PLR0915
    """Math, multi-language code, grounded twins (zero EOD), and stateful tool worlds work deterministically."""
    tok = _tiny_v5_tokenizer()
    for lvl in (1, 2, 3):
        t = make_math(seed=10 + lvl, level=lvl, request_think=(lvl == 2))
        assert t.domain == "math"
        assert "expected_answer" in t.private_key
    with pytest.raises(ValueError, match="level"):
        _ = make_math(0, level=4)

    for lang in ("python", "javascript", "typescript", "java", "cpp", "go", "rust", "sql"):
        tc = make_code(seed=5, language=lang)
        assert tc.private_key["language"] == lang
        assert tc.private_key["golden_solution"] != tc.private_key["wrong_mutation"]
    # Diversified Python task generator partitions train/dev/locked with ZERO exact prompt overlap across Standard scale (Round 3 #6)!
    train_py = {make_code(seed=5_200_001 + 4 * i, language="python", split="train").prompt_turns[0].content for i in range(1024)}
    dev_py = {make_code(seed=5_520_000 + i, language="python", split="dev").prompt_turns[0].content for i in range(64)}
    locked_py = {make_code(seed=9_520_000 + i, language="python", split="locked").prompt_turns[0].content for i in range(64)}
    assert len(train_py) >= 600
    assert train_py.isdisjoint(dev_py)
    assert train_py.isdisjoint(locked_py)
    assert dev_py.isdisjoint(locked_py)
    # Round 4 P1-1: split-partitioned math/grounded/tool generators have ZERO overlap across Standard RL vs dev/locked!
    train_m = {make_math(seed=5_200_000 + 4 * i, level=(i % 3) + 1, split="train").prompt_turns[0].content for i in range(1024)}
    dev_m = {make_math(seed=5_420_000 + i, level=(i % 3) + 1, split="dev").prompt_turns[0].content for i in range(64)}
    locked_m = {make_math(seed=9_420_000 + i, level=(i % 3) + 1, split="locked").prompt_turns[0].content for i in range(64)}
    assert train_m.isdisjoint(dev_m)
    assert train_m.isdisjoint(locked_m)
    assert dev_m.isdisjoint(locked_m)
    # Round 4 P1-14: Python hidden cases ALWAYS separate golden from wrong mutation AND vary operator direction!
    seen_ops: set[bool] = set()
    for s_i in range(40):
        tc_p = make_code(seed=5_820_000 + s_i, language="python", split="dev")
        g_src = str(tc_p.private_key["golden_solution"])
        w_src = str(tc_p.private_key["wrong_mutation"])
        seen_ops.add(">=" in g_src or "<=" in g_src)
        ns_g: dict[str, object] = {}
        ns_w: dict[str, object] = {}
        exec(g_src, ns_g)  # noqa: S102
        exec(w_src, ns_w)  # noqa: S102
        raw_c = cast("list[dict[str, object]]", tc_p.private_key["cases"])
        g_fn = ns_g["solve"]
        w_fn = ns_w["solve"]
        assert callable(g_fn)
        assert callable(w_fn)
        diffs = 0
        for case in raw_c:
            args = cast("list[object]", case["args"])
            exp = case["expected"]
            assert g_fn(*args) == exp
            if w_fn(*args) != exp:
                diffs += 1
        assert diffs >= 1
    assert seen_ops == {True, False}
    # Round 4 P1-13 + Round 5 P1-12: 6/7/8-turn tool worlds execute complete verified chains and NEVER instruct carrier checks on 6-call worlds!
    w6 = make_tool_world(seed=77, turns=6, split="train", tok=tok, context_budget=4096)
    t6 = w6.to_task()
    t6_text = "\n".join(turn.content for turn in t6.prompt_turns).lower()
    assert "tariff" in t6_text
    assert "carrier" not in t6_text
    assert "verify_carrier" not in [d.name for d in w6.tools]
    c6 = make_tool_world_reference_conversation(w6)
    assert sum(1 for t in c6.turns if t.role == "assistant" and t.tool_calls) == 6
    w7 = make_tool_world(seed=79, turns=7, split="dev", tok=tok, context_budget=4096)
    t7_text = "\n".join(turn.content for turn in w7.to_task().prompt_turns).lower()
    assert "tariff" in t7_text
    assert "carrier" in t7_text
    w8 = make_tool_world(seed=78, turns=8, split="locked", tok=tok, context_budget=4096)
    c8 = make_tool_world_reference_conversation(w8)
    assert sum(1 for t in c8.turns if t.role == "assistant" and t.tool_calls) == 8
    with pytest.raises(ValueError, match="Unsupported code language"):
        _ = make_code(0, language="cobol")

    g_norm = make_grounded(7, tok, 512, variant="normal")
    g_swap = make_grounded(7, tok, 512, variant="swapped")
    g_miss = make_grounded(7, tok, 512, variant="missing")
    g_reord = make_grounded(7, tok, 512, variant="reordered")
    assert g_norm.group_id == g_swap.group_id == g_miss.group_id == g_reord.group_id
    assert g_norm.private_key["answer"] != g_swap.private_key["answer"]
    assert g_miss.private_key["answer"] == "INSUFFICIENT_EVIDENCE"
    assert g_norm.private_key["answer"] == g_reord.private_key["answer"]
    # Zero EOD inside prompt!
    assert EOD_ID not in render_generation_prefix(tok, g_norm.prompt_turns)
    # Tight budget over-length rollback preserves required evidence (Finding #28), and 4K vs 8K populate distinct lengths.
    g_tight = make_grounded(0, tok, 256, variant="reordered")
    ev_ids = cast("list[str]", g_tight.private_key["evidence_ids"])
    for ev_id in ev_ids:
        assert f"[{ev_id}]" in g_tight.prompt_turns[0].content
    g_4k = make_grounded(0, tok, 4096, variant="normal")
    g_8k = make_grounded(0, tok, 8192, variant="normal")
    len_4k = len(tok.encode(g_4k.prompt_turns[0].content, add_special_tokens=False).ids)
    len_8k = len(tok.encode(g_8k.prompt_turns[0].content, add_special_tokens=False).ids)
    assert len_8k > len_4k + 2000
    with pytest.raises(ValueError, match="budget"):
        _ = make_grounded(0, tok, 64)

    w0 = make_tool_world(seed=12, turns=4)
    _ = w0.to_task()
    # Odd seeds (e.g. RL/eval strided seeds) cover BOTH within-budget True and False, and reference trajectory has 4 calls + final JSON!
    odd_flags = {make_tool_world(seed=2 * k + 1, turns=4).within_budget for k in range(20)}
    assert odd_flags == {True, False}
    ref_conv = make_tool_world_reference_conversation(w0)
    assert sum(1 for t in ref_conv.turns if t.role == "assistant" and t.tool_calls) == 4
    assert ref_conv.turns[-1].role == "assistant"
    assert not ref_conv.turns[-1].tool_calls
    w1, t1 = advance(w0, [ToolCall("c0", "lookup_inventory", {"sku": w0.sku})])
    assert t1.tool_responses[0].id == "c0"
    w2, _ = advance(w1, [ToolCall("c1", "check_warehouse", {"warehouse": w0.primary_warehouse})])
    w3, _ = advance(w2, [ToolCall("c2", "check_warehouse", {"warehouse": w0.backup_warehouse})])
    w4, _ = advance(w3, [ToolCall("c3", "quote_shipment", {"warehouse": w0.backup_warehouse, "quantity": w0.quantity})])
    assert list(w4.transitions_done) == [
        "lookup_inventory",
        "check_warehouse_primary",
        "check_warehouse_backup",
        "quote_shipment",
    ]
    # Error branches and duplicate call ID rejection.
    _, err_t = advance(w4, [ToolCall("c4", "lookup_inventory", {"sku": "BAD"}), ToolCall("c5", "check_warehouse", {"warehouse": "BAD"}), ToolCall("c6", "quote_shipment", {"warehouse": "BAD", "quantity": 1}), ToolCall("c7", "quote_shipment", {"warehouse": w0.backup_warehouse, "quantity": True}), ToolCall("c8", "nope", {})])
    assert len(err_t.tool_responses) == 5
    with pytest.raises(ValueError, match="Reused tool call id"):
        _ = advance(w1, [ToolCall("c0", "lookup_inventory", {"sku": w0.sku})])
    with pytest.raises(ValueError, match="at least one"):
        _ = advance(w0, [])
    with pytest.raises(ValueError, match="turns"):
        _ = make_tool_world(0, turns=2)


def test_packing_shard_build_verify_and_corruption_detection(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Builds, packs, deduplicates, firewalls, reads deterministically, and detects corrupt/partial builds."""
    tok = _tiny_v5_tokenizer()
    rows: list[PostTrainRow] = []
    for i in range(6):
        t = make_math(seed=i, level=1)
        assert t.reference_conversation is not None
        rows.append(PostTrainRow(f"r{i}", f"g{i}", "math", "local", t.reference_conversation))
    # Duplicate row + firewall row + overlength row.
    rows.append(rows[0])
    fw_conv = ChatConversation(turns=(ChatTurn("user", "Secret eval prompt"), ChatTurn("assistant", "42")))
    fw_fp = normalize_fingerprint("Secret eval prompt\n42")
    rows.append(PostTrainRow("fw", "g_fw", "math", "local", fw_conv))
    huge_conv = ChatConversation(turns=(ChatTurn("user", "word " * 400), ChatTurn("assistant", "ok")))
    rows.append(PostTrainRow("over", "g_over", "chat", "local", huge_conv))

    pair = adapt_pair({"pair_id": "p0", "question": "2+2?", "chosen": "The answer is 4.", "rejected": "The answer is 5."}, source="local")
    assert pair is not None
    recipe = PostTrainBuildRecipe(build_id="pt_test", buckets=(128, 256), firewall_fingerprints=frozenset({fw_fp}))
    out_a = tmp_path / "build_a"
    out_b = tmp_path / "build_b"
    man_a = build_shards(rows, recipe, tok, out_a, pairs=[pair], pref_slot_len=256)
    man_b = build_shards(rows, recipe, tok, out_b, pairs=[pair], pref_slot_len=256)
    assert man_a == man_b
    assert man_a.dropped_duplicates == 1
    assert man_a.dropped_firewall == 1
    assert man_a.dropped_overlength == 1
    assert man_a.pref_pairs == 1

    verified = verify_build(out_a)
    assert verified == man_a
    batch = read_batch(out_a, step=0, rank=0, world_size=1, bucket_len=128, local_batch=1)
    assert batch.x.shape == (1, 128)
    assert batch.y.shape == (1, 128)
    assert batch.mask.shape == (1, 128)
    assert int(batch.x[(0, 0)].item()) == EOD_ID
    assert not bool(batch.mask[batch.y == PAD_ID].any())
    assert not bool(batch.mask[batch.y == EOD_ID].any())

    px, py, cm, rm, pidxs = read_pref_batch(out_a, step=0, rank=0, world_size=1, slot_len=256, local_pairs=1)
    assert pidxs == (0,)
    assert px.shape == py.shape == cm.shape == rm.shape == (1, 256)
    assert bool(cm.any())
    assert bool(rm.any())
    assert not bool((cm & rm).any())

    # Plan multi-bucket schedule deterministically and enforce `max_seq_len` ceiling!
    sched = plan_bucket_schedule(verified, total_steps=4, batch_positions=256, world_size=1, allow_wrap=True)
    assert len(sched) == 4
    assert all(b_len * local_w == 256 for b_len, local_w in sched)
    sched_cap = plan_bucket_schedule(
        verified, total_steps=4, batch_positions=256, world_size=1, max_seq_len=128, allow_wrap=True
    )
    assert all(b_len <= 128 for b_len, _ in sched_cap)
    # `long_fraction` cleanly schedules `>= 4096` long buckets at the target share (Round 3 #12).
    from aro.data.posttrain_data import BucketStats  # noqa: PLC0415

    mix_man = PostTrainManifest(
        "m",
        "t",
        {
            2048: BucketStats(2048, 60, 122880, 122880, 1.0, 30000, "", "", ""),
            4096: BucketStats(4096, 10, 40960, 40960, 1.0, 5000, "", "", ""),
        },
        {"chat": 35000},
        10,
        0,
        0,
        0,
        0,
        2048,
        "",
        "",
        "",
    )
    sched_long = plan_bucket_schedule(mix_man, total_steps=16, batch_positions=8192, world_size=1, long_fraction=0.125)
    assert sum(1 for b_len, _ in sched_long if b_len >= 4096) == 2

    # Independent prompt firewall catches changed assistant answer AND cross-stage preference dedup drops duplicates (#23).
    prompt_only_fp = normalize_fingerprint("Secret eval prompt")
    changed_ans = ChatConversation(turns=(ChatTurn("user", "Secret eval prompt"), ChatTurn("assistant", "999")))
    out_fw = tmp_path / "fw_independent"
    man_fw = build_shards(
        [rows[0], PostTrainRow("fw_changed", "g_fwc", "math", "local", changed_ans)],
        PostTrainBuildRecipe("pt_fw", buckets=(128,), firewall_fingerprints=frozenset({prompt_only_fp})),
        tok,
        out_fw,
        pairs=[pair, pair],
        pref_slot_len=256,
        publish_complete=False,
    )
    assert man_fw.dropped_firewall == 1
    assert man_fw.pref_pairs == 1
    assert not (out_fw / "COMPLETE.json").exists()
    assert verify_build(out_fw, require_complete=False) == man_fw
    _ = publish_complete_marker(out_fw)
    assert verify_build(out_fw, require_complete=True) == man_fw

    # Corrupt mask & partial publication detection.
    _ = (out_a / "sft_L128" / "mask.bin").write_bytes(b"\xff")
    with pytest.raises(ValueError, match=r"Corrupt mask\.bin"):
        _ = verify_build(out_a)
    (out_b / "COMPLETE.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        _ = verify_build(out_b)

    # Edge checks on pack_windows & pack_preference_pair.
    assert pack_preference_pair(pair, tok, slot_len=8) is None
    with pytest.raises(ValueError, match="Bucket length"):
        _ = pack_windows([], 2)
    with pytest.raises(ValueError, match="raw EOD"):
        _ = pack_windows([("bad", "chat", (10, EOD_ID, 11), (False, False, True))], 32)
    with pytest.raises(ValueError, match="mismatch"):
        _ = pack_windows([("bad", "chat", (10, 11), (False,))], 32)
    with pytest.raises(ValueError, match="exceeds"):
        _ = pack_windows([("bad", "chat", (10,) * 20, (True,) * 20)], 16)


def test_data_verify_and_grounded_filler_edge_cases(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Exercise filler scaling in `make_grounded`, corruption checks, and reader guards."""
    tok = _tiny_v5_tokenizer()
    g_long = make_grounded(3, tok, 1024, variant="normal")
    assert g_long.prompt_turns[0].content.count("[DOC-") >= 5
    # Grounding foil price is independent (NOT base_cost + 111!) and doc IDs are randomized (Round 3 #10).
    assert g_long.private_key["evidence_ids"] != ["DOC-01", "DOC-02", "DOC-03"]
    assert adapt_pair({"chosen": [{"role": "bad", "content": "x"}], "rejected": [{"role": "user", "content": "y"}]}) is None
    assert adapt_code({"problem": "x", "solution": "```unknown\nfoo\n```"}) is None

    t0 = make_math(seed=1, level=1)
    assert t0.reference_conversation is not None
    row = PostTrainRow("r0", "g0", "math", "local", t0.reference_conversation)
    fw_pair = adapt_pair({"pair_id": "fw", "question": "Q", "chosen": "Good", "rejected": "Bad"})
    big_pair = adapt_pair({"pair_id": "big", "question": "word " * 120, "chosen": "Good", "rejected": "Bad"})
    ok_pair = adapt_pair({"pair_id": "ok", "question": "Ok?", "chosen": "Yes.", "rejected": "No."})
    assert fw_pair is not None
    assert big_pair is not None
    assert ok_pair is not None
    fw_fp = normalize_fingerprint("Q\nGood\nBad")

    with pytest.raises(ValueError, match="non-empty"):
        _ = build_shards([row], PostTrainBuildRecipe("b", buckets=()), tok, tmp_path / "empty_b")
    with pytest.raises(ValueError, match="utilization"):
        _ = build_shards([row], PostTrainBuildRecipe("b", buckets=(512,), min_utilization=0.99), tok, tmp_path / "low_u")

    out = tmp_path / "verify_checks"
    man = build_shards(
        [row],
        PostTrainBuildRecipe("b", buckets=(128,), firewall_fingerprints=frozenset({fw_fp})),
        tok,
        out,
        pairs=[fw_pair, big_pair, ok_pair],
        pref_slot_len=128,
    )
    assert man.dropped_firewall == 1
    assert man.dropped_overlength == 1
    assert man.pref_pairs == 1

    with pytest.raises(ValueError, match="rank="):
        _ = read_batch(out, step=0, rank=2, world_size=2, bucket_len=128)
    with pytest.raises(ValueError, match="step"):
        _ = read_batch(out, step=-1, rank=0, world_size=1, bucket_len=128)
    with pytest.raises(ValueError, match="rank="):
        _ = read_pref_batch(out, step=0, rank=2, world_size=2, slot_len=128)
    # Round 4 P1-12: undersized shards refuse silent wrap when allow_wrap=False, and long_fraction > 0 refuses short-only builds!
    with pytest.raises(ValueError, match="Undersized SFT bucket"):
        _ = read_batch(out, step=5, rank=0, world_size=1, bucket_len=128, allow_wrap=False)
    with pytest.raises(ValueError, match="Undersized preference shard"):
        _ = read_pref_batch(out, step=5, rank=0, world_size=1, slot_len=128, allow_wrap=False)
    with pytest.raises(ValueError, match="requires occupied >=4096"):
        _ = plan_bucket_schedule(man, total_steps=4, batch_positions=128, world_size=1, long_fraction=0.125)
    # Round 4 P2-1: multi-turn preference pair (shared user/assistant/user history + 2 distinct final answers) passes verify_build!
    mt_pair = adapt_pair(
        {
            "chosen": [
                {"role": "user", "content": "Start"},
                {"role": "assistant", "content": "Prior reply."},
                {"role": "user", "content": "Follow-up"},
                {"role": "assistant", "content": "Strong final answer."},
            ],
            "rejected": [
                {"role": "user", "content": "Start"},
                {"role": "assistant", "content": "Prior reply."},
                {"role": "user", "content": "Follow-up"},
                {"role": "assistant", "content": "Weak final answer."},
            ],
        },
        source="orca_dpo",
        tok=tok,
    )
    assert mt_pair is not None
    mt_out = tmp_path / "mt_pref_verify"
    mt_man = build_shards([row], PostTrainBuildRecipe("mt", buckets=(128,)), tok, mt_out, pairs=[mt_pair], pref_slot_len=256)
    assert mt_man.pref_pairs == 1
    assert verify_build(mt_out, require_complete=True, verify_masks=True) == mt_man
    assert verify_build(mt_out, require_complete=True, verify_masks=False) == mt_man

    # Corrupt preference digest, meta digest, ids digest, and COMPLETE digest.
    p_orig = (out / "pref_L128" / "ids.bin").read_bytes()
    _ = (out / "pref_L128" / "ids.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt preference"):
        _ = verify_build(out)
    _ = (out / "pref_L128" / "ids.bin").write_bytes(p_orig)

    m_orig = (out / "sft_L128" / "meta.jsonl").read_bytes()
    _ = (out / "sft_L128" / "meta.jsonl").write_bytes(b"bad")
    with pytest.raises(ValueError, match=r"Corrupt meta\.jsonl"):
        _ = verify_build(out)
    _ = (out / "sft_L128" / "meta.jsonl").write_bytes(m_orig)

    i_orig = (out / "sft_L128" / "ids.bin").read_bytes()
    _ = (out / "sft_L128" / "ids.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match=r"Corrupt ids\.bin"):
        _ = verify_build(out)
    _ = (out / "sft_L128" / "ids.bin").write_bytes(i_orig)

    _ = (out / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        _ = verify_build(out)

    # Build without preference pairs and verify empty-window / semantic corruption guards.
    no_pref = tmp_path / "no_pref"
    man_np = build_shards([row], PostTrainBuildRecipe("np", buckets=(128,)), tok, no_pref)
    assert man_np.pref_pairs == 0
    assert verify_build(no_pref).pref_pairs == 0
    assert pack_windows([], 16) == []
    exact = pack_windows([("e0", "chat", (10, 11, 12), (False, True, True))], 4)
    assert len(exact) == 1
    assert exact[0].used_positions == 4
    empty_dir = tmp_path / "empty_bucket"
    (empty_dir / "sft_L16").mkdir(parents=True)
    _ = (empty_dir / "sft_L16" / "ids.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="Empty SFT bucket"):
        _ = read_batch(empty_dir, step=0, rank=0, world_size=1, bucket_len=16)
    with pytest.raises(ValueError, match="no occupied SFT buckets"):
        _ = plan_bucket_schedule(
            PostTrainManifest("x", "t", {}, {}, 0, 0, 0, 0, 0, 2048, "", "", ""),
            total_steps=1,
            batch_positions=128,
            world_size=1,
        )
    with pytest.raises(ValueError, match="No occupied SFT bucket"):
        _ = plan_bucket_schedule(man_np, total_steps=1, batch_positions=100, world_size=1)

    # Verify preference semantic guards (overlapping masks, bad EOD, empty branch, meta mismatch).
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    sem_dir = tmp_path / "pref_sem"
    _ = build_shards([row], PostTrainBuildRecipe("s", buckets=(128,)), tok, sem_dir, pairs=[ok_pair], pref_slot_len=128)

    def _rehash_pref() -> None:
        mp = sem_dir / "manifest.json"
        m_obj = cast("dict[str, object]", json.loads(mp.read_text(encoding="utf-8")))
        p_d = sem_dir / "pref_L128"
        m_obj["pref_ids_sha256"] = hashlib.sha256((p_d / "ids.bin").read_bytes()).hexdigest()
        m_obj["pref_chosen_mask_sha256"] = hashlib.sha256((p_d / "chosen_mask.bin").read_bytes()).hexdigest()
        m_obj["pref_rejected_mask_sha256"] = hashlib.sha256((p_d / "rejected_mask.bin").read_bytes()).hexdigest()
        m_obj["pref_meta_sha256"] = hashlib.sha256((p_d / "meta.jsonl").read_bytes()).hexdigest()
        _ = mp.write_text(json.dumps(m_obj), encoding="utf-8")
        # Forge COMPLETE.json directly to test that `verify_build` catches corrupt masks even if COMPLETE.json is forged!
        _ = (sem_dir / "COMPLETE.json").write_text(
            json.dumps({"build_id": str(m_obj["build_id"]), "manifest_sha256": hashlib.sha256(mp.read_bytes()).hexdigest()}),
            encoding="utf-8",
        )

    p_dir = sem_dir / "pref_L128"
    orig_ids = (p_dir / "ids.bin").read_bytes()
    orig_cm = (p_dir / "chosen_mask.bin").read_bytes()
    orig_rm = (p_dir / "rejected_mask.bin").read_bytes()
    orig_meta = (p_dir / "meta.jsonl").read_bytes()

    # 1. Overlapping chosen/rejected masks rejected.
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_cm)
    _rehash_pref()
    with pytest.raises(ValueError, match="overlap"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_rm)

    # 2. Missing leading EOD rejected.
    bad_ids = np.frombuffer(orig_ids, dtype="<u2").copy()
    bad_ids[0] = 5
    _ = (p_dir / "ids.bin").write_bytes(bad_ids.tobytes())
    _rehash_pref()
    with pytest.raises(ValueError, match="leading EOD"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "ids.bin").write_bytes(orig_ids)

    # 3. Zero scored tokens in branch rejected.
    _ = (p_dir / "chosen_mask.bin").write_bytes(bytes(len(orig_cm)))
    _rehash_pref()
    with pytest.raises(ValueError, match="zero scored"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "chosen_mask.bin").write_bytes(orig_cm)

    # 4. Meta row count mismatch rejected.
    _ = (p_dir / "meta.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    _rehash_pref()
    with pytest.raises(ValueError, match="row count"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "meta.jsonl").write_bytes(orig_meta)
    _rehash_pref()
    assert verify_build(sem_dir).pref_pairs == 1

    # SFT semantic guards: leading EOD missing, scored PAD/EOD, and scored count mismatch.
    s_dir = sem_dir / "sft_L128"
    s_ids_orig = (s_dir / "ids.bin").read_bytes()
    s_mask_orig = (s_dir / "mask.bin").read_bytes()

    def _rehash_sft() -> None:
        mp = sem_dir / "manifest.json"
        m_obj = cast("dict[str, object]", json.loads(mp.read_text(encoding="utf-8")))
        b_map = cast("dict[str, dict[str, object]]", m_obj["buckets"])
        b_map["128"]["ids_sha256"] = hashlib.sha256((s_dir / "ids.bin").read_bytes()).hexdigest()
        b_map["128"]["mask_sha256"] = hashlib.sha256((s_dir / "mask.bin").read_bytes()).hexdigest()
        _ = mp.write_text(json.dumps(m_obj), encoding="utf-8")
        _ = (sem_dir / "COMPLETE.json").write_text(
            json.dumps({"build_id": str(m_obj["build_id"]), "manifest_sha256": hashlib.sha256(mp.read_bytes()).hexdigest()}),
            encoding="utf-8",
        )

    s_bad = np.frombuffer(s_ids_orig, dtype="<u2").copy()
    s_bad[0] = 5
    _ = (s_dir / "ids.bin").write_bytes(s_bad.tobytes())
    _rehash_sft()
    with pytest.raises(ValueError, match="leading EOD"):
        _ = verify_build(sem_dir)
    _ = (s_dir / "ids.bin").write_bytes(s_ids_orig)

    _ = (s_dir / "mask.bin").write_bytes(b"\xff" * len(s_mask_orig))
    _rehash_sft()
    with pytest.raises(ValueError, match="EOD or PAD"):
        _ = verify_build(sem_dir)
    _ = (s_dir / "mask.bin").write_bytes(bytes(len(s_mask_orig)))
    _rehash_sft()
    with pytest.raises(ValueError, match="scored count mismatch"):
        _ = verify_build(sem_dir)
    _ = (s_dir / "mask.bin").write_bytes(s_mask_orig)
    _rehash_sft()
    assert verify_build(sem_dir).pref_pairs == 1

    # 5. Rehashed inverted preference masks (chosen <-> rejected swapped!) MUST fail `verify_build` (Round 3 #20)!
    _ = (p_dir / "chosen_mask.bin").write_bytes(orig_rm)
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_cm)
    _rehash_pref()
    with pytest.raises(ValueError, match="inverted or misaligned"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "chosen_mask.bin").write_bytes(orig_cm)
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_rm)
    _rehash_pref()
    assert verify_build(sem_dir).pref_pairs == 1

    # 6. Rehashed SFT mask with 1 scored bit moved onto a header token MUST fail `verify_build` (Round 3 #20)!
    s_mask_bits = np.unpackbits(np.frombuffer(s_mask_orig, dtype=np.uint8), bitorder="little")[: len(np.frombuffer(s_ids_orig, dtype="<u2"))].copy()
    first_one = next(idx for idx in range(len(s_mask_bits)) if s_mask_bits[idx] != 0)
    s_mask_bits[first_one] = 0
    s_mask_bits[2] = 1
    _ = (s_dir / "mask.bin").write_bytes(np.packbits(s_mask_bits, bitorder="little").tobytes())
    _rehash_sft()
    with pytest.raises(ValueError, match="wire-derived assistant spans"):
        _ = verify_build(sem_dir)
    _ = (s_dir / "mask.bin").write_bytes(s_mask_orig)
    _rehash_sft()
    assert verify_build(sem_dir).pref_pairs == 1


def test_wire_assistant_mask_and_preference_layout_rejections() -> None:
    """Vectorized wire span derivation and preference layout checks reject every malformed wire pattern."""
    import torch  # noqa: PLC0415

    from aro.data import posttrain_data as pd_mod  # noqa: PLC0415
    from aro.data.chat_format import EOD_ID, IM_END_ID, PAD_ID  # noqa: PLC0415

    hdr = (10, 11)
    assert pd_mod._derive_wire_assistant_spans_1d(torch.tensor([10], dtype=torch.long), hdr) == []  # pyright: ignore[reportPrivateUsage]
    assert pd_mod._derive_wire_assistant_spans_1d(torch.tensor([5, 6, 7], dtype=torch.long), hdr) == []  # pyright: ignore[reportPrivateUsage]
    assert pd_mod._derive_wire_assistant_spans_1d(torch.tensor([10, 11, 20, 10, 11], dtype=torch.long), hdr) == [(2, 5)]  # pyright: ignore[reportPrivateUsage]
    assert pd_mod._derive_wire_assistant_spans_1d(torch.tensor([5, 10, 11], dtype=torch.long), hdr) == []  # pyright: ignore[reportPrivateUsage]
    m_empty = pd_mod._derive_wire_assistant_mask_2d(torch.tensor([[10]], dtype=torch.long), hdr)  # pyright: ignore[reportPrivateUsage]
    assert not bool(m_empty.any().item())
    m_nohit = pd_mod._derive_wire_assistant_mask_2d(torch.tensor([[5, 6, 7]], dtype=torch.long), hdr)  # pyright: ignore[reportPrivateUsage]
    assert not bool(m_nohit.any().item())
    m_eof = pd_mod._derive_wire_assistant_mask_2d(torch.tensor([[10, 11, 20, 10, 11], [5, 10, 11, PAD_ID, PAD_ID]], dtype=torch.long), hdr)  # pyright: ignore[reportPrivateUsage]
    assert torch.equal(m_eof[0], torch.tensor([False, False, True, True, True]))
    assert torch.equal(m_eof[1], torch.tensor([False, False, False, False, False]))

    # Preference layout rejections: missing EODs, trailing non-PAD, zero scored, wrong branch, missing IM_END, mismatched prompt, unclosed/missing turn.
    z = torch.zeros((12,), dtype=torch.bool)
    with pytest.raises(ValueError, match="missing EOD"):
        pd_mod._verify_preference_wire_layout_t(torch.full((12,), 5, dtype=torch.long), z, z, hdr)  # pyright: ignore[reportPrivateUsage]
    # Trailing non-PAD after sep2:
    bad_trail = torch.tensor([EOD_ID, 10, 11, 20, IM_END_ID, EOD_ID, 10, 11, 21, IM_END_ID, EOD_ID, 99], dtype=torch.long)
    cm = torch.tensor([False, False, False, True, True, False, False, False, False, False, False, False])
    rm = torch.tensor([False, False, False, False, False, False, False, False, True, True, False, False])
    with pytest.raises(ValueError, match="non-PAD"):
        pd_mod._verify_preference_wire_layout_t(bad_trail, cm, rm, hdr)  # pyright: ignore[reportPrivateUsage]
    good = bad_trail.clone()
    good[11] = PAD_ID
    pd_mod._verify_preference_wire_layout_t(good, cm, rm, hdr)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="zero scored"):
        pd_mod._verify_preference_wire_layout_t(good, z, rm, hdr)  # pyright: ignore[reportPrivateUsage]
    bad_rm = rm.clone()
    bad_rm[11] = True
    with pytest.raises(ValueError, match="outside branch 2"):
        pd_mod._verify_preference_wire_layout_t(good, cm, bad_rm, hdr)  # pyright: ignore[reportPrivateUsage]
    bad_end = rm.clone()
    bad_end[9] = False
    with pytest.raises(ValueError, match="IM_END_ID"):
        pd_mod._verify_preference_wire_layout_t(good, cm, bad_end, hdr)  # pyright: ignore[reportPrivateUsage]
    diff_prompt = good.clone()
    diff_prompt[6] = 77
    with pytest.raises(ValueError, match="different prompt prefixes"):
        pd_mod._verify_preference_wire_layout_t(diff_prompt, cm, rm, hdr)  # pyright: ignore[reportPrivateUsage]
    no_hdr = good.clone()
    no_hdr[1] = 88
    no_hdr[6] = 88
    with pytest.raises(ValueError, match="missing wire assistant turn"):
        pd_mod._verify_preference_wire_layout_t(no_hdr, cm, rm, hdr)  # pyright: ignore[reportPrivateUsage]
    # Multi-turn unclosed earlier assistant span inside branch 1:
    with pytest.raises(ValueError, match="unclosed assistant turn"):
        pd_mod._verify_preference_wire_layout_t(  # pyright: ignore[reportPrivateUsage]
            torch.tensor([EOD_ID, 10, 11, 20, PAD_ID, 10, 11, 20, IM_END_ID, EOD_ID, 10, 11, 20, PAD_ID, 10, 11, 21, IM_END_ID, EOD_ID], dtype=torch.long),
            torch.tensor([False] * 7 + [True, True] + [False] * 10),
            torch.tensor([False] * 16 + [True, True, False]),
            hdr,
        )


def test_round5_canonical_splits_exclusions_pref_quotas_sft_shares_and_schedule_capacity(  # noqa: PLR0914, PLR0915
    tmp_path: Path,
) -> None:
    """Verify Codex Round 5 fixes P0-1, P1-4, P1-5, and P1-6 across tasks, scheduler, and builder."""
    from aro.data.posttrain_data import BucketStats  # noqa: PLC0415
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from tools.modal_build_posttrain import (  # noqa: PLC0415
        PRODUCTION_TIER_REQUIREMENTS,
        build_frozen_eval_exclusions,
        build_local_preference_pairs,
        build_posttrain_release,
        interleave_preference_pairs,
        validate_production_release,
    )

    tok = _tiny_v5_tokenizer()

    # 1. P1-4: Canonical split keys eliminate equivalent math fractions & equivalent integer predicates across splits!
    train_math_keys = {
        str(make_math(seed=10_000 + i, level=(i % 3) + 1, split="train").private_key["canonical_key"])
        for i in range(1024)
    }
    dev_math_keys = {
        str(make_math(seed=20_000 + i, level=(i % 3) + 1, split="dev").private_key["canonical_key"])
        for i in range(128)
    }
    locked_math_keys = {
        str(make_math(seed=30_000 + i, level=(i % 3) + 1, split="locked").private_key["canonical_key"])
        for i in range(128)
    }
    assert train_math_keys.isdisjoint(dev_math_keys)
    assert train_math_keys.isdisjoint(locked_math_keys)
    assert dev_math_keys.isdisjoint(locked_math_keys)

    train_code_keys = {
        str(make_code(seed=40_000 + i, language="python", split="train").private_key["canonical_key"])
        for i in range(1024)
    }
    dev_code_keys = {
        str(make_code(seed=50_000 + i, language="python", split="dev").private_key["canonical_key"])
        for i in range(128)
    }
    locked_code_keys = {
        str(make_code(seed=60_000 + i, language="python", split="locked").private_key["canonical_key"])
        for i in range(128)
    }
    assert train_code_keys.isdisjoint(dev_code_keys)
    assert train_code_keys.isdisjoint(locked_code_keys)
    assert dev_code_keys.isdisjoint(locked_code_keys)

    # 2. P1-4: Frozen eval exclusions include 6-call & 8-call long tool worlds AND 7168-token grounding across all 4 variants!
    excls = build_frozen_eval_exclusions(tok, seed=42, cases_per_domain=8, grounded_budgets=(256, 4096, 7168))
    w6_locked = make_tool_world(9_000_000 + 300_000 + 42 * 10_000 + 2, turns=6, split="locked", tok=tok, context_budget=3072)
    w8_locked = make_tool_world(9_000_000 + 300_000 + 42 * 10_000 + 3, turns=8, split="locked", tok=tok, context_budget=5632)
    assert task_prompt_fingerprint(w6_locked.to_task()) in excls
    assert task_prompt_fingerprint(w8_locked.to_task()) in excls
    g_seed_locked = 9_000_000 + 200_000 + 42 * 10_000 + 1
    for gv in ("normal", "swapped", "missing", "reordered"):
        g_7k = make_grounded(g_seed_locked, tok, 7168, variant=gv, split="locked")
        assert task_prompt_fingerprint(g_7k) in excls

    # 3. P0-1: All 8 code languages have rich parameterized diversity, and local pref generator hits 100% of Max (3,072 -> 12,288) quota at seed 42!
    for lang in ("javascript", "typescript", "java", "cpp", "go", "rust", "sql"):
        uniq_prompts = {make_code(seed=70_000 + i, language=lang, split="train").prompt_turns[0].content for i in range(500)}
        assert len(uniq_prompts) >= 480
    for tier_name, reqs in PRODUCTION_TIER_REQUIREMENTS.items():
        total_req = reqs["pref_pairs"]
        uf_n = round(total_req * 0.50)
        orca_n = round(total_req * 0.25)
        local_need = total_req - uf_n - orca_n
        local_pairs = build_local_preference_pairs(
            tok, target_pairs=local_need, seed=42, excluded_fingerprints=excls
        )
        assert len(local_pairs) == local_need, f"{tier_name} fell short: {len(local_pairs)} < {local_need}"
        src_set = {p.source for p in local_pairs}
        assert src_set == {
            "local_verified_code",
            "local_verified_math",
            "local_verified_tools",
            "local_verified_grounded",
        }
        assert len({p.pair_id for p in local_pairs}) == local_need
        assert uf_n + orca_n + len(local_pairs) == total_req

    # 4. P1-6: Non-wrapping scheduler & production validation reject undersized bucket batches (both Codex repros)!
    balanced_domains = {
        "chat": 2500,
        "reasoning": 1500,
        "math": 1500,
        "code": 2000,
        "tools": 1500,
        "grounded": 1000,
    }
    lite_bad = PostTrainManifest(
        "lite_bad",
        "t",
        {
            1024: BucketStats(1024, 32, 32768, 32768, 1.0, 5000, "", "", ""),
            2048: BucketStats(2048, 8176, 16744448, 16744448, 1.0, 5000, "", "", ""),
        },
        balanced_domains,
        100,
        0,
        0,
        0,
        2048,
        2048,
        "",
        "",
        "",
        pref_source_counts={"ultrafeedback": 1024, "orca_dpo": 512, "local_verified_code": 512},
    )
    with pytest.raises(ValueError, match="Insufficient complete SFT"):
        _ = plan_bucket_schedule(lite_bad, total_steps=256, batch_positions=65_536, world_size=1, allow_wrap=False)
    with pytest.raises(ValueError, match="Insufficient complete SFT"):
        validate_production_release(lite_bad, tier="lite")

    max_bad = PostTrainManifest(
        "max_bad",
        "t",
        {
            2048: BucketStats(2048, 50_000, 102_400_000, 102_400_000, 1.0, 5000, "", "", ""),
            8192: BucketStats(8192, 1, 8192, 8192, 1.0, 5000, "", "", ""),
        },
        balanced_domains,
        100,
        0,
        0,
        0,
        12288,
        2048,
        "",
        "",
        "",
        pref_source_counts={"ultrafeedback": 6144, "orca_dpo": 3072, "local_verified_code": 3072},
    )
    with pytest.raises(ValueError, match="requires occupied >=4096"):
        _ = plan_bucket_schedule(
            max_bad,
            total_steps=1536,
            batch_positions=65_536,
            world_size=8,
            max_seq_len=8192,
            long_fraction=0.125,
            allow_wrap=False,
        )
    with pytest.raises(ValueError, match="requires occupied >=4096"):
        validate_production_release(max_bad, tier="max")

    # Long quota shortage (has >=1 complete long batch, but < want_long) and short quota shortage both fail loudly!
    max_few_long = PostTrainManifest(
        "max_few_long",
        "t",
        {
            2048: BucketStats(2048, 50_000, 102_400_000, 102_400_000, 1.0, 5000, "", "", ""),
            8192: BucketStats(8192, 16, 131_072, 131_072, 1.0, 5000, "", "", ""),
        },
        balanced_domains,
        100,
        0,
        0,
        0,
        12288,
        2048,
        "",
        "",
        "",
    )
    with pytest.raises(ValueError, match="Insufficient complete >=4096"):
        _ = plan_bucket_schedule(
            max_few_long,
            total_steps=1536,
            batch_positions=65_536,
            world_size=8,
            max_seq_len=8192,
            long_fraction=0.125,
            allow_wrap=False,
        )
    max_few_short = PostTrainManifest(
        "max_few_short",
        "t",
        {
            2048: BucketStats(2048, 32, 65_536, 65_536, 1.0, 5000, "", "", ""),
            8192: BucketStats(8192, 64, 524_288, 524_288, 1.0, 5000, "", "", ""),
        },
        balanced_domains,
        100,
        0,
        0,
        0,
        0,
        2048,
        "",
        "",
        "",
    )
    with pytest.raises(ValueError, match="Insufficient complete <4096"):
        _ = plan_bucket_schedule(
            max_few_short,
            total_steps=4,
            batch_positions=65_536,
            world_size=8,
            max_seq_len=8192,
            long_fraction=0.25,
            allow_wrap=False,
        )
    # Single-render overlength rejection in adapt_pair(..., tok=tok, max_slot_len=...) works cleanly.
    assert (
        adapt_pair(
            {"question": "word " * 100, "chosen": "ok", "rejected": "no"},
            source="orca_dpo",
            tok=tok,
            max_slot_len=64,
        )
        is None
    )

    # 5. P1-5: 6-domain ±2pp validation rejects skewed grounded share, interleaving mixes all sources, and scored-token builder passes!
    lite_good = PostTrainManifest(
        "lite_good",
        "t",
        {
            1024: BucketStats(1024, 32, 32768, 32768, 1.0, 5000, "", "", ""),
            2048: BucketStats(2048, 8192, 16777216, 16777216, 1.0, 5000, "", "", ""),
        },
        balanced_domains,
        100,
        0,
        0,
        0,
        2048,
        2048,
        "",
        "",
        "",
        pref_source_counts={"ultrafeedback": 1024, "orca_dpo": 512, "local_verified_math": 512},
    )
    validate_production_release(lite_good, tier="lite")

    lite_skewed = PostTrainManifest(
        "lite_skewed",
        "t",
        lite_good.buckets,
        {**balanced_domains, "grounded": 100},
        100,
        0,
        0,
        0,
        2048,
        2048,
        "",
        "",
        "",
        pref_source_counts=lite_good.pref_source_counts,
    )
    with pytest.raises(ValueError, match="outside ±2pp tolerance"):
        validate_production_release(lite_skewed, tier="lite")

    # Interleaving spreads UltraFeedback, Orca, and Local across the prefix (not all local first!).
    uf_pairs = [
        p
        for i in range(8)
        if (
            p := adapt_pair(
                {"question": f"UF {i}?", "chosen": f"Good UF {i}.", "rejected": f"Bad UF {i}.", "score_chosen": 5.0, "score_rejected": 1.0},
                source="ultrafeedback",
            )
        )
        is not None
    ]
    orca_pairs = [
        p
        for i in range(4)
        if (
            p := adapt_pair(
                {"question": f"Orca {i}?", "chosen": f"Good Orca {i}.", "rejected": f"Bad Orca {i}."},
                source="orca_dpo",
            )
        )
        is not None
    ]
    loc_pairs = build_local_preference_pairs(tok, target_pairs=4, seed=42)
    interleaved = interleave_preference_pairs([*loc_pairs, *uf_pairs, *orca_pairs])
    first_four_groups = {
        "local" if p.source.startswith("local_verified_") else p.source for p in interleaved[:4]
    }
    assert first_four_groups == {"ultrafeedback", "orca_dpo", "local"}

    # Full scored-token production build (`hf_rows_per_source=None`) hits all 6 SFT shares within ±2pp (including 10% grounded)!
    tok_file = tmp_path / "tok.json"
    tok.save(str(tok_file))

    def _balanced_hf(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name in {"smoltalk2_magpie", "smoltalk2_everyday", "smoltalk2_persona_if"}:
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Chat prompt {spec.name} {i}"},
                        {"role": "assistant", "content": f"Detailed helpful chat reply number {i} covering key points clearly."},
                    ]
                }
                for i in range(400)
            ]
        if spec.name == "openthoughts3":
            return [
                {
                    "conversations": [
                        {"from": "human", "value": f"Reason carefully about problem {i}?"},
                        {"from": "gpt", "value": f"<think>Step by step derivation {i}.</think>Final reasoned answer {i}."},
                    ]
                }
                for i in range(200)
            ]
        if spec.name == "openmathinstruct2":
            return [
                {
                    "problem": f"Compute {i + 3} * 4 + 1.",
                    "generated_solution": f"Multiplying gives {(i + 3) * 4}, adding 1 gives \\boxed{{{(i + 3) * 4 + 1}}}",
                    "expected_answer": str((i + 3) * 4 + 1),
                }
                for i in range(200)
            ]
        if spec.name == "magicoder_oss":
            langs = ("javascript", "typescript", "rust", "go", "java", "cpp", "python")
            return [
                {
                    "problem": f"Write helper {i}.",
                    "solution": f"```{langs[i % len(langs)]}\n// helper {i}\nreturn x + {i};\n```",
                }
                for i in range(200)
            ]
        if spec.name in {"ultrafeedback", "orca_dpo"}:
            return [
                {
                    "question": f"Compare {spec.name} topic {i}?",
                    "chosen": f"Thorough accurate explanation {i} for {spec.name}.",
                    "rejected": f"Incomplete weak explanation {i} for {spec.name}.",
                    "score_chosen": 5.0,
                    "score_rejected": 1.0,
                }
                for i in range(64)
            ]
        return []

    scored_man, _ = build_posttrain_release(
        tier="lite",
        build_id="pt_scored_mix",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        is_fixture=False,
        hf_loader=_balanced_hf,
        min_sft_positions=8192,
        min_pref_pairs=16,
        required_bucket=512,
        eval_exclusion_cases=4,
    )
    tot_sc = sum(scored_man.domain_scored_tokens.values())
    assert 0.08 <= scored_man.domain_scored_tokens["grounded"] / float(tot_sc) <= 0.12
    assert scored_man.pref_pairs == 16


def test_posttrain_builder_p0_3_p0_4_p1_2_and_overlength_fastpath(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify chat weights + shortfall reallocation, Python<=40% code mix, Smolagents adapter, and pre-firewall overlength skip."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok.json"
    tok.save(str(tok_file))

    # P0-3 & P0-4 weights check.
    chat_weights = dict(mbp._DOMAIN_HF_SOURCE_WEIGHTS["chat"])  # pyright: ignore[reportPrivateUsage]
    assert chat_weights == {
        "smoltalk2_magpie": pytest.approx(0.65),
        "smoltalk2_everyday": pytest.approx(0.10),
        "smoltalk2_persona_if": pytest.approx(0.25),
    }
    code_weights = dict(mbp._DOMAIN_HF_SOURCE_WEIGHTS["code"])  # pyright: ignore[reportPrivateUsage]
    assert code_weights == {
        "magicoder_oss": pytest.approx(0.25),
        "opencodeinstruct": pytest.approx(0.20),
    }

    # P0-3: Everyday shortfall is reallocated to Magpie so chat hits full scored-token quota.
    def _short_everyday_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name == "smoltalk2_everyday":
            return [
                {
                    "messages": [
                        {"role": "user", "content": "Everyday question 0"},
                        {"role": "assistant", "content": "Short everyday reply."},
                    ]
                }
            ]
        if spec.name == "smoltalk2_persona_if":
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Persona prompt {i}"},
                        {"role": "assistant", "content": f"Persona reply number {i} with clear details."},
                    ]
                }
                for i in range(40)
            ]
        if spec.name == "smoltalk2_magpie":
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Magpie prompt {i}"},
                        {"role": "assistant", "content": f"Magpie reply number {i} with helpful details."},
                    ]
                }
                for i in range(120)
            ]
        return []

    chat_rows, _, _, _ = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={
            "smoltalk2_everyday": 400,
            "smoltalk2_persona_if": 200,
            "smoltalk2_magpie": 400,
        },
        max_sft_bucket=512,
        target_pref_pairs=0,
        loader=_short_everyday_loader,
    )
    total_chat_scored = sum(
        sum(1 for m in (r.assistant_action_mask or ()) if m) for r in chat_rows
    )
    magpie_scored = sum(
        sum(1 for m in (r.assistant_action_mask or ()) if m)
        for r in chat_rows
        if r.source == "smoltalk2_magpie"
    )
    assert total_chat_scored >= 1_000
    assert magpie_scored > 400

    # P1-2: Smolagents `final_answer` closed tool-loop row is accepted cleanly and translated.
    smolagents_row: dict[str, object] = {
        "chat_template_kwargs": {
            "xml_tools": [
                {
                    "name": "web_search",
                    "description": "Search the web",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                },
                {
                    "name": "final_answer",
                    "description": "Return final answer",
                    "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}},
                },
            ]
        },
        "messages": [
            {"role": "user", "content": "What is the hub for Project Aurora?"},
            {
                "role": "assistant",
                "content": '<tool_call>{"name": "web_search", "arguments": {"query": "Project Aurora hub"}}</tool_call>',
            },
            {"role": "tool", "content": '<tool_response>{"hub": "Seattle"}</tool_response>'},
            {
                "role": "assistant",
                "content": '<tool_call>{"name": "final_answer", "arguments": {"answer": "Seattle"}}</tool_call>',
            },
        ],
    }

    def _smolagents_loader(spec: SourceSpec) -> list[dict[str, object]]:
        return [smolagents_row] if spec.name == "smoltalk2_smolagents" else []

    sa_rows, _, _, sa_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_rows_per_source={"smoltalk2_smolagents": 5},
        max_sft_bucket=1024,
        target_pref_pairs=0,
        loader=_smolagents_loader,
    )
    assert len(sa_rows) == 1
    assert sa_stats["smoltalk2_smolagents"]["accepted"] == 1
    assert sa_stats["smoltalk2_smolagents"]["rejected"] == {}
    assert sa_rows[0].conversation.turns[-1].role == "assistant"
    assert sa_rows[0].conversation.turns[-1].content == "Seattle"
    assert not sa_rows[0].conversation.turns[-1].tool_calls

    # P0-4: Even with 100%-Python Magicoder + OpenCodeInstruct streams, Python code share stays <= 40%!
    def _python_heavy_hf(spec: SourceSpec) -> list[dict[str, object]]:
        rows_out: list[dict[str, object]] = []
        if spec.name in {"smoltalk2_magpie", "smoltalk2_everyday", "smoltalk2_persona_if"}:
            rows_out = [
                {
                    "messages": [
                        {"role": "user", "content": f"Chat pytest {spec.name} {i}"},
                        {"role": "assistant", "content": f"Helpful chat answer {i} for python share check."},
                    ]
                }
                for i in range(400)
            ]
        elif spec.name == "openthoughts3":
            rows_out = [
                {
                    "conversations": [
                        {"from": "human", "value": f"Reason pytest {i}?"},
                        {"from": "gpt", "value": f"<think>Step {i}.</think>Result {i}."},
                    ]
                }
                for i in range(200)
            ]
        elif spec.name == "openmathinstruct2":
            rows_out = [
                {
                    "problem": f"Compute {i + 5} * 3.",
                    "generated_solution": f"Answer is \\boxed{{{(i + 5) * 3}}}",
                    "expected_answer": str((i + 5) * 3),
                }
                for i in range(200)
            ]
        elif spec.name == "magicoder_oss":
            # Realistic Magicoder mix (~75% Python, ~25% JS) that exceeded 40% under old 0.60 weight.
            rows_out = [
                {
                    "problem": f"Write helper {i}.",
                    "solution": (
                        f"```javascript\nfunction helper_{i}(x) {{ return x + {i}; }}\n```"
                        if i % 4 == 0
                        else f"```python\ndef helper_{i}(x: int) -> int:\n    return x + {i}\n```"
                    ),
                }
                for i in range(200)
            ]
        elif spec.name == "opencodeinstruct":
            rows_out = [
                {
                    "input": f"Write verified Python fn {i}.",
                    "output": f"```python\ndef fn_{i}(x: int) -> int:\n    return x * 2 + {i}\n```",
                    "average_test_score": 1.0,
                    "test_results": ["pass"],
                }
                for i in range(200)
            ]
        elif spec.name in {"ultrafeedback", "orca_dpo"}:
            rows_out = [
                {
                    "question": f"Compare {spec.name} py {i}?",
                    "chosen": f"Strong answer {i} for {spec.name}.",
                    "rejected": f"Weak answer {i} for {spec.name}.",
                    "score_chosen": 5.0,
                    "score_rejected": 1.0,
                }
                for i in range(64)
            ]
        return rows_out

    py_man, _ = mbp.build_posttrain_release(
        tier="lite",
        build_id="pt_py_share_gate",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        is_fixture=False,
        hf_loader=_python_heavy_hf,
        min_sft_positions=8192,
        min_pref_pairs=16,
        required_bucket=512,
        eval_exclusion_cases=4,
    )
    code_tot = sum(py_man.code_lang_scored_tokens.values())
    assert code_tot > 0
    assert py_man.code_lang_scored_tokens.get("python", 0) / float(code_tot) <= mbp.MAX_PYTHON_CODE_SHARE

    # P2: Both huge char-overlength and moderate token-overlength rows skip `passes_v5_firewall_and_holdout`!
    fw_calls: list[ChatConversation] = []
    real_fw = mbp.passes_v5_firewall_and_holdout

    def _spy_fw(conv: ChatConversation, _firewall: object) -> bool:
        fw_calls.append(conv)
        return real_fw(conv, None)

    monkeypatch.setattr(mbp, "passes_v5_firewall_and_holdout", _spy_fw)

    def _ot_overlength_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name != "openthoughts3":
            return []
        return [
            # Giant row rejected by char-length fast path (> 128 * 8 = 1024 chars).
            {
                "conversations": [
                    {"from": "human", "value": "Giant reasoning problem?"},
                    {"from": "gpt", "value": f"<think>{'step ' * 500}</think>Done."},
                ]
            },
            # Moderate overlength row (< 1024 chars, but > 128 tokens) rejected by render length check.
            {
                "conversations": [
                    {"from": "human", "value": "Moderate reasoning problem?"},
                    {"from": "gpt", "value": f"<think>{'x1 y2 z3 ' * 40}</think>Done."},
                ]
            },
            # Short valid row that fits in L=128.
            {
                "conversations": [
                    {"from": "human", "value": "Short reasoning problem?"},
                    {"from": "gpt", "value": "<think>Quick check.</think>42."},
                ]
            },
        ]

    ot_rows, _, _, ot_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_rows_per_source={"openthoughts3": 5},
        max_sft_bucket=128,
        target_pref_pairs=0,
        loader=_ot_overlength_loader,
    )
    assert len(ot_rows) == 1
    assert len(fw_calls) == 1
    assert ot_stats["openthoughts3"]["rejected"] == {"overlength": 2}
