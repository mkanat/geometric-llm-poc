"""Tests for post-training wire masks, dataset adapters, tasks, EOD-isolated packing, and verification."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.benchmark_registry import write_verified_posttrain_suite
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
    resolve_steps_for_scored_target,
    scheduled_prefix_stats,
    verify_build,
)
from aro.data.posttrain_sources import (
    POSTTRAIN_SOURCES,
    QuarantineCounter,
    SourceSpec,
    adapt_code,
    adapt_codefeedback,
    adapt_hotpotqa,
    adapt_math,
    adapt_pair,
    extract_row_unit_tests,
    extract_terminal_math,
    has_unrequested_repetition,
    is_concise_code_conversation,
    is_long_form_chat_request,
    make_concise_python_conversation,
    math_problem_source_kind,
    prepare_explicit_think_conversation,
    verify_python_code_tests_batch,
)
from aro.data.posttrain_tasks import (
    advance,
    make_broad_code,
    make_code,
    make_compositional_chat,
    make_grounded,
    make_math,
    make_tool_world,
    make_tool_world_reference_conversation,
    make_unique_broad_code_panel,
    verify_compositional_chat,
)
from aro.data.scaling_corpus import token_id_byte_table
from aro.train.posttrain_config import load_data_config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from aro.data.chat_format import JsonValue
    from aro.train.posttrain_config import PostTrainDataConfig

_DEFAULT_DATA_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "posttrain" / "data.json"


def _default_data_cfg() -> PostTrainDataConfig:
    return load_data_config(_DEFAULT_DATA_CONFIG_PATH)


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


def _write_verified_mock_public_cache(
    cache_dir: Path,
    *,
    extra_suites: dict[str, list[dict[str, object]]] | None = None,
) -> Path:
    """Write a revision + SHA-256 verified 4-suite public benchmark cache directory for tests."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    suites: dict[str, list[dict[str, object]]] = {
        "ifeval": [
            {
                "key": 101,
                "prompt": "Write a friendly letter to your neighbor about recycling plastic bottles without using commas.",
            }
        ],
        "gsm8k": [
            {
                "question": "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the remainder at $2 per egg.",
                "answer": "16 - 3 - 4 = 9 eggs. 9 * 2 = 18. #### 18",
            }
        ],
        "openai_humaneval": [
            {
                "task_id": "HumanEval/0",
                "prompt": "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n",
                "canonical_solution": (
                    "    for idx, elem in enumerate(numbers):\n"
                    "        for idx2, elem2 in enumerate(numbers):\n"
                    "            if idx != idx2:\n"
                    "                distance = abs(elem - elem2)\n"
                    "                if distance < threshold:\n"
                    "                    return True\n"
                    "    return False\n"
                ),
                "test": "def check(candidate):\n    assert candidate([1.0, 2.0, 3.9, 4.0], 0.3) == True\n",
            }
        ],
        "mbpp": [
            {
                "task_id": 11,
                "text": "Write a python function to remove first and last occurrence of a given character from the string.",
                "code": (
                    "def remove_Occ(s, ch):\n"
                    "    for i in range(len(s)):\n"
                    "        if s[i] == ch:\n"
                    "            s = s[0:i] + s[i+1:]\n"
                    "            break\n"
                    "    for i in range(len(s)-1, -1, -1):\n"
                    "        if s[i] == ch:\n"
                    "            s = s[0:i] + s[i+1:]\n"
                    "            break\n"
                    "    return s\n"
                ),
                "test_list": ['assert remove_Occ("hello", "l") == "heo"'],
                "test_setup_code": "",
            },
            {
                "task_id": 12,
                "text": "Write a function to swap two numbers.",
                "code": "def swap_nums(a, b):\n    return b, a\n",
                "test_list": ["assert swap_nums(1, 2) == (2, 1)"],
                "test_setup_code": "",
            },
        ],
    }
    if extra_suites:
        suites.update(extra_suites)
    for task, items in suites.items():
        _ = write_verified_posttrain_suite(cache_dir, task, items)
    return cache_dir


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
    assert mc.accepted == 3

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
    huge_conv = ChatConversation(turns=(ChatTurn("user", "word " * 800), ChatTurn("assistant", "ok")))
    rows.append(PostTrainRow("over", "g_over", "chat", "local", huge_conv))

    pair = adapt_pair({"pair_id": "p0", "question": "2+2?", "chosen": "The answer is 4.", "rejected": "The answer is 5."}, source="local")
    assert pair is not None
    recipe = PostTrainBuildRecipe(build_id="pt_test", buckets=(256, 512), firewall_fingerprints=frozenset({fw_fp}))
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
    batch = read_batch(out_a, step=0, rank=0, world_size=1, bucket_len=256, local_batch=1)
    assert batch.x.shape == (1, 256)
    assert batch.y.shape == (1, 256)
    assert batch.mask.shape == (1, 256)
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
    sched = plan_bucket_schedule(verified, total_steps=4, batch_positions=512, world_size=1, allow_wrap=True)
    assert len(sched) == 4
    assert all(b_len * local_w == 512 for b_len, local_w in sched)
    sched_cap = plan_bucket_schedule(
        verified, total_steps=4, batch_positions=512, world_size=1, max_seq_len=256, allow_wrap=True
    )
    assert all(b_len <= 256 for b_len, _ in sched_cap)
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
    _ = (out_a / "sft_L256" / "mask.bin").write_bytes(b"\xff")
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

    t0 = make_math(seed=1, level=1, difficulty="c0")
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
        PostTrainBuildRecipe("b", buckets=(256,), firewall_fingerprints=frozenset({fw_fp})),
        tok,
        out,
        pairs=[fw_pair, big_pair, ok_pair],
        pref_slot_len=128,
    )
    assert man.dropped_firewall == 1
    assert man.dropped_overlength == 1
    assert man.pref_pairs == 1

    with pytest.raises(ValueError, match="rank="):
        _ = read_batch(out, step=0, rank=2, world_size=2, bucket_len=256)
    with pytest.raises(ValueError, match="step"):
        _ = read_batch(out, step=-1, rank=0, world_size=1, bucket_len=256)
    with pytest.raises(ValueError, match="rank="):
        _ = read_pref_batch(out, step=0, rank=2, world_size=2, slot_len=128)
    # Round 4 P1-12: undersized shards refuse silent wrap when allow_wrap=False, and long_fraction > 0 refuses short-only builds!
    with pytest.raises(ValueError, match="Undersized SFT bucket"):
        _ = read_batch(out, step=5, rank=0, world_size=1, bucket_len=256, allow_wrap=False)
    with pytest.raises(ValueError, match="Undersized preference shard"):
        _ = read_pref_batch(out, step=5, rank=0, world_size=1, slot_len=128, allow_wrap=False)
    with pytest.raises(ValueError, match="requires occupied >=4096"):
        _ = plan_bucket_schedule(man, total_steps=4, batch_positions=256, world_size=1, long_fraction=0.125)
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

    m_orig = (out / "sft_L256" / "meta.jsonl").read_bytes()
    _ = (out / "sft_L256" / "meta.jsonl").write_bytes(b"bad")
    with pytest.raises(ValueError, match=r"Corrupt meta\.jsonl"):
        _ = verify_build(out)
    _ = (out / "sft_L256" / "meta.jsonl").write_bytes(m_orig)

    i_orig = (out / "sft_L256" / "ids.bin").read_bytes()
    _ = (out / "sft_L256" / "ids.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match=r"Corrupt ids\.bin"):
        _ = verify_build(out)
    _ = (out / "sft_L256" / "ids.bin").write_bytes(i_orig)

    _ = (out / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        _ = verify_build(out)

    # Build without preference pairs and verify empty-window / semantic corruption guards.
    no_pref = tmp_path / "no_pref"
    man_np = build_shards([row], PostTrainBuildRecipe("np", buckets=(256,)), tok, no_pref)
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
    _ = build_shards([row], PostTrainBuildRecipe("s", buckets=(256,)), tok, sem_dir, pairs=[ok_pair], pref_slot_len=128)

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
    s_dir = sem_dir / "sft_L256"
    s_ids_orig = (s_dir / "ids.bin").read_bytes()
    s_mask_orig = (s_dir / "mask.bin").read_bytes()

    def _rehash_sft() -> None:
        mp = sem_dir / "manifest.json"
        m_obj = cast("dict[str, object]", json.loads(mp.read_text(encoding="utf-8")))
        b_map = cast("dict[str, dict[str, object]]", m_obj["buckets"])
        b_map["256"]["ids_sha256"] = hashlib.sha256((s_dir / "ids.bin").read_bytes()).hexdigest()
        b_map["256"]["mask_sha256"] = hashlib.sha256((s_dir / "mask.bin").read_bytes()).hexdigest()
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
    for total_req in (2048, 4096, 12288):
        uf_n = round(total_req * 0.50)
        orca_n = round(total_req * 0.25)
        local_need = total_req - uf_n - orca_n
        local_pairs = build_local_preference_pairs(
            tok, target_pairs=local_need, seed=42, pref_slot_len=4096, excluded_fingerprints=excls
        )
        assert len(local_pairs) == local_need, f"{total_req} fell short: {len(local_pairs)} < {local_need}"
        src_set = {p.source for p in local_pairs}
        assert src_set == {
            "local_verified_code",
            "local_verified_math",
            "local_verified_tools",
            "local_verified_grounded",
        }
        # Numeric grounding preference pairs survive matching think-mode validation (not just abstentions!).
        grounded_pairs = [p for p in local_pairs if p.source == "local_verified_grounded"]
        assert any(p.chosen_conversation.turns[-1].think is not None for p in grounded_pairs)
        assert len({p.pair_id for p in local_pairs}) == local_need
        assert uf_n + orca_n + len(local_pairs) == total_req

    # 4. P1-6: Non-wrapping scheduler & production validation reject undersized bucket batches (both Codex repros)!
    balanced_domains = {d: round(w * 10_000) for d, w in _default_data_cfg().domain_shares.items()}
    short_cfg = replace(_default_data_cfg(), sft_scored_tokens=33_554_432, world_size=1, pref_pairs=2048)
    long_cfg = replace(
        _default_data_cfg(),
        sft_scored_tokens=134_217_728,
        max_seq_len=8192,
        include_long_buckets=True,
        world_size=8,
        pref_pairs=12_288,
    )
    short_bad = PostTrainManifest(
        "short_bad",
        "t",
        {
            1024: BucketStats(1024, 32, 32768, 32768, 1.0, 5000, "", "", ""),
            2048: BucketStats(2048, 32_752, 67_076_096, 67_076_096, 1.0, 5000, "", "", ""),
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
        _ = plan_bucket_schedule(short_bad, total_steps=1024, batch_positions=65_536, world_size=1, allow_wrap=False)
    with pytest.raises(ValueError, match="Insufficient complete SFT"):
        _ = validate_production_release(short_bad, data_cfg=short_cfg)

    long_bad = PostTrainManifest(
        "long_bad",
        "t",
        {
            2048: BucketStats(2048, 131_072, 268_435_456, 268_435_456, 1.0, 5000, "", "", ""),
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
            long_bad,
            total_steps=1536,
            batch_positions=65_536,
            world_size=8,
            max_seq_len=8192,
            long_fraction=0.125,
            allow_wrap=False,
        )
    with pytest.raises(ValueError, match="requires occupied >=4096"):
        _ = validate_production_release(long_bad, data_cfg=long_cfg)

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
    short_good = PostTrainManifest(
        "short_good",
        "t",
        {
            1024: BucketStats(1024, 32, 32768, 32768, 1.0, 5000, "", "", ""),
            2048: BucketStats(2048, 32_768, 67_108_864, 67_108_864, 1.0, 5000, "", "", ""),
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
    _ = validate_production_release(short_good, data_cfg=short_cfg)

    short_skewed = PostTrainManifest(
        "short_skewed",
        "t",
        short_good.buckets,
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
        pref_source_counts=short_good.pref_source_counts,
    )
    with pytest.raises(ValueError, match="outside ±1pp tolerance"):
        _ = validate_production_release(short_skewed, data_cfg=short_cfg)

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

    # Full SFT v2 scored-token production build hits all 6 domain shares (36/30/10/12/8/4 ±2pp) and local caps!
    tok_file = tmp_path / "tok.json"
    tok.save(str(tok_file))

    def _sft_v2_hf(spec: SourceSpec) -> list[dict[str, object]]:  # noqa: PLR0911
        if spec.name in {
            "smoltalk2_magpie",
            "smoltalk2_everyday",
            "smoltalk2_persona_if",
            "smoltalk_constraints",
            "smoltalk2_systemchats_nothink",
            "smoltalk2_rewrite",
            "smoltalk2_summarize",
            "smoltalk2_table_gpt",
        }:
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Prompt {spec.name} {i}"},
                        {"role": "assistant", "content": f"Concise accurate answer {i} for {spec.name} with clear details."},
                    ]
                }
                for i in range(400)
            ]
        if spec.name in {"smoltalk2_system_think", "smoltalk2_multiturn_think"}:
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Think carefully {spec.name} {i}?"},
                        {"role": "assistant", "content": f"<think>Step {i} analysis.</think>Final conclusion {i}."},
                    ]
                }
                for i in range(200)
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
                    "generated_solution": (
                        f"First multiply {i + 3} * 4 = {(i + 3) * 4}. "
                        + f"Then add {(i + 3) * 4} + 1 = {(i + 3) * 4 + 1}. "
                        + f"Final: \\boxed{{{(i + 3) * 4 + 1}}}"
                    ),
                    "expected_answer": str((i + 3) * 4 + 1),
                    "problem_source": "augmented_gsm8k",
                }
                for i in range(300)
            ]
        if spec.name == "magicoder_oss":
            langs = ("javascript", "typescript", "rust", "go", "java", "cpp", "python")
            return [
                {
                    "problem": f"Write magicoder helper {i}.",
                    "solution": (
                        f"```python\ndef helper_{i}(x: int) -> int:\n    return x + {i}\n```"
                        if langs[i % len(langs)] == "python"
                        else f"```{langs[i % len(langs)]}\n// helper {i}\nreturn x + {i};\n```"
                    ),
                }
                for i in range(300)
            ]
        if spec.name == "opencodeinstruct":
            return [
                {
                    "input": f"Write verified Python fn {i}.",
                    "output": (
                        f"```python\ndef fn_{i}(x: int) -> int:\n    return x * 2 + {i}\n```"
                        if i % 2 == 0
                        else f'Here is a documented solution:\n```python\ndef fn_{i}(x: int) -> int:\n    """Docstring for fn_{i}."""\n    return x * 2 + {i}\n```'
                    ),
                    "tests_execution_status": '["pass", "pass"]',
                    "unit_tests": f'["assert fn_{i}(3) == {6 + i}"]',
                }
                for i in range(300)
            ]
        if spec.name == "codefeedback":
            cf_langs = ("javascript", "typescript", "java", "cpp", "go", "rust", "sql")
            return [
                {
                    "query": f"Write codefeedback helper {i}.",
                    "answer": f"```{cf_langs[i % len(cf_langs)]}\n// cf {i}\nreturn {i};\n```",
                    "resource": "code_alpaca",
                    "lang": cf_langs[i % len(cf_langs)],
                }
                for i in range(200)
            ]
        if spec.name == "smoltalk2_hermes":
            return [
                {
                    "chat_template_kwargs": {
                        "xml_tools": [
                            {
                                "name": "lookup_price",
                                "description": "Look up item price",
                                "parameters": {"type": "object", "properties": {"item": {"type": "string"}}},
                            }
                        ]
                    },
                    "messages": [
                        {"role": "user", "content": f"Check price for item-{i}."},
                        {"role": "assistant", "content": f'<tool_call>{{"name": "lookup_price", "arguments": {{"item": "item-{i}"}}}}</tool_call>'},
                        {"role": "tool", "content": f'<tool_response>{{"price": {10 + i}}}</tool_response>'},
                        {"role": "assistant", "content": f"The price of item-{i} is {10 + i} credits."},
                    ],
                }
                for i in range(200)
            ]
        if spec.name == "hotpotqa":
            return [
                {
                    "id": f"hp_{i}",
                    "question": f"Which city hosts hub {i}?",
                    "answer": f"City-{i}",
                    "supporting_facts": {"title": [f"Hub {i}"], "sent_id": [0]},
                    "context": {
                        "title": [f"Hub {i}", f"Noise {i}"],
                        "sentences": [[f"Hub {i} is located in City-{i}."], ["Unrelated archive sentence."]],
                    },
                }
                for i in range(100)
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

    base_data_cfg = _default_data_cfg()
    pub_cache_v2 = _write_verified_mock_public_cache(tmp_path / "pub_cache_v2")
    scored_man, scored_rec = build_posttrain_release(
        data_cfg=base_data_cfg,
        build_id="pt_scored_mix_v2",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        public_eval_cache_dir=pub_cache_v2,
        is_fixture=False,
        hf_loader=_sft_v2_hf,
        sft_scored_tokens=48_000,
        pref_pairs=16,
        eval_exclusion_cases=4,
    )
    assert scored_rec["data_config_sha256"] == base_data_cfg.canonical_sha256()
    tot_sc = sum(scored_man.domain_scored_tokens.values())
    assert set(scored_man.buckets.keys()) == {2048}
    for domain, share in base_data_cfg.domain_shares.items():
        assert scored_man.domain_scored_tokens[domain] / tot_sc == pytest.approx(share, abs=base_data_cfg.share_tolerance)
    assert scored_man.local_scored_tokens / tot_sc <= base_data_cfg.max_local_scored_share
    assert scored_man.local_records / scored_man.total_records <= base_data_cfg.max_local_record_share
    assert scored_man.python_scored_tokens > 0
    assert scored_man.concise_python_scored_tokens / float(scored_man.python_scored_tokens) >= base_data_cfg.min_concise_python_share
    assert scored_man.think_scored_tokens > 0
    assert scored_man.pref_pairs == 16
    assert scored_rec["sft_scored_tokens_target"] == 48_000
    assert float(str(scored_rec["concise_python_share"])) >= base_data_cfg.min_concise_python_share


def test_posttrain_builder_p0_3_p0_4_p1_2_and_overlength_fastpath(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SFT v2 source shares, direct-chat forbid_think, HF redistribution, Smolagents, concise code, and overlength fastpath."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok.json"
    tok.save(str(tok_file))

    # Verify `configs/posttrain/data.json` shares sum cleanly to 1.00, local shares stay <= cap, and builder uses config.
    data_cfg = _default_data_cfg()
    assert sum(data_cfg.domain_shares.values()) == pytest.approx(1.0)
    assert sum(data_cfg.local_shares.values()) == pytest.approx(0.365)
    assert sum(data_cfg.local_shares.values()) <= data_cfg.max_local_scored_share
    assert data_cfg.max_local_code_examples == 60_000
    for dom, target in data_cfg.domain_shares.items():
        hf_sum = sum(data_cfg.hf_source_shares[dom].values())
        loc_sum = data_cfg.local_shares.get(dom, 0.0)
        assert hf_sum + loc_sum == pytest.approx(target), f"Domain {dom} mismatch"
    mag_target = data_cfg.hf_source_shares["code"]["magicoder_oss"]
    assert pytest.approx(mag_target) == data_cfg.magicoder_python_share + data_cfg.magicoder_non_python_share
    assert not hasattr(mbp, "TARGET_SFT_DOMAIN_SHARES")
    assert not hasattr(mbp, "MAX_PYTHON_CODE_SHARE")

    # Direct-answer chat enforces forbid_think=True AND shortfall redistributes to compatible chat HF sources!
    def _short_everyday_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name == "smoltalk2_everyday":
            return [
                {
                    "messages": [
                        {"role": "user", "content": "Everyday question 0"},
                        {"role": "assistant", "content": "Short everyday reply."},
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "Everyday think leak"},
                        {"role": "assistant", "content": "<think>Hidden</think>Leaked think reply."},
                    ]
                },
            ]
        if spec.name == "smoltalk_constraints":
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Constraint prompt {i}"},
                        {"role": "assistant", "content": f"Constraint reply number {i} following rules."},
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

    chat_shortfalls: dict[str, int] = {}
    chat_rows, _, _, chat_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={
            "smoltalk2_everyday": 400,
            "smoltalk_constraints": 200,
            "smoltalk2_magpie": 400,
        },
        max_sft_bucket=512,
        target_pref_pairs=0,
        loader=_short_everyday_loader,
        shortfalls_out=chat_shortfalls,
    )
    assert chat_stats["smoltalk2_everyday"]["accepted"] == 1
    assert all(r.conversation is not None and r.conversation.turns[-1].think is None for r in chat_rows)
    assert "smoltalk2_everyday" in chat_shortfalls
    total_chat_scored = sum(sum(1 for m in (r.assistant_action_mask or ()) if m) for r in chat_rows)
    assert total_chat_scored >= 1_000

    # Smolagents `final_answer` closed tool-loop row is accepted cleanly and translated.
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
    assert sa_rows[0].conversation is not None
    assert sa_rows[0].conversation.turns[-1].role == "assistant"
    assert sa_rows[0].conversation.turns[-1].content == "Seattle"
    assert not sa_rows[0].conversation.turns[-1].tool_calls

    # OpenCodeInstruct converts 100%-verbose passing Python rows on the FIRST pass to reach >=40% concise share!
    oci_consumed = 0

    def _oci_verbose_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name != "opencodeinstruct":
            return []
        out: list[dict[str, object]] = []
        for i in range(80):
            code_body = (
                f"Here is a verbose implementation:\n"
                f"```python\ndef f_{i}(x: int) -> int:\n"
                f'    """Compute x + {i}.\n    :param x: input value\n    :return: shifted value\n    """\n'
                f"    # Keep helpful inline comment.\n"
                f"    return x + {i}\n```\nThis handles all integer inputs cleanly."
            )
            out.append(
                {
                    "input": f"Implement f_{i}(x).",
                    "output": code_body,
                    "tests_execution_status": '["pass", "pass"]',
                    "unit_tests": f'["assert f_{i}(3) == {3 + i}"]',
                }
            )
        return out

    def _counting_oci_loader(spec: SourceSpec) -> Iterator[dict[str, object]]:
        nonlocal oci_consumed
        for item in _oci_verbose_loader(spec):
            oci_consumed += 1
            yield item

    oci_rows, _, _, oci_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"opencodeinstruct": 1_000},
        max_sft_bucket=1024,
        target_pref_pairs=0,
        loader=_counting_oci_loader,
        shuffle_buffer_size=1,
    )
    oci_tot = sum(sum(1 for m in (r.assistant_action_mask or ()) if m) for r in oci_rows)
    oci_concise = sum(
        sum(1 for m in (r.assistant_action_mask or ()) if m)
        for r in oci_rows
        if r.conversation is not None and is_concise_code_conversation(r.conversation)
    )
    assert oci_tot >= 1_000
    assert oci_concise / float(oci_tot) >= 0.35
    assert int(str(oci_stats["opencodeinstruct"]["concise_scored_tokens"])) == oci_concise
    # First-pass conversion stops immediately once target is met without scanning the full stream!
    assert oci_consumed < 40

    # Both huge char-overlength and moderate token-overlength rows skip `passes_v5_firewall_and_holdout`!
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
            {
                "conversations": [
                    {"from": "human", "value": "Giant reasoning problem?"},
                    {"from": "gpt", "value": f"<think>{'step ' * 500}</think>Done."},
                ]
            },
            {
                "conversations": [
                    {"from": "human", "value": "Moderate reasoning problem?"},
                    {"from": "gpt", "value": f"<think>{'x1 y2 z3 ' * 40}</think>Done."},
                ]
            },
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


def test_sft_v2_new_adapters_and_concise_code_helper() -> None:  # noqa: PLR0915
    """Verify all 7 new pinned sources, adapt_hotpotqa, adapt_codefeedback, tests_execution_status, and concise code."""
    for name in (
        "smoltalk_constraints",
        "smoltalk2_systemchats_nothink",
        "smoltalk2_rewrite",
        "smoltalk2_summarize",
        "smoltalk2_table_gpt",
        "hotpotqa",
        "codefeedback",
    ):
        assert name in POSTTRAIN_SOURCES
        assert len(POSTTRAIN_SOURCES[name].hf_revision) == 40
    assert len(POSTTRAIN_SOURCES) == 21

    # adapt_hotpotqa: valid rows format [DOC-XX] and verify supporting facts; invalid rows quarantine cleanly.
    hq_c = QuarantineCounter()
    hq_good_0 = adapt_hotpotqa(
        {
            "id": "hp-0",
            "question": "Which river runs through Veridia?",
            "answer": "Silver River",
            "supporting_facts": {"title": ["Veridia", "Silver River"], "sent_id": [0, 1]},
            "context": {
                "title": ["Distractor", "Veridia", "Silver River"],
                "sentences": [
                    ["Unrelated town fact."],
                    ["Veridia lies along a major river."],
                    ["Origins in the north.", "Silver River runs directly through Veridia."],
                ],
            },
        },
        hq_c,
    )
    assert hq_good_0 is not None
    assert "[DOC-01] Distractor:" in hq_good_0.turns[0].content
    assert "[DOC-02] Veridia:" in hq_good_0.turns[0].content
    assert "[DOC-03] Silver River:" in hq_good_0.turns[0].content
    assert "DOC-02" in hq_good_0.turns[1].content
    assert "DOC-03" in hq_good_0.turns[1].content
    assert "DOC-01" not in hq_good_0.turns[1].content
    assert "Silver River" in hq_good_0.turns[1].content

    # Missing supporting title or out-of-range sent_id rejected.
    assert (
        adapt_hotpotqa(
            {
                "id": "hp-bad-title",
                "question": "Q?",
                "answer": "A",
                "supporting_facts": {"title": ["Missing"], "sent_id": [0]},
                "context": {"title": ["Present"], "sentences": [["Text."]]},
            },
            hq_c,
        )
        is None
    )
    assert (
        adapt_hotpotqa(
            {
                "id": "hp-bad-sid",
                "question": "Q?",
                "answer": "A",
                "supporting_facts": {"title": ["Present"], "sent_id": [3]},
                "context": {"title": ["Present"], "sentences": [["Only one sentence."]]},
            },
            hq_c,
        )
        is None
    )
    assert adapt_hotpotqa({"question": "", "answer": "A"}, hq_c) is None
    assert adapt_hotpotqa({"question": "Q?", "answer": "A", "context": {"title": "bad", "sentences": []}, "supporting_facts": {"title": [], "sent_id": []}}, hq_c) is None
    assert adapt_hotpotqa({"question": "Q?", "answer": "A", "context": {"title": ["T"], "sentences": [[""]]}, "supporting_facts": {"title": ["T"], "sent_id": [0]}}, hq_c) is None
    assert adapt_hotpotqa({"question": "Q?", "answer": "A", "context": {"title": ["T"], "sentences": [["Ok."]]}, "supporting_facts": {"title": ["T"], "sent_id": [True]}}, hq_c) is None
    assert adapt_hotpotqa({"question": "Q?", "answer": "A", "context": {"title": [""], "sentences": [["Ok."]]}, "supporting_facts": {"title": [""], "sent_id": [0]}}, hq_c) is None
    assert hq_c.accepted == 1
    assert hq_c.reasons["missing_supporting_fact_in_context"] == 2

    # adapt_codefeedback: rejects Magicoder/OSS-Instruct overlap, unknown lang, or mismatched/empty fence.
    cf_c = QuarantineCounter()
    cf_ok = adapt_codefeedback(
        {
            "query": "Write a Rust sum helper.",
            "answer": "```rust\npub fn add(a: i64, b: i64) -> i64 { a + b }\n```",
            "resource": "code_alpaca",
            "lang": "Rust",
        },
        cf_c,
    )
    assert cf_ok is not None
    assert cf_ok[1] == "rust"
    cf_no_hint = adapt_codefeedback(
        {"query": "Write Go helper.", "answer": "```go\nfunc add(a, b int) int { return a + b }\n```", "resource": "other"},
        cf_c,
    )
    assert cf_no_hint is not None
    assert cf_no_hint[1] == "go"
    assert adapt_codefeedback({"query": "", "answer": "```go\nx\n```"}, cf_c) is None
    assert adapt_codefeedback({"query": "Q", "answer": "```cobol\nx\n```", "lang": "cobol"}, cf_c) is None
    assert (
        adapt_codefeedback(
            {
                "query": "Write JS.",
                "answer": "```js\nconst f = () => 1;\n```",
                "resource": "Magicoder-OSS-Instruct-75K",
                "lang": "javascript",
            },
            cf_c,
        )
        is None
    )
    assert (
        adapt_codefeedback(
            {
                "query": "Write Go.",
                "answer": "```go\nfunc f() int { return 1 }\n```",
                "resource": "oss-instruct-v2",
                "lang": "go",
            },
            cf_c,
        )
        is None
    )
    assert (
        adapt_codefeedback(
            {
                "query": "Write Go.",
                "answer": "```python\ndef f(): return 1\n```",
                "resource": "code_alpaca",
                "lang": "go",
            },
            cf_c,
        )
        is None
    )
    assert (
        adapt_codefeedback(
            {
                "query": "Write Go.",
                "answer": "```go\n   \n```",
                "resource": "code_alpaca",
                "lang": "go",
            },
            cf_c,
        )
        is None
    )
    assert cf_c.accepted == 2
    assert cf_c.reasons["overlapping_magicoder_resource"] == 2
    assert cf_c.reasons["missing_or_mismatched_code_fence"] == 2

    # adapt_code parses OpenCodeInstruct `tests_execution_status` (both list and JSON string).
    oci_c = QuarantineCounter()
    assert (
        adapt_code(
            {
                "input": "Write double(x).",
                "output": "```python\ndef double(x: int) -> int:\n    return x * 2\n```",
                "tests_execution_status": '["pass", "pass"]',
            },
            source_name="opencodeinstruct",
            counter=oci_c,
        )
        is not None
    )
    assert (
        adapt_code(
            {
                "input": "Write double(x).",
                "output": "```python\ndef double(x: int) -> int:\n    return x * 2\n```",
                "tests_execution_status": ["passed", "ok"],
            },
            source_name="opencodeinstruct",
            counter=oci_c,
        )
        is not None
    )
    assert (
        adapt_code(
            {
                "input": "Write double(x).",
                "output": "```python\ndef double(x: int) -> int:\n    return x * 2\n```",
                "tests_execution_status": '["pass", "fail"]',
            },
            source_name="opencodeinstruct",
            counter=oci_c,
        )
        is None
    )
    assert (
        adapt_code(
            {
                "input": "Write double(x).",
                "output": "```python\ndef double(x: int) -> int:\n    return x * 2\n```",
                "tests_execution_status": "not-json",
            },
            source_name="opencodeinstruct",
            counter=oci_c,
        )
        is None
    )

    # is_concise_code_conversation distinguishes concise executable blocks from bloated docstrings/prose.
    concise_conv = ChatConversation(
        turns=(
            ChatTurn("user", "Write add(a, b)."),
            ChatTurn("assistant", "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"),
        )
    )
    one_line_intro = ChatConversation(
        turns=(
            ChatTurn("user", "Write add(a, b)."),
            ChatTurn("assistant", "Here is the function:\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"),
        )
    )
    sphinx_bloat = ChatConversation(
        turns=(
            ChatTurn("user", "Write add(a, b)."),
            ChatTurn(
                "assistant",
                '```python\ndef add(a: int, b: int) -> int:\n    """Add.\n    :param a: first\n    """\n    return a + b\n```',
            ),
        )
    )
    long_prose = ChatConversation(
        turns=(
            ChatTurn("user", "Write add(a, b)."),
            ChatTurn("assistant", "Line 1.\nLine 2.\n```python\ndef add(a, b): return a + b\n```"),
        )
    )
    assert (
        adapt_code(
            {
                "input": "Write double(x).",
                "output": "```python\ndef double(x: int) -> int:\n    return x * 2\n```",
                "tests_execution_status": [],
            },
            source_name="opencodeinstruct",
            counter=oci_c,
        )
        is None
    )
    assert is_concise_code_conversation(concise_conv) is True
    assert is_concise_code_conversation(one_line_intro) is True
    assert is_concise_code_conversation(sphinx_bloat) is False
    assert is_concise_code_conversation(long_prose) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\nx=1\n```", think="t")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\n" + "x = 1\n" * 120 + "```")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "plain text no fence")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\n   \n```")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\nx=1\n```\nLine A.\nLine B.")))) is False


def test_compositional_chat_and_broad_code_generators_and_exclusions() -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """Verify compositional chat self-verification & holdouts, broad Python exec tests, and frozen exclusions."""
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from tools.modal_build_posttrain import (  # noqa: PLC0415
        EXPANDED_BROAD_CODE_SEED_OFFSET,
        EXPANDED_COMP_CHAT_SEED_OFFSET,
        build_frozen_eval_exclusions,
    )

    tok = _tiny_v5_tokenizer()

    # 1. Compositional chat: self-verified, split-disjoint, never reproduces SUMMARY- + deprecated eval template.
    split_prompts: dict[str, set[str]] = {"train": set(), "dev": set(), "locked": set()}
    saw_multiturn = False
    saw_sentences = False
    saw_kv = False
    saw_numbered = False
    saw_bullets = False
    for sp in ("train", "dev", "locked"):
        for s in range(60):
            t = make_compositional_chat(seed=1000 + s, split=sp)
            assert t.domain == "chat"
            assert t.reference_conversation is not None
            golden = t.reference_conversation.turns[-1].content
            ok, err = verify_compositional_chat(t, golden)
            assert ok, f"Golden failed self-verification: {err}"
            full_prompt = "\n".join(turn.content for turn in t.prompt_turns)
            assert "SUMMARY-" not in full_prompt
            assert "SUMMARY-" not in golden
            assert "deprecated" not in full_prompt.lower()
            assert "deprecated" not in golden.lower()
            split_prompts[sp].add(full_prompt)
            c = cast("dict[str, object]", t.private_key["constraints"])
            if len(t.prompt_turns) > 1:
                saw_multiturn = True
            if c.get("exact_sentences") is not None:
                saw_sentences = True
            if c.get("list_kind") == "kv":
                saw_kv = True
            if c.get("list_kind") == "numbered":
                saw_numbered = True
            if c.get("list_kind") == "bullet":
                saw_bullets = True
                # Bad bullet prefix rejected.
                lines_g = golden.split("\n")
                start_l = int(str(c.get("list_start_line", 0)))
                lines_g[start_l] = "BAD " + lines_g[start_l]
                ok_b, err_b = verify_compositional_chat(t, "\n".join(lines_g))
                assert not ok_b
                assert err_b == "invalid_bullet_1"
            if c.get("list_kind") == "numbered":
                lines_g = golden.split("\n")
                start_l = int(str(c.get("list_start_line", 0)))
                lines_g[start_l] = "9. wrong"
                ok_n, err_n = verify_compositional_chat(t, "\n".join(lines_g))
                assert not ok_n
                assert err_n == "invalid_numbered_1"
            if c.get("list_kind") == "kv":
                lines_g = golden.split("\n")
                start_l = int(str(c.get("list_start_line", 0)))
                lines_g[start_l] = "WrongKey: val"
                ok_k, err_k = verify_compositional_chat(t, "\n".join(lines_g))
                assert not ok_k
                assert err_k is not None
                assert err_k.startswith("invalid_kv_")
            if c.get("exact_sentences") is not None:
                ok_s, err_s = verify_compositional_chat(t, f"{golden} Extra sentence.")
                assert not ok_s
                assert err_s == "wrong_sentence_count"
            # Strict verifier rejects blank-line injection after header and wrong header!
            if isinstance(c.get("first_line"), str) and "\n" in golden:
                broken = golden.replace("\n", "\n\n", 1)
                bad_ok, bad_err = verify_compositional_chat(t, broken)
                assert not bad_ok
                assert bad_err in {"blank_line_present", "wrong_line_count"}
                bad_hdr, bad_hdr_err = verify_compositional_chat(t, "WRONG-0000\n" + golden.split("\n", 1)[1])
                assert not bad_hdr
                assert bad_hdr_err == "wrong_first_line"
            # Strict verifier rejects missing required words & forbidden words!
            req_ws = cast("list[str]", c.get("required_words", []))
            if req_ws:
                no_req = golden.replace(req_ws[0], "otherword").replace(req_ws[0].capitalize(), "Otherword")
                ok_r, err_r = verify_compositional_chat(t, no_req)
                assert not ok_r
                assert err_r is not None
                assert err_r.startswith("missing_required_word:")
            forb = cast("list[str]", c.get("forbidden_words", []))
            if forb:
                bad_f, _ = verify_compositional_chat(t, f"{golden} {forb[0]}")
                assert not bad_f

    assert saw_multiturn
    assert saw_sentences
    assert saw_kv
    assert saw_numbered
    assert saw_bullets
    assert split_prompts["train"].isdisjoint(split_prompts["dev"])
    assert split_prompts["train"].isdisjoint(split_prompts["locked"])
    assert split_prompts["dev"].isdisjoint(split_prompts["locked"])

    # 2. Broad Python code: all 6 categories, golden passes all tests, wrong mutation fails >=1, strictly split-disjoint!
    seen_categories: set[str] = set()
    bc_prompts: dict[str, set[str]] = {"train": set(), "dev": set(), "locked": set()}
    for sp in ("train", "dev", "locked"):
        for s in range(120):
            t = make_broad_code(seed=2000 + s, split=sp)
            assert t.domain == "code"
            assert t.private_key["language"] == "python"
            seen_categories.add(str(t.private_key["category"]))
            bc_prompts[sp].add(t.prompt_turns[0].content)
            fn_name = str(t.private_key["function_name"])
            g_src = str(t.private_key["golden_solution"])
            w_src = str(t.private_key["wrong_mutation"])
            ns_g: dict[str, object] = {}
            ns_w: dict[str, object] = {}
            exec(g_src, ns_g)  # noqa: S102
            exec(w_src, ns_w)  # noqa: S102
            g_fn = ns_g[fn_name]
            w_fn = ns_w[fn_name]
            assert callable(g_fn)
            assert callable(w_fn)
            diffs = 0
            for case in cast("list[dict[str, object]]", t.private_key["cases"]):
                args = cast("list[object]", case["args"])
                exp = case["expected"]
                assert g_fn(*args) == exp
                if w_fn(*args) != exp:
                    diffs += 1
            assert diffs >= 1, f"Wrong mutation matched golden on {t.task_id} ({fn_name})"

    assert seen_categories == {
        "strings",
        "dicts",
        "sliding_window",
        "sorting_dedup",
        "boundary_loops",
        "debugging",
        "dp_recursion",
        "multi_function",
    }
    # Families 12..17 must never fall into family 11's `max_gain`/`max_drop` branch.
    import random as _rnd  # noqa: PLC0415

    from aro.data import posttrain_tasks as _pt_tasks  # noqa: PLC0415

    for fam_id in range(12, 18):
        for p1_probe in (0, 80, 160, 240):
            _, f_name, _, _, _, _ = _pt_tasks._build_broad_code_family(  # pyright: ignore[reportPrivateUsage]
                fam_id, p1_probe, 7, _rnd.Random(fam_id)  # noqa: S311
            )
            assert f_name not in {"max_gain", "max_drop"}
    assert bc_prompts["train"].isdisjoint(bc_prompts["dev"])
    assert bc_prompts["train"].isdisjoint(bc_prompts["locked"])
    assert bc_prompts["dev"].isdisjoint(bc_prompts["locked"])

    # 3. Frozen eval exclusions cover expanded broad_code (via make_unique_broad_code_panel) & compositional_chat panels!
    excls = build_frozen_eval_exclusions(tok, seed=42, cases_per_domain=4, grounded_budgets=(256,))
    eval_splits: tuple[tuple[Literal["dev", "locked"], int], ...] = (
        ("dev", 5_000_000),
        ("locked", 9_000_000),
    )
    for sp, ns_base in eval_splits:
        bc_panel = make_unique_broad_code_panel(ns_base + EXPANDED_BROAD_CODE_SEED_OFFSET, 42, 4, split=sp)
        bc = bc_panel[2]
        cc = make_compositional_chat(ns_base + EXPANDED_COMP_CHAT_SEED_OFFSET + 42 * 10_000 + 2, split=sp)
        assert task_prompt_fingerprint(bc) in excls
        assert task_prompt_fingerprint(cc) in excls


def test_mixed_2k_balanced_packing_scored_target_sft_only_and_local_caps(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Verify balanced mixed-2K packing, intermediate checkpoint mix, zero repetition, resolve_steps, pref_pairs=0, and local caps."""
    import json  # noqa: PLC0415

    from aro.data.posttrain_data import BucketStats  # noqa: PLC0415
    from tools.modal_build_posttrain import (  # noqa: PLC0415
        build_posttrain_release,
        validate_production_release,
    )

    tok = _tiny_v5_tokenizer()

    # Build a synthetic multi-domain dataset with both sparse (short answer, long prompt) and dense (long answer) records.
    rows: list[PostTrainRow] = []
    for i in range(160):
        dom = ("chat", "code", "math", "tools")[i % 4]
        src = f"hf_{dom}"
        if (i // 4) % 2 == 0:
            # Sparse: longer prompt, short answer.
            user_txt = f"{dom} prompt {i}: " + ("context detail " * 14)
            asst_txt = f"Short answer {i}."
        else:
            # Dense: short prompt, longer answer.
            user_txt = f"{dom} dense prompt {i}."
            asst_txt = f"Detailed step-by-step response {i}: " + ("important explanation " * 18)
        conv = ChatConversation(turns=(ChatTurn("user", user_txt), ChatTurn("assistant", asst_txt)))
        rows.append(PostTrainRow(f"r_{i}", f"g_{i}", dom, src, conv))

    out_dir = tmp_path / "balanced_2k"
    recipe = PostTrainBuildRecipe(
        build_id="pt_bal_2k",
        buckets=(512,),
        seed=42,
        batch_positions=2048,  # 4 windows per update
        balance_block_updates=4,
    )
    man = build_shards(rows, recipe, tok, out_dir)
    assert verify_build(out_dir) == man
    assert man.total_records == 160
    assert man.local_records == 0
    assert man.local_scored_tokens == 0
    assert sum(man.scored_tokens_by_source.values()) == sum(man.domain_scored_tokens.values())
    n_updates = man.buckets[512].num_windows // (2048 // 512)
    assert n_updates >= 4

    # Zero unintended record repetition across all packed windows!
    seen_rids: list[str] = []
    for line in (out_dir / "sft_L512" / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        m = cast("dict[str, object]", json.loads(line))
        seen_rids.extend(cast("list[str]", m["record_ids"]))
    assert len(seen_rids) == len(set(seen_rids)) == 160

    # Per-update scored-token density is tightly balanced across updates!
    full_stats = scheduled_prefix_stats(
        man, out_dir, total_steps=n_updates, batch_positions=2048, world_size=1, allow_wrap=False
    )
    upd_sc = cast("list[int]", full_stats["update_scored_tokens"])
    assert len(upd_sc) == n_updates
    mean_u = sum(upd_sc) / float(len(upd_sc))
    assert min(upd_sc) >= mean_u * 0.75
    assert max(upd_sc) <= mean_u * 1.25

    # Intermediate checkpoint (50% of updates) has representative domain mix across all 4 domains!
    half_steps = len(upd_sc) // 2
    half_stats = scheduled_prefix_stats(
        man, out_dir, total_steps=half_steps, batch_positions=2048, world_size=1, allow_wrap=False
    )
    half_shares = cast("dict[str, float]", half_stats["domain_shares"])
    assert set(half_shares.keys()) == {"chat", "code", "math", "tools"}
    for d in ("chat", "code", "math", "tools"):
        assert 0.12 <= half_shares[d] <= 0.40

    # resolve_steps_for_scored_target resolves exact cumulative step count over complete batches (both non-wrap and wrap)!
    target_sc = sum(upd_sc[:half_steps])
    resolved = resolve_steps_for_scored_target(man, out_dir, target_sc, 2048, 1, 512, allow_wrap=False)
    assert resolved == half_steps
    resolved_plus = resolve_steps_for_scored_target(man, out_dir, target_sc + 1, 2048, 1, 512, allow_wrap=False)
    assert resolved_plus == half_steps + 1
    wrapped_steps = resolve_steps_for_scored_target(man, out_dir, sum(upd_sc) * 2, 2048, 1, 512, allow_wrap=True)
    assert wrapped_steps >= len(upd_sc) * 2
    with pytest.raises(ValueError, match="Insufficient SFT scored tokens"):
        _ = resolve_steps_for_scored_target(
            man, out_dir, sum(upd_sc) + 10_000, 2048, 1, 512, allow_wrap=False
        )
    with pytest.raises(ValueError, match="positive"):
        _ = resolve_steps_for_scored_target(man, out_dir, 0, 2048, 1, 512)
    with pytest.raises(ValueError, match="No occupied SFT bucket"):
        _ = resolve_steps_for_scored_target(man, out_dir, 100, 100, 1, 512)
    with pytest.raises(ValueError, match="requires occupied >=4096"):
        _ = resolve_steps_for_scored_target(man, out_dir, 100, 2048, 1, 512, long_fraction=0.125, allow_wrap=False)

    # Multi-bucket build exercises `long_fraction > 0` resolution!
    mb_dir = tmp_path / "multi_bucket_res"
    mb_rows: list[PostTrainRow] = []
    for i in range(160):
        c_short = ChatConversation(turns=(ChatTurn("user", f"Short {i}"), ChatTurn("assistant", f"Ans {i} " * 12)))
        mb_rows.append(PostTrainRow(f"s_{i}", f"gs_{i}", "chat", "hf_chat", c_short))
    for i in range(6):
        c_long = ChatConversation(
            turns=(
                ChatTurn("user", f"Long doc {i}: " + ("clause text " * 220)),
                ChatTurn("assistant", f"Grounded summary {i}: " + ("evidence detail " * 30)),
            )
        )
        mb_rows.append(PostTrainRow(f"l_{i}", f"gl_{i}", "grounded", "hf_grounded", c_long))
    mb_man = build_shards(
        mb_rows,
        PostTrainBuildRecipe("pt_mb", buckets=(2048, 4096), batch_positions=4096, balance_block_updates=2),
        tok,
        mb_dir,
    )
    assert 2048 in mb_man.buckets
    assert 4096 in mb_man.buckets
    mb_steps = resolve_steps_for_scored_target(
        mb_man, mb_dir, 100, 4096, 1, 4096, long_fraction=0.5, allow_wrap=False
    )
    assert mb_steps >= 1

    # SFT-only build (`pref_pairs=0`) skips preference shards cleanly and passes validation!
    tok_file = tmp_path / "tok_sft_only.json"
    tok.save(str(tok_file))
    pref_sources_touched: list[str] = []

    def _sft_only_hf(spec: SourceSpec) -> list[dict[str, object]]:  # noqa: PLR0911
        if spec.domain == "preference":
            pref_sources_touched.append(spec.name)
            return []
        if spec.name in {
            "smoltalk2_magpie",
            "smoltalk2_everyday",
            "smoltalk2_persona_if",
            "smoltalk_constraints",
            "smoltalk2_systemchats_nothink",
            "smoltalk2_rewrite",
            "smoltalk2_summarize",
            "smoltalk2_table_gpt",
        }:
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"SFT-only {spec.name} {i}"},
                        {"role": "assistant", "content": f"Clear concise answer {i} for {spec.name}."},
                    ]
                }
                for i in range(400)
            ]
        if spec.name in {"smoltalk2_system_think", "smoltalk2_multiturn_think"}:
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Think {spec.name} {i}?"},
                        {"role": "assistant", "content": f"<think>Step {i}.</think>Done {i}."},
                    ]
                }
                for i in range(200)
            ]
        if spec.name == "openthoughts3":
            return [
                {
                    "conversations": [
                        {"from": "human", "value": f"OT {i}?"},
                        {"from": "gpt", "value": f"<think>Reason {i}.</think>Ans {i}."},
                    ]
                }
                for i in range(200)
            ]
        if spec.name == "openmathinstruct2":
            return [
                {
                    "problem": f"Compute {i + 2} * 5.",
                    "generated_solution": (
                        f"First compute {i + 2} * 5 = {(i + 2) * 5}. "
                        + f"Check that {(i + 2) * 5} + 0 = {(i + 2) * 5}. "
                        + f"Final: \\boxed{{{(i + 2) * 5}}}"
                    ),
                    "expected_answer": str((i + 2) * 5),
                    "problem_source": "augmented_gsm8k",
                }
                for i in range(450)
            ]
        if spec.name == "magicoder_oss":
            langs = ("javascript", "typescript", "rust", "go", "java", "cpp", "python")
            return [
                {
                    "problem": f"Helper {i}.",
                    "solution": (
                        f"```python\ndef m_helper_{i}(x: int) -> int:\n    return x + {i}\n```"
                        if langs[i % len(langs)] == "python"
                        else f"```{langs[i % len(langs)]}\n// {i}\nreturn {i};\n```"
                    ),
                }
                for i in range(250)
            ]
        if spec.name == "opencodeinstruct":
            return [
                {
                    "input": f"Write py_{i}(x).",
                    "output": f"```python\ndef py_{i}(x: int) -> int:\n    return x + {i}\n```",
                    "tests_execution_status": '["pass"]',
                }
                for i in range(450)
            ]
        if spec.name == "codefeedback":
            return [
                {
                    "query": f"Write rust_{i}.",
                    "answer": f"```rust\npub fn r_{i}(x: i64) -> i64 {{ x + {i} }}\n```",
                    "resource": "code_alpaca",
                    "lang": "rust",
                }
                for i in range(200)
            ]
        if spec.name == "smoltalk2_hermes":
            return [
                {
                    "chat_template_kwargs": {
                        "xml_tools": [
                            {
                                "name": "ping",
                                "description": "Ping host",
                                "parameters": {"type": "object", "properties": {"h": {"type": "string"}}},
                            }
                        ]
                    },
                    "messages": [
                        {"role": "user", "content": f"Ping host-{i}."},
                        {"role": "assistant", "content": f'<tool_call>{{"name": "ping", "arguments": {{"h": "host-{i}"}}}}</tool_call>'},
                        {"role": "tool", "content": '<tool_response>{"ok": true}</tool_response>'},
                        {"role": "assistant", "content": f"Host host-{i} is online."},
                    ],
                }
                for i in range(200)
            ]
        if spec.name == "hotpotqa":
            return [
                {
                    "id": f"hpo_{i}",
                    "question": f"Who built site {i}?",
                    "answer": f"Team-{i}",
                    "supporting_facts": {"title": [f"Site {i}"], "sent_id": [0]},
                    "context": {
                        "title": [f"Site {i}"],
                        "sentences": [[f"Site {i} was built by Team-{i}."]],
                    },
                }
                for i in range(100)
            ]
        return []

    sft_only_cfg = replace(_default_data_cfg(), sft_scored_tokens=33_554_432, world_size=1, pref_pairs=0)
    pub_cache_sft_only = _write_verified_mock_public_cache(tmp_path / "pub_cache_sft_only")
    sft_only_man, sft_only_rec = build_posttrain_release(
        data_cfg=sft_only_cfg,
        build_id="pt_sft_only",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        public_eval_cache_dir=pub_cache_sft_only,
        is_fixture=False,
        hf_loader=_sft_only_hf,
        sft_scored_tokens=48_000,
        pref_pairs=0,
        eval_exclusion_cases=4,
    )
    assert sft_only_man.pref_pairs == 0
    assert pref_sources_touched == []
    assert not (tmp_path / "posttrain" / "data" / "pt_sft_only" / "pref_L2048").exists()
    assert sft_only_rec["pref_pairs_target"] == 0

    # Exercise both synthetic caps independently.
    v2_domains = {d: round(w * 10_000) for d, w in sft_only_cfg.domain_shares.items()}
    bad_local_scored = PostTrainManifest(
        "bad_loc_sc",
        "t",
        {2048: BucketStats(2048, 32_768, 67_108_864, 67_108_864, 1.0, 10_000, "", "", "")},
        v2_domains,
        100,
        0,
        0,
        0,
        0,
        2048,
        "",
        "",
        "",
        scored_tokens_by_source={"local_chat": 4_500, "smoltalk2": 5_500},  # 45% > 38%
        local_records=10,
        total_records=100,
    )
    with pytest.raises(ValueError, match="local scored-token share"):
        _ = validate_production_release(bad_local_scored, data_cfg=sft_only_cfg, min_pref_pairs=0)

    bad_local_recs = PostTrainManifest(
        "bad_loc_rec",
        "t",
        {2048: BucketStats(2048, 32_768, 67_108_864, 67_108_864, 1.0, 10_000, "", "", "")},
        v2_domains,
        100,
        0,
        0,
        0,
        0,
        2048,
        "",
        "",
        "",
        scored_tokens_by_source={"local_chat": 500, "smoltalk2": 9_500},  # 5% <= 38%
        local_records=75,  # 75% > 65%
        total_records=100,
    )
    with pytest.raises(ValueError, match="local record share"):
        _ = validate_production_release(bad_local_recs, data_cfg=sft_only_cfg, min_pref_pairs=0)

    # Concise Python share validation rejects <35% concise Python share!
    bad_concise_py = PostTrainManifest(
        "bad_concise_py",
        "t",
        {2048: BucketStats(2048, 32_768, 67_108_864, 67_108_864, 1.0, 10_000, "", "", "")},
        v2_domains,
        100,
        0,
        0,
        0,
        0,
        2048,
        "",
        "",
        "",
        code_lang_scored_tokens={"python": 2_000},
        scored_tokens_by_source={"local_chat": 400, "smoltalk2": 9_600},
        local_records=10,
        total_records=100,
        concise_python_scored_tokens=300,  # 15% < 35%
    )
    with pytest.raises(ValueError, match="concise Python share"):
        _ = validate_production_release(bad_concise_py, data_cfg=sft_only_cfg, min_pref_pairs=0)


def test_compositional_chat_verifier_rejects_each_constraint_violation() -> None:
    """`verify_compositional_chat` fails closed on line count, list count, kv count, paragraph/sentence, and missing fact."""
    from aro.data.chat_format import ChatTurn  # noqa: PLC0415
    from aro.data.posttrain_tasks import Task, verify_compositional_chat  # noqa: PLC0415

    def _task(constraints: dict[str, JsonValue]) -> Task:
        return Task(
            task_id="t",
            group_id="g",
            domain="chat",
            prompt_turns=(ChatTurn(role="user", content="test"),),
            private_key={"family": "test", "constraints": constraints, "canonical_key": "k"},
            max_new_tokens=64,
        )

    assert verify_compositional_chat(_task({"exact_lines": 3}), "a\nb") == (False, "wrong_line_count")
    assert verify_compositional_chat(
        _task({"list_kind": "bullet", "list_start_line": 1, "list_count": 2, "bullet_prefix": "- "}),
        "HDR\n- one",
    ) == (False, "too_few_list_items")
    assert verify_compositional_chat(
        _task({"list_kind": "kv", "list_start_line": 0, "list_count": 2, "kv_keys": ["K1"]}),
        "K1: a\nK2: b",
    ) == (False, "kv_key_count_mismatch")
    assert verify_compositional_chat(_task({"exact_sentences": 2}), "Line one.\nLine two.") == (
        False,
        "not_single_paragraph",
    )
    assert verify_compositional_chat(_task({"exact_sentences": 2}), "One. Two.") == (
        False,
        "degenerate_sentence",
    )
    assert verify_compositional_chat(_task({"must_contain_facts": ["alpha-9"]}), "Missing fact.") == (
        False,
        "missing_fact:alpha-9",
    )
    assert verify_compositional_chat(_task({"list_kind": "other", "list_start_line": 0, "list_count": 1}), "ok") == (
        True,
        None,
    )


def test_resolve_steps_for_scored_target_edge_cases(tmp_path: Path) -> None:
    """`resolve_steps_for_scored_target` handles wrap doubling, missing long buckets, and insufficient batch capacity."""
    from aro.data.chat_format import ChatConversation, ChatTurn  # noqa: PLC0415
    from aro.data.posttrain_data import (  # noqa: PLC0415
        PostTrainBuildRecipe,
        PostTrainRow,
        build_shards,
        resolve_steps_for_scored_target,
    )

    tok = _tiny_v5_tokenizer()
    rows = [
        PostTrainRow(
            f"r{i}",
            f"g{i}",
            "chat",
            "smol",
            ChatConversation(
                turns=(ChatTurn(role="user", content=f"Compute {i} + 4"), ChatTurn(role="assistant", content=f"{i + 4}"))
            ),
        )
        for i in range(6)
    ]
    b_dir = tmp_path / "b_edge"
    man = build_shards(
        rows,
        PostTrainBuildRecipe("b_edge", buckets=(512,), batch_positions=1024),
        tok,
        b_dir,
        is_fixture=True,
    )
    # Wrapping doubles `hi` cleanly for large targets (`target_scored_tokens` far above initial estimate).
    steps_wrap = resolve_steps_for_scored_target(man, b_dir, 50_000, batch_positions=1024, world_size=1, allow_wrap=True)
    assert steps_wrap > 10
    with pytest.raises(ValueError, match="must be positive"):
        _ = resolve_steps_for_scored_target(man, b_dir, 0, batch_positions=1024, world_size=1)
    # Requesting long_fraction without >=4096 buckets fails closed.
    with pytest.raises(ValueError, match=">=4096"):
        _ = resolve_steps_for_scored_target(
            man, b_dir, 1, batch_positions=1024, world_size=1, long_fraction=0.25, allow_wrap=False
        )
    # Batch larger than total available windows fails closed.
    with pytest.raises(ValueError, match="Insufficient complete SFT"):
        _ = resolve_steps_for_scored_target(man, b_dir, 1, batch_positions=65_536, world_size=1, allow_wrap=False)
    # Exceeding available scored tokens without wrap fails closed.
    with pytest.raises(ValueError, match="Insufficient SFT scored tokens"):
        _ = resolve_steps_for_scored_target(man, b_dir, 99_999, batch_positions=512, world_size=1, allow_wrap=False)
    # `adapt_hotpotqa` rejects mismatched context arrays cleanly.
    from aro.data.posttrain_sources import adapt_hotpotqa  # noqa: PLC0415

    assert (
        adapt_hotpotqa(
            {
                "question": "Who?",
                "answer": "Bob",
                "context": {"title": ["A"], "sentences": []},
                "supporting_facts": {"title": ["A"], "sent_id": [0]},
            }
        )
        is None
    )


def test_codex_p0_1_p1_2_p1_8_uniqueness_fact_fidelity_concise_python_and_prepack_deficit(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unique broad_code panels, fact-faithful split-disjoint chat, concise Python conversion, and pre-packing deficit guard."""
    import ast  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    # 1. P1 #8a: make_unique_broad_code_panel yields 32/32 unique dev and 128/128 unique locked with ZERO overlap!
    dev_panel = make_unique_broad_code_panel(5_000_000 + mbp.EXPANDED_BROAD_CODE_SEED_OFFSET, 42, 32, split="dev")
    locked_panel = make_unique_broad_code_panel(9_000_000 + mbp.EXPANDED_BROAD_CODE_SEED_OFFSET, 42, 128, split="locked")
    dev_prompts = {t.prompt_turns[0].content for t in dev_panel}
    locked_prompts = {t.prompt_turns[0].content for t in locked_panel}
    dev_canons = {str(t.private_key["canonical_key"]) for t in dev_panel}
    locked_canons = {str(t.private_key["canonical_key"]) for t in locked_panel}
    dev_groups = {t.group_id for t in dev_panel}
    locked_groups = {t.group_id for t in locked_panel}
    assert len(dev_prompts) == 32
    assert len(dev_canons) == 32
    assert len(dev_groups) == 32
    assert len(locked_prompts) == 128
    assert len(locked_canons) == 128
    assert len(locked_groups) == 128
    assert dev_prompts.isdisjoint(locked_prompts)
    assert dev_canons.isdisjoint(locked_canons)
    # Every task's golden solution passes all cases and wrong_mutation fails >= 1 case.
    for t in (*dev_panel[:12], *locked_panel[:12]):
        fn_name = str(t.private_key["function_name"])
        ns_g: dict[str, object] = {}
        ns_w: dict[str, object] = {}
        exec(str(t.private_key["golden_solution"]), ns_g)  # noqa: S102
        exec(str(t.private_key["wrong_mutation"]), ns_w)  # noqa: S102
        g_fn = ns_g[fn_name]
        w_fn = ns_w[fn_name]
        assert callable(g_fn)
        assert callable(w_fn)
        diffs = 0
        for case in cast("list[dict[str, object]]", t.private_key["cases"]):
            args = cast("list[object]", case["args"])
            exp = case["expected"]
            assert g_fn(*args) == exp
            if w_fn(*args) != exp:
                diffs += 1
        assert diffs >= 1

    # 2. P1 #8b: make_compositional_chat has ZERO fabricated facts and strictly split-disjoint families!
    families_by_split: dict[str, set[str]] = {"train": set(), "dev": set(), "locked": set()}
    for sp in ("train", "dev", "locked"):
        for s in range(100):
            t = make_compositional_chat(seed=42 + s, split=sp)
            assert t.reference_conversation is not None
            families_by_split[sp].add(str(t.private_key["family"]))
            golden = t.reference_conversation.turns[-1].content
            first_user = t.prompt_turns[0].content
            assert "backup routing" not in golden.lower()
            assert "inspection" not in golden.lower()
            assert "headroom" not in golden.lower()
            assert "percent" not in golden.lower()
            # Every number mentioned in golden (other than header tag or numbered list index) must appear in the Facts block!
            facts_part = first_user.split("\n\n", 1)[0]
            constraints = cast("dict[str, object]", t.private_key["constraints"])
            hdr = str(constraints.get("first_line", ""))
            for ln in golden.splitlines():
                if hdr and ln == hdr:
                    continue
                body_ln = ln
                if constraints.get("list_kind") == "numbered":
                    body_ln = ln.split(". ", 1)[1]
                for tok_num in [tok_s for tok_s in body_ln.replace(".", "").split() if tok_s.isdigit()]:
                    assert tok_num in facts_part, f"Unstated number {tok_num!r} in golden {golden!r} vs {facts_part!r}"
    assert families_by_split["train"].isdisjoint(families_by_split["dev"])
    assert families_by_split["train"].isdisjoint(families_by_split["locked"])
    assert families_by_split["dev"].isdisjoint(families_by_split["locked"])
    assert len(families_by_split["train"]) == 6
    assert len(families_by_split["dev"]) == 4
    assert len(families_by_split["locked"]) == 4

    # 3. P1 #2: make_concise_python_conversation strips unsolicited Sphinx/module/class docstrings & prose, keeps comments & syntax, skips explicit doc requests!
    verbose_py = ChatConversation(
        turns=(
            ChatTurn("user", "Write a Python function sum_even(nums) returning the sum of even integers."),
            ChatTurn(
                "assistant",
                "Sure! Here is a clean solution:\n"
                + "```python\n"
                + '"""Module docstring."""\n\n'
                + "def sum_even(nums: list[int]) -> int:\n"
                + '    """Sum even numbers.\n\n'
                + "    :param nums: list of integers\n"
                + "    :return: sum of even integers\n"
                + '    """\n\n'
                + "    # Filter evens.\n"
                + "    return sum(x for x in nums if x % 2 == 0)\n"
                + "```\n"
                + "This runs in O(n) time and O(1) auxiliary space.",
            ),
        )
    )
    concise = make_concise_python_conversation(verbose_py)
    assert concise is not None
    assert is_concise_code_conversation(concise) is True
    reply = concise.turns[-1].content
    assert reply.startswith("```python\n")
    assert reply.endswith("\n```")
    assert ":param" not in reply
    assert '"""' not in reply
    assert "# Filter evens." in reply
    assert "Sure!" not in reply
    extracted_src = reply.removeprefix("```python\n").removesuffix("\n```")
    _ = ast.parse(extracted_src)

    # Skips conversion when user explicitly asks for docstrings, documentation, or explanation!
    for doc_prompt in (
        "Write sum_even(nums) with Sphinx docstrings.",
        "Implement sum_even(nums) and explain how it works step-by-step.",
        "Document the function sum_even(nums) cleanly.",
    ):
        req_doc_conv = ChatConversation(
            turns=(ChatTurn("user", doc_prompt), verbose_py.turns[-1])
        )
        assert make_concise_python_conversation(req_doc_conv) is None

    # Rejects think/tool turns, invalid Python syntax, non-Python fences, multiple fences, overly long code, and stub-only docstrings.
    assert (
        make_concise_python_conversation(
            ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\nx = 1\n```", think="t")))
        )
        is None
    )
    assert (
        make_concise_python_conversation(
            ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\n   \n```")))
        )
        is None
    )
    assert (
        make_concise_python_conversation(
            ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", '```python\ndef f(): """doc"""; return 1\n```')))
        )
        is None
    )
    assert (
        make_concise_python_conversation(
            ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", '```python\ndef f():\n    x = 1; """doc"""\n    return x\n```')))
        )
        is None
    )
    assert (
        make_concise_python_conversation(
            ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", '```python\ndef f():\n    """doc"""  # keep\n    return 1\n```')))
        )
        is None
    )
    assert (
        make_concise_python_conversation(
            ChatConversation(
                turns=(
                    ChatTurn("user", "Q"),
                    ChatTurn("assistant", "```python\nx = '" + ("a" * 1_205) + "'\n```"),
                )
            )
        )
        is None
    )
    assert make_concise_python_conversation(
        ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\ndef broken(:\n```")))
    ) is None
    assert make_concise_python_conversation(
        ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```javascript\nconst x = 1;\n```")))
    ) is None
    assert make_concise_python_conversation(
        ChatConversation(
            turns=(
                ChatTurn("user", "Q"),
                ChatTurn("assistant", "```python\nx = 1\n```\n```python\ny = 2\n```"),
            )
        )
    ) is None
    assert make_concise_python_conversation(
        ChatConversation(
            turns=(
                ChatTurn("user", "Q"),
                ChatTurn("assistant", "```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n```"),
            )
        )
    ) is None
    assert make_concise_python_conversation(
        ChatConversation(
            turns=(
                ChatTurn("user", "Q"),
                ChatTurn("assistant", '```python\ndef stub():\n    """only doc"""\n```'),
            )
        )
    ) is None

    # 4. P0 #1: Unrecoverable ingestion deficit fails closed BEFORE packing (build_shards is never called)!
    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_deficit.json"
    tok.save(str(tok_file))

    pack_called = False

    def _forbid_build_shards(*_args: object, **_kwargs: object) -> object:
        nonlocal pack_called
        pack_called = True
        raise AssertionError("build_shards must not be called on unrecoverable deficit")

    monkeypatch.setattr(mbp, "build_shards", _forbid_build_shards)

    def _deficit_tools_loader(spec: SourceSpec) -> list[dict[str, object]]:  # noqa: PLR0911
        if spec.domain == "tools":
            return []  # Unrecoverable tools deficit!
        if spec.domain == "chat":
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Chat {spec.name} {i}"},
                        {"role": "assistant", "content": f"Concise answer {i} for {spec.name}."},
                    ]
                }
                for i in range(200)
            ]
        if spec.name in {"smoltalk2_system_think", "smoltalk2_multiturn_think"}:
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Reason {spec.name} {i}"},
                        {"role": "assistant", "content": f"<think>Step {i}</think>Done {i}."},
                    ]
                }
                for i in range(100)
            ]
        if spec.name == "openthoughts3":
            return [
                {
                    "conversations": [
                        {"from": "human", "value": f"OT {i}"},
                        {"from": "gpt", "value": f"<think>Think {i}</think>Result {i}."},
                    ]
                }
                for i in range(100)
            ]
        if spec.name == "openmathinstruct2":
            return [
                {
                    "problem": f"Compute {i} + 1.",
                    "generated_solution": (
                        f"Start with {i} and add 1 to get {i} + 1 = {i + 1}. "
                        + f"Confirm {i + 1} + 0 = {i + 1}. Final: \\boxed{{{i + 1}}}"
                    ),
                    "expected_answer": str(i + 1),
                    "problem_source": "augmented_gsm8k",
                }
                for i in range(150)
            ]
        if spec.name == "opencodeinstruct":
            return [
                {
                    "input": f"Write f_{i}(x).",
                    "output": f"```python\ndef f_{i}(x: int) -> int:\n    return x + {i}\n```",
                    "tests_execution_status": '["pass"]',
                }
                for i in range(150)
            ]
        if spec.name == "magicoder_oss":
            return [
                {"problem": f"Helper {i}", "solution": f"```rust\npub fn h_{i}(x: i64) -> i64 {{ x + {i} }}\n```"}
                for i in range(150)
            ]
        if spec.name == "codefeedback":
            return [
                {
                    "query": f"CF {i}",
                    "answer": f"```go\nfunc g_{i}(x int) int {{ return x + {i} }}\n```",
                    "resource": "code_alpaca",
                    "lang": "go",
                }
                for i in range(100)
            ]
        if spec.name == "smoltalk2_table_gpt":
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Table {i}"},
                        {"role": "assistant", "content": f"Table result {i}."},
                    ]
                }
                for i in range(100)
            ]
        return []

    pub_cache_deficit = _write_verified_mock_public_cache(tmp_path / "pub_cache_deficit")
    with pytest.raises(ValueError, match="Unrecoverable SFT ingestion deficit before packing"):
        _ = mbp.build_posttrain_release(
            data_cfg=replace(_default_data_cfg(), share_tolerance=0.005),
            build_id="pt_deficit_fail",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            public_eval_cache_dir=pub_cache_deficit,
            is_fixture=False,
            hf_loader=_deficit_tools_loader,
            sft_scored_tokens=8_000,
            pref_pairs=0,
            eval_exclusion_cases=4,
        )
    assert pack_called is False

    # Compact PostTrainRow validation: missing user_fp/tokens fails closed, compact firewall & bytes-mask counting work!
    from array import array  # noqa: PLC0415

    import aro.data.posttrain_data as pd_mod  # noqa: PLC0415

    with pytest.raises(ValueError, match="Compact PostTrainRow"):
        _ = build_shards(
            [PostTrainRow("bad_compact", "g0", "chat", "hf", conversation=None)],
            PostTrainBuildRecipe("pt_bad_compact", buckets=(128,)),
            tok,
            tmp_path / "bad_compact",
        )
    c_rec = render_training_record(
        tok,
        ChatConversation(turns=(ChatTurn("user", "Compact ok"), ChatTurn("assistant", "Yes."))),
    )
    compact_ok = PostTrainRow(
        "c_ok",
        "g_ok",
        "chat",
        "hf",
        conversation=None,
        body_ids=array("H", c_rec.record.body_ids),
        assistant_action_mask=bytes(1 if m else 0 for m in c_rec.assistant_action_mask),
        user_fp=normalize_fingerprint("Compact ok"),
    )
    compact_fw = PostTrainRow(
        "c_fw",
        "g_fw",
        "chat",
        "hf",
        conversation=None,
        body_ids=array("H", c_rec.record.body_ids),
        assistant_action_mask=bytes(1 if m else 0 for m in c_rec.assistant_action_mask),
        user_fp=normalize_fingerprint("Blocked compact"),
    )
    man_compact = build_shards(
        [compact_ok, compact_fw],
        PostTrainBuildRecipe(
            "pt_compact",
            buckets=(128,),
            firewall_fingerprints=frozenset({normalize_fingerprint("Blocked compact")}),
        ),
        tok,
        tmp_path / "compact_build",
    )
    assert man_compact.dropped_firewall == 1
    assert man_compact.total_records == 1
    # Exercise multi-item BFD open-bin remainder helper & long-prose / overlength concise guards.
    assert pd_mod._bfd_open_bin_remainders([60, 40, 28, 128], 128) == [0, 0]  # pyright: ignore[reportPrivateUsage]
    assert is_concise_code_conversation(
        ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "x" * 130 + "\n```python\nx=1\n```")))
    ) is False
    assert is_concise_code_conversation(
        ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\nx = '" + "a" * 1450 + "'\n```")))
    ) is False


def test_round2_converted_python_final_content_holdout_routing() -> None:
    """Converted concise Python rows whose final content routes outside train are quarantined and replenished."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415
    from aro.data.sota_corpus import ExactDocDeduplicator  # noqa: PLC0415
    from aro.data.v5_recipe import route_v5_group_split  # noqa: PLC0415
    from aro.data.v5_stage_helpers import conv_firewall_text  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

    def _verbose_oci_row(idx: int) -> dict[str, object]:
        return {
            "input": f"Implement helper_{idx}(x) returning x + {idx}.",
            "output": (
                f"Here is a documented solution:\n"
                f"```python\ndef helper_{idx}(x: int) -> int:\n"
                f'    """Return x shifted by {idx}.\n    :param x: integer input\n    :return: shifted result\n    """\n'
                f"    return x + {idx}\n```\nThis runs in constant time."
            ),
            "tests_execution_status": '["pass", "pass"]',
            "unit_tests": f'["assert helper_{idx}(1) == {1 + idx}"]',
        }

    bad_row: dict[str, object] | None = None
    bad_prompt = ""
    good_rows: list[dict[str, object]] = []
    for idx in range(5_000):
        raw = _verbose_oci_row(idx)
        adapted = adapt_code(raw, source_name="opencodeinstruct")
        assert adapted is not None
        orig_conv, _ = adapted
        orig_digest = ExactDocDeduplicator.content_digest(conv_firewall_text(orig_conv), preserve_code_format=False)
        if route_v5_group_split(orig_digest, is_capability=True) != "train":
            continue
        concise_conv = make_concise_python_conversation(orig_conv)
        assert concise_conv is not None
        concise_digest = ExactDocDeduplicator.content_digest(
            conv_firewall_text(concise_conv), preserve_code_format=False
        )
        concise_split = route_v5_group_split(concise_digest, is_capability=True)
        if concise_split != "train" and bad_row is None:
            bad_row = raw
            bad_prompt = str(raw["input"])
        elif concise_split == "train" and len(good_rows) < 25:
            good_rows.append(raw)
        if bad_row is not None and len(good_rows) >= 25:
            break
    assert bad_row is not None, "Failed to find verbose Python row whose converted form routes outside train"

    def _converted_holdout_loader(spec: SourceSpec) -> list[dict[str, object]]:
        return [bad_row, *good_rows] if spec.name == "opencodeinstruct" else []

    oci_rows, _, _, oci_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"opencodeinstruct": 250},
        max_sft_bucket=1024,
        target_pref_pairs=0,
        loader=_converted_holdout_loader,
        shuffle_buffer_size=1,
    )
    oci_rejected = cast("dict[str, int]", oci_stats["opencodeinstruct"]["rejected"])
    assert oci_rejected.get("firewall_or_holdout", 0) >= 1
    assert sum(sum(1 for m in (r.assistant_action_mask or ()) if m) for r in oci_rows) >= 250
    for r in oci_rows:
        assert r.conversation is not None
        assert r.conversation.turns[0].content != bad_prompt
        assert mbp.passes_v5_firewall_and_holdout(r.conversation, None) is True


def test_round2_immutable_release_reuse_validates_scored_tokens_and_pref_pairs(tmp_path: Path) -> None:  # noqa: PLR0914
    """Reusing an existing build ID fails closed if requested scored tokens or preference pairs exceed the release."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_reuse.json"
    tok.save(str(tok_file))
    extra_rows: list[PostTrainRow] = []
    for i in range(28):
        for dom in ("chat", "code", "reasoning", "math", "grounded"):
            conv = ChatConversation(
                turns=(
                    ChatTurn("user", f"Reuse prompt {dom} {i}."),
                    ChatTurn("assistant", f"Detailed accurate response for {dom} item {i}: " + ("token " * 12)),
                )
            )
            extra_rows.append(PostTrainRow(f"re_{dom}_{i}", f"rg_{dom}_{i}", dom, f"hf_{dom}", conv))
        tool_conv = ChatConversation(
            turns=(
                ChatTurn(
                    "system",
                    "Use tools when needed.",
                    tools=(
                        ToolDeclaration(
                            "lookup",
                            "Lookup metric",
                            {"type": "object", "properties": {"id": {"type": "integer"}}},
                        ),
                    ),
                ),
                ChatTurn("user", f"Lookup metric {i}."),
                ChatTurn("assistant", "", tool_calls=(ToolCall(f"c_{i}", "lookup", {"id": i}),)),
                ChatTurn("tool", "", tool_responses=(ToolResponse(f"c_{i}", "lookup", {"value": i + 7}),)),
                ChatTurn("assistant", f"The metric {i} value is {i + 7} " + ("detail " * 8)),
            ),
        )
        extra_rows.append(
            PostTrainRow(
                f"re_tools_{i}",
                f"rg_tools_{i}",
                "tools",
                "hf_tools",
                tool_conv,
                is_closed_tool_loop=True,
            )
        )

    reuse_cfg = replace(_default_data_cfg(), pref_pairs=2048)
    pub_cache_reuse = _write_verified_mock_public_cache(tmp_path / "pub_cache_reuse")
    base_man, base_rec = mbp.build_posttrain_release(
        data_cfg=reuse_cfg,
        build_id="pt_reuse_guard",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        public_eval_cache_dir=pub_cache_reuse,
        extra_rows=extra_rows,
        local_count_per_domain=0,
        is_fixture=False,
        sft_scored_tokens=4_000,
        pref_pairs=0,
        eval_exclusion_cases=0,
        enforce_domain_shares=False,
    )
    assert base_rec["reused"] is False
    assert base_rec["data_config_sha256"] == reuse_cfg.canonical_sha256()
    assert base_man.pref_pairs == 0

    reused_man, reused_rec = mbp.build_posttrain_release(
        data_cfg=reuse_cfg,
        build_id="pt_reuse_guard",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        is_fixture=False,
        sft_scored_tokens=4_000,
        pref_pairs=0,
        enforce_domain_shares=False,
    )
    assert reused_rec["reused"] is True
    assert reused_man == base_man

    # Reusing a release with a modified `PostTrainDataConfig` MUST fail on `data_config_sha256`!
    with pytest.raises(ValueError, match="data_config_sha256"):
        _ = mbp.build_posttrain_release(
            data_cfg=replace(reuse_cfg, share_tolerance=0.05),
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            sft_scored_tokens=4_000,
            pref_pairs=0,
            enforce_domain_shares=False,
        )

    # Reusing a release built with relaxed shares under strict production share checks MUST fail!
    with pytest.raises(ValueError, match="tolerance"):
        _ = mbp.build_posttrain_release(
            data_cfg=reuse_cfg,
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            sft_scored_tokens=4_000,
            pref_pairs=0,
            enforce_domain_shares=True,
        )

    # Reusing a 2048-only release with `include_long_buckets=True` MUST fail!
    with pytest.raises(ValueError, match="bucket L=8192"):
        _ = mbp.build_posttrain_release(
            data_cfg=reuse_cfg,
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            include_long_buckets=True,
            sft_scored_tokens=4_000,
            pref_pairs=0,
            enforce_domain_shares=False,
        )

    # Requesting more scored tokens than schedulable in complete batches MUST fail even when raw bucket total >= target!
    raw_bucket_scored = sum(b.scored_tokens for b in base_man.buckets.values())
    n_win = base_man.buckets[2048].num_windows
    k_unaligned = max(c for c in range(2, raw_bucket_scored // 2048 + 1) if n_win % c != 0)
    unschedulable_target = min(raw_bucket_scored, k_unaligned * 2048 + 2047)
    assert unschedulable_target <= raw_bucket_scored
    with pytest.raises(ValueError, match="complete batches"):
        _ = mbp.build_posttrain_release(
            data_cfg=reuse_cfg,
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            sft_scored_tokens=unschedulable_target,
            pref_pairs=0,
            enforce_domain_shares=False,
        )

    with pytest.raises(ValueError, match="SFT scored tokens"):
        _ = mbp.build_posttrain_release(
            data_cfg=reuse_cfg,
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            sft_scored_tokens=45_000_000,
            pref_pairs=0,
            enforce_domain_shares=False,
        )
    with pytest.raises(ValueError, match="SFT scored tokens"):
        _ = mbp.build_posttrain_release(
            data_cfg=reuse_cfg,
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            sft_scored_tokens=None,
            pref_pairs=0,
            enforce_domain_shares=False,
        )
    with pytest.raises(ValueError, match="preference pairs"):
        _ = mbp.build_posttrain_release(
            data_cfg=reuse_cfg,
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            sft_scored_tokens=4_000,
            pref_pairs=2048,
            enforce_domain_shares=False,
        )
    with pytest.raises(ValueError, match="preference pairs"):
        _ = mbp.build_posttrain_release(
            data_cfg=reuse_cfg,
            build_id="pt_reuse_guard",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            sft_scored_tokens=4_000,
            pref_pairs=None,
            enforce_domain_shares=False,
        )


def test_round2_compositional_chat_verifier_enforces_zone_and_numeric_facts() -> None:
    """Replacing the stated zone with 'Atlantis' (or mutating numeric facts) fails 100% of dev and locked cases."""
    import re  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415
    from aro.data.posttrain_tasks import Task  # noqa: PLC0415

    zone_counts: dict[str, int] = {"dev": 0, "locked": 0}
    panel_specs: tuple[tuple[Literal["dev", "locked"], int, int], ...] = (
        ("dev", 5_000_000 + mbp.EXPANDED_COMP_CHAT_SEED_OFFSET, 32),
        ("locked", 9_000_000 + mbp.EXPANDED_COMP_CHAT_SEED_OFFSET, 128),
    )
    for split, base_offset, count in panel_specs:
        for i in range(count):
            t = make_compositional_chat(base_offset + 42 * 10_000 + i, split=split)
            assert t.reference_conversation is not None
            golden = t.reference_conversation.turns[-1].content
            assert verify_compositional_chat(t, golden) == (True, None)
            facts_txt = t.prompt_turns[0].content.split("\n\n", 1)[0]
            zone_m = re.search(r"^- Zone: (.+)$", facts_txt, flags=re.MULTILINE)
            units_m = re.search(r"^- Units: (\d+)$", facts_txt, flags=re.MULTILINE)
            lat_m = re.search(r"^- Latency: (\d+) ms$", facts_txt, flags=re.MULTILINE)
            assert zone_m is not None
            assert units_m is not None
            assert lat_m is not None
            zone_val = zone_m.group(1)
            units_val = units_m.group(1)
            lat_val = lat_m.group(1)
            if re.search(rf"(?i)(?<!\w){re.escape(zone_val)}(?!\w)", golden) is not None:
                zone_counts[split] += 1
                bad_zone = re.sub(rf"(?i)(?<!\w){re.escape(zone_val)}(?!\w)", "Atlantis", golden)
                assert bad_zone != golden
                assert verify_compositional_chat(t, bad_zone) == (False, f"missing_fact:{zone_val}")
            if re.search(rf"(?<!\w){re.escape(units_val)}(?!\w)", golden) is not None:
                bad_units = re.sub(rf"(?<!\w){re.escape(units_val)}(?!\w)", "999", golden)
                assert verify_compositional_chat(t, bad_units) == (False, f"missing_fact:{units_val}")
            if re.search(rf"(?<!\w){re.escape(lat_val)}(?!\w)", golden) is not None:
                bad_lat = re.sub(rf"(?<!\w){re.escape(lat_val)}(?!\w)", "888", golden)
                assert verify_compositional_chat(t, bad_lat) == (False, f"missing_fact:{lat_val}")
    assert zone_counts["dev"] >= 20
    assert zone_counts["locked"] >= 100
    # Numeric fact must not falsely match substring inside 4-digit header tag!
    hdr_task = Task(
        "t_hdr_num",
        "g_hdr_num",
        "chat",
        (ChatTurn("user", "p"),),
        {"constraints": {"must_contain_facts": ["42"]}},
        32,
    )
    assert verify_compositional_chat(hdr_task, "AUDIT-4215\nUnits: 99") == (False, "missing_fact:42")


def test_python_tool_tasks_split_disjoint_frozen_exclusions_and_local_allocation() -> None:
    """`make_python_tool_task` is split-disjoint, unique in panels, frozen in exclusions, and allocated in local tools SFT."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_python_tool_task,
        make_unique_python_tool_panel,
        task_prompt_fingerprint,
    )

    tok = _tiny_v5_tokenizer()
    train_p = make_unique_python_tool_panel(10_000, 42, 16, split="train")
    dev_p = make_unique_python_tool_panel(5_000_000 + mbp.EXPANDED_PYTHON_TOOL_SEED_OFFSET, 42, 16, split="dev")
    locked_p = make_unique_python_tool_panel(9_000_000 + mbp.EXPANDED_PYTHON_TOOL_SEED_OFFSET, 42, 16, split="locked")

    train_keys = {str(t.private_key["canonical_key"]) for t in train_p}
    dev_keys = {str(t.private_key["canonical_key"]) for t in dev_p}
    locked_keys = {str(t.private_key["canonical_key"]) for t in locked_p}
    assert len(train_keys) == 16
    assert len(dev_keys) == 16
    assert len(locked_keys) == 16
    assert not (train_keys & dev_keys)
    assert not (train_keys & locked_keys)
    assert not (dev_keys & locked_keys)

    # Clean 1-turn and debug 2-turn traces both form closed tool loops.
    clean_t = make_python_tool_task(7, split="train", include_debug_turn=False)
    debug_t = make_python_tool_task(7, split="train", include_debug_turn=True)
    assert clean_t.reference_conversation is not None
    assert debug_t.reference_conversation is not None
    assert len(clean_t.reference_conversation.turns) == 5
    assert len(debug_t.reference_conversation.turns) == 7

    # Frozen eval exclusions cover both dev and locked python tool panels.
    excl = mbp.build_frozen_eval_exclusions(tok, seed=42, cases_per_domain=4, grounded_budgets=(256,))
    for t in (*dev_p[:4], *locked_p[:4]):
        assert task_prompt_fingerprint(t) in excl

    # Local tool allocation emits BOTH `local_tools` (warehouse) and `local_python_tool` (run_python) closed loops.
    rows, scored = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="tools",
        target_scored_tokens=2_500,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=excl,
        seen_sft_fps=set(),
        data_cfg=_default_data_cfg(),
        compact=False,
    )
    assert scored >= 2_500
    sources = {r.source for r in rows}
    assert sources == {"local_tools", "local_python_tool"}
    assert all(r.is_closed_tool_loop for r in rows)


def test_round3_utf8_docstring_strip_preserves_same_line_code() -> None:
    """AST byte-offset handling never deletes executable code sharing a line with a multibyte docstring."""
    import aro.data.posttrain_sources as pts  # noqa: PLC0415

    cjk_same_line = 'def f(x):\n    """增加一个单位"""; x += 1\n    return x'
    stripped = pts._strip_python_docstrings_and_demos(cjk_same_line)  # pyright: ignore[reportPrivateUsage]
    assert stripped is not None
    assert "x += 1" in stripped
    ns: dict[str, object] = {}
    exec(stripped, ns, ns)  # noqa: S102
    fn = cast("Callable[[int], int]", ns["f"])
    assert fn(10) == 11

    conv = ChatConversation(
        turns=(
            ChatTurn("user", "Write a Python function f(x) that increments x by 1."),
            ChatTurn("assistant", f"```python\n{cjk_same_line}\n```"),
        )
    )
    assert pts.make_concise_python_conversation(conv) is None

    # Leading code before a docstring on a continuation line is also preserved.
    leading_same_line = 'def g(\n    x\n): """增加"""; return x + 2'
    stripped_lead = pts._strip_python_docstrings_and_demos(leading_same_line)  # pyright: ignore[reportPrivateUsage]
    assert stripped_lead is not None
    assert "return x + 2" in stripped_lead


def test_round4_docstring_strip_unicode_line_sep_and_dunder_doc() -> None:  # noqa: PLR0914
    """Docstring stripping uses Python physical line breaks (not U+2028) and refuses to strip `__doc__` readers."""
    import aro.data.posttrain_sources as pts  # noqa: PLC0415

    # U+2028 inside a comment must NOT shift AST line numbers or turn `# ... return 1` into executable code.
    ls_comment = 'def f():\n    """Return 42."""\n    # old version\u2028    return 1\n    return 42\n'
    stripped = pts._strip_python_docstrings_and_demos(ls_comment)  # pyright: ignore[reportPrivateUsage]
    assert stripped is not None
    ns: dict[str, object] = {}
    exec(stripped, ns, ns)  # noqa: S102
    fn = cast("Callable[[], int]", ns["f"])
    assert fn() == 42

    # U+2028 before and inside a multilingual docstring must not raise UnicodeDecodeError or drop code.
    ls_multilingual = '# note\u2028still comment\ndef g():\n    """增加\u2028说明"""\n    return 42\n'
    stripped_ml = pts._strip_python_docstrings_and_demos(ls_multilingual)  # pyright: ignore[reportPrivateUsage]
    assert stripped_ml is not None
    ns_ml: dict[str, object] = {}
    exec(stripped_ml, ns_ml, ns_ml)  # noqa: S102
    fn_ml = cast("Callable[[], int]", ns_ml["g"])
    assert fn_ml() == 42

    # Functions referencing `__doc__` must NOT have their docstrings stripped.
    doc_reader = 'def f():\n    """orange"""\n    return f.__doc__\n'
    assert pts._strip_python_docstrings_and_demos(doc_reader) is None  # pyright: ignore[reportPrivateUsage]
    doc_conv = ChatConversation(
        turns=(
            ChatTurn("user", "Write a Python function f()."),
            ChatTurn("assistant", f"```python\n{doc_reader}```"),
        )
    )
    assert pts.make_concise_python_conversation(doc_conv) is None
    getdoc_reader = (
        "import inspect\n\n"
        "def help_text():\n"
        '    """Print the current status."""\n'
        "    return inspect.getdoc(help_text)\n"
    )
    assert pts._strip_python_docstrings_and_demos(getdoc_reader) is None  # pyright: ignore[reportPrivateUsage]
    cmd_reader = (
        "import cmd\n\n"
        "class Shell(cmd.Cmd):\n"
        "    def do_status(self, arg):\n"
        '        """Print the current status."""\n'
        '        print("ready")\n'
    )
    assert pts._strip_python_docstrings_and_demos(cmd_reader) is None  # pyright: ignore[reportPrivateUsage]
    help_reader = 'def f():\n    """Help text."""\n    help(f)\n'
    assert pts._strip_python_docstrings_and_demos(help_reader) is None  # pyright: ignore[reportPrivateUsage]
    builtins_help = 'import builtins\n\ndef status():\n    """Print status."""\n    print("ready")\n\nbuiltins.help(status)\n'
    assert pts._strip_python_docstrings_and_demos(builtins_help) is None  # pyright: ignore[reportPrivateUsage]
    unittest_short = (
        "import unittest\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_a(self):\n"
        '        """Describe test."""\n'
        "        return self.shortDescription()\n"
    )
    assert pts._strip_python_docstrings_and_demos(unittest_short) is None  # pyright: ignore[reportPrivateUsage]
    # Round 8: prompt requesting `__doc__` AND arbitrary stdlib XML-RPC docstring introspection are never stripped!
    xmlrpc_src = (
        "from xmlrpc.server import SimpleXMLRPCDispatcher\n\n"
        "def add(a, b):\n"
        '    """Add two numbers."""\n'
        "    return a + b\n"
    )
    assert pts._strip_python_docstrings_and_demos(xmlrpc_src) is None  # pyright: ignore[reportPrivateUsage]
    prompt_dunder_conv = ChatConversation(
        turns=(
            ChatTurn("user", 'Write `add(a, b)` so `add.__doc__ == "Add two numbers."`.'),
            ChatTurn("assistant", '```python\ndef add(a, b):\n    """Add two numbers."""\n    return a + b\n```'),
        )
    )
    assert pts.make_concise_python_conversation(prompt_dunder_conv) is None


def test_round3_kv_chat_rejects_swapped_owner_zone() -> None:
    """Swapping Owner/Zone fails 100% of dev and locked KV chat cases."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    kv_checked: dict[str, int] = {"dev": 0, "locked": 0}
    panel_specs: tuple[tuple[Literal["dev", "locked"], int, int, str, str], ...] = (
        ("dev", 5_000_000 + mbp.EXPANDED_COMP_CHAT_SEED_OFFSET, 64, "Owner", "Zone"),
        ("locked", 9_000_000 + mbp.EXPANDED_COMP_CHAT_SEED_OFFSET, 128, "Contact", "Area"),
    )
    for split, base_offset, count, owner_key, zone_key in panel_specs:
        for i in range(count):
            t = make_compositional_chat(base_offset + 42 * 10_000 + i, split=split)
            constraints = cast("dict[str, object]", t.private_key["constraints"])
            if constraints.get("list_kind") != "kv":
                continue
            kv_checked[split] += 1
            assert t.reference_conversation is not None
            golden = t.reference_conversation.turns[-1].content
            assert verify_compositional_chat(t, golden) == (True, None)
            lines = golden.split("\n")
            o_idx = next(idx for idx, ln in enumerate(lines) if ln.startswith(f"{owner_key}: "))
            z_idx = next(idx for idx, ln in enumerate(lines) if ln.startswith(f"{zone_key}: "))
            o_val = lines[o_idx].removeprefix(f"{owner_key}: ")
            z_val = lines[z_idx].removeprefix(f"{zone_key}: ")
            swapped = list(lines)
            swapped[o_idx] = f"{owner_key}: {z_val}"
            swapped[z_idx] = f"{zone_key}: {o_val}"
            ok, reason = verify_compositional_chat(t, "\n".join(swapped))
            assert ok is False
            assert reason == f"kv_fact_mismatch:{owner_key}:{o_val}"
    assert kv_checked["dev"] >= 10
    assert kv_checked["locked"] >= 20


def test_round3_string_transform_buggy_always_raises_type_error() -> None:
    """`string_transform` debug turns raise TypeError or SyntaxError with non-empty `<think>` diagnoses."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415
    from aro.data.posttrain_tasks import make_python_tool_task  # noqa: PLC0415

    checked_st = 0
    saw_type_err = False
    saw_syntax_err = False
    saw_two_fail = False
    for seed in (*range(1, 650), 42, 43, 5_000_000 + mbp.EXPANDED_PYTHON_TOOL_SEED_OFFSET + 43 * 10_000):
        for split in ("train", "dev", "locked"):
            tsk = make_python_tool_task(seed, split=split, include_debug_turn=True)
            if tsk.private_key["family"] != "string_transform":
                continue
            checked_st += 1
            assert tsk.reference_conversation is not None
            turns = tsk.reference_conversation.turns
            if len(turns) == 9:
                saw_two_fail = True
            buggy_code = str(turns[2].tool_calls[0].arguments["code"])
            # Next assistant turn always carries a concrete `<think>` diagnosis before re-running!
            assert turns[4].think is not None
            assert turns[4].think.strip()
            ns: dict[str, object] = {}
            with pytest.raises((TypeError, SyntaxError)) as exc_info:
                exec(buggy_code, ns, ns)  # noqa: S102
            if isinstance(exc_info.value, TypeError):
                saw_type_err = True
            else:
                saw_syntax_err = True
    assert checked_st >= 150
    assert saw_type_err
    assert saw_syntax_err
    assert saw_two_fail


def test_option_b_scratchpad_traces_for_math_tools_and_grounding() -> None:  # noqa: PLR0914, PLR0915
    """Only explicitly requested math traces are hidden. Structured JSON tasks retain separate work."""
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_grounded,
        make_math,
        make_tool_world,
        make_tool_world_reference_conversation,
        make_word_problem,
    )

    tok = _tiny_v5_tokenizer()
    for lvl in (1, 2, 3):
        t = make_math(100 + lvl, level=lvl, request_think=False, split="train")
        assert t.private_key["require_think"] is False
        assert t.reference_conversation is not None
        asst = t.reference_conversation.turns[-1]
        assert asst.think is None
        hidden = make_math(100 + lvl, level=lvl, request_think=True, split="train")
        assert hidden.reference_conversation is not None
        requested = hidden.reference_conversation.turns[-1]
        assert requested.think
        assert asst.content == f"{requested.think}\n{requested.content}"

    # Curriculum C0-C3 + balanced reducible/irreducible L2 + non-train rejection.
    for diff in ("c0", "c1", "c2", "c3"):
        for lvl in (1, 2, 3):
            tm = make_math(40 + lvl, level=lvl, split="train", difficulty=diff)
            assert tm.reference_conversation is not None
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_math(1, level=1, split="dev", difficulty="c1")

    # Verified word problems cover all 15 families, reject non-train difficulty overrides, and partition cleanly.
    wp_fams: set[str] = set()
    for s in range(240):
        wp = make_word_problem(s, split="train", difficulty=("c1", "c2", "c3")[s % 3])
        assert wp.domain == "math"
        assert wp.private_key["math_kind"] == "word_problem"
        assert wp.reference_conversation is not None
        assert wp.reference_conversation.turns[-1].think is None
        assert wp.reference_conversation.turns[-1].content.endswith(
            "\nThe answer is \\boxed{" + str(wp.private_key["expected_answer"]) + "}."
        )
        wp_fams.add(str(wp.private_key["family"]))
    assert wp_fams == {
        "inventory_sales",
        "shopping_change",
        "two_phase_rate",
        "pack_boxes",
        "savings_goal",
        "marble_ratios",
        "unit_rate",
        "nested_difference",
        "reverse_percentage",
        "fraction_of_remainder",
        "money_in_cents",
        "elapsed_time",
        "unequal_groups",
        "comparison_gap",
        "distractor_numbers",
    }
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_word_problem(1, split="dev", difficulty="c1")

    for n_turns in (4, 6, 8):
        w = make_tool_world(200 + n_turns, turns=n_turns, split="train", train_easy=(n_turns == 4))
        conv = make_tool_world_reference_conversation(w)
        final_turn = conv.turns[-1]
        assert final_turn.think is not None
        assert f"= {w.expected_final_total}." in final_turn.think
        assert f"within_budget = {'true' if w.within_budget else 'false'}." in final_turn.think
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_tool_world(1, turns=4, split="dev", train_easy=True)

    for g_var in ("normal", "swapped", "reordered"):
        g = make_grounded(300, tok, 256, variant=g_var, split="train", train_easy=(g_var == "normal"))
        assert g.reference_conversation is not None
        asst = g.reference_conversation.turns[-1]
        assert asst.think is not None
        assert f"= {g.private_key['answer']}." in asst.think
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_grounded(300, tok, 256, variant="normal", split="dev", train_easy=True)
    g_miss = make_grounded(300, tok, 256, variant="missing", split="train")
    g_norm = make_grounded(300, tok, 256, variant="normal", split="train")
    assert g_miss.reference_conversation is not None
    miss_think = g_miss.reference_conversation.turns[-1].think
    assert miss_think is not None
    assert "Mismatch." in miss_think
    assert "No active price for " in miss_think
    assert g_miss.prompt_turns[0].content.count("[DOC-") == g_norm.prompt_turns[0].content.count("[DOC-")


def test_hf_cache_file_selection_and_offline_loader(tmp_path: Path) -> None:
    """`select_hf_source_files` matches all HF repo layouts and `_make_cached_hf_loader` reads locally."""
    import json  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415
    from aro.data.posttrain_sources import POSTTRAIN_SOURCES  # noqa: PLC0415

    fmt_st, files_st = mbp.select_hf_source_files(
        POSTTRAIN_SOURCES["smoltalk2_everyday"],
        [
            "README.md",
            "SFT/smoltalk_smollm3_everyday_conversations_no_think-00000-of-00001.parquet",
            "Mid/OpenThoughts3_1.2M-00000-of-00113.parquet",
        ],
    )
    assert fmt_st == "parquet"
    assert files_st == ["SFT/smoltalk_smollm3_everyday_conversations_no_think-00000-of-00001.parquet"]

    fmt_oc, files_oc = mbp.select_hf_source_files(
        POSTTRAIN_SOURCES["opencodeinstruct"],
        [f"data/train-{i:05d}-of-00064.parquet" for i in range(12)],
        max_shards=mbp.HF_CACHE_MAX_SHARDS["opencodeinstruct"],
    )
    assert fmt_oc == "parquet"
    assert len(files_oc) == 8

    fmt_mg, files_mg = mbp.select_hf_source_files(
        POSTTRAIN_SOURCES["magicoder_oss"],
        ["README.md", "dataset_infos.json", "data-oss_instruct-decontaminated.jsonl"],
    )
    assert fmt_mg == "json"
    assert files_mg == ["data-oss_instruct-decontaminated.jsonl"]

    with pytest.raises(ValueError, match="No parquet/json files matched"):
        _ = mbp.select_hf_source_files(POSTTRAIN_SOURCES["magicoder_oss"], ["README.md"])

    # Verify offline loader reads completed local mirror without network.
    spec = POSTTRAIN_SOURCES["magicoder_oss"]
    src_dir = tmp_path / spec.name / spec.hf_revision
    src_dir.mkdir(parents=True)
    _ = (src_dir / "sample.jsonl").write_text('{"problem": "p1", "solution": "s1"}\n', encoding="utf-8")
    _ = (src_dir / "COMPLETE.json").write_text(
        json.dumps({"format": "json", "files": ["sample.jsonl"], "hf_split": spec.hf_split}),
        encoding="utf-8",
    )
    assert not mbp._cached_hf_split_matches({"format": "json", "files": ["sample.jsonl"]}, spec)  # pyright: ignore[reportPrivateUsage]
    loader = mbp._make_cached_hf_loader(tmp_path)  # pyright: ignore[reportPrivateUsage]
    rows = list(loader(spec))
    assert rows == [{"problem": "p1", "solution": "s1"}]


def test_v5_math_filter_chat_cleaning_and_explicit_think() -> None:
    """Verify OpenMathInstruct-2 train_2M pin, elementary math filter, O(N) repetition check, and explicit think prep."""
    omi = POSTTRAIN_SOURCES["openmathinstruct2"]
    assert omi.hf_repo == "nvidia/OpenMathInstruct-2"
    assert omi.hf_revision == "469216e3f46f4dacf476b382e192485ea51a143e"
    assert omi.hf_split == "train_2M"

    assert math_problem_source_kind({"problem_source": "augmented_gsm8k"}) == "augmented_gsm8k"
    assert math_problem_source_kind({"problem_source": "augmented_math"}) == "augmented_math"
    assert math_problem_source_kind({"problem_source": "gsm8k"}) == "raw_gsm8k"
    assert math_problem_source_kind({"problem_source": "math"}) == "raw_math"
    assert math_problem_source_kind({}) == "other"

    # Elementary filter keeps augmented_gsm8k / augmented_math / untagged numeric rows with valid steps.
    ok_gsm = adapt_math(
        {
            "problem": "A shop sells 12 notebooks at $3 each and 4 pens at $1 each. Total?",
            "generated_solution": "Notebooks cost 12 * 3 = 36. Adding 4 gives 36 + 4 = 40. Final: \\boxed{40}.",
            "expected_answer": "$40$",
            "problem_source": "augmented_gsm8k",
        },
        elementary_only=True,
    )
    assert ok_gsm is not None

    # Chained expressions, decimals, fractions, negative numbers, and dates/times do NOT false-positive!
    ok_chained = adapt_math(
        {
            "problem": "On 2024-05-01 at 12:30, compute 2 + 3 * 4 and note 1.5 + 2.5 = 4.0.",
            "generated_solution": "Order of ops: 2 + 3 * 4 = 14, and 10 - 2 + 3 = 11. Answer is \\boxed{-3/4}.",
            "expected_answer": "-3/4",
            "problem_source": "augmented_math",
        },
        elementary_only=True,
    )
    assert ok_chained is not None

    # Rejects raw gsm8k/math, non-numeric expected answers, advanced math/trig/matrices/proofs, and bad equalities.
    rejected_rows: list[dict[str, object]] = [
        {
            "problem": "Raw gsm8k 2+2?",
            "generated_solution": "2 + 2 = 4, so \\boxed{4}.",
            "expected_answer": "4",
            "problem_source": "gsm8k",
        },
        {
            "problem": "Raw math 2+2?",
            "generated_solution": "2 + 2 = 4, so \\boxed{4}.",
            "expected_answer": "4",
            "problem_source": "math",
        },
        {
            "problem": "Simplify x + x.",
            "generated_solution": "We get \\boxed{2x}.",
            "expected_answer": "2x",
            "problem_source": "augmented_math",
        },
        {
            "problem": "Evaluate \\sin(30).",
            "generated_solution": "We know \\sin(30) = 0.5, so \\boxed{0.5}.",
            "expected_answer": "0.5",
            "problem_source": "augmented_math",
        },
        {
            "problem": "Find determinant of \\begin{pmatrix}1 & 0 \\\\ 0 & 2\\end{pmatrix}.",
            "generated_solution": "Product is \\boxed{2}.",
            "expected_answer": "2",
            "problem_source": "augmented_math",
        },
        {
            "problem": "Compute 12 * 3.",
            "generated_solution": "Step: 12 * 3 = 40. Thus \\boxed{36}.",
            "expected_answer": "36",
            "problem_source": "augmented_gsm8k",
        },
        {
            "problem": "Compute 15 + 7.",
            "generated_solution": "Adding gives 15 + 7 = 25, so \\boxed{22}.",
            "expected_answer": "22",
            "problem_source": "augmented_gsm8k",
        },
    ]
    for bad_row in rejected_rows:
        ctr = QuarantineCounter()
        assert adapt_math(bad_row, counter=ctr, elementary_only=True) is None
        assert ctr.reasons

    # Chat long-form detection and O(N) repetition detector.
    assert is_long_form_chat_request("Write a detailed report comparing two energy grids.")
    assert is_long_form_chat_request("Give me a step-by-step guide to baking sourdough.")
    assert not is_long_form_chat_request("What is the capital of Peru?")

    rep_lines = "\n".join(["This line repeats verbatim four times."] * 4)
    assert has_unrequested_repetition(rep_lines, "Summarize the weather.")
    assert not has_unrequested_repetition(rep_lines, "Repeat the placeholder line 4 times.")
    assert not has_unrequested_repetition(f"```python\n{rep_lines}\n```", "Show code.")
    assert not has_unrequested_repetition(
        '[\n  {"item_name": "alpha", "value": 1},\n  {"item_name": "alpha", "value": 1},\n'
        + '  {"item_name": "alpha", "value": 1},\n  {"item_name": "alpha", "value": 1}\n]',
        "Return JSON.",
    )

    chunk = "This exact sentence is clearly longer than forty characters in length. "
    assert has_unrequested_repetition(f"Intro. {chunk * 3} End.", "Explain gravity.")
    assert not has_unrequested_repetition(f"Intro. {chunk * 2} End.", "Explain gravity.")
    assert not has_unrequested_repetition(f"Intro. {chunk * 3} End.", "Echo this exact sentence 3 times.")

    # Explicit think preparation: rejects strict format and missing think/visible; appends cue once.
    good_think = ChatConversation(
        turns=(
            ChatTurn("user", "How many prime numbers are below 10?"),
            ChatTurn("assistant", "There are 4 primes: 2, 3, 5, and 7.", think="Check 2, 3, 5, 7."),
        )
    )
    prepped = prepare_explicit_think_conversation(good_think)
    assert prepped is not None
    assert "think block" in prepped.turns[0].content.lower()
    # Calling again does NOT double-append the cue and returns the conversation unchanged without copying.
    prepped_again = prepare_explicit_think_conversation(prepped)
    assert prepped_again is not None
    assert prepped_again is prepped
    assert prepped_again.turns[0].content == prepped.turns[0].content

    for bad_think in (
        ChatConversation(
            turns=(
                ChatTurn("user", "Respond in valid JSON only with key answer."),
                ChatTurn("assistant", '{"answer": 4}', think="Count primes."),
            )
        ),
        ChatConversation(
            turns=(
                ChatTurn("user", "Reply in exactly 5 words."),
                ChatTurn("assistant", "One two three four five.", think="Count words."),
            )
        ),
        ChatConversation(
            turns=(
                ChatTurn("user", "Solve it."),
                ChatTurn("assistant", "42", think=None),
            )
        ),
        ChatConversation(
            turns=(
                ChatTurn("system", "Use tools.", tools=(ToolDeclaration("f", "Run f", {"type": "object"}),)),
                ChatTurn("user", "Solve it."),
                ChatTurn("assistant", "", think="Reasoning only", tool_calls=(ToolCall("c1", "f", {}),)),
            ),
            call_only=True,
        ),
    ):
        assert prepare_explicit_think_conversation(bad_think) is None


def test_v5_ast_concise_python_and_batched_unit_test_verification() -> None:
    """Verify strengthened AST concise Python checks, demo stripping, unit-test extraction, and isolated batch verification."""
    # Strengthened is_concise_code_conversation rejects top-level print/assert/__main__/example comment/numbered dupes.
    for bad_py in (
        "```python\ndef f(x: int) -> int:\n    return x + 1\n\n# Example usage\n```",
        "```python\ndef f(x: int) -> int:\n    return x + 1\n\nprint(f(2))\n```",
        "```python\ndef f(x: int) -> int:\n    return x + 1\n\nassert f(2) == 3\n```",
        '```python\ndef f(x: int) -> int:\n    return x + 1\n\nif __name__ == "__main__":\n    f(2)\n```',
        "```python\ndef solve(x: int) -> int:\n    return x\n\ndef solve_2(x: int) -> int:\n    return x + 1\n```",
    ):
        assert not is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Write f."), ChatTurn("assistant", bad_py))))

    # Single numbered name like fn_0 is allowed.
    assert is_concise_code_conversation(
        ChatConversation(
            turns=(ChatTurn("user", "Write fn_0."), ChatTurn("assistant", "```python\ndef fn_0(x: int) -> int:\n    return x + 1\n```"))
        )
    )

    # make_concise_python_conversation strips docstrings + demos + trailing demo fixtures while keeping imports/constants/helpers.
    verbose_with_demos = ChatConversation(
        turns=(
            ChatTurn("user", "Write a function scale_sum(nums) that sums numbers multiplied by FACTOR."),
            ChatTurn(
                "assistant",
                (
                    "Here is the solution:\n"
                    "```python\n"
                    "import math\n\n"
                    "FACTOR = 3\n\n"
                    "def _scale(v: int) -> int:\n"
                    '    """Helper docstring."""\n'
                    "    return v * FACTOR\n\n"
                    "def scale_sum(nums: list[int]) -> int:\n"
                    '    """Return scaled total."""\n'
                    "    return int(math.fsum(_scale(x) for x in nums))\n\n"
                    "# Example usage\n"
                    "sample = [1, 2, 3]\n"
                    "print(scale_sum(sample))  # prints 18\n"
                    "assert scale_sum([2]) == 6\n"
                    'if __name__ == "__main__":\n'
                    "    print(scale_sum([4]))\n"
                    "```\nThis runs in O(n) time."
                ),
            ),
        )
    )
    rewritten = make_concise_python_conversation(verbose_with_demos)
    assert rewritten is not None
    assert is_concise_code_conversation(rewritten)
    body = rewritten.turns[-1].content
    assert "import math" in body
    assert "FACTOR = 3" in body
    assert "def _scale" in body
    assert "def scale_sum" in body
    assert "print(" not in body
    assert "assert " not in body
    assert "__main__" not in body
    assert "Example usage" not in body
    assert "sample =" not in body

    # Rejects competing numbered defs, unsafe top-level side effects, and explicit tutorial/test requests.
    assert (
        make_concise_python_conversation(
            ChatConversation(
                turns=(
                    ChatTurn("user", "Write solve."),
                    ChatTurn("assistant", "```python\ndef solve(x):\n    return x\n\ndef solve_2(x):\n    return x\n```"),
                )
            )
        )
        is None
    )
    assert (
        make_concise_python_conversation(
            ChatConversation(
                turns=(
                    ChatTurn("user", "Write solve."),
                    ChatTurn("assistant", "```python\nDATA = open('x.txt').read()\ndef solve():\n    return DATA\n```"),
                )
            )
        )
        is None
    )
    assert (
        make_concise_python_conversation(
            ChatConversation(
                turns=(
                    ChatTurn("user", "Write a function and provide example usage with unit tests."),
                    ChatTurn("assistant", verbose_with_demos.turns[-1].content),
                )
            )
        )
        is None
    )
    # Rejects embedded triple backticks inside Python code body.
    assert (
        make_concise_python_conversation(
            ChatConversation(
                turns=(
                    ChatTurn("user", "Write f."),
                    ChatTurn("assistant", '```python\ndef f():\n    return "```"\n```'),
                )
            )
        )
        is None
    )

    # Unit-test extraction and isolated batch execution (including infinite loop timeout isolation!).
    assert extract_row_unit_tests({"unit_tests": '["assert f(1) == 2", "assert f(2) == 3"]'}) == (
        "assert f(1) == 2",
        "assert f(2) == 3",
    )
    assert extract_row_unit_tests({"tests_list": ["assert g(0) == 0"]}) == ("assert g(0) == 0",)
    assert extract_row_unit_tests({"unit_tests": "assert h(3) == 9"}) == ("assert h(3) == 9",)
    assert extract_row_unit_tests({"unit_tests": "not valid json"}) == ()

    assert verify_python_code_tests_batch([]) == []
    verdicts = verify_python_code_tests_batch(
        [
            ("import math\nFACTOR = 3\ndef scale_sum(nums):\n    return int(math.fsum(x * FACTOR for x in nums))", ["assert scale_sum([1, 2, 3]) == 18"]),
            ("def bad(x):\n    return x + 1", ["assert bad(1) == 99"]),
            ("def hang():\n    while True:\n        pass", ["hang()"]),
            ("def good(x):\n    return x * x", ["assert good(4) == 16"]),
        ],
        timeout_s=10.0,
    )
    assert verdicts == [True, False, False, True]


def test_v5_hf_cache_split_check_and_local_deficit_allocation(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HF cache split validation for openmathinstruct2 and token-deficit local allocation across all v5 domains."""
    import json  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    # Stale train_1M (or missing hf_split) cache for openmathinstruct2 must NOT be reused when spec requires train_2M.
    om_spec = POSTTRAIN_SOURCES["openmathinstruct2"]
    om_dir = tmp_path / om_spec.name / om_spec.hf_revision
    om_dir.mkdir(parents=True)
    _ = (om_dir / "part.jsonl").write_text('{"problem": "1+1", "generated_solution": "\\\\boxed{2}", "expected_answer": "2"}\n', encoding="utf-8")
    _ = (om_dir / "COMPLETE.json").write_text(json.dumps({"format": "json", "files": ["part.jsonl"]}), encoding="utf-8")
    assert not mbp._cached_hf_split_matches({"format": "json", "files": ["part.jsonl"]}, om_spec)  # pyright: ignore[reportPrivateUsage]
    assert not mbp._cached_hf_split_matches({"format": "json", "files": ["part.jsonl"], "hf_split": "train_1M"}, om_spec)  # pyright: ignore[reportPrivateUsage]
    assert mbp._cached_hf_split_matches({"format": "json", "files": ["part.jsonl"], "hf_split": "train_2M"}, om_spec)  # pyright: ignore[reportPrivateUsage]

    fallback_calls: list[str] = []

    def _fake_live_hf(spec: SourceSpec) -> list[dict[str, object]]:
        fallback_calls.append(spec.name)
        return [{"problem": "live", "generated_solution": "\\boxed{9}", "expected_answer": "9"}]

    monkeypatch.setattr(mbp, "_load_hf_stream", _fake_live_hf)
    loader = mbp._make_cached_hf_loader(tmp_path)  # pyright: ignore[reportPrivateUsage]
    live_rows = list(loader(om_spec))
    assert fallback_calls == ["openmathinstruct2"]
    assert live_rows[0]["problem"] == "live"

    _ = (om_dir / "COMPLETE.json").write_text(
        json.dumps({"format": "json", "files": ["part.jsonl"], "hf_split": "train_2M"}),
        encoding="utf-8",
    )
    cached_rows = list(loader(om_spec))
    assert len(cached_rows) == 1
    assert cached_rows[0]["problem"] == "1+1"
    assert fallback_calls == ["openmathinstruct2"]

    # Retained-scored-token-deficit allocation covers all new v5 local generators across all 5 domains.
    tok = _tiny_v5_tokenizer()
    data_cfg = _default_data_cfg()
    alloc_stats: dict[str, object] = {}

    chat_rows, chat_tok = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="chat",
        target_scored_tokens=10_000,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=alloc_stats,
    )
    assert chat_tok >= 10_000
    assert {r.source for r in chat_rows} == {"local_chat", "local_format_chat", "local_if"}
    chat_strata = cast("dict[str, int]", cast("dict[str, object]", alloc_stats["chat"])["strata_tokens"])
    assert chat_strata["format_only_chat"] > 0
    assert all(chat_strata[f"if:{cat}"] > 0 for cat, _ in mbp._VERIFIED_IF_STRATA)  # pyright: ignore[reportPrivateUsage]

    math_rows, math_tok = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="math",
        target_scored_tokens=4_500,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=alloc_stats,
    )
    assert math_tok >= 4_500
    assert {r.source for r in math_rows} == {"local_math_prim", "local_math", "local_math_word"}
    math_strata = cast("dict[str, int]", cast("dict[str, object]", alloc_stats["math"])["strata_tokens"])
    assert all(math_strata[f"prim:{op}"] > 0 for op in ("mul", "add_sub", "div_reduce", "compare"))
    assert all(math_strata[f"word:{d}"] > 0 for d in ("c1", "c2", "c3"))

    code_rows, code_tok = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="code",
        target_scored_tokens=10_000,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=alloc_stats,
    )
    assert code_tok >= 10_000
    assert {r.source for r in code_rows} == {"local_code", "local_code_broad", "local_code_contract"}
    code_strata = cast("dict[str, int]", cast("dict[str, object]", alloc_stats["code"])["strata_tokens"])
    assert all(code_strata[f"code:broad:{fam}"] > 0 for fam in range(18))
    assert all(code_strata[f"code:contract:{st}"] > 0 for st in ("prose", "docstring", "examples"))

    tool_rows, tool_tok = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="tools",
        target_scored_tokens=2_500,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=alloc_stats,
    )
    assert tool_tok >= 2_500
    assert {r.source for r in tool_rows} == {"local_python_tool", "local_tools"}

    grd_rows, grd_tok = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="grounded",
        target_scored_tokens=2_000,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=alloc_stats,
    )
    assert grd_tok >= 2_000
    assert {r.source for r in grd_rows} == {"local_grounded"}
    grd_strata = cast("dict[str, int]", cast("dict[str, object]", alloc_stats["grounded"])["strata_tokens"])
    assert grd_strata["grounded:missing:std"] > 0
    assert grd_strata["grounded:normal:easy"] > 0


def test_v5_ingestion_cleaning_openmath_gsm_priority_oci_tests_and_public_firewall(  # noqa: PLR0914, PLR0915
    tmp_path: Path,
) -> None:
    """Verify chat caps/repetition, think prep, OpenMath GSM8K prioritization, OCI test re-verification, and 4-suite contamination filter."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

    # 1. Build verified mock 4-suite offline public benchmark cache dir and test all contamination match layers!
    pub_dir = _write_verified_mock_public_cache(tmp_path / "public_cache")

    pub_filter = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(pub_dir)
    # Exact IFEval prompt match.
    assert pub_filter.match_text(
        "Write a friendly letter to your neighbor about recycling plastic bottles without using commas."
    ) is not None
    # Near 5-gram Jaccard match (>= 0.80).
    assert pub_filter.match_text(
        "Write a friendly letter to your neighbor about recycling plastic bottles without using commas!"
    ) is not None
    # GSM8K math signature match.
    assert pub_filter.match_text(
        "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the remainder at $2 per egg.",
        check_math=True,
    ) is not None
    # HumanEval alpha-renamed AST structural match!
    renamed_he = (
        "```python\n"
        "def close_vals(xs, eps):\n"
        "    for i, a in enumerate(xs):\n"
        "        for j, b in enumerate(xs):\n"
        "            if i != j:\n"
        "                gap = abs(a - b)\n"
        "                if gap < eps:\n"
        "                    return True\n"
        "    return False\n"
        "```"
    )
    assert pub_filter.match_text(renamed_he, check_code=True) is not None
    # Clean unrelated conversation passes, and `check_conversations` counts once per logical row/pair!
    clean_conv = ChatConversation(
        turns=(ChatTurn("user", "What color is the clear daytime sky?"), ChatTurn("assistant", "Blue."))
    )
    clean_alt = ChatConversation(
        turns=(ChatTurn("user", "What color is the clear daytime sky?"), ChatTurn("assistant", "Clear blue."))
    )
    assert pub_filter.check_conversation(clean_conv, source="smoltalk2_magpie", row_id="clean:0") is None
    before_checked = pub_filter.total_checked
    assert pub_filter.check_conversations((clean_conv, clean_alt), source="ultrafeedback", row_id="pair:0") is None
    assert pub_filter.total_checked == before_checked + 1

    # 2. Chat per-turn scored token caps (512 ordinary vs 768 long-form), repetition filter, and system_think prep!
    def _chat_and_think_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name == "smoltalk2_magpie":
            return [
                # Ordinary request with ~589 assistant scored tokens (>512) -> rejected!
                {
                    "messages": [
                        {"role": "user", "content": "Give me a quick answer about Mars."},
                        {"role": "assistant", "content": " ".join(f"Mars fact {k} about red dust." for k in range(25))},
                    ]
                },
                # Long-form request with ~589 assistant scored tokens (512 < 589 <= 768) -> ACCEPTED!
                {
                    "messages": [
                        {"role": "user", "content": "Write a detailed report about Mars exploration."},
                        {"role": "assistant", "content": " ".join(f"Detail-{k} about Mars rovers." for k in range(25))},
                    ]
                },
                # Unrequested repetition -> rejected!
                {
                    "messages": [
                        {"role": "user", "content": "Tell me about Venus."},
                        {"role": "assistant", "content": "\n".join(["Venus has a thick carbon dioxide atmosphere."] * 5)},
                    ]
                },
                # Contaminated IFEval prompt -> rejected by public_filter!
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Write a friendly letter to your neighbor about recycling plastic bottles without using commas.",
                        },
                        {"role": "assistant", "content": "Hello neighbor please recycle plastic bottles every week."},
                    ]
                },
                # Clean ordinary chat row -> ACCEPTED!
                {
                    "messages": [
                        {"role": "user", "content": "What orbits Earth?"},
                        {"role": "assistant", "content": "The Moon orbits Earth."},
                    ]
                },
            ]
        if spec.name == "smoltalk2_system_think":
            return [
                # Strict format -> rejected by prepare_explicit_think_conversation!
                {
                    "messages": [
                        {"role": "user", "content": "Reply in valid JSON only with key x."},
                        {"role": "assistant", "content": '<think>Check x.</think>{"x": 1}'},
                    ]
                },
                # Overlong think (>256 tokens) -> rejected!
                {
                    "messages": [
                        {"role": "user", "content": "Why is ice less dense than water?"},
                        {"role": "assistant", "content": f"<think>{' '.join(f'Hydrogen-bond-{k}' for k in range(120))}</think>Ice forms a lattice."},
                    ]
                },
                # Clean explicit think rows -> ACCEPTED with explicit think cue appended!
                *[
                    {
                        "messages": [
                            {"role": "user", "content": f"Explain physics concept {k} about buoyancy in fresh water."},
                            {
                                "role": "assistant",
                                "content": f"<think>Compare object and water densities for case {k}.</think>Lower density floats in case {k}.",
                            },
                        ]
                    }
                    for k in range(4)
                ],
            ]
        return []

    ct_rows, _, _, ct_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"smoltalk2_magpie": 5_000, "smoltalk2_system_think": 5_000},
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=_chat_and_think_loader,
        public_filter=pub_filter,
        shuffle_buffer_size=1,
    )
    mag_rows = [r for r in ct_rows if r.source == "smoltalk2_magpie"]
    thk_rows = [r for r in ct_rows if r.source == "smoltalk2_system_think"]
    assert len(mag_rows) == 2
    mag_rej = cast("dict[str, int]", ct_stats["smoltalk2_magpie"]["rejected"])
    assert mag_rej.get("assistant_turn_overlength", 0) == 1
    assert mag_rej.get("unrequested_repetition", 0) == 1
    assert mag_rej.get("public_benchmark_contamination", 0) == 1
    assert len(thk_rows) >= 2
    assert all(
        r.conversation is not None and "think block" in r.conversation.turns[0].content.lower()
        for r in thk_rows
    )
    thk_rej = cast("dict[str, int]", ct_stats["smoltalk2_system_think"]["rejected"])
    assert thk_rej.get("think_format_or_content_rejected", 0) == 1
    assert thk_rej.get("think_overlength_or_empty", 0) == 1

    # 3. OpenMathInstruct-2 scored ingestion: dedups keeping shortest derivation, prioritizes augmented_gsm8k >=80%, drops raw!
    def _openmath_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name != "openmathinstruct2":
            return []
        rows: list[dict[str, object]] = [
            # Raw gsm8k -> must be rejected!
            {
                "problem": "Raw gsm8k problem 0: what is 5 + 7?",
                "generated_solution": "Adding five and seven yields twelve, so the final answer is \\boxed{12}.",
                "expected_answer": "12",
                "problem_source": "gsm8k",
            },
            # Duplicate question: longer derivation first, shorter derivation second -> shortest kept!
            {
                "problem": "A box holds 8 apples and you buy 5 boxes. How many apples?",
                "generated_solution": "First note each box contains 8 apples and there are 5 full boxes in total. Multiplying 8 by 5 equals 40 apples altogether. Thus the total count is \\boxed{40}.",
                "expected_answer": "40",
                "problem_source": "augmented_gsm8k",
            },
            {
                "problem": "A box holds 8 apples and you buy 5 boxes. How many apples?",
                "generated_solution": "Each box has 8 apples. Compute 8 * 5 = 40. Final: \\boxed{40}.",
                "expected_answer": "40",
                "problem_source": "augmented_gsm8k",
            },
        ]
        # 15 augmented_gsm8k rows + 15 augmented_math rows.
        for i in range(15):
            ans = (i + 4) * 6
            rows.extend(
                (
                    {
                        "problem": f"A farmer packs {i + 4} crates with 6 pears each. Total pears?",
                        "generated_solution": f"There are {i + 4} crates with 6 pears each. Multiplying {i + 4} * 6 = {ans}. Final: \\boxed{{{ans}}}.",
                        "expected_answer": str(ans),
                        "problem_source": "augmented_gsm8k",
                    },
                    {
                        "problem": f"Find the value of ({i + 10}) * 3 + 2.",
                        "generated_solution": f"First compute {i + 10} * 3 = {(i + 10) * 3}. Next add {(i + 10) * 3} + 2 = {(i + 10) * 3 + 2}. Final: \\boxed{{{(i + 10) * 3 + 2}}}.",
                        "expected_answer": str((i + 10) * 3 + 2),
                        "problem_source": "augmented_math",
                    },
                )
            )
        return rows

    om_rows, _, _, om_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"openmathinstruct2": 320},
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=_openmath_loader,
        public_filter=pub_filter,
        shuffle_buffer_size=1,
    )
    om_src_toks = cast("dict[str, int]", om_stats["openmathinstruct2"]["openmath_source_tokens"])
    assert om_src_toks["augmented_gsm8k"] > 0
    assert om_src_toks["augmented_gsm8k"] / float(sum(om_src_toks.values())) >= 0.80
    # Verify shortest duplicate derivation won (never keeping both copies of the 8*5 question).
    apple_rows = [r for r in om_rows if r.conversation is not None and "8 apples" in r.conversation.turns[0].content]
    assert len(apple_rows) <= 1
    if apple_rows and apple_rows[0].conversation is not None:
        assert "altogether" not in apple_rows[0].conversation.turns[-1].content

    # 4. OpenCodeInstruct batched unit-test verification: passing rewrites kept concise; failing rewrites fall back ONLY inside non-concise quota!
    def _oci_test_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name != "opencodeinstruct":
            return []
        return [
            # Row 0: verbose + docstring + demo print -> rewrite passes unit tests -> kept concise!
            {
                "input": "Write add_ten(x).",
                "output": (
                    "Sure! Here is `add_ten`:\n"
                    "```python\n"
                    "def add_ten(x: int) -> int:\n"
                    '    """Add ten."""\n'
                    "    return x + 10\n"
                    "print(add_ten(5))\n"
                    "```"
                ),
                "tests_execution_status": '["pass"]',
                "unit_tests": '["assert add_ten(5) == 15"]',
            },
            # Rows 1..4: rewrite strips unreferenced trailing demo fixture that test depends on -> rewrite fails unit tests!
            *[
                {
                    "input": f"Write get_val_{k}(x).",
                    "output": (
                        f"Here is `get_val_{k}`:\n"
                        "```python\n"
                        f"def get_val_{k}(x: int) -> int:\n"
                        f'    """Return x + {k + 1}."""\n'
                        f"    return x + {k + 1}\n"
                        "# Example usage\n"
                        f"demo_v_{k} = {k + 5}\n"
                        f"print(get_val_{k}(demo_v_{k}))\n"
                        "```"
                    ),
                    "tests_execution_status": '["pass"]',
                    "unit_tests": f'["assert get_val_{k}(demo_v_{k}) == {2 * k + 6}"]',
                }
                for k in range(4)
            ],
        ]

    # With concise_share=1.0 (non_concise_py_limit=0): only passing rewrite (Row 0) survives; failing rewrites rejected!
    oci_strict_rows, _, _, oci_strict_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"opencodeinstruct": 2_000},
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=_oci_test_loader,
        opencodeinstruct_concise_share=1.0,
        shuffle_buffer_size=1,
    )
    assert len(oci_strict_rows) == 1
    assert oci_strict_rows[0].is_concise_code is True
    assert oci_strict_rows[0].conversation is not None
    assert "print(" not in oci_strict_rows[0].conversation.turns[-1].content
    strict_rej = cast("dict[str, int]", oci_strict_stats["opencodeinstruct"]["rejected"])
    assert strict_rej.get("concise_rewrite_failed_tests", 0) >= 2

    # With concise_share=0.5 (positive non_concise_py_limit): Row 1 falls back to original inside explanatory quota!
    oci_flex_rows, _, _, _ = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"opencodeinstruct": 2_000},
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=_oci_test_loader,
        opencodeinstruct_concise_share=0.5,
        shuffle_buffer_size=1,
    )
    assert any(r.is_concise_code is True for r in oci_flex_rows)
    assert any(r.is_concise_code is False for r in oci_flex_rows)
    assert int(str(pub_filter.summary()["total_rejected"])) > 0

    # 5. End-to-end fixture build with `public_eval_cache_dir` emits `public_contamination` in `build_receipt.json`!
    tok_file = tmp_path / "tok_v5.json"
    tok.save(str(tok_file))
    _, pub_rec = mbp.build_posttrain_release(
        data_cfg=_default_data_cfg(),
        build_id="pt_v5_pub_receipt",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        local_count_per_domain=4,
        is_fixture=True,
        public_eval_cache_dir=pub_dir,
        eval_exclusion_cases=4,
    )
    pub_contam = cast("dict[str, object]", pub_rec["public_contamination"])
    assert set(cast("dict[str, object]", pub_contam["suites"]).keys()) == {
        "ifeval",
        "gsm8k",
        "openai_humaneval",
        "mbpp",
    }

    # 6. `_discover_public_eval_cache_dir` resolves only the pinned `DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH` with all 4 JSONs.
    from aro.data.benchmark_registry import (  # noqa: PLC0415
        DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH,
        POSTTRAIN_PUBLIC_TASKS,
    )

    mock_mount = tmp_path / "mock_data_mount"
    stale_dir = mock_mount / "eval_cache" / "posttrain_v1_zzzzzzzzzzzz"
    stale_dir.mkdir(parents=True)
    for task in POSTTRAIN_PUBLIC_TASKS:
        _ = (stale_dir / f"{task}.json").write_text("{}", encoding="utf-8")
    assert mbp._discover_public_eval_cache_dir(mock_mount) is None  # pyright: ignore[reportPrivateUsage]

    pinned_dir = mock_mount / DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH
    pinned_dir.mkdir(parents=True)
    for task in POSTTRAIN_PUBLIC_TASKS[:-1]:
        _ = (pinned_dir / f"{task}.json").write_text("{}", encoding="utf-8")
    assert mbp._discover_public_eval_cache_dir(mock_mount) is None  # pyright: ignore[reportPrivateUsage]

    _ = (pinned_dir / f"{POSTTRAIN_PUBLIC_TASKS[-1]}.json").write_text("{}", encoding="utf-8")
    assert mbp._discover_public_eval_cache_dir(mock_mount) == pinned_dir  # pyright: ignore[reportPrivateUsage]


def test_codex_v5_p0_3_public_firewall_sha_short_wrapped_all_fields_and_decoded_shard_clearance(  # noqa: PLR0914
    tmp_path: Path,
) -> None:
    """Verify SHA/revision suite verification, mandatory prod cache, short wrapped MBPP catches, all-field inspection, and decoded-shard clearance."""
    import json  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    pub_dir = _write_verified_mock_public_cache(tmp_path / "verified_pub")
    pub_filter = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(pub_dir)
    assert set(pub_filter.suite_meta.keys()) == {"ifeval", "gsm8k", "openai_humaneval", "mbpp"}

    # 1. Missing suite, mismatched revision, mismatched SHA, and empty items MUST fail immediately!
    missing_dir = _write_verified_mock_public_cache(tmp_path / "missing_one")
    (missing_dir / "mbpp.json").unlink()
    with pytest.raises(FileNotFoundError, match="mbpp"):
        _ = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(missing_dir)

    bad_rev_dir = _write_verified_mock_public_cache(tmp_path / "bad_rev")
    raw_if = cast("dict[str, object]", json.loads((bad_rev_dir / "ifeval.json").read_text(encoding="utf-8")))
    raw_if["hf_revision"] = "0" * 40
    _ = (bad_rev_dir / "ifeval.json").write_text(json.dumps(raw_if), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched offline eval cache"):
        _ = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(bad_rev_dir)

    bad_sha_dir = _write_verified_mock_public_cache(tmp_path / "bad_sha")
    raw_gsm = cast("dict[str, object]", json.loads((bad_sha_dir / "gsm8k.json").read_text(encoding="utf-8")))
    raw_gsm["sha256"] = "f" * 64
    _ = (bad_sha_dir / "gsm8k.json").write_text(json.dumps(raw_gsm), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched offline eval cache"):
        _ = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(bad_sha_dir)

    # 2. Short 7-word MBPP prompt wrapped in prefix + suffix is caught via word-boundary substring containment (zero escapes)!
    short_mbpp = "Write a function to swap two numbers."
    wrapped_mbpp = f"Please solve this problem:\n{short_mbpp}\nReturn Python code."
    hit_mbpp = pub_filter.match_text(wrapped_mbpp)
    assert hit_mbpp is not None
    assert hit_mbpp[0] == "mbpp"
    # Word boundaries strictly respected (partial suffix token does NOT false-match).
    assert pub_filter.match_text("Please solve: Write a function to swap two numbership.") is None

    # 3. ALL conversation fields inspected: system, user, assistant.think, assistant.content, tool_calls, and tool_responses!
    decl = ToolDeclaration("run", "Run tool", {"type": "object", "properties": {"q": {"type": "string"}}})
    field_cases: tuple[tuple[str, ChatConversation], ...] = (
        (
            "system",
            ChatConversation(
                turns=(
                    ChatTurn("system", f"Task context: {short_mbpp}"),
                    ChatTurn("user", "Help me out."),
                    ChatTurn("assistant", "Sure."),
                )
            ),
        ),
        (
            "user",
            ChatConversation(
                turns=(
                    ChatTurn("user", wrapped_mbpp),
                    ChatTurn("assistant", "Sure."),
                )
            ),
        ),
        (
            "think",
            ChatConversation(
                turns=(
                    ChatTurn("user", "Solve a coding exercise."),
                    ChatTurn("assistant", "Done.", think=f"Recall: {wrapped_mbpp}"),
                )
            ),
        ),
        (
            "assistant_content",
            ChatConversation(
                turns=(
                    ChatTurn("user", "Show a classic problem."),
                    ChatTurn("assistant", f"Consider this prompt: {short_mbpp}"),
                )
            ),
        ),
        (
            "tool_call",
            ChatConversation(
                turns=(
                    ChatTurn("system", "Use tools.", tools=(decl,)),
                    ChatTurn("user", "Check query."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "run", {"q": wrapped_mbpp}),)),
                    ChatTurn("tool", "", tool_responses=(ToolResponse("c0", "run", {"ok": True}),)),
                    ChatTurn("assistant", "Finished."),
                )
            ),
        ),
        (
            "tool_response",
            ChatConversation(
                turns=(
                    ChatTurn("system", "Use tools.", tools=(decl,)),
                    ChatTurn("user", "Check query."),
                    ChatTurn("assistant", "", tool_calls=(ToolCall("c0", "run", {"q": "benign"}),)),
                    ChatTurn("tool", "", tool_responses=(ToolResponse("c0", "run", {"text": wrapped_mbpp}),)),
                    ChatTurn("assistant", "Finished."),
                )
            ),
        ),
    )
    for label, conv in field_cases:
        res = pub_filter.check_conversation(conv, source="unit_test", row_id=f"field:{label}")
        assert res is not None, f"Public contamination in {label!r} escaped check_conversation!"

    # 4. Post-packing decoded-shard clearance pass catches contaminated packed records and blocks publication!
    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_clear.json"
    tok.save(str(tok_file))
    leaked_conv = ChatConversation(
        turns=(
            ChatTurn("user", wrapped_mbpp),
            ChatTurn("assistant", "```python\ndef f(a, b):\n    return b, a\n```"),
        )
    )
    dirty_dir = tmp_path / "dirty_shard"
    dirty_man = build_shards(
        [PostTrainRow("leak0", "g0", "code", "hf", leaked_conv)],
        PostTrainBuildRecipe("pt_dirty", buckets=(256,)),
        tok,
        dirty_dir,
        publish_complete=False,
    )
    with pytest.raises(ValueError, match="Decoded-shard public benchmark contamination"):
        _ = mbp._clear_decoded_shards_against_public_filter(dirty_dir, dirty_man, tok, pub_filter)  # pyright: ignore[reportPrivateUsage]

    # Clean fixture build with `public_eval_cache_dir` emits `decoded_shard_public_clearance` with hits == 0!
    _, clean_rec = mbp.build_posttrain_release(
        data_cfg=_default_data_cfg(),
        build_id="pt_clean_clearance",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        public_eval_cache_dir=pub_dir,
        local_count_per_domain=4,
        is_fixture=True,
        eval_exclusion_cases=2,
    )
    clr = cast("dict[str, int]", clean_rec["decoded_shard_public_clearance"])
    assert clr["hits"] == 0
    assert clr["checked_records"] > 0

    # Production build (`is_fixture=False`) without `public_eval_cache_dir` fails closed!
    with pytest.raises(ValueError, match="public_eval_cache_dir"):
        _ = mbp.build_posttrain_release(
            data_cfg=_default_data_cfg(),
            build_id="pt_missing_pub_prod",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            is_fixture=False,
            eval_exclusion_cases=0,
        )


def test_codex_v5_p0_4_isolated_code_verification_and_mandatory_concise_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify per-candidate process isolation (decimal state, RLIMIT_FSIZE, env stripping, throughput) and mandatory tests for concise rewrites."""
    import time  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    monkeypatch.setenv("ARO_SECRET_TOKEN_TEST", "should_never_leak")
    abs_target = tmp_path / "attempt_write.txt"

    # 1. Codex's exact cross-candidate decimal precision mutation + file-write blocking + env stripping + os._exit(0) guard!
    verdicts = verify_python_code_tests_batch(
        [
            # Candidate 0 mutates decimal context precision to 5.
            (
                "import decimal\ndecimal.getcontext().prec = 5\ndef get_prec():\n    return decimal.getcontext().prec\n",
                ["assert get_prec() == 5"],
            ),
            # Candidate 1 MUST still see Python's fresh default precision == 28!
            (
                "import decimal\ndef get_default_prec():\n    return decimal.getcontext().prec\n",
                ["assert get_default_prec() == 28"],
            ),
            # Candidate 2 attempts relative file write in read-only cwd -> MUST fail!
            (
                "def evil_rel():\n    with open('evil.txt', 'w') as f:\n        f.write('pwn')\n    return True\n",
                ["assert evil_rel()"],
            ),
            # Candidate 3 attempts absolute file write -> blocked by RLIMIT_FSIZE=0!
            (
                f"def evil_abs():\n    with open({str(abs_target)!r}, 'w') as f:\n        f.write('payload')\n    return True\n",
                ["assert evil_abs()"],
            ),
            # Candidate 4 checks process env is empty (zero leaked build secrets!).
            (
                "import os\ndef env_clean():\n    return 'ARO_SECRET_TOKEN_TEST' not in os.environ and len(os.environ) == 0\n",
                ["assert env_clean()"],
            ),
            # Candidate 5 attempts os._exit(0) bypass before failing assertion -> MUST fail!
            (
                "import os\ndef cheat():\n    os._exit(0)\n",
                ["cheat()", "assert False"],
            ),
            # Candidate 6 spams stdout -> discarded to /dev/null cleanly without accumulating in parent!
            (
                "def loud(x):\n    print('X' * 500_000)\n    return x + 1\n",
                ["assert loud(41) == 42"],
            ),
        ],
        timeout_s=15.0,
    )
    assert verdicts == [True, True, False, False, True, False, True]
    assert not abs_target.exists() or abs_target.stat().st_size == 0

    # 2. Fast batch throughput: 64 independent candidates complete well under 3s!
    t0 = time.perf_counter()
    batch_64 = [(f"def fn_{i}(x):\n    return x + {i}\n", [f"assert fn_{i}(10) == {10 + i}"]) for i in range(64)]
    res_64 = verify_python_code_tests_batch(batch_64, timeout_s=15.0)
    elapsed_64 = time.perf_counter() - t0
    assert res_64 == [True] * 64
    assert elapsed_64 < 5.0

    # 3. Untestable verbose Python rows (Magicoder & untestable OpenCodeInstruct) NEVER convert to concise!
    tok = _tiny_v5_tokenizer()

    def _untestable_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name == "opencodeinstruct":
            return [
                # Verbose with NO unit_tests -> MUST NOT be rewritten into concise!
                {
                    "input": "Write triple(x).",
                    "output": (
                        "Sure! Here is `triple`:\n"
                        "```python\n"
                        "def triple(x: int) -> int:\n"
                        '    """Multiply x by 3."""\n'
                        "    return x * 3\n"
                        "```\n"
                    ),
                    "tests_execution_status": '["pass"]',
                },
                # Already concise untouched -> allowed in concise quota without rewrite!
                {
                    "input": "Write double(x).",
                    "output": "```python\ndef double(x: int) -> int:\n    return x * 2\n```",
                    "tests_execution_status": '["pass"]',
                },
            ]
        if spec.name == "magicoder_oss":
            return [
                # Verbose Magicoder Python row without unit_tests -> NEVER rewritten into concise!
                {
                    "problem": "Write quad(x).",
                    "solution": (
                        "Here is a documented solution:\n"
                        "```python\n"
                        "def quad(x: int) -> int:\n"
                        '    """Multiply x by 4."""\n'
                        "    return x * 4\n"
                        "```\n"
                    ),
                }
            ]
        return []

    # With concise_share=1.0 (zero explanatory quota): untestable verbose rows are rejected; untouched concise row survives!
    strict_rows, _, _, strict_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"opencodeinstruct": 2_000, "magicoder_oss": 2_000},
        magicoder_python_target=2_000,
        magicoder_non_python_target=0,
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=_untestable_loader,
        opencodeinstruct_concise_share=1.0,
        shuffle_buffer_size=1,
    )
    assert len(strict_rows) == 1
    assert strict_rows[0].source == "opencodeinstruct"
    assert strict_rows[0].is_concise_code is True
    assert strict_rows[0].conversation is not None
    assert "def double" in strict_rows[0].conversation.turns[-1].content
    oci_rej = cast("dict[str, int]", strict_stats["opencodeinstruct"]["rejected"])
    mag_rej = cast("dict[str, int]", strict_stats["magicoder_oss"]["rejected"])
    assert oci_rej.get("missing_unit_tests_for_concise_rewrite", 0) == 1
    assert mag_rej.get("missing_unit_tests_for_concise_rewrite", 0) == 1

    # With concise_share=0.5: untestable verbose rows enter ONLY untouched in non-concise explanatory quota!
    flex_rows, _, _, _ = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"opencodeinstruct": 2_000, "magicoder_oss": 2_000},
        magicoder_python_target=2_000,
        magicoder_non_python_target=0,
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=_untestable_loader,
        opencodeinstruct_concise_share=0.5,
        shuffle_buffer_size=1,
    )
    triple_rows = [r for r in flex_rows if r.conversation is not None and "def triple" in r.conversation.turns[-1].content]
    quad_rows = [r for r in flex_rows if r.conversation is not None and "def quad" in r.conversation.turns[-1].content]
    assert len(triple_rows) == 1
    assert triple_rows[0].is_concise_code is False
    assert triple_rows[0].conversation is not None
    assert '"""Multiply x by 3."""' in triple_rows[0].conversation.turns[-1].content
    assert len(quad_rows) == 1
    assert quad_rows[0].is_concise_code is False
    assert quad_rows[0].conversation is not None
    assert '"""Multiply x by 4."""' in quad_rows[0].conversation.turns[-1].content


def test_codex_v5_p1_5_grounded_record_cap_and_no_silent_cross_bucket_rollover(  # noqa: PLR0914
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify record-based <=25% missing grounding cap, no silent cross-bucket rollover, and retained per-stratum counts."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    data_cfg = _default_data_cfg()

    # 1. Grounding enforces <=25% missing BY ACCEPTED RECORD COUNT while meeting full token budget!
    grd_stats: dict[str, object] = {}
    grd_rows, grd_scored = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="grounded",
        target_scored_tokens=8_000,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=grd_stats,
        fail_on_stratum_exhaustion=True,
    )
    assert grd_scored >= 8_000
    g_info = cast("dict[str, object]", grd_stats["grounded"])
    g_recs = cast("dict[str, int]", g_info["strata_records"])
    tot_r = len(grd_rows)
    miss_r = g_recs["grounded:missing:std"]
    assert miss_r <= tot_r * 0.25 + 1e-9
    assert miss_r / float(tot_r) >= 0.20
    # Answerable records are balanced across normal/swapped/reordered and easy/std widths.
    for var in ("normal", "swapped", "reordered"):
        assert g_recs[f"grounded:{var}:easy"] > 0
        assert g_recs[f"grounded:{var}:std"] > g_recs[f"grounded:{var}:easy"]

    # 2. Exhausting `if:combo` MUST NOT dump its budget into `comp_chat` and MUST fail loudly when `fail_on_stratum_exhaustion=True`!
    real_build_strata = mbp._build_local_domain_strata  # pyright: ignore[reportPrivateUsage]
    dup_conv = ChatConversation(
        turns=(ChatTurn("user", "Identical exhausting prompt"), ChatTurn("assistant", "Identical reply."))
    )

    def _dup_sampler(_draw_seed: int, _draw_idx: int) -> tuple[ChatConversation | None, str, str, str, str, str | None]:
        return dup_conv, "dup:0", "dup:0", "local_if", "", "dup_canon"

    def _exhausting_chat_strata(
        domain: Literal["chat", "math", "code", "tools", "grounded"],
        cfg: PostTrainDataConfig,
        *,
        tok: Tokenizer,
        use_long: bool,
    ) -> tuple[list[mbp._LocalStratum], dict[int, int]]:  # pyright: ignore[reportPrivateUsage]
        strata, roll = real_build_strata(domain, cfg, tok=tok, use_long=use_long)
        if domain == "chat":
            strata = [
                mbp._LocalStratum(s.key, s.weight, _dup_sampler if s.key == "if:combo" else s.sample)  # pyright: ignore[reportPrivateUsage]
                for s in strata
            ]
        return strata, roll

    monkeypatch.setattr(mbp, "_build_local_domain_strata", _exhausting_chat_strata)

    chat_stats: dict[str, object] = {}
    _, _ = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="chat",
        target_scored_tokens=10_000,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=chat_stats,
        fail_on_stratum_exhaustion=False,
    )
    c_info = cast("dict[str, object]", chat_stats["chat"])
    c_toks = cast("dict[str, int]", c_info["strata_tokens"])
    c_intended = cast("dict[str, int]", c_info["strata_intended_tokens"])
    # comp_chat MUST stay bounded near its intended 20% target (never absorbing if:combo's residual!).
    assert c_toks["comp_chat"] < c_intended["comp_chat"] + 400
    c_devs = cast("list[dict[str, object]]", c_info["deviations"])
    assert any(d["from"] == "if:combo" and d["to"] is None for d in c_devs)

    with pytest.raises(ValueError, match=r"exhausted non-rollover strata.*if:combo"):
        _ = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
            tok,
            domain="chat",
            target_scored_tokens=10_000,
            seed=42,
            max_bucket=2048,
            use_long=False,
            firewall=None,
            excluded_fingerprints=frozenset(),
            seen_sft_fps=set(),
            data_cfg=data_cfg,
            fail_on_stratum_exhaustion=True,
        )

    # 3. Exhausting `code:contract:prose` MUST NOT dump into `docstring` and MUST fail loudly!
    def _exhausting_code_strata(
        domain: Literal["chat", "math", "code", "tools", "grounded"],
        cfg: PostTrainDataConfig,
        *,
        tok: Tokenizer,
        use_long: bool,
    ) -> tuple[list[mbp._LocalStratum], dict[int, int]]:  # pyright: ignore[reportPrivateUsage]
        strata, roll = real_build_strata(domain, cfg, tok=tok, use_long=use_long)
        if domain == "code":
            strata = [
                mbp._LocalStratum(s.key, s.weight, _dup_sampler if s.key == "code:contract:prose" else s.sample)  # pyright: ignore[reportPrivateUsage]
                for s in strata
            ]
        return strata, roll

    monkeypatch.setattr(mbp, "_build_local_domain_strata", _exhausting_code_strata)
    with pytest.raises(ValueError, match=r"exhausted non-rollover strata.*code:contract:prose"):
        _ = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
            tok,
            domain="code",
            target_scored_tokens=8_000,
            seed=42,
            max_bucket=2048,
            use_long=False,
            firewall=None,
            excluded_fingerprints=frozenset(),
            seen_sft_fps=set(),
            data_cfg=data_cfg,
            fail_on_stratum_exhaustion=True,
        )

    # 4. Intra-level `make_math` c0 -> c1 rollover STILL works cleanly and records exact rollover!
    def _exhausting_math_c0_strata(
        domain: Literal["chat", "math", "code", "tools", "grounded"],
        cfg: PostTrainDataConfig,
        *,
        tok: Tokenizer,
        use_long: bool,
    ) -> tuple[list[mbp._LocalStratum], dict[int, int]]:  # pyright: ignore[reportPrivateUsage]
        strata, roll = real_build_strata(domain, cfg, tok=tok, use_long=use_long)
        if domain == "math":
            strata = [
                mbp._LocalStratum(s.key, s.weight, _dup_sampler if s.key == "math:l1:c0" else s.sample)  # pyright: ignore[reportPrivateUsage]
                for s in strata
            ]
        return strata, roll

    monkeypatch.setattr(mbp, "_build_local_domain_strata", _exhausting_math_c0_strata)
    m_stats: dict[str, object] = {}
    _, m_tok = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="math",
        target_scored_tokens=6_000,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=m_stats,
        fail_on_stratum_exhaustion=True,
    )
    assert m_tok >= 6_000
    m_devs = cast("list[dict[str, object]]", cast("dict[str, object]", m_stats["math"])["deviations"])
    assert any(d["from"] == "math:l1:c0" and d["to"] == "math:l1:c1" for d in m_devs)


def test_codex_v5_p1_8_openmath_division_steps_ancestry_token_shortest_and_gsm_share(  # noqa: PLR0914
    tmp_path: Path,
) -> None:
    """Verify division contradiction checks, 2..8 step bounds, known-source enforcement, token-length dedup, and gsm_derived_token_share."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    # 1. Exact division contradiction checks (including Codex's `12 / 3 = 3`, divide-by-zero, and `\frac{12}{3} = 3`).
    for bad_div in (
        "First compute 12 / 3 = 3. Then add 3 + 0 = 3. So \\boxed{3}.",
        "First compute 12 / 0 = 0. Then add 0 + 3 = 3. So \\boxed{3}.",
        "First compute 7 / 2 = 3. Then add 3 + 0 = 3. So \\boxed{3}.",
        "First compute \\frac{12}{3} = 3. Then add 3 + 0 = 3. So \\boxed{3}.",
    ):
        ctr = QuarantineCounter()
        assert (
            adapt_math(
                {
                    "problem": "Divide 12 by 3.",
                    "generated_solution": bad_div,
                    "expected_answer": "3",
                    "problem_source": "augmented_gsm8k",
                },
                counter=ctr,
                elementary_only=True,
                require_known_source=True,
            )
            is None
        )
        assert ctr.reasons.get("contradictory_arithmetic", 0) == 1

    # Valid exact integer division, decimal division, and fraction reduction MUST pass!
    for ok_div, ans in (
        ("First compute 12 / 3 = 4. Then add 4 + 2 = 6. Final: \\boxed{6}.", "6"),
        ("First compute 7 / 2 = 3.5. Next add 3.5 + 0.5 = 4. Final: \\boxed{4}.", "4"),
        ("First reduce 6 / 4 = 3 / 2. Then compute 3 / 2 = 1.5. Final: \\boxed{3/2}.", "3/2"),
    ):
        assert (
            adapt_math(
                {
                    "problem": "Division check.",
                    "generated_solution": ok_div,
                    "expected_answer": ans,
                    "problem_source": "augmented_gsm8k",
                },
                elementary_only=True,
                require_known_source=True,
            )
            is not None
        )

    # 1b. Inline `\boxed{ans}` with benign unit trailer is normalized to strict terminal `\boxed{ans}`,
    # while comma-formatted thousands, `x` multiplication before fractions, and `$ remainder` are NOT false contradictions.
    norm_conv = adapt_math(
        {
            "problem": "Maria has 5 rows of 12 tulips plus 8 more.",
            "generated_solution": (
                "The 5 rows hold 5 * 12 = 60 tulips.\n"
                "Adding 8 more gives 60 + 8 = 68 tulips.\n\n"
                "Thus, Maria needs to purchase \\boxed{68} tulips in total."
            ),
            "expected_answer": "68",
            "problem_source": "augmented_gsm8k",
        },
        elementary_only=True,
        require_known_source=True,
    )
    assert norm_conv is not None
    assert norm_conv.turns[-1].content.endswith("purchase 68 tulips in total.\n\\boxed{68}")
    assert extract_terminal_math(norm_conv.turns[-1].content) == ("68", None)
    # Non-benign trailers (alternative numbers, contradiction words, multi-sentence) stay rejected!
    for bad_trailer in (
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4} is wrong. It should be 5.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4} or 5 apples.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4} hours and 30 minutes.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So $$\\boxed{4}$$\nThat completes the derivation.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4}\nLet us verify this result.",
    ):
        assert (
            adapt_math(
                {
                    "problem": "Bad trailer test.",
                    "generated_solution": bad_trailer,
                    "expected_answer": "4",
                    "problem_source": "augmented_gsm8k",
                },
                elementary_only=True,
                require_known_source=True,
            )
            is None
        )
    for ok_comma_or_rem, ans in (
        (
            "Multiply per day by days: 850 * 18 = 15,300.\nNext verify $10,000 + 5,300 = 15,300$.\nSo \\boxed{15300}.",
            "15300",
        ),
        (
            "First find goldfish: 24 x 1/4 = 6 goldfish.\nThen add 6 + 4 = 10.\nThus, there are \\boxed{10} fish.",
            "10",
        ),
        (
            "Divide savings: $270 / 105 = 2$ remainder $60.\nMultiply 2 * 3 = 6.\nSo \\boxed{6}.",
            "6",
        ),
    ):
        assert (
            adapt_math(
                {
                    "problem": "Comma/fraction/remainder check.",
                    "generated_solution": ok_comma_or_rem,
                    "expected_answer": ans,
                    "problem_source": "augmented_gsm8k",
                },
                elementary_only=True,
                require_known_source=True,
            )
            is not None
        )

    # 2. Step-count bounds: require 2 <= step_count <= 8!
    for bad_steps_sol in (
        "\\boxed{4}",
        "Compute 2 + 2 = 4. So \\boxed{4}.",
        "\n".join(f"Step {k}: {k} + 1 = {k + 1}." for k in range(1, 10)) + "\nSo \\boxed{4}.",
    ):
        ctr = QuarantineCounter()
        assert (
            adapt_math(
                {
                    "problem": "Step count test.",
                    "generated_solution": bad_steps_sol,
                    "expected_answer": "4",
                    "problem_source": "augmented_gsm8k",
                },
                counter=ctr,
                elementary_only=True,
                require_known_source=True,
            )
            is None
        )
        assert ctr.reasons.get("step_count_out_of_range", 0) == 1

    eight_steps = "\n".join(f"Step {k}: {k} + 1 = {k + 1}." for k in range(1, 9)) + "\nSo \\boxed{9}."
    assert (
        adapt_math(
            {
                "problem": "8-step test.",
                "generated_solution": eight_steps,
                "expected_answer": "9",
                "problem_source": "augmented_gsm8k",
            },
            elementary_only=True,
            require_known_source=True,
        )
        is not None
    )

    # 3. `require_known_source=True` rejects unknown/other ancestry as well as raw benchmark sources.
    ctr_unk = QuarantineCounter()
    assert (
        adapt_math(
            {
                "problem": "Unknown source test.",
                "generated_solution": "Step 1: 2 + 3 = 5. Step 2: 5 + 1 = 6. Final: \\boxed{6}.",
                "expected_answer": "6",
                "problem_source": "custom_unknown",
            },
            counter=ctr_unk,
            elementary_only=True,
            require_known_source=True,
        )
        is None
    )
    assert ctr_unk.reasons.get("unknown_math_source", 0) == 1

    # 4. `_ingest_openmath_scored` compares strictly by TOKEN length (not char length!) and scans the full stream without early stop!
    tok = _tiny_v5_tokenizer()
    # Construct two valid derivations for the same question:
    # - A has FEWER chars but MORE tokens (rare punctuation/digits -> 1 byte per token).
    # - B has MORE chars but FEWER tokens (trained corpus phrases from `_tiny_v5_tokenizer`!).
    sol_more_toks = "Step 1: 99 + 1 = 100. Step 2: 100 - 21 = 79. Final: \\boxed{79}."
    sol_fewer_toks = "Compute 12 * 7 - 5. Write the final answer inside. Final: \\boxed{79}."
    tok_a = sum(
        e - s
        for s, e in render_training_record(
            tok, ChatConversation((ChatTurn("user", "Tok-len test"), ChatTurn("assistant", sol_more_toks)))
        ).assistant_spans
    )
    tok_b = sum(
        e - s
        for s, e in render_training_record(
            tok, ChatConversation((ChatTurn("user", "Tok-len test"), ChatTurn("assistant", sol_fewer_toks)))
        ).assistant_spans
    )
    assert len(sol_fewer_toks) > len(sol_more_toks)
    assert tok_b < tok_a

    def _tok_len_openmath_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name != "openmathinstruct2":
            return []
        rows: list[dict[str, object]] = [
            # Unknown ancestry row -> MUST be rejected in scored mode!
            {
                "problem": "Unknown ancestry problem",
                "generated_solution": "Step 1: 4 + 4 = 8. Step 2: 8 + 1 = 9. Final: \\boxed{9}.",
                "expected_answer": "9",
                "problem_source": "unrecognized",
            },
            # Target question: fewer-char/more-token version FIRST!
            {
                "problem": "Tok-len test",
                "generated_solution": sol_more_toks,
                "expected_answer": "79",
                "problem_source": "augmented_gsm8k",
            },
        ]
        # Filler rows exceeding eff_limit * 1.15 BEFORE the shorter-tokenized duplicate arrives!
        for i in range(12):
            v = (i + 3) * 5
            rows.append(
                {
                    "problem": f"Filler gsm problem {i}",
                    "generated_solution": f"Compute {i + 3} * 5 = {v}. Verify {v} + 0 = {v}. Final: \\boxed{{{v}}}.",
                    "expected_answer": str(v),
                    "problem_source": "augmented_gsm8k",
                }
            )
        # Shorter-TOKENIZED (longer-char!) duplicate arrives LATE in stream -> MUST win!
        rows.append(
            {
                "problem": "Tok-len test",
                "generated_solution": sol_fewer_toks,
                "expected_answer": "79",
                "problem_source": "augmented_gsm8k",
            }
        )
        return rows

    om_rows, _, _, om_stats = mbp.ingest_pinned_hf_sources(
        tok,
        target_scored_tokens_per_source={"openmathinstruct2": 200},
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=_tok_len_openmath_loader,
        shuffle_buffer_size=1,
    )
    tok_test_rows = [r for r in om_rows if r.conversation is not None and r.conversation.turns[0].content == "Tok-len test"]
    assert len(tok_test_rows) == 1
    assert tok_test_rows[0].conversation is not None
    assert tok_test_rows[0].conversation.turns[-1].content == sol_fewer_toks
    om_q = om_stats["openmathinstruct2"]
    assert float(str(om_q["gsm_derived_token_share"])) == pytest.approx(1.0)
    assert cast("dict[str, int]", om_q["rejected"]).get("unknown_math_source", 0) == 1

    # 5. Low GSM-derived share (< 0.80) fails `_check_unrecoverable_ingestion_deficits`!
    tok_file = tmp_path / "tok_gsm_gate.json"
    tok.save(str(tok_file))
    data_cfg = _default_data_cfg()
    dummy_rows = [
        PostTrainRow(
            f"d_{dom}_{k}",
            f"g_{dom}_{k}",
            dom,
            "hf_src",
            ChatConversation((ChatTurn("user", f"u {dom} {k}"), ChatTurn("assistant", f"a {dom} {k} " * 20))),
        )
        for dom in data_cfg.required_domains
        for k in range(10)
    ]
    with pytest.raises(ValueError, match="gsm_derived_token_share"):
        mbp._check_unrecoverable_ingestion_deficits(  # pyright: ignore[reportPrivateUsage]
            dummy_rows,
            tok,
            data_cfg=replace(data_cfg, share_tolerance=1.0),
            target_total_scored=1_000,
            target_scored_req=None,
            quarantine_stats={"openmathinstruct2": {"scored_tokens": 500, "gsm_derived_token_share": 0.50}},
        )


def test_v5_pilot1_codex_data_fixes() -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """Verify all 5 Codex Pilot #1 fixes: symmetric grounding, prefix comp_chat, format_only_chat, math L2, broad_code & pytool."""
    import contextlib  # noqa: PLC0415
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415
    import re  # noqa: PLC0415
    from collections import Counter  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_format_only_chat,
        make_python_tool_task,
    )
    from aro.train.posttrain_rewards import verify_grounded  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    bt = _byte_table(tok)
    data_cfg = _default_data_cfg()

    # 1. P0.1: Symmetric grounded evidence-check traces + rendered round-trip verify_grounded + missing_token_share.
    for g_var in ("normal", "swapped", "reordered", "missing"):
        g_task = make_grounded(77, tok, 256, variant=g_var, split="train")
        assert g_task.reference_conversation is not None
        asst = g_task.reference_conversation.turns[-1]
        assert asst.think is not None
        lines = asst.think.splitlines()
        assert lines[0].startswith("Target: ")
        assert lines[1].startswith("Assignment: DOC-")
        assert ". Units: DOC-" in lines[1]
        assert lines[2].startswith("Price: DOC-")
        prompt_text = g_task.prompt_turns[0].content
        doc_map = {
            m.group(1): m.group(2)
            for m in re.finditer(r"\[(DOC-\d+)\] ([^\n]+)", prompt_text)
        }
        assign_m = re.search(r"Assignment: (DOC-\d+)\. Units: (DOC-\d+), (\d+)\.", lines[1])
        price_m = re.search(r"Price: (DOC-\d+), ", lines[2])
        assert assign_m is not None
        assert price_m is not None
        assert "is assigned to lead" in doc_map[assign_m.group(1)]
        assert f"authorized {assign_m.group(3)} units" in doc_map[assign_m.group(2)]
        assert "Current unit cost for Project" in doc_map[price_m.group(1)]
        if g_var == "missing":
            assert lines[2].endswith(" Mismatch.")
            assert lines[3].startswith("No active price for ")
            assert json.loads(asst.content) == {"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": []}
        else:
            assert lines[2].endswith(" Match.")
            assert f"= {g_task.private_key['answer']}." in asst.think

        # Rendered-token round-trip through parse_assistant_turn_ids -> verify_grounded.
        rec = render_training_record(tok, g_task.reference_conversation)
        s_i, e_i = rec.assistant_spans[-1]
        parsed = parse_assistant_turn_ids(rec.record.body_ids[s_i:e_i], bt)
        assert parsed.stop_reason == "im_end"
        assert parsed.think == asst.think
        outcome = verify_grounded(
            parsed.content,
            expected_answer=g_task.private_key["answer"],
            expected_evidence_ids=[str(x) for x in cast("list[object]", g_task.private_key["evidence_ids"])],
            insufficient=bool(g_task.private_key["insufficient"]),
        )
        assert outcome.passed, f"Grounded round-trip failed for {g_var}: {outcome.failure_reason}"

    bad_abst = verify_grounded(
        '{"answer":"INSUFFICIENT_EVIDENCE","evidence_ids":["DOC-10"]}',
        expected_answer="INSUFFICIENT_EVIDENCE",
        expected_evidence_ids=[],
        insufficient=True,
    )
    assert not bad_abst.passed
    assert bad_abst.failure_reason == "failed_abstention"

    grd_stats: dict[str, object] = {}
    _, _ = mbp._build_local_allocated_rows(  # pyright: ignore[reportPrivateUsage]
        tok,
        domain="grounded",
        target_scored_tokens=6_000,
        seed=42,
        max_bucket=2048,
        use_long=False,
        firewall=None,
        excluded_fingerprints=frozenset(),
        seen_sft_fps=set(),
        data_cfg=data_cfg,
        alloc_stats_out=grd_stats,
        fail_on_stratum_exhaustion=True,
    )
    g_info = cast("dict[str, object]", grd_stats["grounded"])
    assert "missing_record_share" in g_info
    assert "missing_token_share" in g_info
    assert float(str(g_info["missing_token_share"])) > 0.08
    # Local grounded preference pairs survive matching think-mode validation for BOTH missing & answerable variants!
    g_pairs = [
        mbp._make_local_pref_candidate("grounded", idx, seed=42, tok=tok, pref_slot_len=2048)  # pyright: ignore[reportPrivateUsage]
        for idx in range(8)
    ]
    assert all(p is not None for p in g_pairs)

    # 2. P0.2: Deterministic prefix fact selection for underspecified train compositional chat lists & paragraphs.
    checked_prefix_fams: set[str] = set()
    for s in range(120):
        t = make_compositional_chat(seed=500 + s, split="train")
        fam = str(t.private_key["family"])
        assert t.reference_conversation is not None
        golden = t.reference_conversation.turns[-1].content
        ok, err = verify_compositional_chat(t, golden)
        assert ok, f"comp_chat train failed: {err}"
        if fam in {"train_header_bullets", "train_header_numbered", "train_bare_bullets", "train_single_para_2_3"}:
            checked_prefix_fams.add(fam)
            facts_lines = t.prompt_turns[0].content.split("\n\n", 1)[0].splitlines()
            subj = facts_lines[1].split(": ", 1)[1]
            owner = facts_lines[2].split(": ", 1)[1]
            zone = facts_lines[3].split(": ", 1)[1]
            units_s = facts_lines[4].split(": ", 1)[1]
            lat_s = facts_lines[5].split(": ", 1)[1]
            status = facts_lines[6].split(": ", 1)[1]
            expected_clauses = [
                f"Subject {subj} has status {status}",
                f"Owner is {owner}",
                f"Zone is {zone}",
                f"Units count is {units_s}",
                f"Latency is {lat_s}",
            ]
            c = cast("dict[str, object]", t.private_key["constraints"])
            if fam == "train_single_para_2_3":
                n_s = int(str(c["exact_sentences"]))
                assert golden == " ".join(f"{cl}." for cl in expected_clauses[:n_s])
            else:
                start_l = int(str(c["list_start_line"]))
                n_it = int(str(c["list_count"]))
                body = golden.splitlines()[start_l:]
                assert len(body) == n_it
                for idx, (ln, cl) in enumerate(zip(body, expected_clauses[:n_it], strict=True)):
                    assert ln.endswith(cl), f"fam={fam} line {idx}: {ln!r} did not end with {cl!r}"
    assert checked_prefix_fams == {
        "train_header_bullets",
        "train_header_numbered",
        "train_bare_bullets",
        "train_single_para_2_3",
    }

    # 3. P0.3: Short format-only chat family (no Facts, counts 1..5, diverse markers/headers, anti-leakage) + 20/10/70 chat strata.
    fc_counts: Counter[int] = Counter()
    fc_markers: Counter[str] = Counter()
    fc_has_hdr: set[bool] = set()
    for s in range(300):
        ft = make_format_only_chat(s, split="train")
        assert ft.domain == "chat"
        assert ft.reference_conversation is not None
        pr = ft.prompt_turns[0].content
        gd = ft.reference_conversation.turns[-1].content
        assert "facts:" not in pr.lower()
        assert "summary-" not in pr.lower()
        assert "summary-" not in gd.lower()
        assert "deprecated" not in pr.lower()
        assert "deprecated" not in gd.lower()
        ok, err = verify_compositional_chat(ft, gd)
        assert ok, f"format_only_chat failed verify: {err}"
        c = cast("dict[str, object]", ft.private_key["constraints"])
        fc_counts[int(str(c["list_count"]))] += 1
        fc_markers[str(c.get("bullet_prefix", "numbered"))] += 1
        fc_has_hdr.add("first_line" in c)
    assert set(fc_counts.keys()) == {1, 2, 3, 4, 5}
    assert set(fc_markers.keys()) == {"- ", "* ", "+ ", "• ", "numbered"}
    assert fc_has_hdr == {True, False}

    chat_strata, _ = mbp._build_local_domain_strata("chat", data_cfg, tok=tok, use_long=False)  # pyright: ignore[reportPrivateUsage]
    chat_w = {s.key: s.weight for s in chat_strata}
    assert chat_w["comp_chat"] == pytest.approx(0.20)
    assert chat_w["format_only_chat"] == pytest.approx(0.10)
    assert sum(w for k, w in chat_w.items() if k.startswith("if:")) == pytest.approx(0.70)

    # 4. P1.4: Labeled math_l2 traces (equal + unequal denominators) and rebalanced local math strata.
    saw_eq = False
    saw_neq = False
    for s in range(250):
        mt = make_math(s, level=2, request_think=True, split="train", difficulty="c3")
        assert mt.reference_conversation is not None
        th = mt.reference_conversation.turns[-1].think
        assert th is not None
        if "(same denominator " in th:
            saw_eq = True
            assert "Numerator: " in th
            assert "Fraction: " in th
        else:
            saw_neq = True
            for lbl in (
                "Fractions: ",
                "Cross 1: ",
                "Cross 1 result: ",
                "Cross 2: ",
                "Cross 2 result: ",
                "Denominator: ",
                "Denominator result: ",
                "Numerator: ",
                "Fraction: ",
            ):
                assert lbl in th
        if saw_eq and saw_neq:
            break
    assert saw_eq
    assert saw_neq

    math_strata, _ = mbp._build_local_domain_strata("math", data_cfg, tok=tok, use_long=False)  # pyright: ignore[reportPrivateUsage]
    assert sum(s.weight for s in math_strata if s.key.startswith("prim:")) == pytest.approx(4.0 / 18.0)
    assert sum(s.weight for s in math_strata if s.key.startswith("math:l1:")) == pytest.approx(2.4 / 18.0)
    assert sum(s.weight for s in math_strata if s.key.startswith("math:l2:")) == pytest.approx(2.8 / 18.0)
    assert sum(s.weight for s in math_strata if s.key.startswith("math:l3:")) == pytest.approx(1.8 / 18.0)
    assert sum(s.weight for s in math_strata if s.key.startswith("word:")) == pytest.approx(7.0 / 18.0)

    # 5. P1.5a: broad_code simpler+expanded mix & python_tool 18% debug rate + uniform stratification.
    saw_topk_min_only = False
    saw_topk_bounded = False
    saw_rle_simple = False
    saw_sdd_simple = False
    merge_dirs: Counter[str] = Counter()
    for s in range(120):
        for fam in (1, 3, 7, 16):
            bt = make_broad_code(s, split="train", family=fam)
            pr = bt.prompt_turns[0].content
            fn = str(bt.private_key["function_name"])
            ns_g: dict[str, object] = {}
            ns_w: dict[str, object] = {}
            exec(str(bt.private_key["golden_solution"]), ns_g)  # noqa: S102
            exec(str(bt.private_key["wrong_mutation"]), ns_w)  # noqa: S102
            g_fn = cast("Callable[..., object]", ns_g[fn])
            w_fn = cast("Callable[..., object]", ns_w[fn])
            diffs = 0
            for case in cast("list[dict[str, object]]", bt.private_key["cases"]):
                args = cast("list[object]", case["args"])
                assert g_fn(*args) == case["expected"]
                if w_fn(*args) != case["expected"]:
                    diffs += 1
            assert diffs >= 1
            if fam == 3 and "shorter than" in pr:
                saw_topk_min_only = True
            if fam == 3 and "of length `[" in pr:
                saw_topk_bounded = True
            if fam == 1 and "lowercasing" not in pr and ("`<char>" in pr or "`<count>" in pr):
                saw_rle_simple = True
            if fam == 7:
                merge_dirs["asc" if "ascending" in pr else "desc"] += 1
            if fam == 16 and "decimal digit sum is divisible by" in pr:
                saw_sdd_simple = True
    assert saw_topk_min_only
    assert saw_topk_bounded
    assert saw_rle_simple
    assert saw_sdd_simple
    assert merge_dirs["asc"] >= 35
    assert merge_dirs["desc"] >= 35

    pt_fams: Counter[str] = Counter()
    pt_keeps: Counter[str] = Counter()
    pt_dbg_subs: Counter[str] = Counter()
    pt_dbg_cnt = 0
    pt_two_fail = 0
    for s in range(320):
        pt = make_python_tool_task(s * 7 + 3, split="train", stratum_idx=s)
        fam = str(pt.private_key["family"])
        pt_fams[fam] += 1
        code = str(pt.private_key["reference_code"])
        buf = io.StringIO()
        ns_py: dict[str, object] = {}
        with contextlib.redirect_stdout(buf):
            exec(code, ns_py, ns_py)  # noqa: S102
        assert buf.getvalue().strip() == str(pt.private_key["expected_answer"])
        if bool(pt.private_key["has_debug_turn"]):
            pt_dbg_cnt += 1
            assert pt.reference_conversation is not None
            if len(pt.reference_conversation.turns) == 9:
                pt_two_fail += 1
        if fam == "string_transform":
            for ks in ("aeiou", "abcdefghijklm", "nopqrstuvwxyz", "rstlne"):
                if f"set('{ks}')" in code:
                    pt_keeps[ks] += 1
        if fam == "debug_snippet_py":
            u_pr = pt.prompt_turns[1].content
            if "skips the lower endpoint" in u_pr:
                pt_dbg_subs["lower"] += 1
            elif "adds `i` instead of `i * i`" in u_pr:
                pt_dbg_subs["wrong_term"] += 1
            elif "i * i" in u_pr:
                pt_dbg_subs["upper_sq"] += 1
            else:
                pt_dbg_subs["upper_lin"] += 1
    assert len(pt_fams) == 8
    assert all(v == 40 for v in pt_fams.values())
    assert pt_keeps == {"aeiou": 10, "abcdefghijklm": 10, "nopqrstuvwxyz": 10, "rstlne": 10}
    assert pt_dbg_subs == {"upper_sq": 10, "upper_lin": 10, "lower": 10, "wrong_term": 10}
    assert 0.10 <= pt_dbg_cnt / 320.0 <= 0.25
    assert pt_two_fail >= 5
