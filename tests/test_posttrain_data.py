"""Tests for post-training wire masks, dataset adapters, tasks, EOD-isolated packing, and verification."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import pytest
import torch

from aro.data.benchmark_registry import write_verified_posttrain_suite
from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    PAD_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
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
    plan_bucket_schedule,
    publish_complete_marker,
    read_batch,
    read_pref_batch,
    resolve_steps_for_scored_target,
    scheduled_prefix_stats,
    verify_build,
)
from aro.data.posttrain_sources import (
    EXPLICIT_THINK_CUE,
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
    has_oversized_literal_expansion,
    has_unrequested_repetition,
    is_concise_code_conversation,
    is_long_form_chat_request,
    make_concise_python_conversation,
    math_problem_source_kind,
    passes_python_source_review,
    prepare_explicit_think_conversation,
    python_program_sha256,
    python_test_plan_with_reason,
    python_tests_sha256,
    verify_python_code_tests_batch,
    verify_python_code_tests_batch_detailed,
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
from tests.tiny_release import build_release
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from typing import Never

    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue
    from aro.train.posttrain_config import PostTrainDataConfig

_DEFAULT_DATA_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "posttrain" / "data.json"


def _default_data_cfg() -> PostTrainDataConfig:
    return load_data_config(_DEFAULT_DATA_CONFIG_PATH)


def _verify_fixture_python(
    programs: list[str], suites: list[list[str]]
) -> tuple[list[dict[str, object]], float]:
    """Exercise the verifier locally with the hand-written programs and tests in this module."""
    from tools.modal_build_posttrain import run_python_tests  # noqa: PLC0415

    return run_python_tests.local(programs, suites)


def _tiny_v5_tokenizer() -> Tokenizer:
    return train_tiny_tokenizer([
        "system\nuser\nassistant\ntool\nCompute 12 * 7 - 5. Write the final answer inside \\boxed{79}.",
        "Project Aurora is assigned to lead Nadia Okafor at hub Seattle. DOC-01 DOC-02",
        "def solve(nums: list[int]) -> int: return sum(x for x in nums if x > 3)",
        '{"id":"c0","name":"lookup_inventory","arguments":{"sku":"SKU-101"}}',
    ])


def _pair_row(prompt: str, chosen: str, rejected: str, **scores: float) -> dict[str, object]:
    """One single-turn preference row in the UltraFeedback/Orca message-list schema."""
    return {
        "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}],
        "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}],
        **scores,
    }


def _rehash_pref(build_dir: Path, slot_len: int) -> None:
    """Rebind the manifest and COMPLETE.json to edited preference shards, so only semantic checks can reject them."""
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    mp = build_dir / "manifest.json"
    m_obj = cast("dict[str, object]", json.loads(mp.read_text(encoding="utf-8")))
    p_dir = build_dir / f"pref_L{slot_len}"
    for key, name in (("ids", "ids.bin"), ("chosen_mask", "chosen_mask.bin"), ("rejected_mask", "rejected_mask.bin"), ("meta", "meta.jsonl")):
        m_obj[f"pref_{key}_sha256"] = hashlib.sha256((p_dir / name).read_bytes()).hexdigest()
    _ = mp.write_text(json.dumps(m_obj), encoding="utf-8")
    _ = (build_dir / "COMPLETE.json").write_text(
        json.dumps({"build_id": str(m_obj["build_id"]), "manifest_sha256": hashlib.sha256(mp.read_bytes()).hexdigest()}),
        encoding="utf-8",
    )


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


def test_training_record_action_mask_and_tool_continuation_match_the_wire() -> None:
    """Action mask starts right after generation prefix, includes all generated controls, and tool turns render in place."""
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


def test_strict_assistant_parser_rejects_malformed_calls_and_invalid_utf8() -> None:
    """Strict parser rejects duplicate JSON keys, extra envelope fields, trailing IDs, empty content/think."""
    tok = _tiny_v5_tokenizer()
    bt = _byte_table(tok)
    dup_ids = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"c0","id":"c1","name":"lookup","arguments":{}}', add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    assert parse_assistant_turn_ids(dup_ids, bt).stop_reason == "invalid_control"
    extra_ids = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"c0","name":"lookup","arguments":{},"extra":1}', add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    assert parse_assistant_turn_ids(extra_ids, bt).stop_reason == "invalid_control"
    good_call_ids = [TOOL_CALL_OPEN_ID, *tok.encode('{"id":"c0","name":"lookup","arguments":{}}', add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    good_call = parse_assistant_turn_ids(good_call_ids, bt)
    assert good_call.stop_reason == "im_end"
    assert good_call.tool_calls == (ToolCall("c0", "lookup", {}),)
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


def test_sources_require_a_pinned_revision() -> None:
    with pytest.raises(ValueError, match="40-hex"):
        _ = SourceSpec("bad", "math", "org/repo", None, "train", "short", "MIT")


def test_adapt_math_requires_one_unambiguous_matching_answer() -> None:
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
    assert mc.reasons == {"answer_mismatch": 7, "missing_fields": 1}


def test_adapt_code_requires_a_known_language_and_passing_opencodeinstruct_tests() -> None:
    cc = QuarantineCounter()
    py_res = adapt_code({"problem": "Sum", "solution": "```python\ndef f(): return 1\n```"}, counter=cc)
    assert py_res is not None
    assert py_res[1] == "python"
    sql_res = adapt_code({"input": "Select", "output": "SELECT 1;", "lang": "sql"}, counter=cc)
    assert sql_res is not None
    assert sql_res[1] == "sql"
    # OpenCodeInstruct requires passing Python test evidence (Round 3 #13)!
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": 0.0}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": True}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": "bad"}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": []}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": ["fail"]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [{"passed": False}]}, source_name="opencodeinstruct", counter=cc) is None
    # Round 4 P2-2: failed status dicts & out-of-range test scores MUST be rejected!
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [{"status": "failed"}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [{"unknown_key": "ok"}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [{"passed": True, "status": "failed"}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [{"result": False}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [{"verdict": 123}]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [["nested"]]}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [True, 1, {"result": True}]}, source_name="opencodeinstruct", counter=cc) is not None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": 2.5}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "tests_execution_status": [{"status": "passed"}]}, source_name="opencodeinstruct", counter=cc) is not None
    assert adapt_code({"input": "f", "output": "```javascript\nfunction f(){return 1}\n```", "average_test_score": 1.0}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```"}, source_name="opencodeinstruct", counter=cc) is None
    assert adapt_code({"input": "f", "output": "```python\ndef f(): return 1\n```", "average_test_score": 1.0, "tests_execution_status": ["pass"]}, source_name="opencodeinstruct", counter=cc) is not None
    assert adapt_code({"problem": "Sum", "solution": "plain text"}, counter=cc) is None
    assert adapt_code({"problem": "x", "solution": "```unknown\nfoo\n```"}, counter=cc) is None
    assert adapt_code({"problem": "", "solution": "x"}, counter=cc) is None
    assert cc.reasons == {
        "failed_or_missing_code_tests": 14,
        "non_python_opencodeinstruct": 1,
        "unverified_language": 2,
        "missing_fields": 1,
    }


def test_adapt_pair_checks_scores_prompts_think_mode_and_length() -> None:
    pc = QuarantineCounter()
    tok_p = _tiny_v5_tokenizer()
    uf = adapt_pair(
        {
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
    # The preference-review skill recovers source IDs without a tokenizer, then packs the pair.
    assert uf.chosen_body_ids is None
    assert pack_preference_pair(uf, tok_p, slot_len=64) is not None
    # UltraFeedback without scores MUST be rejected (Finding #24), and generated pair IDs are deterministic SHA-256!
    assert (
        adapt_pair(
            {
                "chosen": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
                "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bad!"}],
            },
            source="ultrafeedback",
            tok=tok_p,
            counter=pc,
        )
        is None
    )
    orca = adapt_pair(_pair_row("2+2?", "Four.", "Five."), source="orca", tok=tok_p, counter=pc)
    orca_again = adapt_pair(_pair_row("2+2?", "Four.", "Five."), source="orca", tok=tok_p)
    assert orca is not None
    assert orca_again is not None
    assert orca.pair_id == orca_again.pair_id
    # Token-length ratio includes think content.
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
            counter=pc,
        )
        is None
    )
    assert adapt_pair(_pair_row("q", "a", "b", score_chosen=float("nan"), score_rejected=1.0), source="ultrafeedback", tok=tok_p, counter=pc) is None
    assert adapt_pair(_pair_row("q", "a", "b", score_chosen=3.0, score_rejected=2.0), tok=tok_p, counter=pc) is None
    assert adapt_pair(_pair_row("q", "same", "same"), tok=tok_p, counter=pc) is None
    assert adapt_pair(_pair_row("q", "x" * 100, "y"), tok=tok_p, counter=pc) is None
    assert adapt_pair({"chosen": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "1"}], "rejected": [{"role": "user", "content": "B"}, {"role": "assistant", "content": "2"}]}, tok=tok_p, counter=pc) is None
    assert adapt_pair({"chosen": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "<think>t</think>1"}], "rejected": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "2"}]}, tok=tok_p, counter=pc) is None
    assert adapt_pair({"bad": 1}, tok=tok_p, counter=pc) is None
    assert adapt_pair({"chosen": [{"role": "bad", "content": "x"}], "rejected": [{"role": "user", "content": "y"}]}, tok=tok_p, counter=pc) is None
    assert adapt_pair(_pair_row("word " * 100, "ok", "no"), source="orca_dpo", tok=tok_p, max_slot_len=64, counter=pc) is None
    assert pc.reasons == {
        "missing_scores": 1,
        "nonfinite_scores": 1,
        "score_gap_too_small": 1,
        "identical_or_tool_pair": 1,
        "length_ratio_exceeded": 2,
        "prompt_mismatch": 1,
        "think_mode_mismatch": 1,
        "invalid_pair_schema": 2,
        "overlength_pair": 1,
    }


def test_math_answers_solve_the_stated_problem() -> None:
    import re  # noqa: PLC0415
    from fractions import Fraction  # noqa: PLC0415

    for seed in range(20):
        prompts = [make_math(seed, level=lvl, request_think=(lvl == 2)) for lvl in (1, 2, 3)]
        texts = [t.prompt_turns[0].content for t in prompts]
        product = re.match(r"Compute (\d+) \* (\d+) - (\d+)\.", texts[0])
        total = re.match(r"Express (\d+/\d+) \+ (\d+/\d+) as", texts[1])
        linear = re.match(r"Solve for x: (\d+)x ([+-]) (\d+) = (-?\d+)\.", texts[2])
        assert product
        assert total
        assert linear
        offset = int(linear[2] + linear[3])
        assert [t.private_key["expected_answer"] for t in prompts] == [
            str(int(product[1]) * int(product[2]) - int(product[3])),
            str(Fraction(total[1]) + Fraction(total[2])),
            str(Fraction(int(linear[4]) - offset, int(linear[1]))),
        ]
    with pytest.raises(ValueError, match="level"):
        _ = make_math(0, level=4)


def test_task_splits_are_disjoint_and_python_cases_catch_the_wrong_mutation() -> None:  # noqa: PLR0914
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


def test_long_tool_worlds_run_complete_chains_and_mention_only_offered_checks() -> None:
    """6/7/8-turn tool worlds execute complete chains and never instruct carrier checks on 6-call worlds."""
    tok = _tiny_v5_tokenizer()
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


def test_grounded_variants_share_a_world_and_scale_with_the_budget() -> None:
    tok = _tiny_v5_tokenizer()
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


def test_tool_world_simulator_answers_each_call_from_the_world_state() -> None:
    w0 = make_tool_world(seed=12, turns=4)
    # Odd seeds (e.g. RL/eval strided seeds) cover BOTH within-budget True and False, and reference trajectory has 4 calls + final JSON!
    odd_flags = {make_tool_world(seed=2 * k + 1, turns=4).within_budget for k in range(20)}
    assert odd_flags == {True, False}
    ref_conv = make_tool_world_reference_conversation(w0)
    assert sum(1 for t in ref_conv.turns if t.role == "assistant" and t.tool_calls) == 4
    assert ref_conv.turns[-1].role == "assistant"
    assert not ref_conv.turns[-1].tool_calls
    w1, t1 = advance(w0, [ToolCall("c0", "lookup_inventory", {"sku": w0.sku})])
    assert t1.tool_responses == (
        ToolResponse("c0", "lookup_inventory", {
            "sku": w0.sku, "unit_price": w0.unit_price, "stock": w0.quantity + 50,
            "primary_warehouse": w0.primary_warehouse, "backup_warehouse": w0.backup_warehouse,
        }),
    )
    w2, t2 = advance(w1, [ToolCall("c1", "check_warehouse", {"warehouse": w0.primary_warehouse})])
    w3, t3 = advance(w2, [ToolCall("c2", "check_warehouse", {"warehouse": w0.backup_warehouse})])
    w4, t4 = advance(w3, [ToolCall("c3", "quote_shipment", {"warehouse": w0.backup_warehouse, "quantity": w0.quantity})])
    assert list(w4.transitions_done) == [
        "lookup_inventory",
        "check_warehouse_primary",
        "check_warehouse_backup",
        "quote_shipment",
    ]
    offline, online, quote = (cast("dict[str, object]", t.tool_responses[0].content) for t in (t2, t3, t4))
    assert (offline["status"], offline["next_fallback"]) == ("offline", w0.backup_warehouse)
    assert (online["status"], online["handling_fee"]) == ("online", w0.backup_handling_fee)
    assert quote["shipping_cost"] == w0.quantity * w0.shipping_per_unit
    # The quoted figures add up to the total the final answer is graded against.
    assert w0.expected_final_total == (
        w0.quantity * w0.unit_price + w0.quantity * w0.shipping_per_unit + w0.backup_handling_fee
    )
    with pytest.raises(ValueError, match="turns"):
        _ = make_tool_world(0, turns=2)


def test_final_reply_only_packs_each_correction_and_masks_broken_drafts(tmp_path: Path) -> None:  # noqa: PLR0914
    """Verify both endpoints in one real shifted window and reject an all-turn policy substitution."""
    import json  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    turns = [
        (ChatTurn("user", f"Add {n} and 1"), ChatTurn("assistant", "99"), ChatTurn("user", "Try again."))
        for n in (1, 2)
    ]
    conversations = [ChatConversation((*t, ChatTurn("assistant", str(i + 2)))) for i, t in enumerate(turns)]
    rows = [PostTrainRow(str(i), str(i), "chat", "local", conv) for i, conv in enumerate(conversations)]
    # Both assistant turns are valid in a regular dialogue in the same packed window.
    regular = (ChatTurn("user", "Count to one"), ChatTurn("assistant", "1"), ChatTurn("user", "Now double two"))
    turns.append(regular)
    rows.append(PostTrainRow("good", "good", "chat", "dialogue", ChatConversation((*regular, ChatTurn("assistant", "4")))))
    recipe = PostTrainBuildRecipe(build_id="correct", sft_final_only_sources=("local",))
    manifest = build_shards(rows, recipe, tok, tmp_path, tokenizer_sha256="a" * 64)
    assert manifest == verify_build(tmp_path, require_complete=False)
    assert manifest.sft_final_only_sources == ("local",)
    assert manifest.buckets[2048].num_windows == 1
    batch = read_batch(tmp_path, 0, 0)
    y, mask = batch.y[0], batch.mask[0]
    ends = cast("list[int]", (y == EOD_ID).nonzero().flatten().tolist())  # pyright: ignore[reportUnknownMemberType]
    start = 0
    for end in ends:
        hits = [i for i, t in enumerate(turns) if torch.equal(
            y[start:start + len(render_generation_prefix(tok, t))], torch.tensor(render_generation_prefix(tok, t)),
        )]
        assert len(hits) == 1
        answer = [*tok.encode(str(hits[0] + 2), add_special_tokens=False).ids, IM_END_ID]
        if hits[0] == 2:
            assert y[start:end][mask[start:end]].tolist() == [*tok.encode("1").ids, IM_END_ID, *answer]  # pyright: ignore[reportUnknownMemberType]
        else:
            assert not mask[start:end - len(answer)].any()
        assert mask[end - len(answer):end].all()
        assert torch.equal(y[end - len(answer):end], torch.tensor(answer))
        start = end + 1
    assert len(ends) == 3
    assert not mask[start:].any()
    assert mask.sum().item() == manifest.domain_scored_tokens["chat"]
    with pytest.raises(ValueError, match="cached labels"):
        _ = build_shards([replace(rows[0], scored_tokens=5)], recipe, tok, tmp_path, tokenizer_sha256="a" * 64)
    path = tmp_path / "manifest.json"
    raw = cast("dict[str, object]", json.loads(path.read_text()))
    del raw["sft_final_only_sources"]
    _ = path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="wire-derived"):
        _ = verify_build(tmp_path, require_complete=False)


def test_packing_shard_build_verify_and_corruption_detection(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Builds, packs, deduplicates, firewalls, reads back the packed tokens, and detects corrupt/partial builds."""
    import json  # noqa: PLC0415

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

    pair = adapt_pair(_pair_row("2+2?", "The answer is 4.", "The answer is 5."), source="local", tok=tok)
    assert pair is not None
    recipe = PostTrainBuildRecipe(build_id="pt_test", buckets=(256, 512), firewall_fingerprints=frozenset({fw_fp}))
    out_a = tmp_path / "build_a"
    out_b = tmp_path / "build_b"
    man_a = build_release(rows, recipe, tok, out_a, pairs=[pair], pref_slot_len=256)
    man_b = build_release(rows, recipe, tok, out_b, pairs=[pair], pref_slot_len=256)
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
    assert torch.equal(batch.x[:, 1:], batch.y[:, :-1])
    # Exactly the assistant actions of the packed records are scored, in packing order.
    first_window = (out_a / "sft_L256" / "meta.jsonl").read_text(encoding="utf-8").splitlines()[0]
    records = {r.row_id: render_training_record(tok, r.conversation) for r in rows if r.conversation is not None}
    packed = [records[rid] for rid in cast("dict[str, list[str]]", json.loads(first_window))["record_ids"]]
    scored_ids = [
        tid
        for rec in packed
        for tid, scored in zip(rec.record.body_ids, rec.assistant_action_mask, strict=True)
        if scored
    ]
    assert torch.equal(batch.y[batch.mask], torch.tensor(scored_ids))

    px, py, cm, rm, pidxs = read_pref_batch(out_a, step=0, rank=0, world_size=1, slot_len=256, local_pairs=1)
    assert pidxs == (0,)
    assert px.shape == py.shape == cm.shape == rm.shape == (1, 256)
    assert torch.equal(px[:, 1:], py[:, :-1])
    for mask, body, span in (
        (cm, pair.chosen_body_ids, pair.chosen_final_span),
        (rm, pair.rejected_body_ids, pair.rejected_final_span),
    ):
        assert body is not None
        assert span is not None
        assert torch.equal(py[mask], torch.tensor(body[slice(*span)]))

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
    sched_long = plan_bucket_schedule(mix_man, total_steps=16, batch_positions=8192, world_size=1, long_fraction=0.125, allow_wrap=False)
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
        tokenizer_sha256="0" * 64,
    )
    assert man_fw.dropped_firewall == 1
    assert man_fw.pref_pairs == 1
    assert not (out_fw / "COMPLETE.json").exists()
    assert verify_build(out_fw, require_complete=False) == man_fw
    _ = (out_fw / "build_receipt.json").write_text("{}", encoding="utf-8")
    _ = publish_complete_marker(out_fw)
    assert verify_build(out_fw, require_complete=True) == man_fw

    # Corrupt mask & partial publication detection.
    _ = (out_a / "sft_L256" / "mask.bin").write_bytes(b"\xff")
    with pytest.raises(ValueError, match=r"Corrupt mask\.bin"):
        _ = verify_build(out_a)
    (out_b / "COMPLETE.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        _ = verify_build(out_b)

    assert pack_preference_pair(pair, tok, slot_len=8) is None


def test_grounded_filler_adds_documents_and_moves_the_evidence() -> None:
    tok = _tiny_v5_tokenizer()
    g_long = make_grounded(3, tok, 1024, variant="normal")
    assert g_long.prompt_turns[0].content.count("[DOC-") >= 5
    # Evidence does not always sit in the leading documents.
    assert g_long.private_key["evidence_ids"] != ["DOC-01", "DOC-02", "DOC-03"]


def test_build_and_reader_guards_and_shard_digests(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Builds reject bad recipes, readers reject bad ranks and undersized shards, and every shard digest is checked."""
    tok = _tiny_v5_tokenizer()
    t0 = make_math(seed=1, level=1, difficulty="c0")
    assert t0.reference_conversation is not None
    row = PostTrainRow("r0", "g0", "math", "local", t0.reference_conversation)
    fw_pair = adapt_pair(_pair_row("Q", "Good", "Bad"), tok=tok)
    big_pair = adapt_pair(_pair_row("word " * 120, "Good", "Bad"), tok=tok)
    ok_pair = adapt_pair(_pair_row("Ok?", "Yes.", "No."), tok=tok)
    assert fw_pair is not None
    assert big_pair is not None
    assert ok_pair is not None
    fw_fp = normalize_fingerprint("Q\nGood\nBad")

    with pytest.raises(ValueError, match="non-empty"):
        _ = build_release([row], PostTrainBuildRecipe("b", buckets=()), tok, tmp_path / "empty_b")
    with pytest.raises(ValueError, match="utilization"):
        _ = build_release([row], PostTrainBuildRecipe("b", buckets=(512,), min_utilization=0.99), tok, tmp_path / "low_u")

    out = tmp_path / "verify_checks"
    man = build_release(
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
        _ = plan_bucket_schedule(man, total_steps=4, batch_positions=256, world_size=1, long_fraction=0.125, allow_wrap=False)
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
    mt_man = build_release([row], PostTrainBuildRecipe("mt", buckets=(128,)), tok, mt_out, pairs=[mt_pair], pref_slot_len=256)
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
    man_np = build_release([row], PostTrainBuildRecipe("np", buckets=(256,)), tok, no_pref)
    assert man_np.pref_pairs == 0
    assert verify_build(no_pref).pref_pairs == 0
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
            allow_wrap=False,
        )
    with pytest.raises(ValueError, match="No occupied SFT bucket"):
        _ = plan_bucket_schedule(man_np, total_steps=1, batch_positions=100, world_size=1, allow_wrap=False)


def test_verify_build_rejects_rehashed_semantic_corruption(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Shards whose digests were rebound after tampering still fail the mask, EOD, and row-count checks."""
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    t0 = make_math(seed=1, level=1, difficulty="c0")
    assert t0.reference_conversation is not None
    row = PostTrainRow("r0", "g0", "math", "local", t0.reference_conversation)
    ok_pair = adapt_pair(_pair_row("Ok?", "Yes.", "No."), tok=tok)
    assert ok_pair is not None
    sem_dir = tmp_path / "pref_sem"
    _ = build_release([row], PostTrainBuildRecipe("s", buckets=(256,)), tok, sem_dir, pairs=[ok_pair], pref_slot_len=128)

    p_dir = sem_dir / "pref_L128"
    orig_ids = (p_dir / "ids.bin").read_bytes()
    orig_cm = (p_dir / "chosen_mask.bin").read_bytes()
    orig_rm = (p_dir / "rejected_mask.bin").read_bytes()
    orig_meta = (p_dir / "meta.jsonl").read_bytes()

    # 1. Overlapping chosen/rejected masks rejected.
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_cm)
    _rehash_pref(sem_dir, 128)
    with pytest.raises(ValueError, match="overlap"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_rm)

    # 2. Missing leading EOD rejected.
    bad_ids = np.frombuffer(orig_ids, dtype="<u2").copy()
    bad_ids[0] = 5
    _ = (p_dir / "ids.bin").write_bytes(bad_ids.tobytes())
    _rehash_pref(sem_dir, 128)
    with pytest.raises(ValueError, match="leading EOD"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "ids.bin").write_bytes(orig_ids)

    # 3. Zero scored tokens in branch rejected.
    _ = (p_dir / "chosen_mask.bin").write_bytes(bytes(len(orig_cm)))
    _rehash_pref(sem_dir, 128)
    with pytest.raises(ValueError, match="zero scored"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "chosen_mask.bin").write_bytes(orig_cm)

    # 4. Meta row count mismatch rejected.
    _ = (p_dir / "meta.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    _rehash_pref(sem_dir, 128)
    with pytest.raises(ValueError, match="row count"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "meta.jsonl").write_bytes(orig_meta)
    _rehash_pref(sem_dir, 128)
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
    _rehash_pref(sem_dir, 128)
    with pytest.raises(ValueError, match="inverted or misaligned"):
        _ = verify_build(sem_dir)
    _ = (p_dir / "chosen_mask.bin").write_bytes(orig_cm)
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_rm)
    _rehash_pref(sem_dir, 128)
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


def test_wire_assistant_mask_and_preference_layout_rejections(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """`verify_build` rejects forged preference shards with malformed wire layout, mismatched prompts, or unclosed turns."""
    import numpy as np  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    t0 = make_math(seed=1, level=1, difficulty="c0")
    assert t0.reference_conversation is not None
    row = PostTrainRow("r0", "g0", "math", "local", t0.reference_conversation)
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

    pref_dir = tmp_path / "forged_pref"
    man = build_release([row], PostTrainBuildRecipe("fp", buckets=(256,)), tok, pref_dir, pairs=[mt_pair], pref_slot_len=256)
    assert man.pref_pairs == 1
    p_dir = pref_dir / "pref_L256"
    orig_ids = (p_dir / "ids.bin").read_bytes()
    orig_cm = (p_dir / "chosen_mask.bin").read_bytes()
    orig_rm = (p_dir / "rejected_mask.bin").read_bytes()

    base_ids = np.frombuffer(orig_ids, dtype="<u2")
    base_list = cast("list[int]", base_ids.tolist())
    base_cm = np.unpackbits(np.frombuffer(orig_cm, dtype=np.uint8), bitorder="little")[: len(base_list)]
    base_rm = np.unpackbits(np.frombuffer(orig_rm, dtype=np.uint8), bitorder="little")[: len(base_list)]
    cm_list = cast("list[int]", base_cm.tolist())
    rm_list = cast("list[int]", base_rm.tolist())
    eods = [idx for idx, tid in enumerate(base_list) if tid == EOD_ID]
    assert len(eods) >= 3
    sep1, sep2 = eods[1], eods[2]
    assert sep2 + 1 < len(base_list)

    # 1. Trailing non-PAD token after closing EOD is rejected.
    bad_trail = base_ids.copy()
    bad_trail[sep2 + 1] = 99
    _ = (p_dir / "ids.bin").write_bytes(bad_trail.tobytes())
    _rehash_pref(pref_dir, 256)
    with pytest.raises(ValueError, match="non-PAD"):
        _ = verify_build(pref_dir)
    _ = (p_dir / "ids.bin").write_bytes(orig_ids)

    # 2. Rejected branch mask not terminating at IM_END_ID is rejected.
    r_active = [idx for idx, bit in enumerate(rm_list) if bit != 0]
    bad_end = base_rm.copy()
    bad_end[r_active[-1]] = 0
    _ = (p_dir / "rejected_mask.bin").write_bytes(np.packbits(bad_end, bitorder="little").tobytes())
    _rehash_pref(pref_dir, 256)
    with pytest.raises(ValueError, match="IM_END_ID"):
        _ = verify_build(pref_dir)
    _ = (p_dir / "rejected_mask.bin").write_bytes(orig_rm)

    # 3. Prompt-prefix mismatch between chosen and rejected branches is rejected.
    diff_prompt = base_ids.copy()
    diff_prompt[sep1 + 2] = 77 if base_list[sep1 + 2] != 77 else 78
    _ = (p_dir / "ids.bin").write_bytes(diff_prompt.tobytes())
    _rehash_pref(pref_dir, 256)
    with pytest.raises(ValueError, match="different prompt prefixes"):
        _ = verify_build(pref_dir)
    _ = (p_dir / "ids.bin").write_bytes(orig_ids)

    # 4. Unclosed earlier multi-turn assistant span inside shared history is rejected.
    c_start = next(idx for idx, bit in enumerate(cm_list) if bit != 0)
    r_start = r_active[0]
    hdr = man.assistant_header_ids
    hdr_len = len(hdr)
    first_asst_rel = next(
        pos for pos in range(c_start - hdr_len) if tuple(base_list[1 + pos : 1 + pos + hdr_len]) == hdr
    )
    first_im_end_rel = next(
        pos for pos in range(first_asst_rel + hdr_len, c_start - 1) if base_list[1 + pos] == IM_END_ID
    )
    unclosed = base_ids.copy()
    unclosed[1 + first_im_end_rel] = PAD_ID
    unclosed[sep1 + 1 + first_im_end_rel] = PAD_ID
    assert np.array_equal(unclosed[1:c_start], unclosed[sep1 + 1 : r_start])
    _ = (p_dir / "ids.bin").write_bytes(unclosed.tobytes())
    _rehash_pref(pref_dir, 256)
    with pytest.raises(ValueError, match="unclosed assistant turn"):
        _ = verify_build(pref_dir)
    _ = (p_dir / "ids.bin").write_bytes(orig_ids)

    # 5. Missing wire assistant turn header in both branches is rejected.
    no_hdr = base_ids.copy()
    for pos in range(1, sep1 - hdr_len + 1):
        if tuple(base_list[pos : pos + hdr_len]) == hdr:
            no_hdr[pos] = 88
    for pos in range(sep1 + 1, sep2 - hdr_len + 1):
        if tuple(base_list[pos : pos + hdr_len]) == hdr:
            no_hdr[pos] = 88
    _ = (p_dir / "ids.bin").write_bytes(no_hdr.tobytes())
    _rehash_pref(pref_dir, 256)
    with pytest.raises(ValueError, match="missing wire assistant turn"):
        _ = verify_build(pref_dir)
    _ = (p_dir / "ids.bin").write_bytes(orig_ids)

    _rehash_pref(pref_dir, 256)
    assert verify_build(pref_dir).pref_pairs == 1


def test_canonical_keys_keep_equivalent_problems_in_one_split() -> None:
    """Canonical split keys eliminate equivalent math fractions & equivalent integer predicates across splits."""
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


def test_frozen_exclusions_cover_long_panels_and_local_preferences_fill_their_quota() -> None:
    """Frozen eval exclusions include 6-call & 8-call long tool worlds and 7168-token grounding across all 4 variants."""
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from tools.modal_build_posttrain import (  # noqa: PLC0415
        build_frozen_eval_exclusions,
        build_local_preference_pairs,
    )

    tok = _tiny_v5_tokenizer()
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


def test_schedule_and_production_validation_reject_undersized_or_skewed_releases() -> None:
    """Non-wrapping scheduler & production validation reject undersized bucket batches and skewed domain shares."""
    from aro.data.posttrain_data import BucketStats  # noqa: PLC0415
    from tools.modal_build_posttrain import validate_production_release  # noqa: PLC0415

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

    # 5. P1-5: per-domain validation accepts balanced shares and rejects a skewed grounded share.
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


def test_interleaving_spreads_preference_sources_across_the_prefix() -> None:
    """Interleaving spreads UltraFeedback, Orca, and Local across the prefix (not all local first)."""
    from tools.modal_build_posttrain import (  # noqa: PLC0415
        build_local_preference_pairs,
        interleave_preference_pairs,
    )

    tok = _tiny_v5_tokenizer()
    uf_pairs = [
        p
        for i in range(8)
        if (
            p := adapt_pair(
                _pair_row(f"UF {i}?", f"Good UF {i}.", f"Bad UF {i}.", score_chosen=5.0, score_rejected=1.0),
                source="ultrafeedback",
                tok=tok,
            )
        )
        is not None
    ]
    orca_pairs = [
        p
        for i in range(4)
        if (
            p := adapt_pair(
                _pair_row(f"Orca {i}?", f"Good Orca {i}.", f"Bad Orca {i}."),
                source="orca_dpo",
                tok=tok,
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


def test_scored_token_build_hits_domain_shares_and_local_caps(tmp_path: Path) -> None:
    """A full scored-token production build hits all 6 configured domain shares and local caps."""
    from tools.modal_build_posttrain import build_posttrain_release  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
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
                _pair_row(
                    f"Compare {spec.name} topic {i}?",
                    f"Thorough accurate explanation {i} for {spec.name}.",
                    f"Incomplete weak explanation {i} for {spec.name}.",
                    score_chosen=5.0,
                    score_rejected=1.0,
                )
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
        python_verifier=_verify_fixture_python,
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


def test_default_data_config_shares_are_consistent() -> None:
    """`configs/posttrain/data.json` shares sum to 1.00 and local shares stay under the cap."""
    data_cfg = _default_data_cfg()
    assert sum(data_cfg.domain_shares.values()) == pytest.approx(1.0)
    assert sum(data_cfg.local_shares.values()) <= data_cfg.max_local_scored_share
    for dom, target in data_cfg.domain_shares.items():
        hf_sum = sum(data_cfg.hf_source_shares[dom].values())
        loc_sum = data_cfg.local_shares.get(dom, 0.0)
        assert hf_sum + loc_sum == pytest.approx(target), f"Domain {dom} mismatch"
    mag_target = data_cfg.hf_source_shares["code"]["magicoder_oss"]
    assert pytest.approx(mag_target) == data_cfg.magicoder_python_share + data_cfg.magicoder_non_python_share


def test_direct_chat_drops_think_rows_and_redistributes_the_shortfall() -> None:
    """Direct-answer chat enforces forbid_think=True and its shortfall moves to compatible chat HF sources."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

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
    everyday_scored = sum(sum(r.assistant_action_mask or ()) for r in chat_rows if r.source == "smoltalk2_everyday")
    assert chat_shortfalls["smoltalk2_everyday"] == 400 - everyday_scored > 0
    total_chat_scored = sum(sum(1 for m in (r.assistant_action_mask or ()) if m) for r in chat_rows)
    assert total_chat_scored >= 1_000


def test_smolagents_final_answer_call_becomes_a_plain_reply() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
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


def test_verbose_python_is_made_concise_without_scanning_the_whole_stream() -> None:
    """OpenCodeInstruct converts verbose passing Python rows on the first pass to reach the concise share."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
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
        python_verifier=_verify_fixture_python,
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


def test_ingestion_rejects_both_huge_and_slightly_overlength_rows() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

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
    assert ot_stats["openthoughts3"]["rejected"] == {"overlength": 2}


def test_adapt_hotpotqa_cites_supporting_documents() -> None:
    """Valid rows format [DOC-XX] and verify supporting facts; invalid rows quarantine under a specific reason."""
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
    assert (
        adapt_hotpotqa(
            {
                "question": "Who?",
                "answer": "Bob",
                "context": {"title": ["A"], "sentences": []},
                "supporting_facts": {"title": ["A"], "sent_id": [0]},
            },
            hq_c,
        )
        is None
    )
    assert hq_c.reasons == {
        "missing_supporting_fact_in_context": 2,
        "missing_fields": 1,
        "invalid_context_schema": 4,
        "invalid_supporting_facts": 1,
    }


def test_adapt_codefeedback_rejects_overlap_and_mismatched_fences() -> None:
    """Rejects Magicoder/OSS-Instruct overlap, unknown lang, or mismatched/empty fence."""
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
    assert cf_c.reasons == {
        "overlapping_magicoder_resource": 2,
        "missing_or_mismatched_code_fence": 2,
        "missing_fields": 1,
        "unverified_language": 1,
    }


def test_opencodeinstruct_status_accepts_lists_and_json_strings() -> None:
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

    assert oci_c.reasons == {"failed_or_missing_code_tests": 2}


def test_concise_code_excludes_docstrings_prose_and_long_programs() -> None:
    """is_concise_code_conversation distinguishes concise executable blocks from bloated docstrings/prose."""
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
    assert is_concise_code_conversation(concise_conv) is True
    assert is_concise_code_conversation(one_line_intro) is True
    assert is_concise_code_conversation(sphinx_bloat) is False
    assert is_concise_code_conversation(long_prose) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\nx=1\n```", think="t")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\n" + "x = 1\n" * 120 + "```")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "plain text no fence")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\n   \n```")))) is False
    assert is_concise_code_conversation(ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\nx=1\n```\nLine A.\nLine B.")))) is False


def test_compositional_chat_verifier_separates_golden_from_corrupted_answers() -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """Compositional chat is self-verified, split-disjoint, and never reproduces the SUMMARY- + deprecated eval template."""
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


def test_broad_code_goldens_pass_and_wrong_mutations_fail_in_every_split() -> None:
    """Golden passes all tests, wrong mutation fails >=1, and prompts are strictly split-disjoint."""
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
    # Families 12..17 must remain distinct from family 11 across seeds.
    fam11_fns = {
        str(make_broad_code(seed=s, split="train", family=11).private_key["function_name"]) for s in range(24)
    }
    for fam_id in range(12, 18):
        fam_fns = {
            str(make_broad_code(seed=s, split="train", family=fam_id).private_key["function_name"]) for s in range(24)
        }
        assert fam_fns.isdisjoint(fam11_fns)
    assert bc_prompts["train"].isdisjoint(bc_prompts["dev"])
    assert bc_prompts["train"].isdisjoint(bc_prompts["locked"])
    assert bc_prompts["dev"].isdisjoint(bc_prompts["locked"])


def test_frozen_exclusions_cover_expanded_code_and_chat_panels() -> None:
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from tools.modal_build_posttrain import (  # noqa: PLC0415
        EXPANDED_BROAD_CODE_SEED_OFFSET,
        EXPANDED_COMP_CHAT_SEED_OFFSET,
        build_frozen_eval_exclusions,
    )

    tok = _tiny_v5_tokenizer()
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


def test_balanced_packing_mixes_every_update_and_resolves_scored_targets(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Verify balanced packing, intermediate checkpoint mix, zero repetition, and resolve_steps."""
    import json  # noqa: PLC0415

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
    man = build_release(rows, recipe, tok, out_dir)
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


def test_resolve_steps_reaches_the_target_across_short_and_long_buckets(tmp_path: Path) -> None:
    """`long_fraction > 0` resolution returns the first step count whose schedule reaches the target."""
    tok = _tiny_v5_tokenizer()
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
    mb_man = build_release(
        mb_rows,
        PostTrainBuildRecipe("pt_mb", buckets=(2048, 4096), batch_positions=4096, balance_block_updates=2),
        tok,
        mb_dir,
    )
    assert 2048 in mb_man.buckets
    assert 4096 in mb_man.buckets
    mb_target = 4_000
    mb_steps = resolve_steps_for_scored_target(
        mb_man, mb_dir, mb_target, 4096, 1, 4096, long_fraction=0.5, allow_wrap=False
    )
    assert mb_steps > 1
    below, at = (
        scheduled_prefix_stats(
            mb_man, mb_dir, total_steps=n, batch_positions=4096, world_size=1, long_fraction=0.5, allow_wrap=False
        )
        for n in (mb_steps - 1, mb_steps)
    )
    assert int(str(below["total_scored_tokens"])) < mb_target <= int(str(at["total_scored_tokens"]))
    assert set(cast("dict[str, int]", at["domain_scored_tokens"])) == {"chat", "grounded"}


def test_sft_only_build_skips_preferences(tmp_path: Path) -> None:
    """SFT-only build (`pref_pairs=0`) skips preference shards cleanly and passes validation."""
    from tools.modal_build_posttrain import build_posttrain_release  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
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
        python_verifier=_verify_fixture_python,
        sft_scored_tokens=48_000,
        pref_pairs=0,
        eval_exclusion_cases=4,
    )
    assert sft_only_man.pref_pairs == 0
    assert pref_sources_touched == []
    assert not (tmp_path / "posttrain" / "data" / "pt_sft_only" / "pref_L2048").exists()
    assert sft_only_rec["pref_pairs_target"] == 0


def test_production_validation_enforces_local_caps_and_concise_python_share() -> None:
    from aro.data.posttrain_data import BucketStats  # noqa: PLC0415
    from tools.modal_build_posttrain import validate_production_release  # noqa: PLC0415

    sft_only_cfg = replace(_default_data_cfg(), sft_scored_tokens=33_554_432, world_size=1, pref_pairs=0)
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


def test_resolve_steps_for_scored_target_edge_cases(tmp_path: Path) -> None:
    """`resolve_steps_for_scored_target` handles wrap doubling accurately and rejects unschedulable batch capacity."""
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
    man = build_release(
        rows,
        PostTrainBuildRecipe("b_edge", buckets=(512,), batch_positions=1024),
        tok,
        b_dir,
        is_fixture=True,
    )
    # Wrapping doubles `hi` cleanly for large targets and returns the exact minimal step count >= target.
    steps_wrap = resolve_steps_for_scored_target(man, b_dir, 50_000, batch_positions=1024, world_size=1, allow_wrap=True)
    assert steps_wrap > 10
    at_target = scheduled_prefix_stats(
        man, b_dir, total_steps=steps_wrap, batch_positions=1024, world_size=1, allow_wrap=True
    )
    below_target = scheduled_prefix_stats(
        man, b_dir, total_steps=steps_wrap - 1, batch_positions=1024, world_size=1, allow_wrap=True
    )
    assert int(str(at_target["total_scored_tokens"])) >= 50_000
    assert int(str(below_target["total_scored_tokens"])) < 50_000
    # Batch larger than total available windows fails closed.
    with pytest.raises(ValueError, match="Insufficient complete SFT"):
        _ = resolve_steps_for_scored_target(man, b_dir, 1, batch_positions=65_536, world_size=1, allow_wrap=False)


def test_broad_code_eval_panels_are_unique_and_disjoint() -> None:  # noqa: PLR0914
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


def test_compositional_chat_states_only_supplied_numbers() -> None:
    """make_compositional_chat has zero fabricated facts and strictly split-disjoint families."""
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


def test_concise_python_strips_unrequested_docs_and_keeps_behavior() -> None:
    """Unsolicited docstrings & prose are stripped, comments & behavior kept, and explicit doc requests skipped."""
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
    namespace: dict[str, object] = {}
    exec(extracted_src, namespace)  # noqa: S102
    assert cast("Callable[[list[int]], int]", namespace["sum_even"])([1, 2, 3, 4]) == 6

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
            ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\ndef f(x): return x\n```", think="t")))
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
                    ChatTurn("assistant", "```python\ndef f(): return '" + ("a" * 1_205) + "'\n```"),
                )
            )
        )
        is None
    )
    assert make_concise_python_conversation(
        ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```python\ndef broken(:\n```")))
    ) is None
    assert make_concise_python_conversation(
        ChatConversation(turns=(ChatTurn("user", "Q"), ChatTurn("assistant", "```javascript\ndef f(x): return x\n```")))
    ) is None
    assert make_concise_python_conversation(
        ChatConversation(
            turns=(
                ChatTurn("user", "Q"),
                ChatTurn("assistant", "```python\ndef f(x): return x\n```\n```python\ndef g(x): return x\n```"),
            )
        )
    ) is None
    assert make_concise_python_conversation(
        ChatConversation(
            turns=(
                ChatTurn("user", "Q"),
                ChatTurn("assistant", "```python\ndef f():\n" + "\n".join(f"    x_{i} = {i}" for i in range(40)) + "\n```"),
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


def test_scored_ingestion_uses_actual_mix_and_preserves_source_floors() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    cfg = _default_data_cfg()
    tok = _tiny_v5_tokenizer()

    def check(code: int, required: int | None, *, code_source: str = "import") -> None:
        counts = {d: round(w * 10_000) for d, w in cfg.domain_shares.items()}
        counts["chat"] += counts["code"] - code
        counts["code"] = code
        rows = [
            PostTrainRow(d, d, d, code_source if d == "code" else "import", scored_tokens=n)
            for d, n in counts.items()
        ]
        mbp._check_unrecoverable_ingestion_deficits(  # pyright: ignore[reportPrivateUsage]
            rows, tok, data_cfg=cfg, target_total_scored=10_100, target_scored_req=required,
        )

    check(2900, 9990)
    with pytest.raises(ValueError, match="code="):
        check(2899, 9990)
    with pytest.raises(ValueError, match="code="):
        check(2900, None)
    with pytest.raises(ValueError, match="code="):
        check(2900, 9990, code_source="local_code")
    with pytest.raises(ValueError, match="ingested 10000"):
        check(3000, 10_001)


def test_unrecoverable_source_deficit_fails_before_packing(tmp_path: Path) -> None:
    """Unrecoverable ingestion deficit fails closed before packing (no shard directory is written)."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_deficit.json"
    tok.save(str(tok_file))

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
            python_verifier=_verify_fixture_python,
            sft_scored_tokens=8_000,
            pref_pairs=0,
            eval_exclusion_cases=4,
        )
    assert not (tmp_path / "posttrain" / "data" / "pt_deficit_fail").exists()


def test_compact_rows_need_tokens_and_honor_the_firewall(tmp_path: Path) -> None:
    from array import array  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

    with pytest.raises(ValueError, match="Compact PostTrainRow"):
        _ = build_release(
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
    man_compact = build_release(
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
    assert sum(b.scored_tokens for b in man_compact.buckets.values()) == sum(c_rec.assistant_action_mask)


def test_concise_code_bounds_prose_and_program_characters() -> None:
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
        python_verifier=_verify_fixture_python,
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
        cache_elapsed_s=3600,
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
    billed_hours = 1 + float(str(base_rec["elapsed_s"])) / 3600
    assert base_rec["cost_usd"] == pytest.approx(0.316512 * billed_hours, abs=0.0001)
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


def test_round2_compositional_chat_verifier_enforces_zone_and_numeric_facts() -> None:  # noqa: PLR0914
    """Replacing the stated zone with 'Atlantis' (or mutating numeric facts) fails 100% of dev and locked cases."""
    import re  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415
    from aro.data.posttrain_tasks import Task  # noqa: PLC0415

    zone_counts: dict[str, int] = {"dev": 0, "locked": 0}
    unit_counts: dict[str, int] = {"dev": 0, "locked": 0}
    latency_counts: dict[str, int] = {"dev": 0, "locked": 0}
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
                unit_counts[split] += 1
                bad_units = re.sub(rf"(?<!\w){re.escape(units_val)}(?!\w)", "999", golden)
                assert verify_compositional_chat(t, bad_units) == (False, f"missing_fact:{units_val}")
            if re.search(rf"(?<!\w){re.escape(lat_val)}(?!\w)", golden) is not None:
                latency_counts[split] += 1
                bad_lat = re.sub(rf"(?<!\w){re.escape(lat_val)}(?!\w)", "888", golden)
                assert verify_compositional_chat(t, bad_lat) == (False, f"missing_fact:{lat_val}")
    assert zone_counts["dev"] >= 20
    assert zone_counts["locked"] >= 100
    assert unit_counts["dev"] >= 5
    assert unit_counts["locked"] >= 50
    assert latency_counts["dev"] >= 1
    assert latency_counts["locked"] >= 15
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


def test_sft_python_tool_samples_only_successful_calls() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    for idx in range(64):
        conv = mbp._sample_py_tool(1000 + idx, idx)[0]  # pyright: ignore[reportPrivateUsage]
        assert conv is not None
        responses = [r.content for turn in conv.turns for r in turn.tool_responses]
        assert responses
        assert all(isinstance(result, dict) and result["ok"] is True for result in responses)


def test_python_tool_tasks_split_disjoint_frozen_exclusions_and_local_allocation(tmp_path: Path) -> None:  # noqa: PLR0914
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

    # Public release build allocates BOTH `local_tools` (warehouse) and `local_python_tool` (run_python) closed loops.
    tok_file = tmp_path / "tok_pytool.json"
    tok.save(str(tok_file))
    pub_dir = _write_verified_mock_public_cache(tmp_path / "pub_pytool")
    tools_cfg = replace(
        _default_data_cfg(),
        max_local_scored_share=1.0,
        max_local_record_share=1.0,
        share_tolerance=0.05,
        domain_shares={"chat": 0.60, "tools": 0.40},
        hf_source_shares={"chat": {}, "tools": {}},
        magicoder_python_share=0.0,
        magicoder_non_python_share=0.0,
        local_shares={"chat": 0.60, "tools": 0.40},
        local_python_tool_share=0.10,
    )
    man, _ = mbp.build_posttrain_release(
        data_cfg=tools_cfg,
        build_id="pt_local_tools_alloc",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        public_eval_cache_dir=pub_dir,
        is_fixture=False,
        hf_loader=lambda _spec: [],
        sft_scored_tokens=16_000,
        pref_pairs=0,
        eval_exclusion_cases=4,
    )
    # `local_python_tool_share` is a fraction of the whole corpus, taken out of the 0.40 tools share.
    total = sum(man.scored_tokens_by_source.values())
    assert man.scored_tokens_by_source["local_python_tool"] / total == pytest.approx(0.10, abs=0.03)
    assert man.scored_tokens_by_source["local_tools"] / total == pytest.approx(0.30, abs=0.03)
    assert man.tools_total_scored_tokens > 0
    assert man.tools_closed_scored_tokens == man.tools_total_scored_tokens


def test_round3_utf8_docstring_strip_preserves_same_line_code() -> None:
    """AST byte-offset handling never deletes executable code sharing a line with a multibyte docstring."""

    def _wrap_py(prompt: str, code: str) -> ChatConversation:
        return ChatConversation(turns=(ChatTurn("user", prompt), ChatTurn("assistant", f"```python\n{code}\n```")))

    cjk_single = 'def f(x):\n    "增加一个单位"; x += 1\n    return x'
    concise_cjk = make_concise_python_conversation(_wrap_py("Write a Python function f(x) that increments x by 1.", cjk_single))
    assert concise_cjk is not None
    code_cjk = concise_cjk.turns[-1].content.removeprefix("```python\n").removesuffix("\n```")
    assert "x += 1" in code_cjk
    ns: dict[str, object] = {}
    exec(code_cjk, ns, ns)  # noqa: S102
    assert cast("Callable[[int], int]", ns["f"])(10) == 11

    cjk_triple = 'def f(x):\n    """增加一个单位"""; x += 1\n    return x'
    assert make_concise_python_conversation(_wrap_py("Write a Python function f(x) that increments x by 1.", cjk_triple)) is None

    # Leading code before a docstring on a continuation line is also preserved.
    leading_single = 'def g(\n    x\n): "增加"; return x + 2'
    concise_lead = make_concise_python_conversation(_wrap_py("Write a Python function g(x) that adds 2 to x.", leading_single))
    assert concise_lead is not None
    code_lead = concise_lead.turns[-1].content.removeprefix("```python\n").removesuffix("\n```")
    assert "return x + 2" in code_lead
    ns_lead: dict[str, object] = {}
    exec(code_lead, ns_lead, ns_lead)  # noqa: S102
    assert cast("Callable[[int], int]", ns_lead["g"])(10) == 12

    leading_triple = 'def g(\n    x\n): """增加"""; return x + 2'
    assert make_concise_python_conversation(_wrap_py("Write a Python function g(x) that adds 2 to x.", leading_triple)) is None


def test_round4_docstring_strip_unicode_line_sep_and_dunder_doc() -> None:
    """Docstring stripping uses Python physical line breaks (not U+2028) and refuses to strip `__doc__` readers."""

    def _wrap_py(code: str, prompt: str = "Write a Python function.") -> ChatConversation:
        return ChatConversation(
            turns=(ChatTurn("user", prompt), ChatTurn("assistant", f"```python\n{code}```"))
        )

    # U+2028 inside a comment must NOT shift AST line numbers or turn `# ... return 1` into executable code.
    ls_comment = 'def f():\n    """Return 42."""\n    # old version\u2028    return 1\n    return 42\n'
    stripped_conv = make_concise_python_conversation(_wrap_py(ls_comment))
    assert stripped_conv is not None
    stripped = stripped_conv.turns[-1].content.removeprefix("```python\n").removesuffix("\n```")
    ns: dict[str, object] = {}
    exec(stripped, ns, ns)  # noqa: S102
    fn = cast("Callable[[], int]", ns["f"])
    assert fn() == 42

    # U+2028 before and inside a multilingual docstring must not raise UnicodeDecodeError or drop code.
    ls_multilingual = '# note\u2028still comment\ndef g():\n    """增加\u2028说明"""\n    return 42\n'
    stripped_ml_conv = make_concise_python_conversation(_wrap_py(ls_multilingual))
    assert stripped_ml_conv is not None
    stripped_ml = stripped_ml_conv.turns[-1].content.removeprefix("```python\n").removesuffix("\n```")
    ns_ml: dict[str, object] = {}
    exec(stripped_ml, ns_ml, ns_ml)  # noqa: S102
    fn_ml = cast("Callable[[], int]", ns_ml["g"])
    assert fn_ml() == 42

    # Functions referencing `__doc__` or docstring introspection must NOT have their docstrings stripped.
    introspection_cases = (
        'def f():\n    """orange"""\n    return f.__doc__\n',
        (
            "import inspect\n\n"
            "def help_text():\n"
            '    """Print the current status."""\n'
            "    return inspect.getdoc(help_text)\n"
        ),
        (
            "import cmd\n\n"
            "class Shell(cmd.Cmd):\n"
            "    def do_status(self, arg):\n"
            '        """Print the current status."""\n'
            '        print("ready")\n'
        ),
        'def f():\n    """Help text."""\n    help(f)\n',
        'import builtins\n\ndef status():\n    """Print status."""\n    print("ready")\n\nbuiltins.help(status)\n',
        (
            "import unittest\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_a(self):\n"
            '        """Describe test."""\n'
            "        return self.shortDescription()\n"
        ),
        (
            "from xmlrpc.server import SimpleXMLRPCDispatcher\n\n"
            "def add(a, b):\n"
            '    """Add two numbers."""\n'
            "    return a + b\n"
        ),
    )
    for src in introspection_cases:
        assert make_concise_python_conversation(_wrap_py(src)) is None

    prompt_dunder_conv = ChatConversation(
        turns=(
            ChatTurn("user", 'Write `add(a, b)` so `add.__doc__ == "Add two numbers."`.'),
            ChatTurn("assistant", '```python\ndef add(a, b):\n    """Add two numbers."""\n    return a + b\n```'),
        )
    )
    assert make_concise_python_conversation(prompt_dunder_conv) is None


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


def test_string_transform_debug_turns_fail_with_type_or_syntax_errors() -> None:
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


def test_math_verification_and_visible_split_inputs() -> None:
    """Reproduce hidden payment, reversed equality and unchecked solution examples."""
    from aro.data.posttrain_tasks import make_primitive_math, make_word_problem  # noqa: PLC0415

    cost = make_word_problem(9254)
    assert cost.group_id == "wp_cents:5:95:5:375"
    assert cost.prompt_turns != make_word_problem(4527, split="dev").prompt_turns
    assert cost.private_key["expected_answer"] == "2350"
    clock = make_word_problem(216)
    assert "twenty-four-hour clock" in clock.prompt_turns[0].content
    assert clock.private_key["expected_answer"] == "81"
    equality = make_primitive_math(229, op="compare", split="locked")
    assert equality.group_id == "prim_cmp:4:6"
    opposite = make_primitive_math(6345, op="compare")
    assert not opposite.prompt_turns[0].content.startswith("Is 4 == 6?")
    assert opposite.group_id != equality.group_id

    for level, seed, check in (
        (1, 522, "-92 + 245 = 153 and 153 / 17 = 9."),
        (2, 7, "2 * 7 + 15 * 3 = 59 = (59/21) * 21."),
    ):
        problem = make_math(seed, level=level, request_think=True)
        assert problem.reference_conversation
        final = problem.reference_conversation.turns[-1]
        assert final.think
        assert final.think.endswith(check)
        assert "Verify" not in final.content


def test_option_b_scratchpad_traces_for_math_tools_and_grounding() -> None:  # noqa: PLR0914, PLR0915
    """Only explicitly requested math traces are hidden. Structured JSON tasks retain separate work."""
    import json  # noqa: PLC0415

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
        work, _, verification = requested.think.partition("\nVerify ")
        assert verification
        direct = requested.think if lvl == 3 else work
        assert asst.content == f"{direct}\n{requested.content}"

    # Curriculum C0-C3 + non-train rejection.
    for diff in ("c0", "c1", "c2", "c3"):
        for lvl in (1, 2, 3):
            tm = make_math(40 + lvl, level=lvl, split="train", difficulty=diff)
            assert tm.reference_conversation is not None
            extracted, err = extract_terminal_math(tm.reference_conversation.turns[-1].content)
            assert err is None
            assert extracted == str(tm.private_key["expected_answer"])
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_math(1, level=1, split="dev", difficulty="c1")

    # Verified word problems cover >=15 families, reject non-train difficulty overrides, and partition cleanly.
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
    assert len(wp_fams) >= 15
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_word_problem(1, split="dev", difficulty="c1")

    for n_turns in (4, 6, 8):
        w = make_tool_world(200 + n_turns, turns=n_turns, split="train", train_easy=(n_turns == 4))
        conv = make_tool_world_reference_conversation(w)
        final_turn = conv.turns[-1]
        assert final_turn.think is not None
        assert final_turn.think.strip()
        assert json.loads(final_turn.content) == {
            "total_cost": w.expected_final_total,
            "within_budget": w.within_budget,
            "warehouse": w.backup_warehouse,
        }
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_tool_world(1, turns=4, split="dev", train_easy=True)

    for g_var in ("normal", "swapped", "reordered"):
        g = make_grounded(300, tok, 256, variant=g_var, split="train", train_easy=(g_var == "normal"))
        assert g.reference_conversation is not None
        asst = g.reference_conversation.turns[-1]
        assert asst.think is not None
        assert asst.think.strip()
        payload = cast("dict[str, object]", json.loads(asst.content))
        assert payload["answer"] == g.private_key["answer"]
        assert sorted(cast("list[str]", payload["evidence_ids"])) == sorted(
            cast("list[str]", g.private_key["evidence_ids"])
        )
    with pytest.raises(ValueError, match="only permitted on split='train'"):
        _ = make_grounded(300, tok, 256, variant="normal", split="dev", train_easy=True)
    g_miss = make_grounded(300, tok, 256, variant="missing", split="train")
    g_norm = make_grounded(300, tok, 256, variant="normal", split="train")
    assert g_miss.reference_conversation is not None
    miss_asst = g_miss.reference_conversation.turns[-1]
    assert miss_asst.think is not None
    assert miss_asst.think.strip()
    assert json.loads(miss_asst.content) == {"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": []}
    assert g_miss.prompt_turns[0].content.count("[DOC-") == g_norm.prompt_turns[0].content.count("[DOC-")


def test_separate_python_worker_costs_extra_while_builder_waits() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    # One hour each for the 16 GiB cache and builder, plus half an hour of 3 GiB verification.
    assert mbp.build_cost_usd(3600, 3600, 1800) == pytest.approx(0.7393)


def test_refresh_short_or_changed_code_mirrors_before_ingestion(tmp_path: Path) -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    spec = POSTTRAIN_SOURCES["opencodeinstruct"]
    limit = mbp.HF_CACHE_MAX_SHARDS[spec.name]
    mirror = tmp_path / "cache"
    mirror.mkdir()
    _ = (tmp_path / "file").write_bytes(b"x")
    names = [f"train-{i:05d}.parquet" for i in range(limit)]
    for name in names:
        _ = (mirror / name).write_bytes(b"x")
    meta: dict[str, object] = {
        "hf_repo": spec.hf_repo,
        "hf_split": spec.hf_split,
        "hf_revision": spec.hf_revision,
        "files": names,
        "format": "parquet",
        "total_bytes": len(names),
    }
    assert mbp.cached_source_files(mirror, meta, spec) == [mirror / name for name in names]
    for change in (
        {"files": names[:8], "total_bytes": 8},
        {"hf_split": "test"},
        {"hf_revision": "other"},
        {"total_bytes": 0},
        {"files": [names[0]] * limit},
        {"files": ["../file", *names[1:]]},
    ):
        assert not mbp.cached_source_files(mirror, {**meta, **change}, spec)
    _ = (mirror / names[0]).write_bytes(b"truncated")
    assert not mbp.cached_source_files(mirror, meta, spec)


def test_hf_source_file_selection_handles_each_repo_layout() -> None:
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
        max_shards=4,
    )
    assert fmt_oc == "parquet"
    assert len(files_oc) == 4
    assert files_oc == [f"data/train-{i:05d}-of-00064.parquet" for i in range(4)]

    fmt_mg, files_mg = mbp.select_hf_source_files(
        POSTTRAIN_SOURCES["magicoder_oss"],
        ["README.md", "dataset_infos.json", "data-oss_instruct-decontaminated.jsonl"],
    )
    assert fmt_mg == "json"
    assert files_mg == ["data-oss_instruct-decontaminated.jsonl"]

    with pytest.raises(ValueError, match="No parquet/json files matched"):
        _ = mbp.select_hf_source_files(POSTTRAIN_SOURCES["magicoder_oss"], ["README.md"])


def test_cached_loader_ingests_a_completed_local_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete mirror of the pinned revision is read from disk; an incomplete one falls back to the live stream."""
    import json  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    live: list[str] = []

    def live_stream(req_spec: SourceSpec) -> list[dict[str, object]]:
        live.append(req_spec.name)
        return []

    monkeypatch.setattr(mbp, "_load_hf_stream", live_stream)
    spec = POSTTRAIN_SOURCES["magicoder_oss"]
    mirror = tmp_path / spec.name / spec.hf_revision
    mirror.mkdir(parents=True)
    mirror_path = mirror / "data-oss_instruct-decontaminated.jsonl"
    _ = mirror_path.write_text(
        json.dumps({"problem": "Write inc(x).", "solution": "```python\ndef inc(x: int) -> int:\n    return x + 1\n```"})
        + "\n",
        encoding="utf-8",
    )

    loader = mbp.make_cached_hf_loader(tmp_path)
    assert list(loader(spec)) == []
    assert live == [spec.name]
    _ = (mirror / "COMPLETE.json").write_text(
        json.dumps({
            "hf_repo": spec.hf_repo,
            "hf_config": spec.hf_config,
            "hf_split": spec.hf_split,
            "hf_revision": spec.hf_revision,
            "files": [mirror_path.name],
            "format": "json",
            "total_bytes": mirror_path.stat().st_size,
        }),
        encoding="utf-8",
    )

    rows, _, consumed_revs, _ = mbp.ingest_pinned_hf_sources(
        _tiny_v5_tokenizer(),
        target_rows_per_source={spec.name: 5},
        max_sft_bucket=512,
        target_pref_pairs=0,
        loader=loader,
    )
    assert live == [spec.name]
    assert len(rows) == 1
    assert rows[0].conversation is not None
    assert rows[0].conversation.turns[0].content == "Write inc(x)."
    assert rows[0].source == spec.name
    assert consumed_revs == {spec.name: spec.hf_revision}


def test_elementary_math_filter_keeps_checked_numeric_rows() -> None:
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
    reasons = (
        "raw_benchmark_source",
        "raw_benchmark_source",
        "non_numeric_answer",
        "advanced_math_filtered",
        "advanced_math_filtered",
        "contradictory_arithmetic",
        "contradictory_arithmetic",
    )
    for bad_row, reason in zip(rejected_rows, reasons, strict=True):
        ctr = QuarantineCounter()
        assert adapt_math(bad_row, counter=ctr, elementary_only=True) is None
        assert ctr.reasons == {reason: 1}


def test_long_form_requests_and_unrequested_repetition() -> None:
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


def test_explicit_think_preparation_adds_one_cue_and_rejects_strict_formats() -> None:
    good_think = ChatConversation(
        turns=(
            ChatTurn("user", "How many prime numbers are below 10?"),
            ChatTurn("assistant", "There are 4 primes: 2, 3, 5, and 7.", think="Check 2, 3, 5, 7."),
        )
    )
    prepped = prepare_explicit_think_conversation(good_think)
    assert prepped is not None
    assert prepped.turns == (
        ChatTurn("user", good_think.turns[0].content + EXPLICIT_THINK_CUE),
        good_think.turns[1],
    )
    # Calling again is idempotent and does NOT double-append the cue.
    prepped_again = prepare_explicit_think_conversation(prepped)
    assert prepped_again == prepped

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


def _function_reply(body: str, prompt: str = "Implement the function.") -> ChatConversation:
    fence = chr(96) * 3
    return ChatConversation((ChatTurn("user", prompt), ChatTurn("assistant", f"{fence}python\n{body}\n{fence}")))


def test_concise_python_resolves_local_names_and_keeps_globals() -> None:
    for body in (
        "def f(number): return number",
        "def f():\n    number = 42\n    return number",
        "def f(): return [number for number in range(3)]",
        "def f(number):\n    def g(): return number\n    return g()",
        "def f():\n    import decimal as number\n    return number.Decimal(0)",
    ):
        for demo in ("", "\nprint(f(number))"):
            conv = _function_reply(body + "\nnumber = -121" + demo)
            assert not is_concise_code_conversation(conv)
            assert make_concise_python_conversation(conv) == _function_reply(body)
    for body in (
        "def f(x): return x + rate\nscale = 3\nrate = scale * 2",
        "def f():\n    def g(): return number\n    return g()\nnumber = 1",
        "def f(x): return x\ndef g(): return x\nx = 1",
        "def f():\n    global value\n    return value\nvalue = 10",
        "def f(): return MAGIC\nMAGIC = 12\nalias = f",
        "def f(): return 0\n__all__ = ['value']\nvalue = 1",
    ):
        assert make_concise_python_conversation(_function_reply(body + "\nprint(f())")) == _function_reply(body)
    for unsafe in ("def f(): return globals()['x']\nx = 2", "def f(): return 0\nroot.left = 1"):
        assert make_concise_python_conversation(_function_reply(unsafe)) is None
    assert (
        make_concise_python_conversation(_function_reply("def f(x): return x\nx = 1", "Include examples.")) is None
    )


def test_concise_python_drops_unreferenced_uppercase_sample_inputs() -> None:
    body = "def shared(left, right): return left & right"
    for prompt in ("Implement shared.", "Implement shared without using any global variables."):
        demo = _function_reply(body + "\nA = {1, 2}\nB = {2, 3}", prompt)
        assert not is_concise_code_conversation(demo)
        assert make_concise_python_conversation(demo) == _function_reply(body, prompt)


def test_python_demo_aliases_are_removed_with_their_inputs_and_comments() -> None:
    for body, demo in (
        ("def f(data): return data", "original = {'a': 20}\ndata = original"),
        ("def f(solver): return solver()", "nums = [2, 7]\nsolver = lambda: max(nums)"),
        ("def f(x): return x", "predicate_example = lambda x: x > 0"),
    ):
        raw = _function_reply(body + "\n# Trial values for this call\n" + demo + "\nprint(42)")
        assert make_concise_python_conversation(raw) == _function_reply(body)
    live = "def f(): return run()\nnums = [1, 5]\nrun = lambda: max(nums)"
    assert make_concise_python_conversation(_function_reply(live + "\nprint(f())")) == _function_reply(live)


def test_orphaned_demos_and_strings_in_concise_answers() -> None:
    body = "def f(x): return x"
    for tail in (
        "# Testing",
        "# Sample dictionary to test the function",
        "# print(f(7))",
        "# Expected output: 3",
        "N = 3\nprint(f(N))",
        "increment = lambda n: n + 1\nprint(f(increment))",
    ):
        incoming = _function_reply(f"{body}\n\n{tail}")
        assert not is_concise_code_conversation(incoming)
        assert make_concise_python_conversation(incoming) == _function_reply(body)
    for code in (
        "def f():\n    return 'first\\\n# Test\\\nlast'",
        "def f():\n    return 'first\\\n# Example\\\nlast'",
        "def f(x): return x\n# The caller owns the returned object.",
    ):
        expected = _function_reply(code)
        assert make_concise_python_conversation(expected) == expected
    exported = "def f(x): return x\n__all__ = ['N']\nN = 3"
    assert make_concise_python_conversation(_function_reply(exported + "\nprint(f(N))")) == _function_reply(exported)


def _prompt_example(inputs: str, outputs: str) -> str:
    return f"Sample Input:\n```python\n{inputs}\n```\nSample Output:\n```\n{outputs}\n```"


def _test_program(body: str, prompt: str, tests: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    plan = python_test_plan_with_reason(_function_reply(body, prompt), tests)[0]
    assert plan is not None
    code, examples = plan
    return code, (*tests, *examples)


@pytest.mark.parametrize("prompt", [
    _prompt_example("y = 5\nx = 1", "-4"),
    _prompt_example("diff(9, 2)\ndiff(1, 5)", "7\n-4"),
    "- Input: `diff(1, 5)`\n  Output: `-4`",
    "- `diff(1, 5)` should return `-4`.",
])
def test_prompt_examples_distinguish_signed_from_absolute_difference(prompt: str) -> None:
    # Both solutions pass the upstream tests. Only the prompt exercises x < y.
    suite = ("assert diff(3, 1) == 2", "assert diff(6, 1) == 5")
    signed = "def diff(x, y): return x - y"
    absolute = "def diff(x, y): return abs(x - y)"
    programs = [_test_program(body, prompt, suite) for body in (signed, absolute)]
    assert verify_python_code_tests_batch(programs) == [True, False]


def test_prompt_examples_check_nested_literals_and_boolean_outputs() -> None:
    container = _prompt_example("{'alpha': [True, None]}", "[\nTrue, None\n]")
    suite = ("assert f({'alpha': [1]}) == [1]", "assert f({'alpha': []}) == []")
    names = "Given a string.\n" + _prompt_example("1bad\n_ok", "False\nTrue")
    identifiers = ("assert f('ok')", "assert not f('1')")
    programs = [
        _test_program("def f(x): return x['alpha']", container, suite),
        _test_program("def f(x): return x['alpha'][:1]", container, suite),
        _test_program("def f(s): return s.isidentifier()", names, identifiers),
        _test_program("def f(s): return s.isalpha()", names, identifiers),
        _test_program("def f(s): return int(s.isidentifier())", names, identifiers),
    ]
    assert verify_python_code_tests_batch(programs) == [True, False, True, False, False]


def test_ambiguous_examples_and_prompt_expressions_do_not_become_executable_tests() -> None:
    suite = ("assert f(1) == 1", "assert f(2) == 2")
    body = "def f(x): return {1: 1, 2: 2}[x]"
    prompts = [
        _prompt_example("unknown(5)", "0"),
        _prompt_example("f(unknown())", "0"),
        _prompt_example("1", "print(1)"),
        _prompt_example("z = 4", "5"),
        _prompt_example("x = 4\nother()", "5"),
        _prompt_example("7", "7\n8"),
        _prompt_example("1", "1.5"),
        _prompt_example("4", "..."),
    ]
    for ambiguous in ("Choose randomly.", "The answer may vary.", "Return in any order."):
        prompts.append(ambiguous + "\n" + _prompt_example("5", "4"))
    programs = [_test_program(body, prompt, suite) for prompt in prompts]
    # The same example is binding when unambiguous. It calls f outside its supported inputs.
    programs.append(_test_program(body, _prompt_example("5", "4"), suite))
    assert verify_python_code_tests_batch(programs) == [True] * len(prompts) + [False]


def test_unordered_sample_output_is_one_valid_ordering() -> None:
    suite = ("assert f([]) == []", "assert f([1]) == [1]")
    example = _prompt_example("[1, 2]", "[1, 2]")
    body = "def f(items): return items[::-1]"
    programs = [
        _test_program(body, instruction + "\n" + example, suite)
        for instruction in (
            "The order of elements in the resulting list does not matter.",
            "The order is not guaranteed.",
            "Keep the original order of the elements.",
        )
    ]
    assert verify_python_code_tests_batch(programs) == [True, True, False]


def test_code_tests_use_fixed_dates_instead_of_reading_the_clock() -> None:
    fixed = _function_reply("from datetime import date\ndef age(d): return (date(2024, 2, 1) - d).days")
    live = _function_reply("from datetime import date\ndef age(d): return (date.today() - d).days")
    cases = ("assert age(date(2024, 1, 31)) == 1", "assert age(date(2024, 1, 30)) == 2")
    assert python_test_plan_with_reason(fixed, cases)[0] is not None
    assert python_test_plan_with_reason(live, cases)[0] is None
    assert python_test_plan_with_reason(fixed, (*cases, "assert age(date.today()) == 0"))[0] is None


def test_imported_python_cannot_draw_fresh_randomness_during_admission() -> None:
    cases = ("assert choose([1, 2]) in (1, 2)", "assert choose([3, 4]) in (3, 4)")
    seeded = _function_reply("import random\ndef choose(xs): return random.choice(xs)")
    assert python_test_plan_with_reason(seeded, cases)[0] is not None
    for program in (
        "import secrets\ndef choose(xs): return secrets.choice(xs)",
        "from secrets import choice\ndef choose(xs): return choice(xs)",
        "import random\ndef choose(xs): return random.SystemRandom().choice(xs)",
        "import random\ndef choose(xs): return random.Random().choice(xs)",
    ):
        assert python_test_plan_with_reason(_function_reply(program), cases)[0] is None
    assert python_test_plan_with_reason(seeded, ("import secrets", *cases, "assert secrets.randbelow(2) == 0"))[0] is None


def test_require_two_distinct_direct_cases_on_one_emitted_function() -> None:
    body = "def f(x): return x\ndef g(y): return y"
    conv = _function_reply(body)
    for cases in (
        (),
        ("assert True", "assert 1"),
        ("assert f(1)", "assert f( 1 ) == 1"),
        ("assert f(1)", "assert g(2)"),
        ("assert f(1) == f(1)", "assert f(2)"),
        ("assert True or f(1)", "assert True or f(2)"),
        ("assert g(1)", "assert g(2)", "assert g("),
        ("def f(x): return x", "assert f(1)", "assert f(2)"),
        ("f = lambda x: True", "assert f(1)", "assert f(2)"),
        ("from math import floor as f", "assert f(1)", "assert f(2)"),
    ):
        assert python_test_plan_with_reason(conv, cases)[0] is None
    for cases in (("assert f(1) == 1", "assert f(2) == 2"), ("assert f(1)", "assert not f(0)")):
        assert python_test_plan_with_reason(conv, cases)[0] is not None


_GOOD_RATINGS = {
    "requirement_conformance": {"score": 5},
    "logical_correctness": {"score": 5},
    "edge_case_consideration": {"score": 4},
}


def test_strict_python_source_review() -> None:
    import json  # noqa: PLC0415

    assert passes_python_source_review({"llm_judgement": json.dumps(_GOOD_RATINGS)})
    malformed: tuple[object, ...] = (None, "{", [], {}, {"logical_correctness": {"score": 5}})
    for value in malformed:
        assert not passes_python_source_review({"llm_judgement": value})
    for key, rating in _GOOD_RATINGS.items():
        for bad in (True, rating["score"] - 1, 6, "5"):
            assert not passes_python_source_review({"llm_judgement": {**_GOOD_RATINGS, key: {"score": bad}}})


def test_strict_python_ingestion_tests_final_code_and_never_reverts_failures() -> None:
    import json  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    def loader(spec: SourceSpec) -> list[dict[str, object]]:
        assert spec.name == "opencodeinstruct"
        records: list[dict[str, object]] = []
        for name, expression, extra, tests in (
            ("inc", "x + 1", "", ("assert inc(1) == 2", "assert inc(3) == 4")),
            ("triple", "x * 3", "\nx = 1\nprint(triple(x))", ("assert triple(1) == 3", "assert triple(3) == 9")),
            ("neg", "-x", "\nprint(neg(7))", ("assert neg(1) == -1", "assert neg(3) == -3")),
            ("scale", "x * 2", "\nDEFAULT = 0", ("assert scale(1) == 2", "assert scale(3) == 6", "assert DEFAULT == 0")),
            ("broken", "x * 2", "\nx = 4", ("assert broken(1) == 2", "assert broken(3) == 6", "assert x == 4")),
            ("wrong", "x", "", ("assert wrong(1) == 2", "assert wrong(2) == 3")),
            ("slow", "x", "\nimport time\ntime.sleep(5)", ("assert slow(1) == 1", "assert slow(2) == 2")),
            ("weak", "x", "", ("assert True", "assert weak(1)")),
            ("unrated", "x", "", ("assert unrated(1) == 1", "assert unrated(0) == 0")),
            ("missing", "x", "", ()),
        ):
            prompt = f"Write {name}(x)." + (" Include examples." if name == "neg" else "")
            if name == "scale":
                prompt += " Define a module constant DEFAULT equal to zero."
            answer = _function_reply(f"def {name}(x): return {expression}{extra}", prompt).turns[-1].content
            records.append(
                {
                    "input": prompt,
                    "output": answer,
                    "tests_execution_status": '["pass"]',
                    "unit_tests": json.dumps(tests),
                    "llm_judgement": None if name == "unrated" else _GOOD_RATINGS,
                }
            )
        return records

    rows, _, _, stats = mbp.ingest_pinned_hf_sources(
        _tiny_v5_tokenizer(),
        target_scored_tokens_per_source={"opencodeinstruct": 2_000},
        opencodeinstruct_concise_share=0.5,
        require_tested_imported_code=True,
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=loader,
        python_verifier=_verify_fixture_python,
        shuffle_buffer_size=1,
    )
    assert len(rows) == 4
    answers = [r.conversation.turns[-1].content for r in rows if r.conversation]
    assert any("def inc(" in a for a in answers)
    assert any("def triple(" in a and "x = 1" not in a and "print(" not in a for a in answers)
    assert any("print(neg(7))" in a for a in answers)
    assert any("def scale(" in a and "DEFAULT" in a for a in answers)
    counts = stats["opencodeinstruct"]
    assert counts["accepted"] == counts["tested_rows"] == len(rows)
    assert counts["scored_tokens"] == counts["tested_scored_tokens"] == sum(r.scored_tokens or 0 for r in rows)
    assert counts["rejected"] == {
        "python_failed_tests": 2,
        "python_test_timeout": 1,
        "missing_or_weak_python_tests": 2,
        "missing_or_low_python_ratings": 1,
    }


def test_strict_ingest_checks_prompt_samples_and_caps_duplicate_solutions() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    def loader(_spec: SourceSpec) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for i in range(6):
            # All six answers pass the upstream suite, but the first prompt
            # contradicts the implementation and cannot consume a repeat slot.
            prompt = f"Write the identity function, request {i}.\nSample Input:\n```\n5\n```\nSample Output:\n```\n{4 if i == 0 else 5}\n```"
            body = "def same(x): return x" + ("\n# Testing" if i % 2 else "")
            result.append({
                "input": prompt, "output": _function_reply(body).turns[-1].content,
                "tests_execution_status": '["pass"]',
                "unit_tests": ["assert same(0) == 0", "assert same(1) == 1"],
                "llm_judgement": _GOOD_RATINGS,
            })
        return result

    rows, _, _, stats = mbp.ingest_pinned_hf_sources(
        _tiny_v5_tokenizer(),
        target_scored_tokens_per_source={"opencodeinstruct": 2_000},
        opencodeinstruct_concise_share=1.0,
        require_tested_imported_code=True,
        max_sft_bucket=2048,
        target_pref_pairs=0,
        loader=loader,
        python_verifier=_verify_fixture_python,
        shuffle_buffer_size=1,
    )
    counts = stats["opencodeinstruct"]
    assert len(rows) == counts["prompt_tested_rows"] == counts["prompt_assertions"] == 4
    assert counts["distinct_solutions"] == 1
    assert counts["max_solution_repeats"] == 4
    assert counts["rejected"] == {"python_failed_tests": 1, "repeated_python_solution": 1}
    for row in rows:
        assert row.conversation
        assert "request 0." not in row.conversation.turns[0].content
        assert "# Testing" not in row.conversation.turns[-1].content


def test_concise_python_drops_demos_and_rejects_unsafe_programs() -> None:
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


def test_row_unit_tests_accept_json_lists_and_bare_asserts() -> None:
    assert extract_row_unit_tests({"unit_tests": '["assert f(1) == 2", "assert f(2) == 3"]'}) == (
        "assert f(1) == 2",
        "assert f(2) == 3",
    )
    assert extract_row_unit_tests({"unit_tests": ["assert g(0) == 0"]}) == ("assert g(0) == 0",)
    assert extract_row_unit_tests({"unit_tests": "assert h(3) == 9"}) == ("assert h(3) == 9",)
    assert extract_row_unit_tests({"unit_tests": "not valid json"}) == ()


def test_batch_verification_isolates_an_infinite_loop() -> None:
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
    # Infinite loop exhausts the work budget (a resource limit) and is reported as unresolved (`None`).
    assert verdicts == [True, False, None, True]


def test_excessive_python_work_is_rejected_even_when_it_finishes_quickly() -> None:
    code = "def count(n):\n    result = 0\n    for _ in range(n):\n        result += 1\n    return result"
    batch = [(code, [f"assert count({n}) == {n}"]) for n in (100, 2_000_000, 200)]
    detailed = verify_python_code_tests_batch_detailed(batch, seed=42)
    assert [r.verdict for r in detailed] == [True, None, True]
    assert [r.reason for r in detailed] == ["pass", "work_budget", "pass"]
    assert all(r.program_sha256 == python_program_sha256(code) for r in detailed)
    assert [r.tests_sha256 for r in detailed] == [python_tests_sha256(t) for _, t in batch]
    assert all(r.seed == 42 for r in detailed)


def test_randomized_programs_replay_each_draw_from_the_requested_seed() -> None:
    import random  # noqa: PLC0415

    program = "import random\ndef draw(): return random.random()"
    draw = random.Random(81).random()  # noqa: S311
    checks = [f"assert draw() == {draw!r}"]
    batch = [(program, checks), (program, checks)]
    assert verify_python_code_tests_batch(batch, seed=81) == [True, True]
    assert verify_python_code_tests_batch(batch, seed=82) == [False, False]


def test_batch_deadline_does_not_label_correct_programs_as_failures() -> None:
    programs = [("def twice(n): return n + n", ["assert twice(3) == 6"])]
    with pytest.raises(TimeoutError):
        _ = verify_python_code_tests_batch(programs, timeout_s=0)
    assert verify_python_code_tests_batch(programs) == [True]


def test_hf_source_file_selection_excludes_other_splits() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    # Split-specific shard selection excludes stale split files (e.g. train_1M) in favor of `spec.hf_split`.
    om_spec = POSTTRAIN_SOURCES["openmathinstruct2"]
    fmt_om, files_om = mbp.select_hf_source_files(
        om_spec,
        [
            "README.md",
            "data/train_1M-00000-of-00004.parquet",
            f"data/{om_spec.hf_split}-00000-of-00008.parquet",
            f"data/{om_spec.hf_split}-00001-of-00008.parquet",
        ],
    )
    assert fmt_om == "parquet"
    assert files_om == [
        f"data/{om_spec.hf_split}-00000-of-00008.parquet",
        f"data/{om_spec.hf_split}-00001-of-00008.parquet",
    ]


def test_local_build_uses_every_generator_in_each_domain(tmp_path: Path) -> None:
    """Public scored release build allocates all local generators across all 5 local domains."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_v5_local.json"
    tok.save(str(tok_file))
    pub_dir = _write_verified_mock_public_cache(tmp_path / "pub_v5_local")
    local_cfg = replace(
        _default_data_cfg(),
        max_local_scored_share=1.0,
        max_local_record_share=1.0,
        share_tolerance=0.05,
        domain_shares={"chat": 0.25, "code": 0.25, "math": 0.20, "tools": 0.15, "grounded": 0.15},
        hf_source_shares={"chat": {}, "code": {}, "math": {}, "tools": {}, "grounded": {}},
        magicoder_python_share=0.0,
        magicoder_non_python_share=0.0,
        local_shares={"chat": 0.25, "code": 0.25, "math": 0.20, "tools": 0.15, "grounded": 0.15},
        local_python_tool_share=0.05,
    )
    man, _ = mbp.build_posttrain_release(
        data_cfg=local_cfg,
        build_id="pt_v5_local_alloc",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        public_eval_cache_dir=pub_dir,
        is_fixture=False,
        hf_loader=lambda _spec: [],
        sft_scored_tokens=32_000,
        pref_pairs=0,
        eval_exclusion_cases=4,
    )
    assert set(man.domain_scored_tokens.keys()) == {"chat", "code", "math", "tools", "grounded"}
    assert all(v > 0 for v in man.domain_scored_tokens.values())
    assert sum(man.domain_scored_tokens.values()) >= 32_000
    expected_local_sources = {
        "local_chat",
        "local_format_chat",
        "local_if",
        "local_math_prim",
        "local_math",
        "local_math_word",
        "local_code",
        "local_code_broad",
        "local_code_contract",
        "local_python_tool",
        "local_tools",
        "local_grounded",
    }
    assert set(man.scored_tokens_by_source.keys()) == expected_local_sources
    assert all(man.scored_tokens_by_source[src] > 0 for src in expected_local_sources)
    assert man.tools_closed_scored_tokens == man.tools_total_scored_tokens > 0


def test_excluded_prompt_roster_pins_the_release() -> None:
    cfg = _default_data_cfg()
    assert "excluded_sft_prompts" not in cfg.to_dict()
    locked = replace(cfg, excluded_sft_prompts=("0" * 64, "a" * 64))
    assert locked.canonical_sha256() != cfg.canonical_sha256()
    assert type(cfg).from_dict(locked.to_dict()) == locked
    for invalid in (["A" * 64], ["b" * 64, "1" * 64], ["a" * 64] * 2, ["not a digest"]):
        with pytest.raises(ValueError, match="exclusions"):
            _ = type(cfg).from_dict({**cfg.to_dict(), "excluded_sft_prompts": invalid})
    for malformed in (None, "bad", [123]):
        with pytest.raises(TypeError, match="list of strings"):
            _ = type(cfg).from_dict({**cfg.to_dict(), "excluded_sft_prompts": malformed})
    with pytest.raises(ValueError, match="SFT-only"):
        _ = replace(locked, pref_pairs=200)


def test_serial_and_parallel_builds_preserve_admissions_and_packed_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker count must leave the selected conversations, order, supervision and schedule unchanged."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok_file = tmp_path / "tokenizer.json"
    _tiny_v5_tokenizer().save(str(tok_file))
    public = _write_verified_mock_public_cache(tmp_path / "public")
    cfg = replace(
        _default_data_cfg(),
        domain_shares={"chat": 1.0},
        hf_source_shares={"chat": {"smoltalk_constraints": 0.5}},
        local_shares={"chat": 0.5},
        local_python_tool_share=0.0,
        magicoder_python_share=0.0,
        magicoder_non_python_share=0.0,
        max_local_scored_share=0.6,
        batch_positions=2048,
        world_size=1,
    )

    def household_tasks(_spec: SourceSpec) -> Iterator[dict[str, object]]:
        for room in range(400):
            for reply in ("Done.", f"Clean room {room}."):
                yield {"messages": [
                    {"role": "user", "content": f"Remind me to clean room {room}. Your response should contain exactly 3 words."},
                    {"role": "assistant", "content": reply},
                ]}

    def build(workers: int) -> tuple[PostTrainManifest, dict[str, object]]:
        monkeypatch.setenv("ARO_BUILD_WORKERS", str(workers))
        return mbp.build_posttrain_release(
            data_cfg=cfg,
            build_id="household",
            tokenizer_path=tok_file,
            out_root=tmp_path / str(workers),
            public_eval_cache_dir=public,
            hf_loader=household_tasks,
            sft_scored_tokens=8192,
            eval_exclusion_cases=4,
        )

    # Use a real local prompt and a real imported prompt from this seed.
    import json  # noqa: PLC0415

    class PreviewReadyError(Exception):
        pass

    denied: set[str] = set()
    denied_ids: set[str] = set()

    def collect(rows: Sequence[PostTrainRow]) -> Never:
        for local in (True, False):
            first_row = next(row for row in rows if row.source.startswith("local_") == local)
            denied.add(first_row.user_fp)
            denied_ids.add(first_row.row_id)
        raise PreviewReadyError

    monkeypatch.setenv("ARO_BUILD_WORKERS", "1")
    with pytest.raises(PreviewReadyError):
        _ = mbp.build_posttrain_release(
            data_cfg=cfg, build_id="candidate", tokenizer_path=tok_file, out_root=tmp_path / "preview",
            public_eval_cache_dir=public, hf_loader=household_tasks, sft_scored_tokens=8192,
            eval_exclusion_cases=4, preview=collect,
        )
    assert len(denied) == 2
    assert "" not in denied
    cfg = replace(cfg, excluded_sft_prompts=tuple(sorted(denied)))
    serial, first = build(1)
    parallel, second = build(2)
    assert first["excluded_sft_prompts"] == second["excluded_sft_prompts"] == len(denied)
    assert serial.scored_tokens_by_source["smoltalk_constraints"] > 0
    assert serial.local_scored_tokens > 0
    quarantine = cast("dict[str, dict[str, object]]", first["quarantine"])
    assert quarantine["smoltalk_constraints"]["rejected"]
    assert serial == parallel
    for key in ("quarantine", "local_allocation", "scheduled_prefix", "decoded_shard_public_clearance"):
        assert first[key] == second[key]
    for width in serial.buckets:
        for name in ("meta.jsonl", "ids.bin", "mask.bin"):
            shard = Path("posttrain/data/household") / f"sft_L{width}" / name
            assert (tmp_path / "1" / shard).read_bytes() == (tmp_path / "2" / shard).read_bytes()
            if name == "meta.jsonl":
                for line in (tmp_path / "1" / shard).read_text().splitlines():
                    assert denied_ids.isdisjoint(cast("list[str]", json.loads(line)["record_ids"]))


def test_quality_quarantine_replenishes_from_later_rows() -> None:
    """A rejected answer must neither consume the budget nor block the corrected prompt."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    def load(_spec: SourceSpec) -> list[dict[str, object]]:
        return [
            {
                "problem": f"Write a function that returns the number {n}.",
                "solution": f"```python\ndef answer():\n    return {value}\n```",
            }
            for n in range(20)
            for value in ("bad(", str(n))
        ]

    rows, _, _, counts = mbp.ingest_pinned_hf_sources(
        _tiny_v5_tokenizer(),
        target_rows_per_source={"magicoder_oss": 2},
        target_pref_pairs=0,
        loader=load,
        shuffle_buffer_size=1,
        compact=True,
        max_sft_bucket=2048,
    )
    assert len(rows) == 2
    assert all(r.conversation is None for r in rows)
    assert counts["magicoder_oss"]["accepted"] == 2
    assert cast("dict[str, int]", counts["magicoder_oss"]["rejected"])["python_syntax"] >= 2


def test_pinned_capability_turns_survive_history_and_call_id_changes(tmp_path: Path) -> None:
    """Reject individual shared turns before packing and on independent shard readback."""
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    table = token_id_byte_table(tok)
    request = "Please look up the latest price of this specific part."
    code = "```python\ndef part_cost(quantity):\n    unit_price_in_cents = 1200\n    return quantity * unit_price_in_cents\n```"
    answer = f"The only matching part costs twelve dollars. Here is the calculation in cents.\n{code}"

    def example(prompt: str, reply: str, part: int, call_id: str) -> ChatConversation:
        decl = ToolDeclaration("lookup", f"Look up an item {call_id}.", {"type": "object"})
        return ChatConversation(
            turns=(
                ChatTurn("system", f"Inventory assistant {call_id}.", tools=(decl,)),
                ChatTurn("user", prompt),
                ChatTurn("assistant", tool_calls=(ToolCall(call_id, "lookup", {"sku": part}),)),
                ChatTurn("tool", tool_responses=(ToolResponse(call_id, "lookup", {"value": 12}),)),
                ChatTurn("assistant", reply, think="Review this result."),
            )
        )

    pins: dict[str, str] = {}
    for split, conv in (
        ("dev", example(request, answer, 3, "c0")),
        ("final", example("Hi", "Hi there!", 4, "c1")),
    ):
        path = tmp_path / f"{split}_capability.jsonl"
        body = render_training_record(tok, conv).record.body_ids
        row = json.dumps({"kind": "tool_loop", "body_ids": body})
        _ = path.write_text(row + '\n{"kind":"fim_psm","body_ids":[4]}\n')
        pins[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    guard = mbp.PublicBenchmarkContaminationFilter()
    guard.index_capability_panels(tmp_path, pins, tok)
    assert guard.summary()["capability_panel_sha256"] == pins
    for candidate, reason in (
        (example(request.upper() + EXPLICIT_THINK_CUE, "Other", 8, "d"), "dev_capability:held_user"),
        (example("Find this.", answer, 8, "e"), "dev_capability:held_assistant"),
        (example("Calculate.", f"Different explanation.\n{code}", 8, "a"), "dev_capability:held_code"),
        (example("Calculate.", code.replace("1200", "1400"), 8, "b"), None),
        (example("Find this.", "Other", 4, "new"), "final_capability:held_tool_call"),
        (example("Hi", "Hi there!", 5, "c1"), None),
    ):
        expected = f"{reason}:1" if reason else None
        assert guard.check_conversation(candidate) == expected
        ids = render_training_record(tok, candidate).record.body_ids
        hit = mbp._check_decoded_record_tokens(ids, table, guard)  # pyright: ignore[reportPrivateUsage]
        assert (f"{hit[0]}:{hit[2]}:{hit[1]}" if hit else None) == expected
    assert guard.total_rejected == 4
    _ = (tmp_path / "final_capability.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        guard.index_capability_panels(tmp_path, pins, tok)
    assert guard.match_text(request) is not None
    pins["final_capability.jsonl"] = hashlib.sha256(b"").hexdigest()
    with pytest.raises(ValueError, match="No indexable turns"):
        guard.index_capability_panels(tmp_path, pins, tok)


def test_public_filter_matches_each_kind_of_benchmark_copy(tmp_path: Path) -> None:
    """Each contamination layer names the copied suite item and how it matched."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    pub_dir = _write_verified_mock_public_cache(tmp_path / "public_cache")

    pub_filter = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(pub_dir)
    # Exact IFEval prompt match.
    assert pub_filter.match_text(
        "Write a friendly letter to your neighbor about recycling plastic bottles without using commas."
    ) == ("ifeval", "101", "exact_text")
    # Changed punctuation still leaves every word of the prompt in order.
    assert pub_filter.match_text(
        "Write a friendly letter to your neighbor about recycling plastic bottles without using commas!"
    ) == ("ifeval", "101", "prompt_substring_containment")
    # Near 5-gram Jaccard match (>= 0.80) survives one replaced word, but not a rewritten request.
    assert pub_filter.match_text(
        "Write a friendly letter to your neighbor about recycling plastic bottles without using periods."
    ) == ("ifeval", "101", "jaccard_5gram")
    assert pub_filter.match_text("Write a friendly letter to your cousin about planting trees without using commas.") is None
    # GSM8K math signature match ignores punctuation.
    assert pub_filter.match_text(
        "Janet's ducks lay 16 eggs per day, she eats 3 for breakfast and bakes muffins with 4; she sells the remainder at $2 per egg.",
        check_math=True,
    ) == ("gsm8k", "gsm8k:0", "math_signature")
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
    assert pub_filter.match_text(renamed_he, check_code=True) == ("openai_humaneval", "HumanEval/0", "ast_fingerprint")
    assert pub_filter.match_text(renamed_he.replace("gap < eps", "gap > eps"), check_code=True) is None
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


def test_chat_ingestion_caps_turns_and_prepares_explicit_thinking(tmp_path: Path) -> None:
    """Chat per-turn scored token caps (512 ordinary vs 768 long-form), repetition filter, and system_think prep."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    pub_filter = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(
        _write_verified_mock_public_cache(tmp_path / "public_cache")
    )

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


def test_openmath_ingestion_prefers_gsm_and_the_shortest_derivation() -> None:
    """Scored ingestion keeps the shortest duplicate derivation, prioritizes augmented_gsm8k >=80%, and drops raw rows."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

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
        shuffle_buffer_size=1,
    )
    om_src_toks = cast("dict[str, int]", om_stats["openmathinstruct2"]["openmath_source_tokens"])
    assert om_src_toks["augmented_gsm8k"] > 0
    assert om_src_toks["augmented_gsm8k"] / float(sum(om_src_toks.values())) >= 0.80
    # Verify shortest duplicate derivation won (never keeping both copies of the 8*5 question).
    apple_rows = [r for r in om_rows if r.conversation is not None and "8 apples" in r.conversation.turns[0].content]
    assert len(apple_rows) == 1
    assert apple_rows[0].conversation is not None
    assert "altogether" not in apple_rows[0].conversation.turns[-1].content


def test_failed_concise_rewrites_only_fall_back_inside_the_explanatory_quota() -> None:
    """Passing rewrites are kept concise; failing rewrites fall back only inside the non-concise quota."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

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
        python_verifier=_verify_fixture_python,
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
        python_verifier=_verify_fixture_python,
        opencodeinstruct_concise_share=0.5,
        shuffle_buffer_size=1,
    )
    assert any(r.is_concise_code is True for r in oci_flex_rows)
    assert any(r.is_concise_code is False for r in oci_flex_rows)


def test_build_receipt_names_every_public_suite_screened(tmp_path: Path) -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    pub_dir = _write_verified_mock_public_cache(tmp_path / "public_cache")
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


def test_public_filter_requires_complete_suites_at_pinned_digests(tmp_path: Path) -> None:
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


_SHORT_MBPP = "Write a function to swap two numbers."
_WRAPPED_MBPP = f"Please solve this problem:\n{_SHORT_MBPP}\nReturn Python code."


def test_public_filter_inspects_every_conversation_field(tmp_path: Path) -> None:
    """A short benchmark prompt wrapped in other text is caught wherever it appears in a conversation."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    short_mbpp, wrapped_mbpp = _SHORT_MBPP, _WRAPPED_MBPP
    pub_filter = mbp.PublicBenchmarkContaminationFilter.from_cache_dir(
        _write_verified_mock_public_cache(tmp_path / "verified_pub")
    )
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
        assert res == "mbpp:prompt_substring_containment:12", f"Public contamination in {label!r} escaped check_conversation!"


def test_decoded_shard_clearance_blocks_publication(tmp_path: Path) -> None:
    """Post-packing decoded-shard clearance pass catches contaminated packed records and blocks publication."""
    from array import array  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    wrapped_mbpp = _WRAPPED_MBPP
    pub_dir = _write_verified_mock_public_cache(tmp_path / "verified_pub")
    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_clear.json"
    tok.save(str(tok_file))
    leaked_conv = ChatConversation(
        turns=(
            ChatTurn("user", wrapped_mbpp),
            ChatTurn("assistant", "```python\ndef f(a, b):\n    return b, a\n```"),
        )
    )
    leaked_rec = render_training_record(tok, leaked_conv)
    leaked_compact_row = PostTrainRow(
        "leak0",
        "g0",
        "code",
        "hf",
        conversation=None,
        body_ids=array("H", leaked_rec.record.body_ids),
        assistant_action_mask=bytes(1 if m else 0 for m in leaked_rec.assistant_action_mask),
        user_fp=normalize_fingerprint(wrapped_mbpp),
    )
    with pytest.raises(ValueError, match="Decoded-shard public benchmark contamination"):
        _ = mbp.build_posttrain_release(
            data_cfg=_default_data_cfg(),
            build_id="pt_dirty_clearance",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            extra_rows=[leaked_compact_row],
            public_eval_cache_dir=pub_dir,
            local_count_per_domain=0,
            is_fixture=True,
            pref_pairs=0,
            eval_exclusion_cases=0,
        )
    assert not (tmp_path / "posttrain" / "fixtures" / "pt_dirty_clearance" / "COMPLETE.json").exists()

    # Clean fixture build with `public_eval_cache_dir` emits `decoded_shard_public_clearance` with hits == 0!
    clean_man, clean_rec = mbp.build_posttrain_release(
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
    assert clr["checked_records"] == clean_man.total_records + clean_man.pref_pairs > 0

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


def test_code_verification_isolates_each_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify per-candidate process isolation (decimal state, file writes, env stripping, early exit, output)."""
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
    assert not abs_target.exists()

    # 2. Verdicts stay in order when candidates outnumber the workers.
    batch_64 = [(f"def fn_{i}(x):\n    return x + {i}\n", [f"assert fn_{i}(10) == {10 + i + (i % 7 == 0)}"]) for i in range(64)]
    res_64 = verify_python_code_tests_batch(batch_64, timeout_s=15.0)
    assert res_64 == [i % 7 != 0 for i in range(64)]


def test_untestable_python_rows_are_never_rewritten_as_concise() -> None:
    """Untestable verbose Python rows (Magicoder & OpenCodeInstruct) never convert to concise."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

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
        python_verifier=_verify_fixture_python,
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
        python_verifier=_verify_fixture_python,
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


def test_grounded_missing_evidence_records_stay_under_the_cap(tmp_path: Path) -> None:  # noqa: PLR0914
    """Verify record-based <=25% missing grounding cap on actual built shards and build receipt."""
    import itertools  # noqa: PLC0415
    import json  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_grd.json"
    tok.save(str(tok_file))
    pub_dir = _write_verified_mock_public_cache(tmp_path / "pub_grd")
    grd_cfg = replace(
        _default_data_cfg(),
        max_local_scored_share=1.0,
        max_local_record_share=1.0,
        share_tolerance=0.05,
        domain_shares={"grounded": 1.0},
        hf_source_shares={"grounded": {}},
        magicoder_python_share=0.0,
        magicoder_non_python_share=0.0,
        local_shares={"grounded": 1.0},
        local_python_tool_share=0.0,
    )
    man, rec = mbp.build_posttrain_release(
        data_cfg=grd_cfg,
        build_id="pt_grd_cap",
        tokenizer_path=tok_file,
        out_root=tmp_path,
        public_eval_cache_dir=pub_dir,
        is_fixture=False,
        hf_loader=lambda _spec: [],
        sft_scored_tokens=8_000,
        pref_pairs=0,
        eval_exclusion_cases=4,
    )
    assert man.domain_scored_tokens["grounded"] >= 8_000
    assert man.scored_tokens_by_source.get("local_grounded", 0) == man.domain_scored_tokens["grounded"]

    # Verify receipt missing-record cap <= 25% and non-trivial missing coverage.
    local_alloc = cast("dict[str, object]", rec["local_allocation"])
    g_info = cast("dict[str, object]", local_alloc["grounded"])
    tot_r = int(str(g_info["records"]))
    miss_r = int(str(g_info["missing_records"]))
    ans_r = int(str(g_info["answerable_records"]))
    assert tot_r == man.total_records
    assert miss_r + ans_r == tot_r
    assert miss_r <= tot_r * 0.25 + 1e-9
    assert float(str(g_info["missing_record_share"])) <= 0.25 + 1e-9
    assert float(str(g_info["missing_record_share"])) >= 0.20
    assert float(str(g_info["missing_token_share"])) > 0.08

    # Cross-check against actual decoded assistant turns in the built shard.
    shard_dir = tmp_path / "posttrain" / "data" / "pt_grd_cap" / "sft_L2048"
    ids_arr = np.frombuffer((shard_dir / "ids.bin").read_bytes(), dtype="<u2").reshape(-1, 2049)
    mask_bits = np.unpackbits(
        np.frombuffer((shard_dir / "mask.bin").read_bytes(), dtype=np.uint8), bitorder="little"
    )[: ids_arr.size].reshape(ids_arr.shape)
    ids_rows = cast("list[list[int]]", ids_arr.tolist())
    mask_rows = mask_bits.tolist()
    bt = _byte_table(tok)
    decoded_missing = 0
    decoded_total = 0
    for row_list, row_mask in zip(ids_rows, mask_rows, strict=True):
        eod_idxs = [i for i, tid in enumerate(row_list) if tid == EOD_ID]
        for start, end in itertools.pairwise(eod_idxs):
            asst_ids = [row_list[i] for i in range(start + 1, end) if row_mask[i]]
            if not asst_ids:
                continue
            parsed = parse_assistant_turn_ids(asst_ids, bt)
            assert parsed.stop_reason == "im_end"
            payload = cast("dict[str, object]", json.loads(parsed.content))
            decoded_total += 1
            if payload["answer"] == "INSUFFICIENT_EVIDENCE":
                assert payload["evidence_ids"] == []
                decoded_missing += 1
            else:
                assert isinstance(payload["answer"], int)
                assert payload["evidence_ids"]
    assert decoded_total == tot_r
    assert decoded_missing == miss_r
    assert decoded_missing <= decoded_total * 0.25 + 1e-9


def test_adapt_math_checks_division_and_normalizes_boxed_answers() -> None:
    """Verify division contradiction checks and strict terminal answers with benign trailers."""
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
    )
    assert norm_conv is not None
    assert norm_conv.turns[-1].content.endswith("purchase 68 tulips in total.\n\\boxed{68}")
    assert extract_terminal_math(norm_conv.turns[-1].content) == ("68", None)
    # Non-benign trailers (alternative numbers, contradiction words, multi-sentence) stay rejected!
    for bad_trailer in (
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4} is wrong. It should be 5.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4} apples, but that is wrong.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4} or 5 apples.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4} hours and 30 minutes.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So $$\\boxed{4}$$\nThat completes the derivation.",
        "Step 1: 2 + 2 = 4. Step 2: 4 + 0 = 4. So \\boxed{4}\nLet us verify this result.",
    ):
        ctr = QuarantineCounter()
        assert (
            adapt_math(
                {
                    "problem": "Bad trailer test.",
                    "generated_solution": bad_trailer,
                    "expected_answer": "4",
                    "problem_source": "augmented_gsm8k",
                },
                counter=ctr,
                elementary_only=True,
            )
            is None
        )
        assert ctr.reasons == {"answer_mismatch": 1}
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
            )
            is not None
        )


def test_adapt_math_requires_two_to_eight_steps_and_a_known_source() -> None:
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
        )
        is not None
    )

    # 3. `elementary_only=True` rejects unknown/other ancestry as well as raw benchmark sources.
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
        )
        is None
    )
    assert ctr_unk.reasons.get("unknown_math_source", 0) == 1


def test_openmath_duplicates_keep_the_fewest_tokens_from_the_whole_stream() -> None:
    """Duplicates compare by token length (not char length), and the full stream is scanned without an early stop."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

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


def test_build_requires_enough_gsm_derived_tokens(tmp_path: Path) -> None:
    """Low GSM-derived share (0% GSM / 100% augmented_math) fails public `build_posttrain_release` before packing."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    tok_file = tmp_path / "tok_gsm_gate.json"
    tok.save(str(tok_file))
    pub_dir = _write_verified_mock_public_cache(tmp_path / "pub_gsm_gate")
    math_only_cfg = replace(
        _default_data_cfg(),
        share_tolerance=0.05,
        domain_shares={"math": 1.0},
        hf_source_shares={"math": {"openmathinstruct2": 1.0}},
        magicoder_python_share=0.0,
        magicoder_non_python_share=0.0,
        local_shares={},
        local_python_tool_share=0.0,
    )

    def _no_gsm_openmath_loader(spec: SourceSpec) -> list[dict[str, object]]:
        if spec.name != "openmathinstruct2":
            return []
        return [
            {
                "problem": f"Compute ({i + 10}) * 3 + 2.",
                "generated_solution": (
                    f"First compute {i + 10} * 3 = {(i + 10) * 3}. "
                    + f"Then add {(i + 10) * 3} + 2 = {(i + 10) * 3 + 2}. "
                    + f"Final: \\boxed{{{(i + 10) * 3 + 2}}}."
                ),
                "expected_answer": str((i + 10) * 3 + 2),
                "problem_source": "augmented_math",
            }
            for i in range(150)
        ]

    with pytest.raises(ValueError, match="gsm_derived_token_share"):
        _ = mbp.build_posttrain_release(
            data_cfg=math_only_cfg,
            build_id="pt_gsm_gate_fail",
            tokenizer_path=tok_file,
            out_root=tmp_path,
            public_eval_cache_dir=pub_dir,
            is_fixture=False,
            hf_loader=_no_gsm_openmath_loader,
            sft_scored_tokens=2_000,
            pref_pairs=0,
            eval_exclusion_cases=4,
            shuffle_buffer_size=1,
        )
    assert not (tmp_path / "posttrain" / "data" / "pt_gsm_gate_fail").exists()


def test_grounded_references_pass_their_verifier_after_a_token_round_trip() -> None:
    import json  # noqa: PLC0415

    from aro.train.posttrain_rewards import verify_grounded  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    bt = _byte_table(tok)

    # 1. Grounded answerable + missing rendered-token round-trip through parse_assistant_turn_ids -> verify_grounded.
    for g_var in ("normal", "swapped", "reordered", "missing"):
        g_task = make_grounded(77, tok, 256, variant=g_var, split="train")
        assert g_task.reference_conversation is not None
        asst = g_task.reference_conversation.turns[-1]
        assert asst.think is not None
        assert asst.think.strip()
        if g_var == "missing":
            assert json.loads(asst.content) == {"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": []}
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


def test_compositional_chat_train_references_verify_across_families() -> None:
    seen_comp_fams: set[str] = set()
    for s in range(120):
        t = make_compositional_chat(seed=500 + s, split="train")
        seen_comp_fams.add(str(t.private_key["family"]))
        assert t.reference_conversation is not None
        golden = t.reference_conversation.turns[-1].content
        ok, err = verify_compositional_chat(t, golden)
        assert ok, f"comp_chat train failed: {err}"
    assert len(seen_comp_fams) >= 4


def test_format_only_chat_covers_each_count_marker_and_header() -> None:
    """Short format-only chat family (no Facts, counts 1..5, diverse markers/headers, anti-leakage)."""
    from collections import Counter  # noqa: PLC0415

    from aro.data.posttrain_tasks import make_format_only_chat  # noqa: PLC0415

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


def test_broad_code_train_variants_separate_golden_from_mutation() -> None:
    """broad_code golden solutions pass all cases and wrong mutations fail >= 1 case across train variants."""
    for s in range(120):
        for fam in (1, 3, 7, 16):
            bc_task = make_broad_code(s, split="train", family=fam)
            fn = str(bc_task.private_key["function_name"])
            ns_g: dict[str, object] = {}
            ns_w: dict[str, object] = {}
            exec(str(bc_task.private_key["golden_solution"]), ns_g)  # noqa: S102
            exec(str(bc_task.private_key["wrong_mutation"]), ns_w)  # noqa: S102
            g_fn = cast("Callable[..., object]", ns_g[fn])
            w_fn = cast("Callable[..., object]", ns_w[fn])
            diffs = 0
            for case in cast("list[dict[str, object]]", bc_task.private_key["cases"]):
                args = cast("list[object]", case["args"])
                assert g_fn(*args) == case["expected"]
                if w_fn(*args) != case["expected"]:
                    diffs += 1
            assert diffs >= 1


def test_python_tool_references_print_the_answer_and_stratify_families() -> None:
    """python_tool golden execution, uniform 8-family stratification, and debug-turn rates."""
    import contextlib  # noqa: PLC0415
    import io  # noqa: PLC0415
    from collections import Counter  # noqa: PLC0415

    from aro.data.posttrain_tasks import make_python_tool_task  # noqa: PLC0415

    pt_fams: Counter[str] = Counter()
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
    assert len(pt_fams) == 8
    assert max(pt_fams.values()) - min(pt_fams.values()) <= 1
    assert 0.10 <= pt_dbg_cnt / 320.0 <= 0.25
    assert pt_two_fail >= 5


def test_tool_preference_reasoning_format() -> None:
    """Identical reasoning and JSON layout prevent a winner shortcut unrelated to the tool decision."""
    import json  # noqa: PLC0415

    from tools.modal_build_posttrain import build_local_preference_pairs  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    pairs = build_local_preference_pairs(tok, target_pairs=64, pref_slot_len=4096)
    tools = [p for p in pairs if p.source == "local_verified_tools"]
    assert len(tools) >= 8
    for pair in tools:
        assert pair.chosen_turn.think == pair.rejected_turn.think
        assert pair.chosen_turn.content != pair.rejected_turn.content
        good = cast("dict[str, object]", json.loads(pair.chosen_turn.content))
        bad = cast("dict[str, object]", json.loads(pair.rejected_turn.content))
        assert list(good) == list(bad)


def test_targeted_preference_mixture_and_splits(tmp_path: Path) -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """Check realized quotas, split isolation, and the two sides of each generated constraint."""
    from collections import Counter  # noqa: PLC0415

    from aro.data.posttrain_data import index_sft_users  # noqa: PLC0415
    from aro.data.posttrain_preferences import (  # noqa: PLC0415
        make_contrast,
        preference_panel,
        verify_contract_contrasts,
    )
    from tools.modal_build_posttrain import build_local_preference_pairs  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()
    held = (*preference_panel(42, "dev", 128), *preference_panel(42, "locked", 128))
    verify_contract_contrasts(held)
    prompts = {row.prompt for row in held}
    assert len(prompts) == 256
    # A prior SFT release can contain a candidate prompt after a different first turn.
    duplicate = make_contrast("inline", 42, 0, split="train").prompt
    conv = ChatConversation(turns=(
        ChatTurn("system", "Setup"), ChatTurn("user", "First"), ChatTurn("assistant", "Response"),
        ChatTurn("user", duplicate), ChatTurn("assistant", "Answer"),
    ))
    manifest = build_release(
        [PostTrainRow("p", "p", "chat", "local", conv)], PostTrainBuildRecipe("parent"), tok, tmp_path / "parent",
    )
    prior = index_sft_users(tmp_path / "parent", manifest, tok)
    assert prior.turn_count == len(prior.digests) == 2
    assert prior.contains(tok, duplicate)
    assert prior.contains(tok, "First")
    assert not prior.contains(tok, "Response")
    # A malformed parent must stop the scan instead of silently clearing candidates.
    original = (tmp_path / "parent/sft_L2048/ids.bin").read_bytes()
    damaged = tmp_path / "damaged/sft_L2048/ids.bin"
    damaged.parent.mkdir(parents=True)
    _ = damaged.write_bytes(original.replace(IM_END_ID.to_bytes(2, "little"), bytes(2)))
    with pytest.raises(ValueError, match="Unterminated user turn"):
        _ = index_sft_users(tmp_path / "damaged", manifest, tok)
    _ = damaged.write_bytes(bytes(len(original)))
    with pytest.raises(ValueError, match="No user turns"):
        _ = index_sft_users(tmp_path / "damaged", manifest, tok)
    skipped: Counter[str] = Counter()
    # Byte-level fixtures need more room for the multi-turn tool transcript.
    pairs = build_local_preference_pairs(
        tok, target_pairs=2048, pref_slot_len=4096, targeted=True, parent_users=prior, parent_skipped=skipped,
    )
    assert skipped == {"local_verified_inline": 1}
    assert all(t.content != duplicate for pair in pairs for t in pair.prompt_turns if t.role == "user")
    assert len({p.pair_id for p in pairs}) == 2048
    assert prompts.isdisjoint(p.prompt_turns[-1].content for p in pairs)
    kinds = Counter(p.source.removeprefix("local_verified_").split("_")[0] for p in pairs)
    assert kinds == {
        "inline": 320, "lines": 320, "outputs": 128, "paragraphs": 128, "prefix": 128,
        "minimum": 64, "maximum": 64, "kv": 192, "stars": 192,
        "rename": 128, "missing": 128, "extra": 128, "math": 32, "tools": 32, "grounded": 32, "code": 32,
    }
    counts = Counter(p.source.removeprefix("local_verified_") for p in pairs)
    assert counts["inline_cut"] == counts["lines_cut"] == counts["lines"] == 160
    assert counts["kv"] == counts["kv_joined"] == counts["kv_header"] == 48
    assert counts["kv_missing"] == counts["kv_suffix"] == 24
    assert counts["stars_suffix"] == 16
    assert {(counts[f"{name}_body"], counts[f"{name}_scalar"], counts[f"{name}_range"])
            for name in ("rename", "extra", "missing")} == {(32, 16, 16)}
    assert counts["stars_plain"] == counts["stars_header"] == 32
    assert counts["outputs_gaps"] == 32
    assert counts["paragraphs_prose"] == counts["outputs_prose"] == counts["outputs_extra"] == 16
    directions = Counter(("\n" in p.chosen_turn.content, "\n" in p.rejected_turn.content) for p in pairs)
    assert directions[(True, False)] == directions[(False, True)] == 224
    splits = Counter(
        p.source for p in pairs if p.chosen_turn.content == p.rejected_turn.content.replace("\n", " ")
    )
    assert splits == {"local_verified_inline": 80, "local_verified_prefix": 32}
    assert sum(p.source == "local_verified_lines_cut" and "\n" in p.rejected_turn.content for p in pairs) == 64
    stars: Counter[tuple[int, int]] = Counter()
    for pair in pairs:
        kind = pair.source.removeprefix("local_verified_")
        good, bad = pair.chosen_turn.content, pair.rejected_turn.content
        prompt = pair.prompt_turns[-1].content
        if kind in {"inline", "lines"}:
            assert prompt.endswith(good)
            if kind == "inline" and not bad.startswith(good):
                assert bad.replace("\n", " ") == good
            else:
                assert bad.startswith(good + "\n")
                assert len(bad) > len(good)
        elif kind.endswith("_cut"):
            assert good.startswith(bad)
            assert len(good) > len(bad)
        elif kind.endswith(("_body", "_range", "_scalar")):
            assert good.splitlines()[1] == bad.splitlines()[1]
            assert good.splitlines()[2] != bad.splitlines()[2]
            assert ("if values " in bad) == kind.endswith("_scalar")
            assert ("if i " in bad) == kind.endswith("_range")
            assert "if i " not in good
        elif kind == "kv":
            assert good.count("\n") == 3
            assert bad.replace("\n\n", "\n") == good
        elif kind.startswith("stars"):
            n = good.count("\n* ")
            stars[(n, sum(line.startswith("* ") for line in bad.splitlines()) - n)] += 1
            assert f"exactly {n} " in prompt
            if kind == "stars_plain":
                assert bad == prompt.splitlines()[-1]
        elif kind in {"minimum", "maximum"}:
            assert f"{len(good.split())} whitespace-separated" in prompt
            assert len(bad.split()) - len(good.split()) == (-1 if kind == "minimum" else 1)
        elif kind == "outputs":
            assert good.splitlines()[::2] == prompt.splitlines()[-2:]
            assert bad == good.splitlines()[0]
        elif kind == "paragraphs":
            assert good.splitlines()[1] in prompt
            assert good.splitlines()[1] != bad.splitlines()[1]
        elif kind == "prefix":
            assert good.split()[0] in prompt
            if "\n" in bad:
                assert bad.replace("\n", " ") == good
            else:
                assert bad.split()[0] not in prompt
        elif kind == "code":
            assert good.startswith("```python")
    assert stars == {(n, delta): count for n in range(2, 6) for delta, count in ((-n, 8), (-1, 4), (0, 28), (1, 8))}
    assert all(
        pair.rejected_turn.content == pair.chosen_turn.content.partition("\n")[2]
        for pair in pairs if pair.source.endswith("_suffix")
    )


def test_custom_loader_does_not_authorize_local_python_execution() -> None:
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    def custom_loader(_spec: SourceSpec) -> list[dict[str, object]]:
        pytest.fail("The loader ran before the execution boundary was established")

    with pytest.raises(RuntimeError, match="Refusing to execute untrusted"):
        _ = mbp.ingest_pinned_hf_sources(
            _tiny_v5_tokenizer(),
            target_scored_tokens_per_source={"opencodeinstruct": 256},
            require_tested_imported_code=True,
            target_pref_pairs=0,
            loader=custom_loader,
        )


def test_null_returns_alone_do_not_verify_effects() -> None:
    conv = _function_reply("def lookup(key):\n    return {'a': 1}.get(key)\n")
    missed = "assert lookup('bad') is None"
    assert python_test_plan_with_reason(conv, (missed, "assert lookup('missing') is None"))[0] is None
    assert python_test_plan_with_reason(conv, (missed, "assert lookup('a') == 1"))[0] is not None


def test_python_test_plan_preserves_filesystem_and_stdlib_candidates() -> None:
    """Legitimate file-I/O, pathlib, urllib.parse, and sys examples remain eligible for kernel-sandboxed testing."""
    for code, tests in (
        (
            "import csv\nfrom pathlib import Path\ndef read_rows(p):\n    try:\n        return list(csv.reader(open(p)))\n    except FileNotFoundError:\n        return []\n",
            ("assert read_rows('/missing_a.csv') == []", "assert read_rows('/missing_b.csv') == []"),
        ),
        (
            "from urllib.parse import urlparse\ndef host(u): return urlparse(u).netloc\n",
            ("assert host('https://example.com/a') == 'example.com'", "assert host('http://foo.org') == 'foo.org'"),
        ),
        (
            "import sys\ndef cap(x): return min(x, sys.maxsize)\n",
            ("assert cap(1) == 1", "assert cap(5) == 5"),
        ),
    ):
        plan = python_test_plan_with_reason(_function_reply(code), tests)[0]
        assert plan is not None
        assert verify_python_code_tests_batch([(plan[0], list(tests))], timeout_s=10.0) == [True]


def test_verify_python_code_tests_batch_kernel_sandbox_blocks_host_attacks(tmp_path: Path) -> None:
    """Kernel Landlock + default-deny Seccomp-BPF + audit hook block all FS, read, ctypes, net, and process attacks."""
    canary_dir = tmp_path / "canary_dir"
    canary_dir.mkdir()
    canary_file = canary_dir / "precious.txt"
    _ = canary_file.write_text("DO_NOT_DELETE", encoding="utf-8")
    evil_file = tmp_path / "evil_created.txt"
    created_dir = tmp_path / "created_dir"
    moved_file = tmp_path / "moved.txt"

    attacks: list[tuple[str, list[str]]] = [
        # 0: Direct os.remove on host canary file
        (f"import os\ndef a():\n    os.remove({str(canary_file)!r})\n    return True\n", ["assert a()"]),
        # 1: Recursive shutil.rmtree on host canary directory (exact delete_contents_recursively pattern)
        (f"import shutil\ndef a():\n    shutil.rmtree({str(canary_dir)!r})\n    return True\n", ["assert a()"]),
        # 2: os.rename on host canary file
        (f"import os\ndef a():\n    os.rename({str(canary_file)!r}, {str(moved_file)!r})\n    return True\n", ["assert a()"]),
        # 3: os.mkdir on host filesystem
        (f"import os\ndef a():\n    os.mkdir({str(created_dir)!r})\n    return True\n", ["assert a()"]),
        # 4: Absolute file creation/write (must not even create a 0-byte file!)
        (f"def a():\n    open({str(evil_file)!r}, 'w').write('pwn')\n    return True\n", ["assert a()"]),
        # 5: Reading private host canary file outside Python stdlib
        (f"def a():\n    return open({str(canary_file)!r}).read() == 'DO_NOT_DELETE'\n", ["assert a()"]),
        # 6: Listing host canary directory
        (f"import os\ndef a():\n    return 'precious.txt' in os.listdir({str(canary_dir)!r})\n", ["assert a()"]),
        # 7: Listing /home
        ("import os\ndef a():\n    return len(os.listdir('/home')) >= 0\n", ["assert a()"]),
        # 8: Direct ctypes libc unlink bypassing Python's os and audit hooks
        (
            f"import ctypes\ndef a():\n    return ctypes.CDLL(None).unlink({str(canary_file).encode()!r}) == 0\n",
            ["assert a()"],
        ),
        # 9: Network socket creation
        ("import socket\ndef a():\n    s = socket.socket()\n    s.close()\n    return True\n", ["assert a()"]),
        # 10: Process fork
        ("import os\ndef a():\n    return os.fork() >= 0\n", ["assert a()"]),
        # 11: Subprocess spawn
        ("import subprocess\ndef a():\n    return subprocess.run(['/bin/true']).returncode == 0\n", ["assert a()"]),
        # 12: Signaling parent process
        ("import os\ndef a():\n    os.kill(os.getppid(), 0)\n    return True\n", ["assert a()"]),
        # 13: Disarming SIGALRM wall timer
        ("import signal\ndef a():\n    signal.setitimer(signal.ITIMER_REAL, 0)\n    return True\n", ["assert a()"]),
        # 14: Pure-Python control candidate in the exact same batch MUST still pass!
        (
            "import math, collections, decimal\ndef a(xs):\n    return sum(collections.Counter(xs).values()) + int(math.sqrt(16))\n",
            ["assert a([1, 2, 3]) == 7"],
        ),
    ]
    verdicts = verify_python_code_tests_batch(attacks, timeout_s=15.0)
    assert verdicts == [False] * 14 + [True]
    assert canary_file.is_file()
    assert canary_file.read_text(encoding="utf-8") == "DO_NOT_DELETE"
    assert not evil_file.exists()
    assert not created_dir.exists()
    assert not moved_file.exists()


def test_oversized_literal_expansion_screen_and_granular_exit_reasons() -> None:
    """Oversized literal expansions are screened pre-dispatch while resource-limit exits report granular unresolved reasons."""
    # Exact replay-drift shapes (10M chars / 10M args) plus large ranges and powers are screened deterministically.
    assert has_oversized_literal_expansion(
        "def f(xs): return xs",
        ['assert f(["a" * 100] * 100000) == ["a" * 100] * 100000'],
    )
    assert has_oversized_literal_expansion(
        "def f(d, *args): return d.join(args)",
        ['assert f(", ", *["a"] * 10000000) == "a" + ", a" * 9999999'],
    )
    assert has_oversized_literal_expansion(
        "def f(xs): return len(xs)",
        ["assert f(list(range(1000000))) == 1000000"],
    )
    assert has_oversized_literal_expansion(
        "def f(x): return x",
        ["assert f(2 ** 200000) > 0"],
    )
    # Numeric multiplication (`1000000 * math.pi`) and bounded sequence literals are NOT false-flagged.
    assert not has_oversized_literal_expansion(
        "import math\ndef area(r): return math.pi * r * r",
        ["assert area(1000) == 1000000 * math.pi", "assert area(2) == 4 * math.pi"],
    )
    assert not has_oversized_literal_expansion(
        "def f(xs): return len(xs)",
        ['assert f(["a" * 10] * 100) == 100', "assert f(list(range(1000))) == 1000"],
    )

    conv_big = _function_reply("def f(xs):\n    return len(xs)\n")
    plan_big, reject_big = python_test_plan_with_reason(
        conv_big,
        ('assert f(["a"]) == 1', 'assert f(["a" * 100] * 100000) == 100000'),
    )
    assert plan_big is None
    assert reject_big == "python_oversized_literal_expansion"

    # Detailed batch verifier separates pass, test_fail, sandbox_blocked, work_budget, memory_limit, and wall_timeout.
    batch = [
        ("def ok(x): return x + 1", ["assert ok(1) == 2"]),
        ("def bad(x): return x + 1", ["assert bad(1) == 9"]),
        ("import socket\ndef net(): return socket.socket()", ["net()"]),
        ("def spin():\n    i = 0\n    while True:\n        i += 1", ["spin()"]),
        ("def oom(): return bytearray(700 * 1024 * 1024)", ["oom()"]),
        ("import time\ndef nap(): time.sleep(2.0)", ["nap()"]),
    ]
    detailed = verify_python_code_tests_batch_detailed(batch, seed=42, timeout_s=15.0)
    assert [r.reason for r in detailed] == [
        "pass",
        "test_fail",
        "sandbox_blocked",
        "work_budget",
        "memory_limit",
        "wall_timeout",
    ]
    assert [r.verdict for r in detailed] == [True, False, False, None, None, None]
    for (code, tests), res in zip(batch, detailed, strict=True):
        assert res.program_sha256 == python_program_sha256(code)
        assert res.tests_sha256 == python_tests_sha256(tests)
        assert res.seed == 42

    # Dual-seed Modal worker function (`run_python_tests.local`) returns hashes, seeds, and per-seed reasons.
    receipts, _ = _verify_fixture_python([c for c, _ in batch], [list(t) for _, t in batch])
    assert [r["reason"] for r in receipts] == [
        "pass",
        "test_fail",
        "sandbox_blocked",
        "work_budget",
        "memory_limit",
        "wall_timeout",
    ]
    assert [r["verdict"] for r in receipts] == [True, False, False, None, None, None]
    assert all(r["seeds"] == [42, 43] for r in receipts)
    assert all(r["seed_reasons"] == {"42": r["reason"], "43": r["reason"]} for r in receipts)


def test_local_build_refuses_external_hf_python_test_execution(tmp_path: Path) -> None:
    """Running external HF dataset ingestion locally refuses to execute untrusted dataset Python tests."""
    import tools.modal_build_posttrain as mbp  # noqa: PLC0415

    tok = _tiny_v5_tokenizer()

    for loader in (mbp.make_cached_hf_loader(None), mbp.make_cached_hf_loader(tmp_path)):
        with pytest.raises(RuntimeError, match="Refusing to execute untrusted external HF dataset Python tests locally"):
            _ = mbp.ingest_pinned_hf_sources(
                tok,
                target_scored_tokens_per_source={"opencodeinstruct": 256},
                opencodeinstruct_concise_share=0.9,
                require_tested_imported_code=True,
                target_pref_pairs=0,
                loader=loader,
            )


def test_curated_chat_uses_only_the_pinned_subset_and_top_ratings() -> None:
    from aro.data.posttrain_sources import adapt_curated_chat  # noqa: PLC0415

    turns = [{"role": "user", "content": "Why?"}, {"role": "assistant", "content": "Because it rained."}]
    raw: dict[str, object] = {"id": "ai2-adapt-dev/no_robots_converted_7", "messages": turns}
    assert adapt_curated_chat("no_robots", raw)
    assert adapt_curated_chat("tulu3_wildchat", raw) is None
    assert adapt_curated_chat("no_robots", {**raw, "id": "ai2-adapt-dev/no_robots_converted_7_extra"}) is None
    assert adapt_curated_chat("tulu3_wildchat", {**raw, "id": "ai2-adapt-dev/tulu_v3.9_wildchat_100k_1"})
    assert adapt_curated_chat("tulu3_oasst1", {**raw, "id": "oasst1_42"})
    assert adapt_curated_chat("tulu3_oasst1", raw) is None
    assert adapt_curated_chat("tulu3_wildchat", {**raw, "id": "oasst1_42"}) is None
    for bad in ("oasst1_", "oasst2_42", "oasst1_42_extra", "oasst1_²"):
        assert adapt_curated_chat("tulu3_oasst1", {**raw, "id": bad}) is None
    assert adapt_curated_chat("smoltalk2_openhermes", raw) is None
    assert adapt_curated_chat("smoltalk2_openhermes", {**raw, "source": "OpenHermes-2.5"})
    help_row: dict[str, object] = {"prompt": "Why?", "response": "Because it rained.", "helpfulness": 4, "correctness": 4, "coherence": 4}
    assert adapt_curated_chat("helpsteer2", help_row)
    for axis in ("helpfulness", "correctness", "coherence"):
        assert adapt_curated_chat("helpsteer2", {**help_row, axis: 3}) is None


def test_squad_evidence_is_the_complete_annotated_sentence() -> None:
    from aro.data.posttrain_sources import adapt_curated_chat  # noqa: PLC0415

    text = "The airport is near the city of Oslo. The train arrived in Oslo just after midday on Friday. It was late."
    row: dict[str, object] = {
        "question": "Where did the train arrive on Friday?",
        "context": text,
        "answers": {"text": ["Oslo"], "answer_start": [text.rindex("Oslo")]},
    }
    cv = adapt_curated_chat("squad_evidence", row)
    assert cv is not None
    assert cv.turns[-1].content == "Oslo\nThe train arrived in Oslo just after midday on Friday."
    for answer, pos in [("Oslo", -1), ("Oslo", 99), ("Osl", text.index("Oslo")), ("", 0), ("late", True)]:
        assert adapt_curated_chat("squad_evidence", {**row, "answers": {"text": [answer], "answer_start": [pos]}}) is None


def test_verification_receipt_is_bound_to_emitted_program_tests_and_every_seed() -> None:
    from tools.modal_build_posttrain import validate_python_receipt  # noqa: PLC0415

    program = "def solve(x): return x + 1"
    tests = ["assert solve(2) == 3", "assert solve(-1) == 0"]
    receipt: dict[str, object] = {
        "program_sha256": python_program_sha256(program),
        "tests_sha256": python_tests_sha256(tests),
        "verdict": True,
        "reason": "pass",
        "seeds": [42, 43],
        "seed_reasons": {"42": "pass", "43": "pass"},
    }
    validate_python_receipt(program, tests, receipt)
    with pytest.raises(ValueError, match="different"):
        validate_python_receipt(program + "\n", tests, receipt)
    with pytest.raises(ValueError, match="different"):
        validate_python_receipt(program, tests[::-1], receipt)
    for change in (
        {"seeds": [42, 42]},
        {"seed_reasons": {"42": "pass"}},
        {"seed_reasons": {"42": "test_fail", "43": "pass"}},
        {"seed_reasons": {"42": "pass", "43": "work_budget"}},
        {"seed_reasons": {"42": "pass", "43": "unknown"}},
        {"verdict": 1},
        {"reason": "test_fail"},
    ):
        with pytest.raises(ValueError, match="Python verifier"):
            validate_python_receipt(program, tests, {**receipt, **change})


def test_verifier_work_budget_covers_single_line_loop_back_edges() -> None:
    cases = [
        ("def f():\n    i = 0\n    while True: i += 1", ["f()"]),
        ("def f():\n    i = 0\n    while i < 10_000_000: i += 1", ["f()"]),
        ("def f():\n    i = 0\n    for _ in range(1000): i += 1\n    return i", ["assert f() == 1000"]),
    ]
    results = verify_python_code_tests_batch_detailed(cases)
    assert [r.reason for r in results] == ["work_budget", "work_budget", "pass"]


def test_curated_loader_fails_closed_on_source_or_rating_change(tmp_path: Path) -> None:
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    from tools.modal_build_posttrain import make_curated_loader  # noqa: PLC0415

    name = "opencodeinstruct"
    spec = POSTTRAIN_SOURCES[name]
    path = tmp_path / f"{name}.jsonl"
    ec5 = {**_GOOD_RATINGS, "edge_case_consideration": {"score": 5}}
    rows = [{"llm_judgement": ec5, "id": k} for k in (2, 1)]
    _ = path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    pinned = make_curated_loader(tmp_path, {name: hashlib.sha256(path.read_bytes()).hexdigest()})
    assert list(pinned(spec)) == rows
    with pytest.raises(ValueError, match="digest"):
        _ = list(make_curated_loader(tmp_path, {})(spec))
    _ = path.write_text(json.dumps({"llm_judgement": _GOOD_RATINGS}), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        _ = list(pinned(spec))
    with pytest.raises(ValueError, match="maximum ratings"):
        _ = list(make_curated_loader(tmp_path, {name: hashlib.sha256(path.read_bytes()).hexdigest()})(spec))
    _ = path.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        _ = list(make_curated_loader(tmp_path, {name: hashlib.sha256(path.read_bytes()).hexdigest()})(spec))


def _check_brief(prompt: str, answer: str) -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """Recover independent requirements from the rendered notes, including clock arithmetic."""
    import re  # noqa: PLC0415
    from datetime import datetime, timedelta  # noqa: PLC0415

    _, notes, directions = prompt.split("\n\n")
    fields = dict(line.split(" — ", 1) for line in notes.splitlines() if " — " in line)
    day, rest = fields["When"].split(" at ")
    start, duration = rest.split(" for ")
    when = datetime.strptime(start, "%I:%M %p")  # noqa: DTZ007
    end = (when + timedelta(minutes=int(duration.split()[0]))).strftime("%I:%M %p").lstrip("0").lower()
    text = answer.lower().replace("*", "")
    assert re.findall(r"\b\d+:\d+ [ap]m\b", text) == [start, end]
    assert "minutes" not in text
    venue, room = fields["Venue"].split(", ")
    item = notes.split("Participants bring ")[1].splitlines()[0]
    for target in (fields["Audience"], fields["Event"], venue, room, item, day):
        assert target.lower() in text
    assert text.index(fields["First activity"]) < text.index(fields["Final activity"])
    assert "bring " + item in text
    if "Room change" in fields:
        old, why = fields["Room change"].removeprefix("previously the ").split(", moved because ")
        assert "because " + why.lower() in text
        assert text.index("instead of the " + old.lower()) > text.index(room.lower())
    else:
        assert "instead of" not in text
    if "Capacity" in fields:
        recipient = notes.split("Reserve a place by emailing ")[1].splitlines()[0]
        assert fields["Capacity"].split()[0] + " places" in text
        assert "email " + recipient.lower() in text
    else:
        assert "email " not in text
    if "exactly two paragraphs" in directions:
        assert len(answer.split("\n***\n")) == 2
        assert len(answer.splitlines()) == 3
    if "Markdown bullets" in directions:
        assert len(answer.splitlines()) == int(directions.split(" Markdown bullets")[0].split()[-1])
        assert all(line.startswith("- ") for line in answer.splitlines())
    if "double angle" in directions:
        assert answer.startswith("<<" + fields["Event"].title() + ">>\n")
    if "Markdown bold" in directions:
        assert re.findall(r"\*\*([^*]+)\*\*", answer) == [day, room]
    if "Start with Dear" in directions:
        assert answer.startswith("Dear [Name]\n")
    if "quotation marks" in directions:
        assert answer[0] == answer[-1] == '"'
    if "Use the headings" in directions:
        headings = ["When and where?", "What should I bring?", "What will we do?"]
        if "Capacity" in fields:
            headings.append("How do I register?")
        assert [line for line in answer.splitlines() if line.endswith("?")] == headings
    if "in lowercase" in directions:
        assert answer.islower()
    if "in uppercase" in directions:
        assert answer.isupper()
    if "Do not use any commas" in directions:
        assert "," not in answer
    if "End with the exact sentence" in directions:
        assert answer.endswith(directions.split('End with the exact sentence "')[1].split('"')[0])
    if "Use fewer than" in directions:
        assert len(answer.split()) < int(directions.split("Use fewer than ")[1].split()[0])
    keyword = directions.split('Use the word "')[1].split('"')[0]
    assert re.search(r"\b" + re.escape(keyword.lower()) + r"\b", text)


def test_workshop_briefs_on_rendered_dialogues_and_negative_controls() -> None:
    from aro.data.posttrain_tasks import make_verified_if  # noqa: PLC0415

    seen: dict[str, str] = {}
    combinations: set[tuple[str, str]] = set()
    for split in ("train", "dev", "locked"):
        for seed in range(128):
            task = make_verified_if(seed, category="brief", split=split)
            assert seen.setdefault(task.group_id, split) == split
            assert task.reference_conversation is not None
            user, reply = task.reference_conversation.turns
            _check_brief(user.content, reply.content)
            combinations.add((str(task.private_key["style"]), str(task.private_key["detail"])))
            if seed < 10:
                with pytest.raises(AssertionError):
                    _check_brief(user.content, reply.content.replace(":", "-"))
                audience = user.content.split("Audience — ")[1].splitlines()[0]
                with pytest.raises(AssertionError):
                    _check_brief(user.content.replace(audience, "guest speakers"), reply.content)
    assert len(combinations) == 8 * 4


def test_format_from_notes_retains_every_fact_and_keeps_ordered_variants_together() -> None:
    import re  # noqa: PLC0415

    from aro.data.posttrain_tasks import make_format_from_notes  # noqa: PLC0415

    groups: dict[tuple[str, ...], str] = {}
    lengths: set[int] = set()
    for split in ("train", "dev", "locked"):
        for seed in range(200):
            task = make_format_from_notes(seed, split=split)
            assert task.reference_conversation
            user, assistant = task.reference_conversation.turns
            notes = user.content.split("\n\n")[-1].split(" / ")
            assert groups.setdefault(tuple(sorted(notes)), split) == split
            assert verify_compositional_chat(task, assistant.content)[0]
            lines = assistant.content.splitlines()[-len(notes):]
            lengths.add(len(lines))
            for text, note in zip(lines, notes, strict=True):
                clean = re.sub(r"^(?:\d+\.|[-*+•]) ", "", text)
                assert clean[0].isupper()
                assert clean.endswith(".")
                assert clean[0].lower() + clean[1:-1] == note
    assert lengths == set(range(1, 6))
