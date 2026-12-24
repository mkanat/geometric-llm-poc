"""Unit tests for offline-cached public post-training benchmarks (IFEval, GSM8K, HumanEval, MBPP)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.benchmark_registry import (
    POSTTRAIN_BENCHMARK_SPECS,
    POSTTRAIN_BENCHMARK_SPECS_BY_TASK,
    benchmark_registry_sha256,
    extract_firewall_spans,
    posttrain_benchmark_registry_sha256,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train.posttrain_eval import (
    DomainMetrics,
    EvalCaseResult,
    StageEvalReport,
    summarize_posttrain_diagnostics,
)
from aro.train.posttrain_public_eval import (
    assemble_humaneval_script,
    assemble_mbpp_script,
    check_ifeval_instruction,
    evaluate_posttrain_public_suite,
    extract_gsm8k_answer,
    extract_python_candidate,
    load_verified_posttrain_suite,
    parse_gsm8k_gold,
    score_ifeval_item,
    write_verified_suite_json,
)
from aro.train.posttrain_sandbox import (
    SandboxInfraError,
    SandboxRawResult,
    SubprocessSandboxBackend,
)
from tests import test_posttrain_data as pt_data

if TYPE_CHECKING:
    from pathlib import Path


def test_posttrain_benchmark_registry_preserves_v5_sha_and_pins_four_suites() -> None:
    """Post-training benchmark specs are pinned separately without mutating v5 pretrain registry SHA."""
    assert benchmark_registry_sha256() == "099a0fa13a42f4033d8015a20a5b2d8cef673da79b1180ddb22ba9b876088b66"
    assert len(POSTTRAIN_BENCHMARK_SPECS) == 4
    assert set(POSTTRAIN_BENCHMARK_SPECS_BY_TASK) == {"ifeval", "gsm8k", "openai_humaneval", "mbpp"}
    assert all(len(s.hf_revision) == 40 for s in POSTTRAIN_BENCHMARK_SPECS)
    assert len(posttrain_benchmark_registry_sha256()) == 64

    if_spans = extract_firewall_spans("ifeval", {"prompt": "Write a poem with no commas."})
    assert if_spans.fields == ("Write a poem with no commas.",)
    mb_spans = extract_firewall_spans(
        "mbpp",
        {"text": "Double x", "code": "def f(x): return 2*x", "test_list": ["assert f(2) == 4"]},
    )
    assert "def f(x): return 2*x" in mb_spans.code_spans


def test_ifeval_all_25_official_instruction_checkers_and_loose_scoring() -> None:  # noqa: PLR0915
    """Exercise every single one of the 25 official Google IFEval instruction verifiers plus loose mode."""
    assert check_ifeval_instruction("No commas here.", "punctuation:no_comma", {})
    assert not check_ifeval_instruction("Yes, comma.", "punctuation:no_comma", {})

    assert check_ifeval_instruction("ALL CAPS TEXT!", "change_case:english_capital", {})
    assert not check_ifeval_instruction("Mixed Caps", "change_case:english_capital", {})
    assert check_ifeval_instruction("all lower text!", "change_case:english_lowercase", {})
    assert not check_ifeval_instruction("Not Lower", "change_case:english_lowercase", {})
    assert check_ifeval_instruction(
        "ONE TWO three", "change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}
    )
    assert check_ifeval_instruction(
        "ONE two three", "change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "less than"}
    )

    assert check_ifeval_instruction(
        "Say hi.\nHello world!", "combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}
    )
    assert check_ifeval_instruction("First answer\n******\nSecond answer", "combination:two_responses", {})
    assert not check_ifeval_instruction("Same\n******\nSame", "combination:two_responses", {})

    assert check_ifeval_instruction(
        "Dear [name], meet at [place].", "detectable_content:number_placeholders", {"num_placeholders": 2}
    )
    assert check_ifeval_instruction("Done.\nP.S. hello", "detectable_content:postscript", {"postscript_marker": "P.S."})
    assert check_ifeval_instruction("Done.\nP.P.S. hi", "detectable_content:postscript", {"postscript_marker": "P.P.S"})
    assert check_ifeval_instruction("Done.\nNote: hi", "detectable_content:postscript", {"postscript_marker": "Note:"})

    assert check_ifeval_instruction("My answer is yes.", "detectable_format:constrained_response", {})
    assert not check_ifeval_instruction("Probably", "detectable_format:constrained_response", {})
    assert check_ifeval_instruction('```json\n{"a": 1}\n```', "detectable_format:json_format", {})
    assert not check_ifeval_instruction("{bad json", "detectable_format:json_format", {})
    assert check_ifeval_instruction(
        "Section 1: A\nSection 2: B",
        "detectable_format:multiple_sections",
        {"section_spliter": "Section", "num_sections": 2},
    )
    assert check_ifeval_instruction(
        "* one\n- two", "detectable_format:number_bullet_lists", {"num_bullets": 2}
    )
    assert check_ifeval_instruction(
        "This has *one* and **two** highlights.",
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 2},
    )
    assert check_ifeval_instruction("<<My Title>>\nBody.", "detectable_format:title", {})

    assert check_ifeval_instruction("Alpha and Beta.", "keywords:existence", {"keywords": ["alpha", "beta"]})
    assert check_ifeval_instruction("Clean text.", "keywords:forbidden_words", {"forbidden_words": ["banned"]})
    assert not check_ifeval_instruction("Contains BANNED word.", "keywords:forbidden_words", {"forbidden_words": ["banned"]})
    assert check_ifeval_instruction(
        "cat cat dog", "keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}
    )
    assert check_ifeval_instruction(
        "banana", "keywords:letter_frequency", {"letter": "a", "let_frequency": 3, "let_relation": "at least"}
    )

    # Language detection across scripts & Latin languages.
    assert check_ifeval_instruction("The quick brown fox and this test.", "language:response_language", {"language": "en"})
    assert check_ifeval_instruction("Das ist ein Test und der Hund ist nicht hier.", "language:response_language", {"language": "de"})
    assert check_ifeval_instruction("هذا نص باللغة العربية للاختبار", "language:response_language", {"language": "ar"})
    assert check_ifeval_instruction("این یک متن فارسی برای آزمایش است", "language:response_language", {"language": "fa"})
    assert check_ifeval_instruction("یہ اردو زبان کا ایک ٹیسٹ ہے", "language:response_language", {"language": "ur"})
    assert check_ifeval_instruction("Это тест и как это работает для всех", "language:response_language", {"language": "ru"})
    assert check_ifeval_instruction("Това е тест за това че ще работи", "language:response_language", {"language": "bg"})  # noqa: RUF001
    assert check_ifeval_instruction("Xin chào, đây là một bài kiểm tra tiếng Việt.", "language:response_language", {"language": "vi"})
    assert not check_ifeval_instruction("", "language:response_language", {"language": "en"})
    assert not check_ifeval_instruction("12345", "language:response_language", {"language": "ar"})
    assert not check_ifeval_instruction("Hello world", "language:response_language", {"language": "ko"})
    assert not check_ifeval_instruction("Hello world", "language:response_language", {"language": "xx"})
    assert not check_ifeval_instruction("...", "language:response_language", {"language": "de"})

    assert check_ifeval_instruction(
        "Alpha first.\n\nBeta second.",
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "beta"},
    )
    assert not check_ifeval_instruction(
        "Only one.",
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "only"},
    )
    assert check_ifeval_instruction(
        "Para one *** Para two", "length_constraints:number_paragraphs", {"num_paragraphs": 2}
    )
    assert check_ifeval_instruction(
        "Dr. Smith ran. He won!", "length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}
    )
    assert not check_ifeval_instruction(
        "", "length_constraints:number_sentences", {"num_sentences": 1, "relation": "at least"}
    )
    assert check_ifeval_instruction(
        "one two three four", "length_constraints:number_words", {"num_words": 4, "relation": "at least"}
    )
    assert check_ifeval_instruction(
        "Done now. See you soon!", "startend:end_checker", {"end_phrase": "See you soon!"}
    )
    assert check_ifeval_instruction('"Quoted response"', "startend:quotation", {})

    with pytest.raises(ValueError, match="Unsupported IFEval"):
        _ = check_ifeval_instruction("hi", "unknown:rule", {})

    # Loose mode strips preamble line and markdown stars cleanly.
    sp, si, lp, li = score_ifeval_item(
        "Sure, here you go:\n**ALL CAPS**",
        ["change_case:english_capital"],
        [{}],
    )
    assert not sp
    assert si == [False]
    assert lp
    assert li == [True]


def test_gsm8k_humaneval_mbpp_verifiers_and_cache_integrity(tmp_path: Path) -> None:
    """Verify GSM8K numeric parsing, HumanEval/MBPP assembly, and SHA-verified offline cache."""
    assert parse_gsm8k_gold("Step 1.\n#### 1,234.50") == Decimal("1234.50")
    with pytest.raises(ValueError, match="missing '####'"):
        _ = parse_gsm8k_gold("no hash")
    with pytest.raises(ValueError, match="Unparseable"):
        _ = parse_gsm8k_gold("#### nope")

    assert extract_gsm8k_answer(r"Therefore \boxed{$1,200.00}.") == Decimal("1200.00")
    assert extract_gsm8k_answer("Final #### -42") == Decimal(-42)
    assert extract_gsm8k_answer("Total is 99.") == Decimal(99)
    assert extract_gsm8k_answer("No numbers here.") is None

    assert extract_python_candidate("```python\nx = 1\n```") == "x = 1\n"
    assert extract_python_candidate("x = 2") == "x = 2"

    he_prompt = "from typing import List\n\ndef add(a: int, b: int) -> int:\n    '''Add.'''\n"
    he_test = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    sc_full, err_full = assemble_humaneval_script(
        he_prompt, "add", "```python\ndef add(a, b):\n    return a + b\n```", he_test
    )
    assert err_full is None
    assert sc_full is not None
    assert "from typing import List" in sc_full
    sc_body, err_body = assemble_humaneval_script(he_prompt, "add", "return a + b", he_test)
    assert err_body is None
    assert sc_body is not None
    assert "    return a + b" in sc_body
    assert assemble_humaneval_script(he_prompt, "add", "   ", he_test) == (None, "extraction_error")
    assert assemble_humaneval_script(he_prompt, "add", "def add(:\n", he_test) == (None, "syntax_error")

    mb_sc, mb_err = assemble_mbpp_script("BIAS = 1", "def inc(x): return x + BIAS", ["assert inc(2) == 3"])
    assert mb_err is None
    assert mb_sc is not None
    assert "BIAS = 1" in mb_sc
    assert assemble_mbpp_script("", "  ", ["assert True"]) == (None, "extraction_error")
    assert assemble_mbpp_script("", "def bad(:", ["assert True"]) == (None, "syntax_error")

    # Verified offline cache write / load / corruption rejection / missing-file failure.
    with pytest.raises(FileNotFoundError, match="Missing offline"):
        _ = load_verified_posttrain_suite(tmp_path, "gsm8k")
    path, sha = write_verified_suite_json(tmp_path, "gsm8k", [{"question": "1+1?", "answer": "#### 2"}])
    items, loaded_sha = load_verified_posttrain_suite(tmp_path, "gsm8k")
    assert loaded_sha == sha
    assert len(items) == 1
    raw = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    raw["sha256"] = "0" * 64
    _ = path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or mismatched"):
        _ = load_verified_posttrain_suite(tmp_path, "gsm8k")


def test_evaluate_posttrain_public_suite_end_to_end_and_diagnostics(tmp_path: Path) -> None:
    """Run all 4 offline-cached public post-training tasks end-to-end on a tiny ARO model + check diagnostics."""
    tok = pt_data._tiny_v5_tokenizer()  # pyright: ignore[reportPrivateUsage]
    cfg = AROLMConfig(
        vocab_size=tok.get_vocab_size(),
        max_seq_len=256,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        eod_token_id=0,
    )
    model = AROLanguageModel(cfg).eval()
    _ = write_verified_suite_json(
        tmp_path,
        "ifeval",
        [
            {
                "key": 1,
                "prompt": "Say hello with no commas.",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            }
        ],
    )
    _ = write_verified_suite_json(
        tmp_path,
        "gsm8k",
        [{"question": "What is 2 + 3?", "answer": "2 + 3 = 5\n#### 5"}],
    )
    _ = write_verified_suite_json(
        tmp_path,
        "openai_humaneval",
        [
            {
                "task_id": "HumanEval/0",
                "prompt": "def add(a: int, b: int) -> int:\n    '''Add.'''\n",
                "canonical_solution": "    return a + b\n",
                "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n",
                "entry_point": "add",
            }
        ],
    )
    _ = write_verified_suite_json(
        tmp_path,
        "mbpp",
        [
            {
                "task_id": 11,
                "text": "Return x + 1.",
                "code": "def inc(x): return x + 1",
                "test_list": ["assert inc(1) == 2"],
                "test_setup_code": "",
            }
        ],
    )

    msgs: list[str] = []
    results, shas, preds = evaluate_posttrain_public_suite(
        model,
        tok,
        cache_dir=tmp_path,
        sandbox_backend=SubprocessSandboxBackend(),
        max_new_tokens=8,
        batch_size=2,
        use_compile=False,
        save_predictions=True,
        progress_fn=msgs.append,
    )
    assert set(results) == {"ifeval", "gsm8k", "openai_humaneval", "mbpp"}
    assert set(shas) == set(results)
    assert preds is not None
    assert len(preds) == 4
    assert len(msgs) == 4

    with pytest.raises(ValueError, match="requires a SandboxBackend"):
        _ = evaluate_posttrain_public_suite(
            model, tok, cache_dir=tmp_path, tasks=("mbpp",), sandbox_backend=None, max_new_tokens=4
        )

    # Exercise sandbox execution branches (pass, assertion error, timeout) directly via _run_code_scripts.
    from aro.train.posttrain_public_eval import _run_code_scripts  # noqa: PLC0415, PLC2701  # pyright: ignore[reportPrivateUsage]

    class _InfraFailBackend:
        @staticmethod
        def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = payload_bytes, timeout_s
            return SandboxRawResult(exit_code=-9, stdout=b"", stderr=b"", timed_out=True)

    out_ok = _run_code_scripts(
        [(0, "assert 1 + 1 == 2\n", None), (1, "assert 1 == 2\n", None), (2, None, "syntax_error")],
        backend=SubprocessSandboxBackend(),
        max_workers=2,
    )
    assert out_ok[0] == (True, None)
    assert out_ok[1] == (False, "runtime_or_assertion_error")
    assert out_ok[2] == (False, "syntax_error")
    out_to = _run_code_scripts(
        [(0, "while True:\n    pass\n", None)],
        backend=SubprocessSandboxBackend(),
        max_workers=1,
        timeout_s=0.3,
    )
    assert out_to[0] == (False, "timeout")
    with pytest.raises(SandboxInfraError, match="sandbox infra error"):
        _ = _run_code_scripts([(0, "x = 1\n", None)], backend=_InfraFailBackend(), max_workers=1)

    # Verify posttrain_eval diagnostics breakdown (grounding missing vs answerable, tools protocol, math L1-L3).
    rep = StageEvalReport(
        stage="rl",
        checkpoint_sha256="a" * 64,
        panel_id="dev",
        panel_sha256="b" * 64,
        panel_kind="dev",
        domains={"grounding": DomainMetrics("grounding", 2, 0, 1, 0.5, 0.5, 1.0, 50.0)},
        cases=(
            EvalCaseResult("grounded_dev_1_256_missing", "g1", "grounding", passed=True, score=1.0, valid_stop=True, output_tokens=20),
            EvalCaseResult("grounded_dev_1_256_normal", "g1", "grounding", passed=False, score=0.0, valid_stop=True, output_tokens=80, failure_reason="wrong_grounded_answer"),
            EvalCaseResult("tool_1", "t1", "tools", passed=False, score=0.0, valid_stop=True, output_tokens=120, failure_reason="final_json_mismatch"),
            EvalCaseResult("tool_2", "t2", "tools", passed=True, score=1.0, valid_stop=True, output_tokens=110),
            EvalCaseResult("math_l1_dev_1", "m1", "math", passed=False, score=0.0, valid_stop=True, output_tokens=90, failure_reason="wrong_answer"),
            EvalCaseResult("math_l3_dev_2", "m2", "math", passed=True, score=1.0, valid_stop=True, output_tokens=60),
        ),
    )
    diag = summarize_posttrain_diagnostics(rep)
    g_miss = diag["grounding_missing"]
    g_ans = diag["grounding_answerable"]
    t_wh = diag["tools_warehouse"]
    assert isinstance(g_miss, dict)
    assert g_miss["passed"] == 1
    assert g_miss["eligible"] == 1
    assert isinstance(g_ans, dict)
    assert g_ans["passed"] == 0
    assert g_ans["eligible"] == 1
    assert isinstance(t_wh, dict)
    assert t_wh["protocol_valid"] == 2
    assert t_wh["passed"] == 1
