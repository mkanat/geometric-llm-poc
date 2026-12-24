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
    load_verified_posttrain_suite,
    posttrain_benchmark_registry_sha256,
    write_verified_posttrain_suite,
)
from aro.data.chat_format import (
    IM_END_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    parse_assistant_turn_ids,
)
from aro.data.ifeval_verifier import check_ifeval_instruction
from aro.data.scaling_corpus import token_id_byte_table
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train import posttrain_public_eval as pe
from aro.train.posttrain_public_eval import (
    PUBLIC_EVAL_SCORER_VERSION,
    assemble_humaneval_script,
    assemble_mbpp_script,
    evaluate_posttrain_public_suite,
    evaluate_public_release_gate,
    extract_gsm8k_answer_with_source,
    extract_gsm8k_strict_boxed,
    extract_python_candidate,
    parse_gsm8k_gold,
    score_ifeval_item,
    score_ifeval_item_v1_historical,
)
from aro.train.posttrain_sandbox import (
    HANDSHAKE_PREFIX,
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


def test_ifeval_all_25_official_instruction_checkers_and_loose_scoring() -> None:  # noqa: PLR0914, PLR0915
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

    # Empty / whitespace-only responses MUST fail strict AND loose even for negative/upper-bound rules.
    neg_rules: list[tuple[str, dict[str, object]]] = [
        ("keywords:forbidden_words", {"forbidden_words": ["yo", "check"]}),
        ("length_constraints:number_sentences", {"num_sentences": 10, "relation": "less than"}),
        ("length_constraints:number_words", {"num_words": 50, "relation": "less than"}),
        ("punctuation:no_comma", {}),
        ("change_case:capital_word_frequency", {"capital_frequency": 3, "capital_relation": "less than"}),
        ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "less than"}),
        ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "less than"}),
    ]
    neg_iids = [iid for iid, _ in neg_rules]
    neg_kws = [kw for _, kw in neg_rules]
    for empty_resp in ("", "   \n\t  "):
        sp_e, si_e, lp_e, li_e = score_ifeval_item(empty_resp, neg_iids, neg_kws)
        assert sp_e is False
        assert lp_e is False
        assert si_e == [False] * len(neg_rules)
        assert li_e == [False] * len(neg_rules)

    # Single-line violation or star-only text MUST NOT get a free loose pass via empty trimmed variants.
    sp_v, si_v, lp_v, li_v = score_ifeval_item(
        "Contains BANNED word.",
        ["keywords:forbidden_words"],
        [{"forbidden_words": ["banned"]}],
    )
    assert (sp_v, si_v, lp_v, li_v) == (False, [False], False, [False])
    sp_star, si_star, lp_star, li_star = score_ifeval_item(
        "***",
        ["keywords:forbidden_words"],
        [{"forbidden_words": ["banned"]}],
    )
    assert sp_star is True
    assert si_star == [True]
    assert lp_star is True
    assert li_star == [True]
    sp_s2, si_s2, lp_s2, li_s2 = score_ifeval_item(
        "*,*",
        ["punctuation:no_comma"],
        [{}],
    )
    assert (sp_s2, si_s2, lp_s2, li_s2) == (False, [False], False, [False])

    # Loose mode strips preamble line and markdown stars cleanly, skipping empty trimmed slices.
    sp, si, lp, li = score_ifeval_item(
        "Sure, here you go:\n**ALL CAPS**",
        ["change_case:english_capital"],
        [{}],
    )
    assert not sp
    assert si == [False]
    assert lp
    assert li == [True]
    assert all(v.strip() for v in pe._ifeval_loose_variants("Header\n***\nFooter"))  # pyright: ignore[reportPrivateUsage]
    assert all(v.strip() for v in pe._ifeval_loose_variants("Header\n\n"))  # pyright: ignore[reportPrivateUsage]


def test_gsm8k_humaneval_mbpp_verifiers_and_cache_integrity(tmp_path: Path) -> None:
    """Verify GSM8K numeric parsing, HumanEval/MBPP assembly, and SHA-verified offline cache."""
    assert parse_gsm8k_gold("Step 1.\n#### 1,234.50") == Decimal("1234.50")
    with pytest.raises(ValueError, match="missing '####'"):
        _ = parse_gsm8k_gold("no hash")
    with pytest.raises(ValueError, match="Unparseable"):
        _ = parse_gsm8k_gold("#### nope")

    assert extract_gsm8k_answer_with_source(r"Therefore \boxed{$1,200.00}.") == (Decimal("1200.00"), "boxed")
    assert extract_gsm8k_answer_with_source("Final #### -42") == (Decimal(-42), "hashes")
    assert extract_gsm8k_answer_with_source("Total is 99.") == (Decimal(99), "fallback")
    assert extract_gsm8k_answer_with_source("No numbers here.") == (None, "none")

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
    path, sha = write_verified_posttrain_suite(tmp_path, "gsm8k", [{"question": "1+1?", "answer": "#### 2"}])
    items, loaded_sha = load_verified_posttrain_suite(tmp_path, "gsm8k")
    assert loaded_sha == sha
    assert len(items) == 1
    raw = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    raw["sha256"] = "0" * 64
    _ = path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or mismatched"):
        _ = load_verified_posttrain_suite(tmp_path, "gsm8k")


def test_gsm8k_strict_boxed_and_ifeval_v1_historical() -> None:
    r"""P1 #10: strict boxed rejects partial expressions like `\boxed{1/2}`; historical v1 IFEval tracks empty-pass delta."""
    assert extract_gsm8k_answer_with_source(r"\boxed{1/2}") == (Decimal(2), "boxed")
    assert extract_gsm8k_strict_boxed(r"\boxed{1/2}") is None
    assert extract_gsm8k_strict_boxed(r"\boxed{2 + 3}") is None
    assert extract_gsm8k_strict_boxed(r"\boxed{2 apples}") is None
    assert extract_gsm8k_strict_boxed(r"\boxed{1,2}") is None
    assert extract_gsm8k_strict_boxed(r"\boxed{1$2}") is None
    assert extract_gsm8k_strict_boxed(r"\boxed{\frac{1}{2}}") is None
    assert extract_gsm8k_strict_boxed(r"\boxed{}") is None
    assert extract_gsm8k_strict_boxed("Final answer 2") is None
    assert extract_gsm8k_strict_boxed(r"Therefore \boxed{$1,200.00}.") == Decimal("1200.00")
    assert extract_gsm8k_strict_boxed(r"\boxed{-$1,200}") == Decimal(-1200)
    assert extract_gsm8k_strict_boxed(r"\boxed{75%.}") == Decimal(75)
    assert extract_gsm8k_strict_boxed(r"\boxed{+3.5}") == Decimal("3.5")
    assert extract_gsm8k_strict_boxed(r"First \boxed{1/2}, then \boxed{2.}") == Decimal(2)

    v1_empty_ok, v1_empty_insts = score_ifeval_item_v1_historical(
        "", ["keywords:forbidden_words"], [{"forbidden_words": ["bad"]}]
    )
    assert v1_empty_ok is True
    assert v1_empty_insts == [True]


def test_evaluate_posttrain_public_suite_end_to_end(tmp_path: Path) -> None:
    """Run all 4 offline-cached public post-training tasks end-to-end on a tiny ARO model."""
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
    _ = write_verified_posttrain_suite(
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
    _ = write_verified_posttrain_suite(
        tmp_path,
        "gsm8k",
        [{"question": "What is 2 + 3?", "answer": "2 + 3 = 5\n#### 5"}],
    )
    _ = write_verified_posttrain_suite(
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
    _ = write_verified_posttrain_suite(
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
    for task_k in ("ifeval", "gsm8k"):
        assert "think_used_rate" in results[task_k]
        assert "think_completed_rate" in results[task_k]
        assert "invalid_control_rate" in results[task_k]
        assert "spurious_tool_call_rate" in results[task_k]
    failures = cast("dict[str, int]", results["gsm8k"]["extraction_fail_counts"])
    gsm_count = int(str(results["gsm8k"]["n"]))
    assert sum(failures.values()) / gsm_count == pytest.approx(float(str(results["gsm8k"]["extraction_fail_rate"])))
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

    class _EmptyErrBackend:
        @staticmethod
        def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = timeout_s
            req = cast("dict[str, object]", json.loads(payload_bytes.decode("utf-8")))
            nonce = str(req["nonce"])
            body = json.dumps({"nonce": nonce, "status": "error", "error": ""})
            return SandboxRawResult(exit_code=0, stdout=f"{HANDSHAKE_PREFIX}{nonce}\n{body}".encode(), stderr=b"")

    out_ok = _run_code_scripts(
        [(0, "assert 1 + 1 == 2\n", None), (1, "assert 1 == 2\n", None), (2, None, "syntax_error")],
        backend=SubprocessSandboxBackend(),
        max_workers=2,
    )
    assert out_ok[0] == (True, None, None)
    assert out_ok[1][:2] == (False, "runtime_or_assertion_error")
    assert out_ok[1][2] is not None
    assert "AssertionError" in out_ok[1][2]
    assert out_ok[2] == (False, "syntax_error", None)
    out_empty = _run_code_scripts([(0, "x = 1\n", None)], backend=_EmptyErrBackend(), max_workers=1)
    assert out_empty[0] == (False, "runtime_or_assertion_error", "RuntimeError")
    out_to = _run_code_scripts(
        [(0, "while True:\n    pass\n", None)],
        backend=SubprocessSandboxBackend(),
        max_workers=1,
        timeout_s=0.3,
    )
    assert out_to[0][:2] == (False, "timeout")
    with pytest.raises(SandboxInfraError, match="sandbox infra error"):
        _ = _run_code_scripts([(0, "x = 1\n", None)], backend=_InfraFailBackend(), max_workers=1)


def test_public_eval_diagnostics_and_code_error_taxonomy(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify IFEval, GSM8K, HumanEval, and MBPP diagnostic metrics and granular code error taxonomy."""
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

    def _enc(text: str, *, end_im: bool = True, think: str | None = None, close_think: bool = True) -> tuple[int, ...]:
        ids: list[int] = []
        if think is not None:
            ids.append(THINK_OPEN_ID)
            ids.extend(tok.encode(think, add_special_tokens=False).ids)
            if close_think:
                ids.append(THINK_CLOSE_ID)
        if text:
            ids.extend(tok.encode(text, add_special_tokens=False).ids)
        if end_im:
            ids.append(IM_END_ID)
        return tuple(ids)

    # Direct helper checks for hidden/visible token accounting, repeated lines, fences, and AST entry detection.
    bt = token_id_byte_table(tok)
    empty_turn = parse_assistant_turn_ids((), bt)
    assert (empty_turn.hidden_tokens, empty_turn.visible_tokens) == (0, 0)
    unclosed_think = parse_assistant_turn_ids(_enc("", end_im=False, think="plan", close_think=False), bt)
    assert unclosed_think.hidden_tokens > 0
    assert unclosed_think.visible_tokens == 0
    closed_think = parse_assistant_turn_ids(_enc("hi", end_im=True, think="plan", close_think=True), bt)
    assert closed_think.hidden_tokens > 0
    assert closed_think.visible_tokens > 0
    ws_think = parse_assistant_turn_ids(_enc("hi", end_im=True, think="   ", close_think=True), bt)
    assert ws_think.stop_reason == "invalid_control"
    assert ws_think.content == ""
    assert ws_think.hidden_tokens > 0
    assert ws_think.visible_tokens == 0
    tool_turn = parse_assistant_turn_ids((TOOL_CALL_OPEN_ID, 40, TOOL_CALL_CLOSE_ID, IM_END_ID), bt)
    assert (tool_turn.hidden_tokens, tool_turn.visible_tokens) == (0, 0)

    assert pe._has_repeated_line("Alpha line.\n\n---\nalpha   line.\nALPHA LINE.\n") is True  # pyright: ignore[reportPrivateUsage]
    assert pe._has_repeated_line("---\n---\n---\n\n\n") is False  # pyright: ignore[reportPrivateUsage]
    assert pe._extract_exception_name("AssertionError: failed") == "AssertionError"  # pyright: ignore[reportPrivateUsage]
    assert pe._extract_exception_name("123 bad") == "RuntimeError"  # pyright: ignore[reportPrivateUsage]
    assert pe._extract_exception_name("") == "RuntimeError"  # pyright: ignore[reportPrivateUsage]
    assert pe._extract_unclosed_fence_body("```text\nfoo\n```") is None  # pyright: ignore[reportPrivateUsage]
    assert pe._extract_unclosed_fence_body("```text\nfoo") is None  # pyright: ignore[reportPrivateUsage]

    he_prompt = "def add(a: int, b: int) -> int:\n    '''Add.'''\n"
    he_test = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    _, _, pc_indented = pe._assemble_humaneval_from_cand(he_prompt, "add", "    return a + b", he_test)  # pyright: ignore[reportPrivateUsage]
    assert pc_indented is not None
    assert pe._is_missing_entry(task="openai_humaneval", parsed_code=pc_indented, entry_point="add") is False  # pyright: ignore[reportPrivateUsage]
    _, _, pc_helper_ret = pe._assemble_humaneval_from_cand(  # pyright: ignore[reportPrivateUsage]
        he_prompt, "add", "def helper(x):\n    return x\nreturn helper(a + b)", he_test
    )
    assert pc_helper_ret is not None
    assert pe._is_missing_entry(task="openai_humaneval", parsed_code=pc_helper_ret, entry_point="add") is False  # pyright: ignore[reportPrivateUsage]
    _, _, pc_no_def_prompt = pe._assemble_humaneval_from_cand(  # pyright: ignore[reportPrivateUsage]
        "def other():\n    '''Other.'''\n", "add", "def wrong(): pass", he_test
    )
    assert pc_no_def_prompt is not None
    assert pe._is_missing_entry(task="openai_humaneval", parsed_code=pc_no_def_prompt, entry_point="add") is False  # pyright: ignore[reportPrivateUsage]
    _, _, pc_mb_no_entry = pe._assemble_mbpp_from_cand("", "def x(): pass", ["assert True"])  # pyright: ignore[reportPrivateUsage]
    assert pc_mb_no_entry is not None
    assert pe._is_missing_entry(task="mbpp", parsed_code=pc_mb_no_entry, entry_point=None) is False  # pyright: ignore[reportPrivateUsage]
    _, _, pc_mb_imp = pe._assemble_mbpp_from_cand(  # pyright: ignore[reportPrivateUsage]
        "", "x: int = 1\ny = 2\nfrom math import sqrt as foo\n", ["assert set(foo(1)) == {1}"]
    )
    assert pc_mb_imp is not None
    assert pe._is_missing_entry(task="mbpp", parsed_code=pc_mb_imp, entry_point=None) is False  # pyright: ignore[reportPrivateUsage]
    assert pe._is_missing_entry(task="mbpp", parsed_code=pc_mb_imp, entry_point="x") is False  # pyright: ignore[reportPrivateUsage]
    assert pe._is_missing_entry(task="mbpp", parsed_code=pc_mb_imp, entry_point="y") is False  # pyright: ignore[reportPrivateUsage]

    # Write deterministic 4-suite offline cache.
    _ = write_verified_posttrain_suite(
        tmp_path,
        "ifeval",
        [
            {"key": 1, "prompt": "p0", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
            {"key": 2, "prompt": "p1", "instruction_id_list": ["keywords:forbidden_words"], "kwargs": [{"forbidden_words": ["bad"]}]},
            {"key": 3, "prompt": "p2", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        ],
    )
    _ = write_verified_posttrain_suite(
        tmp_path,
        "gsm8k",
        [
            {"question": "q0", "answer": "#### 5"},
            {"question": "q1", "answer": "#### 7"},
            {"question": "q2", "answer": "#### 9"},
            {"question": "q3", "answer": "#### 11"},
            {"question": "q4", "answer": "#### 2"},
        ],
    )
    _ = write_verified_posttrain_suite(
        tmp_path,
        "openai_humaneval",
        [
            {"task_id": f"HumanEval/{i}", "prompt": he_prompt, "canonical_solution": "    return a + b\n", "test": he_test, "entry_point": "add"}
            for i in range(11)
        ],
    )
    _ = write_verified_posttrain_suite(
        tmp_path,
        "mbpp",
        [
            {"task_id": 100, "text": "inc", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 101, "text": "inc", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 102, "text": "inc", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 103, "text": "inc", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 104, "text": "inc", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
        ],
    )

    rep_tail = ("This is a long repeated phrase without commas. " * 4).strip()
    gsm_rep_tail = ("Therefore the intermediate step equals 9. " * 4).strip()
    rep_lines = "Same line here.\nSame line here.\nSame line here."
    scripted_batches: list[tuple[list[tuple[int, ...]], list[str]]] = [
        # IFEval: [clean strict pass with closed think, unclosed think -> empty -> MUST FAIL v2 (passes v1), capped strict pass with tail+repeated lines]
        (
            [
                _enc("Hello world.", end_im=True, think="plan", close_think=True),
                _enc("", end_im=False, think="stuck thinking forever", close_think=False),
                _enc(f"{rep_lines}\n{rep_tail}", end_im=False),
            ],
            ["im_end", "max_tokens", "max_tokens"],
        ),
        # GSM8K: [clean boxed pass, hashes pass (not clean boxed), fallback capped pass with tail hit, none extraction fail, `\boxed{1/2}` with gold=2 -> historical pass ONLY, NOT clean_stop_boxed!]
        (
            [
                _enc(r"Step 1. \boxed{5}", end_im=True, think="2+3"),
                _enc("#### 7", end_im=True),
                _enc(gsm_rep_tail, end_im=False),
                _enc("no digits", end_im=True),
                _enc(r"Answer: \boxed{1/2}", end_im=True),
            ],
            ["im_end", "im_end", "max_tokens", "im_end", "im_end"],
        ),
        # HumanEval (11 items):
        # 0: pass
        # 1: unclosed fence with compilable body (NEVER awards points!)
        # 2: unclosed fence with non-compilable body
        # 3: closed fence invalid python
        # 4: missing entry (wrong function name)
        # 5: assertion error
        # 6: runtime error (ZeroDivisionError)
        # 7: prompt overflow (overlength)
        # 8: non-overflow extraction error (empty)
        # 9: closed non-python fence (` ```text\nfoo\n``` `) -> invalid_python, NOT unclosed_fence!
        # 10: arity mismatch (`def add(a): return a` called with 2 positional args) -> arity_mismatch!
        (
            [
                _enc("```python\ndef add(a, b):\n    return a + b\n```", end_im=True),
                _enc("```python\n    return a + b\n", end_im=False),
                _enc("```python\ndef add(a, b):\n    return a +", end_im=False),
                _enc("```python\ndef add(:\n```", end_im=True),
                _enc("```python\ndef wrong_fn(a, b):\n    return a + b\n```", end_im=True),
                _enc("```python\ndef add(a, b):\n    return a - b\n```", end_im=True),
                _enc("```python\ndef add(a, b):\n    return 1 / 0\n```", end_im=True),
                (),
                (IM_END_ID,),
                _enc("```text\nfoo\n```", end_im=True),
                _enc("```python\ndef add(a):\n    return a\n```", end_im=True),
            ],
            ["im_end", "max_tokens", "max_tokens", "im_end", "im_end", "im_end", "im_end", "overlength", "im_end", "im_end", "im_end"],
        ),
        # MBPP (5 items):
        # 0: pass
        # 1: unclosed fence with compilable body + tail hit (NEVER awards points!)
        # 2: missing entry (`wrong_inc` instead of `inc`) -> NameError
        # 3: wall timeout (`time.sleep(5)`)
        # 4: arity mismatch (`def inc(x, y): return x + y`) -> TypeError missing required positional argument!
        (
            [
                _enc("```python\ndef inc(x):\n    return x + 1\n```", end_im=True),
                _enc("```python\ndef inc(x):\n    return x + 1\n" + ("# repeat comment padding for tail hit\n" * 4), end_im=False),
                _enc("```python\ndef wrong_inc(x):\n    return x + 1\n```", end_im=True),
                _enc("```python\nimport time\ndef inc(x):\n    time.sleep(5)\n    return x + 1\n```", end_im=True),
                _enc("```python\ndef inc(x, y):\n    return x + y\n```", end_im=True),
            ],
            ["im_end", "max_tokens", "im_end", "im_end", "im_end"],
        ),
    ]
    call_idx = 0

    def _fake_generate(
        session: object,
        prompts: list[tuple[int, ...]],
        *,
        max_new_tokens: int,
        max_seq_len: int,
        batch_size: int,
    ) -> tuple[list[tuple[int, ...]], list[str]]:
        nonlocal call_idx
        _ = (session, max_new_tokens, max_seq_len, batch_size)
        out = scripted_batches[call_idx]
        call_idx += 1
        assert len(out[0]) == len(prompts)
        return out

    monkeypatch.setattr(pe, "_batched_greedy_generate", _fake_generate)
    results, _, preds = evaluate_posttrain_public_suite(
        model,
        tok,
        cache_dir=tmp_path,
        sandbox_backend=SubprocessSandboxBackend(),
        max_new_tokens=64,
        batch_size=8,
        use_compile=False,
        save_predictions=True,
    )
    assert preds is not None

    # 1. IFEval diagnostics (v2 nonempty strict + historical v1 strict side-by-side)
    ifev = results["ifeval"]
    assert ifev["scorer_version"] == PUBLIC_EVAL_SCORER_VERSION == "v2"
    assert ifev["prompt_level_strict_acc"] == pytest.approx(2.0 / 3.0)
    assert ifev["historical_v1_strict_acc"] == pytest.approx(1.0)
    assert ifev["clean_stop_strict_acc"] == pytest.approx(1.0 / 3.0)
    assert ifev["empty_response_rate"] == pytest.approx(1.0 / 3.0)
    assert ifev["tail_hit_rate"] == pytest.approx(1.0 / 3.0)
    assert ifev["repeated_line_rate"] == pytest.approx(1.0 / 3.0)
    assert float(str(ifev["mean_hidden_tokens"])) > 0.0
    assert float(str(ifev["mean_visible_tokens"])) > 0.0
    per_inst = cast("dict[str, dict[str, int | float]]", ifev["per_instruction_acc"])
    assert per_inst["punctuation:no_comma"] == {"passed": 2, "total": 2, "acc": 1.0}
    assert per_inst["keywords:forbidden_words"] == {"passed": 0, "total": 1, "acc": 0.0}
    ifev_preds = [p for p in preds if p["task"] == "ifeval"]
    assert ifev_preds[0]["strict_insts"] == [True]
    assert ifev_preds[1]["strict_insts"] == [False]
    assert ifev_preds[1]["historical_v1_strict_prompt"] is True
    assert int(str(ifev_preds[1]["hidden_tokens"])) > 0
    assert int(str(ifev_preds[1]["visible_tokens"])) == 0
    assert ifev_preds[2]["tail_hit"] is True

    # 2. GSM8K diagnostics (`\boxed{1/2}` with gold=2 counts in historical `acc` but NOT `clean_stop_boxed_acc`!)
    gsm = results["gsm8k"]
    assert gsm["scorer_version"] == "v2"
    assert gsm["acc"] == pytest.approx(4.0 / 5.0)
    assert gsm["clean_stop_boxed_acc"] == pytest.approx(1.0 / 5.0)
    assert gsm["extraction_source_counts"] == {"boxed": 2, "hashes": 1, "fallback": 1, "none": 1}
    assert gsm["tail_hit_rate"] == pytest.approx(1.0 / 5.0)
    assert float(str(gsm["mean_hidden_tokens"])) > 0.0
    assert float(str(gsm["mean_visible_tokens"])) > 0.0
    gsm_preds = [p for p in preds if p["task"] == "gsm8k"]
    assert gsm_preds[4]["passed"] is True
    assert gsm_preds[4]["clean_stop_boxed"] is False
    assert gsm_preds[4]["strict_boxed_pred"] is None

    # 3. HumanEval granular error taxonomy (including `arity_mismatch`)
    he = results["openai_humaneval"]
    assert he["scorer_version"] == "v2"
    assert he["passed"] == 1
    assert he["error_counts"] == {
        "syntax_error": 4,
        "runtime_or_assertion_error": 4,
        "timeout": 0,
        "extraction_error": 2,
    }
    assert he["detailed_error_counts"] == {
        "prompt_overflow": 1,
        "unclosed_fence": 2,
        "invalid_python": 2,
        "extraction_error": 1,
        "missing_entry": 1,
        "arity_mismatch": 1,
        "assertion_error": 1,
        "runtime_error": 1,
        "timeout": 0,
    }
    he_preds = [p for p in preds if p["task"] == "openai_humaneval"]
    assert he_preds[9]["detailed_failure_reason"] == "invalid_python"
    assert he_preds[10]["detailed_failure_reason"] == "arity_mismatch"
    assert he_preds[10]["exception"] == "TypeError"
    assert he["unclosed_fence_prefix_compiles"] == 1
    he_excs = cast("dict[str, int]", he["exception_counts"])
    assert he_excs["ZeroDivisionError"] == 1
    assert he_excs["TypeError"] == 1
    assert he_excs["AssertionError"] >= 1
    assert he["tail_hit_rate"] == pytest.approx(0.0)

    # 4. MBPP granular error taxonomy (including `arity_mismatch`)
    mb = results["mbpp"]
    assert mb["scorer_version"] == "v2"
    assert mb["passed"] == 1
    assert mb["error_counts"] == {
        "syntax_error": 1,
        "runtime_or_assertion_error": 2,
        "timeout": 1,
        "extraction_error": 0,
    }
    assert mb["detailed_error_counts"] == {
        "prompt_overflow": 0,
        "unclosed_fence": 1,
        "invalid_python": 0,
        "extraction_error": 0,
        "missing_entry": 1,
        "arity_mismatch": 1,
        "assertion_error": 0,
        "runtime_error": 0,
        "timeout": 1,
    }
    assert mb["unclosed_fence_prefix_compiles"] == 1
    assert mb["exception_counts"] == {"NameError": 1, "TypeError": 1}
    assert mb["tail_hit_rate"] == pytest.approx(1.0 / 5.0)


def test_evaluate_public_release_gate() -> None:  # noqa: PLR0914, PLR0915
    """Checkpoint-bound 4-suite public release gate enforces SHA binding, v2 scorer, floors, and <=24 code caps."""
    good_sha = "a" * 64

    def _v5_target_report() -> dict[str, object]:
        return {
            "ok": True,
            "scorer_version": "v2",
            "max_examples": 0,
            "model": {
                "checkpoint_sha256": good_sha,
                "checkpoint_sha256_verified": True,
            },
            "results": {
                "ifeval": {
                    "scorer_version": "v2",
                    "n": 541,
                    "prompt_level_strict_acc": 0.42,
                    "think_used_rate": 0.005,
                    "valid_stop_rate": 0.85,
                },
                "gsm8k": {
                    "scorer_version": "v2",
                    "n": 1319,
                    "acc": 0.05,
                    "clean_stop_boxed_acc": 0.02,
                    "valid_stop_rate": 0.92,
                },
                "openai_humaneval": {
                    "scorer_version": "v2",
                    "n": 164,
                    "passed": 14,
                    "pass_at_1": 14 / 164,
                    "valid_stop_rate": 154 / 164,  # 10 caps
                },
                "mbpp": {
                    "scorer_version": "v2",
                    "n": 500,
                    "passed": 35,
                    "pass_at_1": 0.07,
                    "valid_stop_rate": 486 / 500,  # 14 caps -> combined 24 <= 24 (exact boundary!)
                },
            },
        }

    ok_gate = evaluate_public_release_gate(_v5_target_report(), expected_checkpoint_sha256=good_sha)
    assert ok_gate == {
        "release": True,
        "checkpoint_sha256": good_sha,
        "scorer_version": "v2",
        "reasons": [],
    }

    # Rejects v4-like report across every failing threshold.
    v4_report: dict[str, object] = {
        "ok": True,
        "model": {
            "checkpoint_sha256": good_sha,
            "checkpoint_sha256_verified": True,
        },
        "results": {
            "ifeval": {
                "scorer_version": "v1",
                "n": 541,
                "prompt_level_strict_acc": 0.34,
                "think_used_rate": 0.08,
                "valid_stop_rate": 0.72,
            },
            "gsm8k": {
                "scorer_version": "v2",
                "n": 1319,
                "acc": 0.02,
                "valid_stop_rate": 0.80,
            },
            "openai_humaneval": {
                "scorer_version": "v2",
                "n": 164,
                "passed": 9,
                "pass_at_1": 9 / 164,
                "valid_stop_rate": 144 / 164,  # 20 caps
            },
            "mbpp": {
                "scorer_version": "v2",
                "n": 500,
                "passed": 20,
                "pass_at_1": 0.04,
                "valid_stop_rate": 475 / 500,  # 25 caps -> combined 45 > 24
            },
        },
    }
    v4_gate = evaluate_public_release_gate(v4_report, expected_checkpoint_sha256=good_sha)
    assert v4_gate["release"] is False
    v4_reasons = cast("list[str]", v4_gate["reasons"])
    assert any("ifeval scorer_version" in r for r in v4_reasons)
    assert any("ifeval.prompt_level_strict_acc" in r for r in v4_reasons)
    assert any("ifeval.think_used_rate" in r for r in v4_reasons)
    assert any("ifeval.valid_stop_rate" in r for r in v4_reasons)
    assert any("gsm8k.acc" in r for r in v4_reasons)
    assert any("gsm8k.valid_stop_rate" in r for r in v4_reasons)
    assert any("openai_humaneval.passed" in r for r in v4_reasons)
    assert any("mbpp.pass_at_1" in r for r in v4_reasons)
    assert any("combined code caps" in r for r in v4_reasons)

    # Rejects checkpoint SHA mismatch and unverified SHA.
    sha_mismatch = evaluate_public_release_gate(_v5_target_report(), expected_checkpoint_sha256="b" * 64)
    assert sha_mismatch["release"] is False
    assert any("checkpoint_sha256 mismatch" in r for r in cast("list[str]", sha_mismatch["reasons"]))

    unverified = _v5_target_report()
    cast("dict[str, object]", unverified["model"])["checkpoint_sha256_verified"] = False
    unv_gate = evaluate_public_release_gate(unverified, expected_checkpoint_sha256=good_sha)
    assert unv_gate["release"] is False
    assert any("checkpoint_sha256_verified" in r for r in cast("list[str]", unv_gate["reasons"]))

    # Rejects 25 combined code caps (just above 24).
    over_caps = _v5_target_report()
    cast("dict[str, dict[str, object]]", over_caps["results"])["mbpp"]["valid_stop_rate"] = 485 / 500
    caps_gate = evaluate_public_release_gate(over_caps, expected_checkpoint_sha256=good_sha)
    assert caps_gate["release"] is False
    assert any("combined code caps" in r for r in cast("list[str]", caps_gate["reasons"]))

    # Rejects missing results/model/suites and ok=False cleanly without raising.
    empty_gate = evaluate_public_release_gate({"ok": False, "scorer_version": "v1"}, expected_checkpoint_sha256="")
    assert empty_gate["release"] is False
    empty_reasons = cast("list[str]", empty_gate["reasons"])
    assert any("expected_checkpoint_sha256" in r for r in empty_reasons)
    assert any("ok=False" in r for r in empty_reasons)
    assert any("report scorer_version" in r for r in empty_reasons)
    assert any("missing 'model'" in r for r in empty_reasons)
    assert any("missing 'results'" in r for r in empty_reasons)

    missing_suites = evaluate_public_release_gate(
        {"model": {"checkpoint_sha256": good_sha, "checkpoint_sha256_verified": True}, "results": {}},
        expected_checkpoint_sha256=good_sha,
    )
    assert missing_suites["release"] is False
    ms_reasons = cast("list[str]", missing_suites["reasons"])
    for suite_name in ("ifeval", "gsm8k", "openai_humaneval", "mbpp"):
        assert any(f"missing required suite {suite_name!r}" in r for r in ms_reasons)

    # Rejects truncated/incomplete evaluations (e.g. n=20 / max_examples=20) even with high scores!
    truncated = _v5_target_report()
    truncated["max_examples"] = 20
    for suite_obj in cast("dict[str, dict[str, object]]", truncated["results"]).values():
        suite_obj["n"] = 20
    trunc_gate = evaluate_public_release_gate(truncated, expected_checkpoint_sha256=good_sha)
    assert trunc_gate["release"] is False
    trunc_reasons = cast("list[str]", trunc_gate["reasons"])
    assert any("max_examples=20" in r for r in trunc_reasons)
    for suite_name in ("ifeval", "gsm8k", "openai_humaneval", "mbpp"):
        assert any(f"{suite_name}.n 20" in r for r in trunc_reasons)

    # Rejects zero clean-boxed GSM8K improvement over frozen v4 baseline (0.0) even if historical acc is 0.10!
    zero_clean_boxed = _v5_target_report()
    cast("dict[str, dict[str, object]]", zero_clean_boxed["results"])["gsm8k"]["acc"] = 0.10
    cast("dict[str, dict[str, object]]", zero_clean_boxed["results"])["gsm8k"]["clean_stop_boxed_acc"] = 0.0
    zcb_gate = evaluate_public_release_gate(zero_clean_boxed, expected_checkpoint_sha256=good_sha)
    assert zcb_gate["release"] is False
    assert any("clean_stop_boxed_acc" in r for r in cast("list[str]", zcb_gate["reasons"]))

    # Rejects mismatched scorer_version on ANY of the 4 suites (not only IFEval)!
    bad_mbpp_ver = _v5_target_report()
    cast("dict[str, dict[str, object]]", bad_mbpp_ver["results"])["mbpp"]["scorer_version"] = "v1"
    bmv_gate = evaluate_public_release_gate(bad_mbpp_ver, expected_checkpoint_sha256=good_sha)
    assert bmv_gate["release"] is False
    assert any("mbpp scorer_version" in r for r in cast("list[str]", bmv_gate["reasons"]))
