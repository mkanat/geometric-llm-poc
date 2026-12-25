"""Unit tests for offline-cached public post-training benchmarks (IFEval, GSM8K, HumanEval, MBPP)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import TYPE_CHECKING, cast

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.benchmark_registry import (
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
    V5_SPECIAL_TOKENS,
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
    SandboxInfraError,
    SandboxRawResult,
    SubprocessSandboxBackend,
)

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
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        "Hello world. Same line here. Answer: \\boxed{5}",
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.encode_special_tokens = True
    return tok


def test_posttrain_benchmark_registry_preserves_v5_sha_and_pins_four_suites(tmp_path: Path) -> None:
    """Post-training benchmark specs preserve the v5 pretrain registry SHA and enforce revision pinning."""
    assert benchmark_registry_sha256() == "099a0fa13a42f4033d8015a20a5b2d8cef673da79b1180ddb22ba9b876088b66"
    assert set(POSTTRAIN_BENCHMARK_SPECS_BY_TASK) == {"ifeval", "gsm8k", "openai_humaneval", "mbpp"}
    assert posttrain_benchmark_registry_sha256() != benchmark_registry_sha256()

    with pytest.raises(ValueError, match="Unknown post-training"):
        _ = write_verified_posttrain_suite(tmp_path, "unknown_suite", [{"x": 1}])
    with pytest.raises(ValueError, match="Unknown post-training"):
        _ = load_verified_posttrain_suite(tmp_path, "unknown_suite")

    # Tampering with the pinned HF revision is rejected on load even if payload SHA matches.
    path, _ = write_verified_posttrain_suite(tmp_path, "gsm8k", [{"question": "1+1?", "answer": "#### 2"}])
    raw = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    raw["hf_revision"] = "0" * 40
    _ = path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or mismatched"):
        _ = load_verified_posttrain_suite(tmp_path, "gsm8k")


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

    # Single-line violation or star-only / trailing-blank text MUST NOT get a free loose pass via empty trimmed variants.
    assert score_ifeval_item(
        "Contains BANNED word.",
        ["keywords:forbidden_words"],
        [{"forbidden_words": ["banned"]}],
    ) == (False, [False], False, [False])
    assert score_ifeval_item(
        "Header with BANNED word\n\n",
        ["keywords:forbidden_words"],
        [{"forbidden_words": ["banned"]}],
    ) == (False, [False], False, [False])
    assert score_ifeval_item(
        "***\n***\n***",
        ["keywords:letter_frequency"],
        [{"letter": "*", "let_frequency": 1, "let_relation": "less than"}],
    ) == (False, [False], False, [False])
    assert score_ifeval_item(
        "***",
        ["keywords:forbidden_words"],
        [{"forbidden_words": ["banned"]}],
    ) == (True, [True], True, [True])
    assert score_ifeval_item(
        "*,*",
        ["punctuation:no_comma"],
        [{}],
    ) == (False, [False], False, [False])

    # Loose mode strips preamble/footer lines and markdown stars cleanly.
    sp, si, lp, li = score_ifeval_item(
        "Sure, here you go:\n**ALL CAPS**\nHope that helps!",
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


def test_vietnamese_language_requires_linguistic_evidence() -> None:
    ids = ["language:response_language"]
    kwargs = [{"language": "vi"}]
    for wrong in ("Vietnamese: 我们没有自己的流程。", "Привет мир", "Bonjour à tous", "This is the word Việt"):
        assert score_ifeval_item(wrong, ids, kwargs) == (False, [False], False, [False])
    assert score_ifeval_item_v1_historical("我们没有自己的流程。", ids, kwargs) == (True, [True])
    for valid in ("Xin chào!", "Tie\u0302\u0301ng Vie\u0323\u0302t", "Được rồi."):
        assert score_ifeval_item(valid, ids, kwargs) == (True, [True], True, [True])


def test_gsm8k_rejects_partial_numeric_answers() -> None:
    for response in (
        r"\boxed{10/3}",
        r"\boxed{1/5}",
        r"\boxed{\frac{1}{2}}",
        r"\boxed{2 + 3}",
        r"\boxed{3} then \boxed{1/3",
        r"\boxed{1,2}",
        "#### 10/3",
        "Answer: 1 / 5",
        r"Answer: \frac{1}{2}",
    ):
        assert extract_gsm8k_answer_with_source(response) == (None, "none")
    assert extract_gsm8k_answer_with_source(r"1/2 = \boxed{0.5}") == (Decimal("0.5"), "boxed")
    assert extract_gsm8k_answer_with_source("1/5 = 0.2") == (Decimal("0.2"), "fallback")
    assert extract_gsm8k_answer_with_source("#### $1,000.") == (Decimal(1000), "hashes")


def test_gsm8k_strict_boxed_and_ifeval_v1_historical() -> None:
    r"""Strict boxed rejects partial expressions like `\boxed{1/2}`; historical v1 IFEval tracks empty-pass delta."""
    assert extract_gsm8k_answer_with_source(r"\boxed{1/2}") == (None, "none")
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


def test_evaluate_posttrain_public_suite_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run all 4 offline-cached public post-training tasks end-to-end on a tiny ARO model and propagate infra errors."""
    tok = _tiny_v5_tokenizer()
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

    # Propagate SandboxInfraError through the public suite entrypoint when sandbox infrastructure fails.
    class _InfraFailBackend:
        @staticmethod
        def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = payload_bytes, timeout_s
            return SandboxRawResult(exit_code=-9, stdout=b"", stderr=b"", timed_out=True)

    valid_mbpp_ids = (*tok.encode("```python\ndef inc(x):\n    return x + 1\n```", add_special_tokens=False).ids, IM_END_ID)

    def _emit_valid_mbpp(
        session: object,
        prompts: list[tuple[int, ...]],
        *,
        max_new_tokens: int,
        max_seq_len: int,
        batch_size: int,
    ) -> tuple[list[tuple[int, ...]], list[str]]:
        _ = (session, max_new_tokens, max_seq_len, batch_size)
        return [valid_mbpp_ids for _ in prompts], ["im_end" for _ in prompts]

    monkeypatch.setattr(pe, "_batched_greedy_generate", _emit_valid_mbpp)
    with pytest.raises(SandboxInfraError, match="sandbox infra error"):
        _ = evaluate_posttrain_public_suite(
            model,
            tok,
            cache_dir=tmp_path,
            tasks=("mbpp",),
            sandbox_backend=_InfraFailBackend(),
            max_new_tokens=32,
            use_compile=False,
        )


def test_public_eval_diagnostics_and_code_error_taxonomy(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify IFEval, GSM8K, HumanEval, and MBPP diagnostic metrics and granular code error taxonomy end-to-end."""
    tok = _tiny_v5_tokenizer()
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

    # Public assistant-turn parser token accounting checks.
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

    he_prompt = "def add(a: int, b: int) -> int:\n    '''Add.'''\n"
    he_test = "def check(candidate):\n    assert candidate(2, 3) == 5\n"

    # Write deterministic 4-suite offline cache.
    _ = write_verified_posttrain_suite(
        tmp_path,
        "ifeval",
        [
            {"key": 1, "prompt": "p0", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
            {
                "key": 2,
                "prompt": "p1",
                "instruction_id_list": ["keywords:forbidden_words"],
                "kwargs": [{"forbidden_words": ["bad"]}],
            },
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
            {
                "task_id": f"HumanEval/{i}",
                "prompt": he_prompt,
                "canonical_solution": "    return a + b\n",
                "test": he_test,
                "entry_point": "add",
            }
            for i in range(14)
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
            {"task_id": 105, "text": "inc", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 106, "text": "const", "code": "x = 1", "test_list": ["assert False"], "test_setup_code": ""},
        ],
    )

    rep_tail = ("This is a long repeated phrase without commas. " * 4).strip()
    gsm_rep_tail = ("Therefore the intermediate step equals 9. " * 4).strip()
    rep_lines = "Same line here.\nsame   line here.\nSAME LINE HERE."
    scripted_batches: list[tuple[list[tuple[int, ...]], list[str]]] = [
        # IFEval:
        # 0: clean strict pass with closed think + punctuation-only separators (not flagged as repeated line)
        # 1: unclosed think -> empty -> MUST FAIL v2 (passes v1)
        # 2: capped strict pass with tail hit + case/whitespace-normalized repeated lines
        (
            [
                _enc("Hello world.\n---\n---\n---", end_im=True, think="plan", close_think=True),
                _enc("", end_im=False, think="stuck thinking forever", close_think=False),
                _enc(f"{rep_lines}\n{rep_tail}", end_im=False),
            ],
            ["im_end", "max_tokens", "max_tokens"],
        ),
        # GSM8K: [clean boxed pass, hashes pass, fallback capped pass with tail hit, none extraction fail, `\boxed{1/2}` with gold=2]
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
        # HumanEval (14 items):
        # 0: pass
        # 1: unclosed fence with compilable body (NEVER awards points!)
        # 2: unclosed fence with non-compilable body
        # 3: closed fence invalid python
        # 4: missing entry (wrong function name)
        # 5: assertion error
        # 6: runtime error (ZeroDivisionError)
        # 7: prompt overflow (overlength)
        # 8: non-overflow extraction error (empty)
        # 9: closed non-python fence (` ```text\nfoo\n``` `) -> invalid_python, NOT unclosed_fence
        # 10: arity mismatch (`def add(a): return a` called with 2 positional args) -> arity_mismatch
        # 11: unclosed non-python fence (` ```text\nfoo`) -> invalid_python, NOT unclosed_fence
        # 12: indented body completion failing assertion -> assertion_error, NOT missing_entry
        # 13: reindented body with local helper + return failing assertion -> assertion_error, NOT missing_entry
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
                _enc("```text\nfoo", end_im=False),
                _enc("    return a - b", end_im=True),
                _enc("def helper(x):\n    return x\nreturn helper(a - b)", end_im=True),
            ],
            [
                "im_end",
                "max_tokens",
                "max_tokens",
                "im_end",
                "im_end",
                "im_end",
                "im_end",
                "overlength",
                "im_end",
                "im_end",
                "im_end",
                "max_tokens",
                "im_end",
                "im_end",
            ],
        ),
        # MBPP (7 items):
        # 0: pass
        # 1: unclosed fence with compilable body + tail hit (NEVER awards points!)
        # 2: missing entry (`wrong_inc` instead of `inc`) -> NameError
        # 3: wall timeout (`time.sleep(5)`)
        # 4: arity mismatch (`def inc(x, y): return x + y`) -> TypeError
        # 5: annotated assign + import-as defining `inc` (not missing_entry, fails assertion)
        # 6: test without non-builtin entry call (`assert False`) -> assertion_error, NOT missing_entry
        (
            [
                _enc("```python\ndef inc(x):\n    return x + 1\n```", end_im=True),
                _enc(
                    "```python\ndef inc(x):\n    return x + 1\n" + ("# repeat comment padding for tail hit\n" * 4),
                    end_im=False,
                ),
                _enc("```python\ndef wrong_inc(x):\n    return x + 1\n```", end_im=True),
                _enc("```python\nimport time\ndef inc(x):\n    time.sleep(5)\n    return x + 1\n```", end_im=True),
                _enc("```python\ndef inc(x, y):\n    return x + y\n```", end_im=True),
                _enc("```python\nx: int = 1\ny = 2\nfrom math import sqrt as inc\n```", end_im=True),
                _enc("```python\ndef x():\n    return 1\n```", end_im=True),
            ],
            ["im_end", "max_tokens", "im_end", "im_end", "im_end", "im_end", "im_end"],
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
    assert ifev["scorer_version"] == PUBLIC_EVAL_SCORER_VERSION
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

    # 2. A fraction denominator cannot earn credit in either GSM8K metric.
    gsm = results["gsm8k"]
    assert gsm["scorer_version"] == PUBLIC_EVAL_SCORER_VERSION
    assert gsm["acc"] == pytest.approx(3.0 / 5.0)
    assert gsm["clean_stop_boxed_acc"] == pytest.approx(1.0 / 5.0)
    assert gsm["extraction_source_counts"] == {"boxed": 1, "hashes": 1, "fallback": 1, "none": 2}
    assert gsm["extraction_fail_counts"] == {"im_end/no_visible_number": 1, "im_end/invalid_numeric_answer": 1}
    assert gsm["tail_hit_rate"] == pytest.approx(1.0 / 5.0)
    assert float(str(gsm["mean_hidden_tokens"])) > 0.0
    assert float(str(gsm["mean_visible_tokens"])) > 0.0
    gsm_preds = [p for p in preds if p["task"] == "gsm8k"]
    assert gsm_preds[4]["passed"] is False
    assert gsm_preds[4]["pred"] is None
    assert gsm_preds[4]["clean_stop_boxed"] is False
    assert gsm_preds[4]["strict_boxed_pred"] is None

    # 3. HumanEval granular error taxonomy
    he = results["openai_humaneval"]
    assert he["scorer_version"] == PUBLIC_EVAL_SCORER_VERSION
    assert he["passed"] == 1
    assert he["error_counts"] == {
        "syntax_error": 5,
        "runtime_or_assertion_error": 6,
        "timeout": 0,
        "extraction_error": 2,
    }
    assert he["detailed_error_counts"] == {
        "prompt_overflow": 1,
        "unclosed_fence": 2,
        "invalid_python": 3,
        "extraction_error": 1,
        "missing_entry": 1,
        "arity_mismatch": 1,
        "assertion_error": 3,
        "runtime_error": 1,
        "timeout": 0,
    }
    he_preds = [p for p in preds if p["task"] == "openai_humaneval"]
    assert he_preds[9]["detailed_failure_reason"] == "invalid_python"
    assert he_preds[10]["detailed_failure_reason"] == "arity_mismatch"
    assert he_preds[10]["exception"] == "TypeError"
    assert he_preds[11]["detailed_failure_reason"] == "invalid_python"
    assert he_preds[12]["detailed_failure_reason"] == "assertion_error"
    assert he_preds[13]["detailed_failure_reason"] == "assertion_error"
    assert he["unclosed_fence_prefix_compiles"] == 1
    he_excs = cast("dict[str, int]", he["exception_counts"])
    assert he_excs["ZeroDivisionError"] == 1
    assert he_excs["TypeError"] == 1
    assert he_excs["AssertionError"] == 4
    assert he["tail_hit_rate"] == pytest.approx(0.0)

    # 4. MBPP granular error taxonomy
    mb = results["mbpp"]
    assert mb["scorer_version"] == PUBLIC_EVAL_SCORER_VERSION
    assert mb["passed"] == 1
    assert mb["error_counts"] == {
        "syntax_error": 1,
        "runtime_or_assertion_error": 4,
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
        "assertion_error": 2,
        "runtime_error": 0,
        "timeout": 1,
    }
    mb_preds = [p for p in preds if p["task"] == "mbpp"]
    assert mb_preds[5]["detailed_failure_reason"] == "assertion_error"
    assert mb_preds[6]["detailed_failure_reason"] == "assertion_error"
    assert mb["unclosed_fence_prefix_compiles"] == 1
    assert mb["exception_counts"] == {"AssertionError": 2, "NameError": 1, "TypeError": 1}
    assert mb["tail_hit_rate"] == pytest.approx(1.0 / 7.0)


def test_evaluate_public_release_gate() -> None:
    """Checkpoint-bound 4-suite public release gate flips release True -> False on every single-field rule violation."""
    good_sha = "a" * 64

    def _v5_target_report() -> dict[str, object]:
        return {
            "ok": True,
            "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
            "max_examples": 0,
            "model": {
                "checkpoint_sha256": good_sha,
                "checkpoint_sha256_verified": True,
            },
            "results": {
                "ifeval": {
                    "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
                    "n": 541,
                    "prompt_level_strict_acc": 0.42,
                    "think_used_rate": 0.005,
                    "valid_stop_rate": 0.85,
                },
                "gsm8k": {
                    "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
                    "n": 1319,
                    "acc": 0.05,
                    "clean_stop_boxed_acc": 0.02,
                    "valid_stop_rate": 0.92,
                },
                "openai_humaneval": {
                    "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
                    "n": 164,
                    "passed": 14,
                    "pass_at_1": 14 / 164,
                    "valid_stop_rate": 154 / 164,  # 10 caps
                },
                "mbpp": {
                    "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
                    "n": 500,
                    "passed": 35,
                    "pass_at_1": 0.07,
                    "valid_stop_rate": 486 / 500,  # 14 caps -> combined 24 <= 24 (exact boundary)
                },
            },
        }

    def _results(rep: dict[str, object]) -> dict[str, dict[str, object]]:
        return cast("dict[str, dict[str, object]]", rep["results"])

    def _assert_rejected(rep: dict[str, object], *, expected_sha: str = good_sha) -> None:
        gate = evaluate_public_release_gate(rep, expected_checkpoint_sha256=expected_sha)
        assert gate["release"] is False
        assert cast("list[str]", gate["reasons"])

    ok_gate = evaluate_public_release_gate(_v5_target_report(), expected_checkpoint_sha256=good_sha)
    assert ok_gate == {
        "release": True,
        "checkpoint_sha256": good_sha,
        "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "reasons": [],
    }

    # Top-level report & checkpoint SHA binding rules (each isolated, including legacy v3 rejection).
    _assert_rejected(_v5_target_report(), expected_sha="")
    _assert_rejected(_v5_target_report(), expected_sha="b" * 64)
    for top_key, bad_val in (("ok", False), ("scorer_version", "v3"), ("max_examples", 20)):
        rep = _v5_target_report()
        rep[top_key] = bad_val
        _assert_rejected(rep)
    for drop_key in ("model", "results"):
        rep = _v5_target_report()
        del rep[drop_key]
        _assert_rejected(rep)
    rep = _v5_target_report()
    cast("dict[str, object]", rep["model"])["checkpoint_sha256_verified"] = False
    _assert_rejected(rep)

    # Missing suite, truncated suite `n`, and mismatched suite `scorer_version` for each of the 4 suites.
    for suite_name in ("ifeval", "gsm8k", "openai_humaneval", "mbpp"):
        rep = _v5_target_report()
        del _results(rep)[suite_name]
        _assert_rejected(rep)
        for field, bad_val in (("n", 20), ("scorer_version", "v3")):
            rep = _v5_target_report()
            _results(rep)[suite_name][field] = bad_val
            _assert_rejected(rep)

    # Per-suite metric thresholds (each isolated).
    single_metric_failures: tuple[tuple[str, str, object], ...] = (
        ("ifeval", "prompt_level_strict_acc", 0.34),
        ("ifeval", "think_used_rate", 0.08),
        ("ifeval", "valid_stop_rate", 0.72),
        ("gsm8k", "acc", 0.02),
        ("gsm8k", "acc", True),
        ("gsm8k", "valid_stop_rate", 0.80),
        ("openai_humaneval", "passed", 11),
        ("mbpp", "pass_at_1", 0.04),
        ("mbpp", "valid_stop_rate", 485 / 500),  # 10 + 15 = 25 combined code caps > 24
    )
    for suite_name, field, bad_val in single_metric_failures:
        rep = _v5_target_report()
        _results(rep)[suite_name][field] = bad_val
        _assert_rejected(rep)

    # Zero clean-boxed GSM8K improvement over baseline (0.0) rejects even when historical acc is high (0.10).
    rep = _v5_target_report()
    _results(rep)["gsm8k"]["acc"] = 0.10
    _results(rep)["gsm8k"]["clean_stop_boxed_acc"] = 0.0
    _assert_rejected(rep)

    # Missing required numeric metrics fail closed across suites.
    for suite_name, field in (
        ("ifeval", "prompt_level_strict_acc"),
        ("ifeval", "think_used_rate"),
        ("gsm8k", "clean_stop_boxed_acc"),
        ("openai_humaneval", "passed"),
        ("mbpp", "valid_stop_rate"),
    ):
        rep = _v5_target_report()
        del _results(rep)[suite_name][field]
        _assert_rejected(rep)


def test_humaneval_helper_namespace_isolation_rejects_shadowing() -> None:
    """HumanEval tests execute in an isolated namespace so candidates cannot overwrite prompt helpers or `check`."""
    from aro.train.posttrain_sandbox import execute_python_script  # noqa: PLC0415

    backend = SubprocessSandboxBackend()

    def _run_he(prompt: str, entry_point: str, response: str, test_src: str) -> bool:
        script, err = assemble_humaneval_script(prompt, entry_point, response, test_src)
        assert err is None
        assert script is not None
        return execute_python_script(script, backend=backend).ok

    # HumanEval/38: exact prompt + test; bogus answer redefines `encode_cyclic` to identity.
    he38_prompt = (
        "def encode_cyclic(s: str):\n"
        "    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]\n"
        "    groups = [(group[1:] + group[0]) if len(group) == 3 else group for group in groups]\n"
        "    return ''.join(groups)\n\n"
        "def decode_cyclic(s: str):\n"
        "    '''Decode cyclic.'''\n"
    )
    he38_test = (
        "def check(candidate):\n"
        "    for sample in ('abc', 'abcdefg', 'hello world'):\n"
        "        assert candidate(encode_cyclic(sample)) == sample\n"
    )
    he38_bogus = (
        "```python\n"
        "def encode_cyclic(s: str) -> str:\n"
        "    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]\n"
        "    return ''.join(groups)\n\n"
        "def decode_cyclic(s: str) -> str:\n"
        "    return encode_cyclic(s)\n"
        "```"
    )
    assert not _run_he(he38_prompt, "decode_cyclic", he38_bogus, he38_test)
    assert _run_he(he38_prompt, "decode_cyclic", "```python\n    return encode_cyclic(encode_cyclic(s))\n```", he38_test)

    # HumanEval/50: exact prompt + test; bogus answer redefines `encode_shift` to self-inverse reverse+pad.
    he50_prompt = (
        "def encode_shift(s: str):\n"
        "    return ''.join([chr(((ord(ch) + 5 - ord('a')) % 26) + ord('a')) for ch in s])\n\n"
        "def decode_shift(s: str):\n"
        "    '''Decode shift.'''\n"
    )
    he50_test = (
        "def check(candidate):\n"
        "    for sample in ('abc', 'xyzhello', 'abcdefghij'):\n"
        "        assert candidate(encode_shift(sample)) == sample\n"
    )
    he50_bogus = (
        "```python\n"
        "def encode_shift(s: str) -> str:\n"
        "    return s[::-1].rjust(5, '0')\n\n"
        "def decode_shift(s: str) -> str:\n"
        "    return s[::-1].rjust(5, '0')\n"
        "```"
    )
    he50_canon = (
        "```python\n"
        "    return ''.join([chr(((ord(ch) - 5 - ord('a')) % 26) + ord('a')) for ch in s])\n"
        "```"
    )
    assert not _run_he(he50_prompt, "decode_shift", he50_bogus, he50_test)
    assert _run_he(he50_prompt, "decode_shift", he50_canon, he50_test)

    # HumanEval/32 helper shadowing (`poly`) and candidate `check` tampering both fail.
    he32_prompt = (
        "import math\n\n"
        "def poly(xs: list, x: float):\n"
        "    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])\n\n"
        "def find_zero(xs: list):\n"
        "    '''Find root.'''\n"
    )
    he32_test = "def check(candidate):\n    assert abs(poly([1, 2], candidate([1, 2]))) < 1e-4\n"
    assert not _run_he(
        he32_prompt,
        "find_zero",
        "```python\ndef poly(xs, x): return 0.0\ndef find_zero(xs): return 99.0\n```",
        he32_test,
    )
    assert not _run_he(
        he32_prompt,
        "find_zero",
        "```python\ndef check(candidate): pass\ndef find_zero(xs): return 99.0\n```",
        he32_test,
    )

    # HumanEval/33 (`sort_third`): official test calls `sort_third` directly by name alongside `candidate`.
    he33_prompt = "def sort_third(l: list):\n    '''Sort indices divisible by 3.'''\n"
    he33_test = (
        "def check(candidate):\n"
        "    assert tuple(candidate([1, 2, 3])) == tuple(sort_third([1, 2, 3]))\n"
        "    assert tuple(candidate([5, 6, 3, 4, 8, 9, 2])) == (2, 6, 3, 4, 8, 9, 5)\n"
    )
    he33_canon = (
        "```python\n"
        "def sort_third(l: list):\n"
        "    l = list(l)\n"
        "    l[::3] = sorted(l[::3])\n"
        "    return l\n"
        "```"
    )
    assert _run_he(he33_prompt, "sort_third", he33_canon, he33_test)


@pytest.mark.parametrize("body", ["raise SystemExit(0)", "raise SystemExit", "return a - b", "return a + b"])
def test_code_pass_requires_completed_checks(body: str) -> None:
    candidate = f"def add(a, b):\n    {body}\n"
    he = assemble_humaneval_script(
        "def add(a, b):\n", "add", candidate, "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    )
    mbpp = assemble_mbpp_script("", candidate, ["assert add(2, 3) == 5"])
    outcomes = pe._run_code_scripts(  # pyright: ignore[reportPrivateUsage]
        [(0, *he), (1, *mbpp)], backend=SubprocessSandboxBackend()
    )
    assert [outcomes[i][0] for i in range(2)] == [body == "return a + b"] * 2


def test_mixed_context_budgets_match_serial_decoding() -> None:
    from aro.inference import StaticInferenceSession  # noqa: PLC0415

    model = AROLanguageModel(AROLMConfig(
        vocab_size=64, max_seq_len=32, spatial_dim=4, emergent_frame_dim=4,
        num_channels=4, n_heads=2, n_layers=1, scalar_dim=16, eod_token_id=0,
    ))
    session = StaticInferenceSession(model.eval())
    prompts = [(0, *([39] * 27)), (0, *([38] * 19)), (0, *([37] * 23))]

    def generate(size: int) -> tuple[list[tuple[int, ...]], list[str]]:
        return pe._batched_greedy_generate(  # pyright: ignore[reportPrivateUsage]
            session, prompts, max_new_tokens=10, max_seq_len=32, batch_size=size
        )

    assert generate(3) == generate(1)
