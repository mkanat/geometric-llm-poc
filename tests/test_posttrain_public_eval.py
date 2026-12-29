"""Unit tests for offline-cached public post-training benchmarks (IFEval, GSM8K, HumanEval, MBPP)."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.data.benchmark_registry import (
    POSTTRAIN_BENCHMARK_SPECS_BY_TASK,
    benchmark_registry_sha256,
    load_verified_posttrain_suite,
    posttrain_benchmark_registry_sha256,
    stable_json_sha256,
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
from aro.inference import ActionBatch, StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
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
)
from aro.train.posttrain_sandbox import (
    PythonScriptResult,
    SandboxInfraError,
    SandboxRawResult,
    SubprocessSandboxBackend,
    execute_python_script,
)
from tests.tiny_tokenizer import train_tiny_tokenizer
from tools import modal_posttrain_public_eval as launcher

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from tokenizers import Tokenizer


def _tiny_v5_tokenizer() -> Tokenizer:
    return train_tiny_tokenizer([
        "system\nuser\nassistant\ntool\nCompute 12 * 7 - 5. Write the final answer inside \\boxed{79}.",
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        "Hello world. Same line here. Answer: \\boxed{5}",
    ])


def test_posttrain_benchmark_registry_preserves_v5_sha_and_pins_four_suites(tmp_path: Path) -> None:
    """Post-training benchmark specs preserve the v5 pretrain registry SHA and pin exact dataset revisions."""
    assert benchmark_registry_sha256() == "099a0fa13a42f4033d8015a20a5b2d8cef673da79b1180ddb22ba9b876088b66"
    assert set(POSTTRAIN_BENCHMARK_SPECS_BY_TASK) == {"ifeval", "gsm8k", "openai_humaneval", "mbpp"}
    for spec in POSTTRAIN_BENCHMARK_SPECS_BY_TASK.values():
        assert re.fullmatch(r"[0-9a-f]{40}", spec.hf_revision)

    with pytest.raises(ValueError, match="Unknown post-training"):
        _ = write_verified_posttrain_suite(tmp_path, "unknown_suite", [{"x": 1}])
    with pytest.raises(ValueError, match="Unknown post-training"):
        _ = load_verified_posttrain_suite(tmp_path, "unknown_suite")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", "mbpp"),
        ("hf_revision", "0" * 40),
        ("sha256", "0" * 64),
        ("count", 2),
        ("items", [{"question": "1+1?", "answer": "#### 3"}]),
    ],
)
def test_posttrain_suite_cache_roundtrips_and_rejects_tampering(tmp_path: Path, field: str, value: object) -> None:
    with pytest.raises(FileNotFoundError, match="Missing offline"):
        _ = load_verified_posttrain_suite(tmp_path, "gsm8k")
    rows: list[dict[str, object]] = [{"question": "1+1?", "answer": "#### 2"}]
    path, sha = write_verified_posttrain_suite(tmp_path, "gsm8k", rows)
    assert load_verified_posttrain_suite(tmp_path, "gsm8k") == (rows, sha)

    raw = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    raw[field] = value
    _ = path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or mismatched"):
        _ = load_verified_posttrain_suite(tmp_path, "gsm8k")


# One row or more for each official instruction: (instruction, kwargs, accepted response, rejected response).
_IFEVAL_CASES: tuple[tuple[str, dict[str, object], str, str], ...] = (
    ("punctuation:no_comma", {}, "No commas here.", "Yes, comma."),
    ("change_case:english_capital", {}, "ALL CAPS TEXT!", "Mixed Caps"),
    ("change_case:english_lowercase", {}, "all lower text!", "Not Lower"),
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "at least"},
        "ONE TWO three",
        "ONE two three",
    ),
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "less than"},
        "ONE two three",
        "ONE TWO three",
    ),
    (
        "combination:repeat_prompt",
        {"prompt_to_repeat": "Say hi."},
        "Say hi.\nHello world!",
        "Hello world!\nSay hi.",
    ),
    ("combination:two_responses", {}, "First answer\n******\nSecond answer", "Same\n******\nSame"),
    ("combination:two_responses", {}, "First answer\n******\nSecond answer", "Only one answer"),
    (
        "detectable_content:number_placeholders",
        {"num_placeholders": 2},
        "Dear [name], meet at [place].",
        "Dear [name], meet at noon.",
    ),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Done.\nP.S. hello", "Done.\nPS hello"),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Done.\nP.P.S. hi", "Done.\nP.S. hi"),
    ("detectable_content:postscript", {"postscript_marker": "Note:"}, "Done.\nNote: hi", "Done.\nP.S. hi"),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "Probably"),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{bad json"),
    (
        "detectable_format:multiple_sections",
        {"section_spliter": "Section", "num_sections": 2},
        "Section 1: A\nSection 2: B",
        "Section 1: A\nChapter 2: B",
    ),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two", "* one\n- two\n- three"),
    (
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 2},
        "This has *one* and **two** highlights.",
        "This has *one* highlight.",
    ),
    ("detectable_format:title", {}, "<<My Title>>\nBody.", "My Title\nBody."),
    ("keywords:existence", {"keywords": ["alpha", "beta"]}, "Alpha and Beta.", "Alpha only."),
    ("keywords:forbidden_words", {"forbidden_words": ["banned"]}, "Clean text.", "Contains BANNED word."),
    (
        "keywords:frequency",
        {"keyword": "cat", "frequency": 2, "relation": "at least"},
        "cat cat dog",
        "cat dog dog",
    ),
    (
        "keywords:letter_frequency",
        {"letter": "a", "let_frequency": 3, "let_relation": "at least"},
        "banana",
        "bandit",
    ),
    ("language:response_language", {"language": "en"}, "The quick brown fox and this test.", "Das ist nicht hier."),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "beta"},
        "Alpha first.\n\nBeta second.",
        "Beta first.\n\nAlpha second.",
    ),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 1, "first_word": "only"},
        "Only this.\n\nAnd that.",
        "Only one.",
    ),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "Para one *** Para two", "Para one\n\nPara two"),
    (
        "length_constraints:number_sentences",
        {"num_sentences": 2, "relation": "at least"},
        "Dr. Smith ran. He won!",
        "Dr. Smith ran.",
    ),
    ("length_constraints:number_sentences", {"num_sentences": 1, "relation": "at least"}, "One.", ""),
    (
        "length_constraints:number_words",
        {"num_words": 4, "relation": "at least"},
        "one two three four",
        "one two three",
    ),
    ("startend:end_checker", {"end_phrase": "See you soon!"}, "Done now. See you soon!", "See you soon! Bye."),
    ("startend:quotation", {}, '"Quoted response"', '"Half quoted'),
)


@pytest.mark.parametrize(("instruction_id", "kwargs", "accepted", "rejected"), _IFEVAL_CASES)
def test_ifeval_instruction_checker_separates_responses(
    instruction_id: str, kwargs: dict[str, object], accepted: str, rejected: str
) -> None:
    assert check_ifeval_instruction(accepted, instruction_id, kwargs)
    assert not check_ifeval_instruction(rejected, instruction_id, kwargs)


def test_ifeval_cases_cover_all_25_official_instructions() -> None:
    assert len({case[0] for case in _IFEVAL_CASES}) == 25
    with pytest.raises(ValueError, match="Unsupported IFEval"):
        _ = check_ifeval_instruction("hi", "unknown:rule", {})


def test_ifeval_language_detection_separates_related_languages() -> None:
    samples = {
        "en": "The quick brown fox and this test.",
        "de": "Das ist ein Test und der Hund ist nicht hier.",
        "ar": "هذا نص باللغة العربية للاختبار",
        "fa": "این یک متن فارسی برای آزمایش است",
        "ur": "یہ اردو زبان کا ایک ٹیسٹ ہے",
        "ru": "Это тест и как это работает для всех",
        "bg": "Това е тест за това че ще работи",  # noqa: RUF001
        "vi": "Xin chào, đây là một bài kiểm tra tiếng Việt.",
    }

    def _matches(text: str, language: str) -> bool:
        return check_ifeval_instruction(text, "language:response_language", {"language": language})

    for language, text in samples.items():
        assert _matches(text, language)
    # Arabic script and Cyrillic are each shared by several languages.
    for written, claimed in (("ar", "fa"), ("ar", "ur"), ("ru", "bg"), ("bg", "ru"), ("en", "de"), ("de", "en")):
        assert not _matches(samples[written], claimed)
    for text, language in (("", "en"), ("12345", "ar"), ("Hello world", "ko"), ("Hello world", "xx"), ("...", "de")):
        assert not _matches(text, language)


def test_ifeval_empty_response_fails_even_upper_bound_rules() -> None:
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


def test_ifeval_loose_mode_does_not_pass_on_emptied_variants() -> None:
    """Trimming a line or stripping stars must not turn a violation into an empty, trivially passing response."""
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


def test_ifeval_loose_mode_ignores_preamble_footer_and_stars() -> None:
    sp, si, lp, li = score_ifeval_item(
        "Sure, here you go:\n**ALL CAPS**\nHope that helps!",
        ["change_case:english_capital"],
        [{}],
    )
    assert not sp
    assert si == [False]
    assert lp
    assert li == [True]


def test_parse_gsm8k_gold() -> None:
    assert parse_gsm8k_gold("Step 1.\n#### 1,234.50") == Decimal("1234.50")
    with pytest.raises(ValueError, match="missing '####'"):
        _ = parse_gsm8k_gold("no hash")
    with pytest.raises(ValueError, match="Unparseable"):
        _ = parse_gsm8k_gold("#### nope")


def test_extract_gsm8k_answer_reports_its_source() -> None:
    assert extract_gsm8k_answer_with_source(r"Therefore \boxed{$1,200.00}.") == (Decimal("1200.00"), "boxed")
    assert extract_gsm8k_answer_with_source("Final #### -42") == (Decimal(-42), "hashes")
    assert extract_gsm8k_answer_with_source("Total is 99.") == (Decimal(99), "fallback")
    assert extract_gsm8k_answer_with_source("No numbers here.") == (None, "none")


def test_extract_python_candidate_prefers_closed_fence() -> None:
    assert extract_python_candidate("```python\nx = 1\n```") == ("x = 1\n", True)
    assert extract_python_candidate("x = 2") == ("x = 2", False)


def _run_assembled(script: str | None) -> PythonScriptResult:
    assert script is not None
    return execute_python_script(script, backend=SubprocessSandboxBackend(), require_completion=True)


def test_assembled_humaneval_script_runs_functions_and_bodies() -> None:
    prompt = "import math\n\ndef add(a: int, b: int) -> int:\n    '''Add.'''\n"
    test_src = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    # The prompt's import is available to complete functions and to bodies, indented or not.
    for candidate in (
        "def add(a, b):\n    return math.floor(a + b)\n",
        "return math.floor(a + b)",
        "    return math.floor(a + b)",
    ):
        script, error, _ = assemble_humaneval_script(prompt, "add", candidate, test_src)
        assert error is None
        assert _run_assembled(script).ok
        wrong, _, _ = assemble_humaneval_script(prompt, "add", candidate.replace("+", "-"), test_src)
        assert str(_run_assembled(wrong).error).startswith("AssertionError")
    assert assemble_humaneval_script(prompt, "add", "   ", test_src) == (None, "extraction_error", None)
    assert assemble_humaneval_script(prompt, "add", "def add(:\n", test_src) == (None, "syntax_error", None)


def test_assembled_mbpp_script_runs_setup_and_every_assertion() -> None:
    candidate = "def inc(x): return x + BIAS"
    script, error, _ = assemble_mbpp_script("BIAS = 1", candidate, ["assert inc(2) == 3"])
    assert error is None
    assert _run_assembled(script).ok
    failing, _, _ = assemble_mbpp_script("BIAS = 1", candidate, ["assert inc(2) == 3", "assert inc(2) == 4"])
    assert str(_run_assembled(failing).error).startswith("AssertionError")
    assert assemble_mbpp_script("", "  ", ["assert True"]) == (None, "extraction_error", None)
    assert assemble_mbpp_script("", "def bad(:", ["assert True"]) == (None, "syntax_error", None)


def test_vietnamese_language_requires_linguistic_evidence() -> None:
    ids = ["language:response_language"]
    kwargs = [{"language": "vi"}]
    for wrong in ("Vietnamese: 我们没有自己的流程。", "Привет мир", "Bonjour à tous", "This is the word Việt"):
        assert score_ifeval_item(wrong, ids, kwargs) == (False, [False], False, [False])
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


def test_gsm8k_strict_boxed() -> None:
    r"""Strict boxed rejects partial expressions like `\boxed{1/2}`."""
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


def _tiny_model(tok: Tokenizer, max_seq_len: int) -> AROLanguageModel:
    seed_all(3)
    return AROLanguageModel(AROLMConfig(
        vocab_size=tok.get_vocab_size(),
        max_seq_len=max_seq_len,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        eod_token_id=0,
    )).eval()


def _script_model_replies(
    monkeypatch: pytest.MonkeyPatch, tok: Tokenizer, replies: Mapping[str, tuple[int, ...]]
) -> None:
    """Replace sampling with a model that gives a fixed reply to the prompt containing each marker."""

    def _sample_actions(
        _session: StaticInferenceSession,
        prompt_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        max_new_tokens_per_prompt: Sequence[int],
        temperature: float,
    ) -> ActionBatch:
        assert temperature <= 0.0
        assert max_new_tokens == max(max_new_tokens_per_prompt)
        actions: list[tuple[int, ...]] = []
        for prompt, budget in zip(prompt_ids, max_new_tokens_per_prompt, strict=True):
            text = tok.decode(list(prompt), skip_special_tokens=False)
            (reply,) = (ids for marker, ids in replies.items() if marker in text)
            assert len(reply) <= budget
            actions.append(reply)
        return ActionBatch(
            prompt_ids=tuple(tuple(p) for p in prompt_ids),
            action_ids=tuple(actions),
            behavior_log_probs=tuple((0.0,) * len(ids) for ids in actions),
            stop_reasons=tuple("im_end" if ids[-1] == IM_END_ID else "max_tokens" for ids in actions),
            group_indices=tuple(range(len(actions))),
        )

    monkeypatch.setattr(StaticInferenceSession, "sample_actions", _sample_actions)


def test_evaluate_posttrain_public_suite_end_to_end(tmp_path: Path) -> None:
    """Run all 4 offline-cached tasks with a real tiny model, and check each summary against its predictions."""
    tok = _tiny_v5_tokenizer()
    written: dict[str, str] = {}
    _, written["ifeval"] = write_verified_posttrain_suite(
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
    _, written["gsm8k"] = write_verified_posttrain_suite(
        tmp_path,
        "gsm8k",
        [{"question": "What is 2 + 3?", "answer": "2 + 3 = 5\n#### 5"}],
    )
    _, written["openai_humaneval"] = write_verified_posttrain_suite(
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
    _, written["mbpp"] = write_verified_posttrain_suite(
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
        _tiny_model(tok, 256),
        tok,
        cache_dir=tmp_path,
        sandbox_backend=SubprocessSandboxBackend(),
        max_new_tokens=8,
        batch_size=2,
        use_compile=False,
        save_predictions=True,
        repeat_code=True,
        progress_fn=msgs.append,
    )
    tasks = ["ifeval", "gsm8k", "openai_humaneval", "mbpp"]
    assert list(results) == tasks
    assert shas == written
    assert len(msgs) == 4
    assert preds is not None
    assert [p["task"] for p in preds] == tasks
    for name in ("mbpp", "openai_humaneval"):
        assert results[name]["verification_rounds"] == 2
    for pred in preds:
        assert len(cast("list[int]", pred["action_ids"])) == pred["output_tokens"]
        result = results[str(pred["task"])]
        assert result["n"] == 1
        assert 1 <= int(str(pred["output_tokens"])) <= 8
        assert result["mean_output_tokens"] == pred["output_tokens"]
        assert result["valid_stop_rate"] == int(pred["stop_reason"] == "im_end")
        assert result["tail_hit_rate"] == int(pred["tail_hit"] is True)
    # Eight tokens of an untrained model solve nothing.
    assert [results[t]["passed"] for t in tasks[1:]] == [0, 0, 0]


def test_code_suite_requires_working_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing or failing sandbox raises instead of scoring candidates as wrong."""
    tok = _tiny_v5_tokenizer()
    model = _tiny_model(tok, 256)
    _ = write_verified_posttrain_suite(
        tmp_path,
        "mbpp",
        [{"task_id": 11, "text": "mbpp-0;", "code": "", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""}],
    )
    with pytest.raises(ValueError, match="requires a SandboxBackend"):
        _ = evaluate_posttrain_public_suite(model, tok, cache_dir=tmp_path, tasks=("mbpp",), sandbox_backend=None)

    class _InfraFailBackend:
        @staticmethod
        def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = payload_bytes, timeout_s
            return SandboxRawResult(exit_code=-9, stdout=b"", stderr=b"", timed_out=True)

    code = "```python\ndef inc(x):\n    return x + 1\n```"
    _script_model_replies(
        monkeypatch, tok, {"mbpp-0;": (*tok.encode(code, add_special_tokens=False).ids, IM_END_ID)}
    )
    with pytest.raises(SandboxInfraError, match="sandbox infra error"):
        _ = evaluate_posttrain_public_suite(
            model,
            tok,
            cache_dir=tmp_path,
            tasks=("mbpp",),
            sandbox_backend=_InfraFailBackend(),
            max_new_tokens=64,
            use_compile=False,
        )

    judgments = iter((True, False))

    def disagree(_script: str, **_kwargs: object) -> PythonScriptResult:
        return PythonScriptResult(ok=next(judgments), stdout="")

    monkeypatch.setattr(pe, "execute_python_script", disagree)
    with pytest.raises(SandboxInfraError, match="Unstable isolated code verdicts"):
        _ = evaluate_posttrain_public_suite(
            model, tok, cache_dir=tmp_path, tasks=("mbpp",), sandbox_backend=_InfraFailBackend(),
            max_new_tokens=64, use_compile=False, repeat_code=True,
        )


def _encode_turn(
    tok: Tokenizer, text: str, *, end_im: bool = True, think: str | None = None, close_think: bool = True
) -> tuple[int, ...]:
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


def test_assistant_turn_parser_counts_hidden_and_visible_tokens() -> None:
    tok = _tiny_v5_tokenizer()
    bt = token_id_byte_table(tok)
    n_plan, n_blank, n_hi = (len(tok.encode(s, add_special_tokens=False).ids) for s in ("plan", "   ", "hi"))

    def _counts(ids: tuple[int, ...]) -> tuple[str, int, int]:
        turn = parse_assistant_turn_ids(ids, bt)
        return turn.stop_reason, turn.hidden_tokens, turn.visible_tokens

    assert _counts(()) == ("max_tokens", 0, 0)
    assert _counts(_encode_turn(tok, "", end_im=False, think="plan", close_think=False)) == ("max_tokens", n_plan, 0)
    assert _counts(_encode_turn(tok, "hi", think="plan")) == ("im_end", n_plan, n_hi)
    # Blank reasoning is malformed, so the answer after it is not read.
    assert _counts(_encode_turn(tok, "hi", think="   ")) == ("invalid_control", n_blank, 0)
    tool_turn = (TOOL_CALL_OPEN_ID, 40, TOOL_CALL_CLOSE_ID, IM_END_ID)
    assert _counts(tool_turn) == ("invalid_control", 0, 0)


def test_public_eval_diagnostics_and_code_error_taxonomy(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scripted replies to a real 4-suite cache produce the expected metrics and code error taxonomy."""
    tok = _tiny_v5_tokenizer()

    def _enc(text: str, *, end_im: bool = True, think: str | None = None, close_think: bool = True) -> tuple[int, ...]:
        return _encode_turn(tok, text, end_im=end_im, think=think, close_think=close_think)

    he_prompt = "def add(a: int, b: int) -> int:\n    '''Add for he-{};{}'''\n"
    he_test = "def check(candidate):\n    assert candidate(2, 3) == 5\n"

    # Write deterministic 4-suite offline cache.
    _ = write_verified_posttrain_suite(
        tmp_path,
        "ifeval",
        [
            {"key": 1, "prompt": "if-0;", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
            {
                "key": 2,
                "prompt": "if-1;",
                "instruction_id_list": ["keywords:forbidden_words"],
                "kwargs": [{"forbidden_words": ["bad"]}],
            },
            {"key": 3, "prompt": "if-2;", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        ],
    )
    _ = write_verified_posttrain_suite(
        tmp_path,
        "gsm8k",
        [
            {"question": "gsm-0;", "answer": "#### 5"},
            {"question": "gsm-1;", "answer": "#### 7"},
            {"question": "gsm-2;", "answer": "#### 9"},
            {"question": "gsm-3;", "answer": "#### 11"},
            {"question": "gsm-4;", "answer": "#### 2"},
        ],
    )
    _ = write_verified_posttrain_suite(
        tmp_path,
        "openai_humaneval",
        [
            {
                "task_id": f"HumanEval/{i}",
                "prompt": he_prompt.format(i, " pad" * 1100 if i == 7 else ""),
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
            {"task_id": 100, "text": "mbpp-0;", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 101, "text": "mbpp-1;", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 102, "text": "mbpp-2;", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 103, "text": "mbpp-3;", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 104, "text": "mbpp-4;", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 105, "text": "mbpp-5;", "code": "def inc(x): return x + 1", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""},
            {"task_id": 106, "text": "mbpp-6;", "code": "x = 1", "test_list": ["assert False"], "test_setup_code": ""},
        ],
    )

    rep_tail = ("This is a long repeated phrase without commas. " * 4).strip()
    gsm_rep_tail = ("Therefore the intermediate step equals 9. " * 4).strip()
    rep_lines = "Same line here.\nsame   line here.\nSAME LINE HERE."
    replies: dict[str, tuple[int, ...]] = {
        # IFEval:
        # 0: clean strict pass with closed think + punctuation-only separators (not flagged as repeated line)
        # 1: unclosed think -> empty response fails
        # 2: capped strict pass with tail hit + case/whitespace-normalized repeated lines
        "if-0;": _enc("Hello world.\n---\n---\n---", end_im=True, think="plan", close_think=True),
        "if-1;": _enc("", end_im=False, think="stuck thinking forever", close_think=False),
        "if-2;": _enc(f"{rep_lines}\n{rep_tail}", end_im=False),
        # GSM8K:
        # 0: clean boxed pass; 1: hashes pass; 2: capped fallback pass with tail hit; 3: no number; 4: boxed fraction, gold 2
        "gsm-0;": _enc(r"Step 1. \boxed{5}", end_im=True, think="2+3"),
        "gsm-1;": _enc("#### 7", end_im=True),
        "gsm-2;": _enc(gsm_rep_tail, end_im=False),
        "gsm-3;": _enc("no digits", end_im=True),
        "gsm-4;": _enc(r"Answer: \boxed{1/2}", end_im=True),
        # HumanEval:
        # 0: pass
        # 1: unclosed fence with compilable body (NEVER awards points!)
        # 2: unclosed fence with non-compilable body
        # 3: closed fence invalid python
        # 4: missing entry (wrong function name)
        # 5: assertion error
        # 6: runtime error (ZeroDivisionError)
        # 7: prompt overflow (never generated)
        # 8: non-overflow extraction error (empty)
        # 9: closed non-python fence (` ```text\nfoo\n``` `) -> invalid_python, NOT unclosed_fence
        # 10: arity mismatch (`def add(a): return a` called with 2 positional args) -> arity_mismatch
        # 11: unclosed non-python fence (` ```text\nfoo`) -> invalid_python, NOT unclosed_fence
        # 12: indented body completion failing assertion -> assertion_error, NOT missing_entry
        # 13: reindented body with local helper + return failing assertion -> assertion_error, NOT missing_entry
        "he-0;": _enc("```python\ndef add(a, b):\n    return a + b\n```", end_im=True),
        "he-1;": _enc("```python\n    return a + b\n", end_im=False),
        "he-2;": _enc("```python\ndef add(a, b):\n    return a +", end_im=False),
        "he-3;": _enc("```python\ndef add(:\n```", end_im=True),
        "he-4;": _enc("```python\ndef wrong_fn(a, b):\n    return a + b\n```", end_im=True),
        "he-5;": _enc("```python\ndef add(a, b):\n    return a - b\n```", end_im=True),
        "he-6;": _enc("```python\ndef add(a, b):\n    return 1 / 0\n```", end_im=True),
        "he-8;": (IM_END_ID,),
        "he-9;": _enc("```text\nfoo\n```", end_im=True),
        "he-10;": _enc("```python\ndef add(a):\n    return a\n```", end_im=True),
        "he-11;": _enc("```text\nfoo", end_im=False),
        "he-12;": _enc("    return a - b", end_im=True),
        "he-13;": _enc("def helper(x):\n    return x\nreturn helper(a - b)", end_im=True),
        # MBPP:
        # 0: pass
        # 1: unclosed fence with compilable body + tail hit (NEVER awards points!)
        # 2: missing entry (`wrong_inc` instead of `inc`) -> NameError
        # 3: wall timeout (`time.sleep(5)`)
        # 4: arity mismatch (`def inc(x, y): return x + y`) -> TypeError
        # 5: annotated assign + import-as defining `inc` (not missing_entry, fails assertion)
        # 6: test without non-builtin entry call (`assert False`) -> assertion_error, NOT missing_entry
        "mbpp-0;": _enc("```python\ndef inc(x):\n    return x + 1\n```", end_im=True),
        "mbpp-1;": _enc(
            "```python\ndef inc(x):\n    return x + 1\n" + ("# repeat comment padding for tail hit\n" * 4),
            end_im=False,
        ),
        "mbpp-2;": _enc("```python\ndef wrong_inc(x):\n    return x + 1\n```", end_im=True),
        "mbpp-3;": _enc("```python\nimport time\ndef inc(x):\n    time.sleep(5)\n    return x + 1\n```", end_im=True),
        "mbpp-4;": _enc("```python\ndef inc(x, y):\n    return x + y\n```", end_im=True),
        "mbpp-5;": _enc("```python\nx: int = 1\ny = 2\nfrom math import sqrt as inc\n```", end_im=True),
        "mbpp-6;": _enc("```python\ndef x():\n    return 1\n```", end_im=True),
    }
    _script_model_replies(monkeypatch, tok, replies)
    results, _, preds = evaluate_posttrain_public_suite(
        _tiny_model(tok, 1024),
        tok,
        cache_dir=tmp_path,
        sandbox_backend=SubprocessSandboxBackend(),
        max_new_tokens=400,
        batch_size=4,
        use_compile=False,
        save_predictions=True,
    )
    assert preds is not None

    # 1. IFEval diagnostics (nonempty strict)
    ifev = results["ifeval"]
    assert ifev["scorer_version"] == PUBLIC_EVAL_SCORER_VERSION
    assert ifev["prompt_level_strict_acc"] == pytest.approx(2.0 / 3.0)
    assert ifev["clean_stop_strict_acc"] == pytest.approx(1.0 / 3.0)
    assert ifev["empty_response_rate"] == pytest.approx(1.0 / 3.0)
    assert ifev["tail_hit_rate"] == pytest.approx(1.0 / 3.0)
    assert ifev["repeated_line_rate"] == pytest.approx(1.0 / 3.0)
    n_hidden = [len(tok.encode(s, add_special_tokens=False).ids) for s in ("plan", "stuck thinking forever")]
    assert ifev["mean_hidden_tokens"] == pytest.approx(sum(n_hidden) / 3)
    # Two think markers and one end marker in reply 0, and one think marker in reply 1.
    total = sum(len(replies[f"if-{i};"]) for i in range(3))
    assert ifev["mean_visible_tokens"] == pytest.approx((total - sum(n_hidden) - 4) / 3)
    assert ifev["think_used_rate"] == pytest.approx(2.0 / 3.0)
    assert ifev["think_completed_rate"] == pytest.approx(1.0 / 3.0)
    assert ifev["valid_stop_rate"] == pytest.approx(1.0 / 3.0)
    per_inst = cast("dict[str, dict[str, int | float]]", ifev["per_instruction_acc"])
    assert per_inst["punctuation:no_comma"] == {"passed": 2, "total": 2, "acc": 1.0}
    assert per_inst["keywords:forbidden_words"] == {"passed": 0, "total": 1, "acc": 0.0}
    ifev_preds = [p for p in preds if p["task"] == "ifeval"]
    assert ifev_preds[0]["strict_insts"] == [True]
    assert ifev_preds[1]["strict_insts"] == [False]
    assert (ifev_preds[1]["hidden_tokens"], ifev_preds[1]["visible_tokens"]) == (n_hidden[1], 0)
    assert ifev_preds[2]["tail_hit"] is True

    # 2. A fraction denominator cannot earn credit in either GSM8K metric.
    gsm = results["gsm8k"]
    assert gsm["scorer_version"] == PUBLIC_EVAL_SCORER_VERSION
    assert gsm["acc"] == pytest.approx(3.0 / 5.0)
    assert gsm["clean_stop_boxed_acc"] == pytest.approx(1.0 / 5.0)
    assert gsm["extraction_source_counts"] == {"boxed": 1, "hashes": 1, "fallback": 1, "none": 2}
    assert gsm["extraction_fail_counts"] == {"im_end/no_visible_number": 1, "im_end/invalid_numeric_answer": 1}
    assert gsm["tail_hit_rate"] == pytest.approx(1.0 / 5.0)
    assert gsm["extraction_fail_rate"] == pytest.approx(2.0 / 5.0)
    assert gsm["truncation_rate"] == pytest.approx(1.0 / 5.0)
    assert gsm["mean_hidden_tokens"] == pytest.approx(len(tok.encode("2+3", add_special_tokens=False).ids) / 5)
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
    assert he["exception_counts"] == {"AssertionError": 4, "TypeError": 1, "ZeroDivisionError": 1}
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


_GOOD_SHA = "a" * 64
_BASE_SHA = "c" * 64


def _v5_target_report() -> dict[str, object]:
    return {
        "ok": True,
        "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "max_examples": 0,
        "max_new_tokens": 512,
        "batch_size": 32,
        "tokenizer_sha256": pe.PUBLIC_GATE_TOKENIZER,
        "posttrain_registry_sha256": posttrain_benchmark_registry_sha256(),
        "task_shas": dict(pe.PUBLIC_GATE_TASK_SHAS),
        "protocol": pe.public_release_protocol(),
        "sandbox_qualified": True,
        "predictions_sha256": "d" * 64,
        "model": {
            "checkpoint_tokenizer_sha256": pe.PUBLIC_GATE_TOKENIZER,
            "checkpoint_sha256": _GOOD_SHA,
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
                "passed": 66,
                "acc": 66 / 1319,
                "clean_stop_boxed_acc": 26 / 1319,
                "valid_stop_rate": 0.92,
            },
            "openai_humaneval": {
                "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
                "n": 164,
                "verification_rounds": 2,
                "verified_scripts_sha256": "7" * 64,
                "verdicts_sha256": "8" * 64,
                "passed": 14,
                "pass_at_1": 14 / 164,
                "valid_stop_rate": 154 / 164,  # 10 caps
            },
            "mbpp": {
                "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
                "n": 500,
                "verification_rounds": 2,
                "verified_scripts_sha256": "7" * 64,
                "verdicts_sha256": "8" * 64,
                "passed": 35,
                "pass_at_1": 0.07,
                "valid_stop_rate": 486 / 500,  # 14 caps -> combined 24 <= 24 (exact boundary)
            },
        },
    }


def _results(rep: dict[str, object]) -> dict[str, dict[str, object]]:
    return cast("dict[str, dict[str, object]]", rep["results"])


def _matched_report() -> dict[str, object]:
    rep = _v5_target_report()
    cast("dict[str, object]", rep["model"])["checkpoint_sha256"] = _BASE_SHA
    _results(rep)["gsm8k"]["clean_stop_boxed_acc"] = 13 / 1319
    return rep


def _release(rep: dict[str, object], expected: str = _GOOD_SHA) -> dict[str, object]:
    return evaluate_public_release_gate(
        rep, expected_checkpoint_sha256=expected, baseline_report=_matched_report(), expected_baseline_sha256=_BASE_SHA,
    )


def _assert_gate_rejects(
    rep: dict[str, object], *expected_reasons: str, expected_sha: str = _GOOD_SHA
) -> None:
    """Require exactly the named rules to fail, so an unrelated rejection cannot satisfy the test."""
    gate = _release(rep, expected_sha)
    assert gate["release"] is False
    reasons = cast("list[str]", gate["reasons"])
    assert len(reasons) == len(expected_reasons), reasons
    for reason, expected in zip(reasons, expected_reasons, strict=True):
        assert expected in reason


def test_release_gate_accepts_report_at_the_code_cap_boundary() -> None:
    ok_gate = _release(_v5_target_report())
    assert ok_gate == {
        "release": True,
        "baseline_sha256": _BASE_SHA,
        "baseline_clean_stop_boxed_acc": 13 / 1319,
        "checkpoint_sha256": _GOOD_SHA,
        "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "reasons": [],
    }


def test_no_implicit_zero_or_unmatched_public_baseline() -> None:
    rep = _v5_target_report()
    assert evaluate_public_release_gate(rep, expected_checkpoint_sha256=_GOOD_SHA)["release"] is False

    def rejects(baseline: dict[str, object], reason: str, sha: str = _BASE_SHA) -> None:
        gate = evaluate_public_release_gate(
            rep, expected_checkpoint_sha256=_GOOD_SHA, baseline_report=baseline, expected_baseline_sha256=sha
        )
        assert gate["release"] is False
        assert reason in str(gate["reasons"])

    rejects(_matched_report(), "baseline checkpoint_sha256 mismatch", "f" * 64)
    rejects(_v5_target_report(), "distinct checkpoints", _GOOD_SHA)
    for key in ("protocol", "tokenizer_sha256", "task_shas", "max_new_tokens", "predictions_sha256", "sandbox_qualified"):
        bad = _matched_report()
        del bad[key]
        rejects(bad, "baseline missing")
        _assert_gate_rejects({**rep, key: None}, "missing")
    rejects({**_matched_report(), "batch_size": 16}, "different batch_size")
    bad = _matched_report()
    _results(bad)["mbpp"]["verification_rounds"] = 1
    rejects(bad, "missing repeated code evidence")
    bad = _matched_report()
    _results(bad)["gsm8k"]["clean_stop_boxed_acc"] = 0.02
    rejects(bad, "did not improve")
    _results(bad)["gsm8k"]["clean_stop_boxed_acc"] = -0.5
    rejects(bad, "missing or invalid")


def test_release_gate_binds_the_report_to_a_verified_full_run() -> None:
    _assert_gate_rejects(_v5_target_report(), "must be non-empty", "checkpoint_sha256 mismatch", expected_sha="")
    _assert_gate_rejects(_v5_target_report(), "checkpoint_sha256 mismatch", expected_sha="b" * 64)
    for top_key, bad_val, reason in (
        ("ok", False, "marked ok=False"),
        ("scorer_version", "v3", "report scorer_version 'v3'"),
        ("max_examples", 20, "max_examples=20"),
    ):
        rep = _v5_target_report()
        rep[top_key] = bad_val
        _assert_gate_rejects(rep, reason)
    for drop_key in ("model", "results"):
        rep = _v5_target_report()
        del rep[drop_key]
        _assert_gate_rejects(rep, f"report missing {drop_key!r}")
    rep = _v5_target_report()
    cast("dict[str, object]", rep["model"])["checkpoint_sha256_verified"] = False
    _assert_gate_rejects(rep, "checkpoint_sha256_verified is not True")


@pytest.mark.parametrize("suite_name", ["ifeval", "gsm8k", "openai_humaneval", "mbpp"])
def test_release_gate_requires_every_full_suite(suite_name: str) -> None:
    rep = _v5_target_report()
    del _results(rep)[suite_name]
    _assert_gate_rejects(rep, f"missing required suite {suite_name!r}")
    for field, bad_val, reason in (("n", 20, ".n 20 != required"), ("scorer_version", "v3", " scorer_version 'v3'")):
        rep = _v5_target_report()
        _results(rep)[suite_name][field] = bad_val
        _assert_gate_rejects(rep, suite_name + reason)


@pytest.mark.parametrize(
    ("suite_name", "field", "bad_val", "reason"),
    [
        ("ifeval", "prompt_level_strict_acc", 0.34, "ifeval.prompt_level_strict_acc 0.3400 < required"),
        ("ifeval", "think_used_rate", 0.08, "ifeval.think_used_rate 0.0800 > allowed"),
        ("ifeval", "valid_stop_rate", 0.72, "ifeval.valid_stop_rate 0.7200 < required"),
        ("gsm8k", "acc", 26 / 1319, "gsm8k.acc 0.0197 < required"),
        ("gsm8k", "acc", True, "gsm8k missing numeric 'acc'"),
        ("gsm8k", "valid_stop_rate", 0.80, "gsm8k.valid_stop_rate 0.8000 < required"),
        ("gsm8k", "clean_stop_boxed_acc", 0.0, "gsm8k.clean_stop_boxed_acc 0.0000 did not improve"),
        ("openai_humaneval", "passed", 11, "openai_humaneval.passed 11 < required"),
        ("mbpp", "pass_at_1", 0.04, "mbpp.pass_at_1 0.0400 < required"),
        ("mbpp", "valid_stop_rate", 485 / 500, "combined code caps 25.00"),  # 10 + 15 caps
    ],
)
def test_release_gate_rejects_each_weak_metric(suite_name: str, field: str, bad_val: object, reason: str) -> None:
    rep = _v5_target_report()
    suite = _results(rep)[suite_name]
    suite[field] = bad_val
    if (suite_name, field) == ("gsm8k", "acc") and isinstance(bad_val, float):
        suite["passed"] = 26
    elif (suite_name, field) == ("openai_humaneval", "passed"):
        suite["pass_at_1"] = 11 / 164
    elif (suite_name, field) == ("mbpp", "pass_at_1"):
        suite["passed"] = 20
    _assert_gate_rejects(rep, reason)


@pytest.mark.parametrize(
    ("suite_name", "field", "reason"),
    [
        ("ifeval", "prompt_level_strict_acc", "ifeval missing numeric 'prompt_level_strict_acc'"),
        ("ifeval", "think_used_rate", "ifeval missing numeric 'think_used_rate'"),
        ("gsm8k", "clean_stop_boxed_acc", "gsm8k missing numeric 'clean_stop_boxed_acc'"),
        ("openai_humaneval", "passed", "openai_humaneval missing integer 'passed'"),
        ("mbpp", "valid_stop_rate", "code suites missing valid"),
    ],
)
def test_release_gate_fails_closed_on_missing_metrics(suite_name: str, field: str, reason: str) -> None:
    rep = _v5_target_report()
    del _results(rep)[suite_name][field]
    _assert_gate_rejects(rep, reason)


@pytest.mark.parametrize(
    ("suite", "field", "value", "reason"),
    [
        ("ifeval", "prompt_level_strict_acc", 1.1, "outside [0, 1]"),
        ("ifeval", "think_used_rate", -0.1, "outside [0, 1]"),
        ("gsm8k", "passed", 100, "disagrees with 100 passes"),
        ("gsm8k", "clean_stop_boxed_acc", 0.3, "exceeds correct answers"),
        ("openai_humaneval", "passed", 165, "outside [0, 164]"),
        ("openai_humaneval", "passed", 14.5, "missing integer"),
        ("openai_humaneval", "pass_at_1", 1.0, "disagrees with 14 passes"),
        ("mbpp", "passed", 0, "disagrees with 0 passes"),
    ],
)
def test_release_gate_rejects_impossible_scores(suite: str, field: str, value: object, reason: str) -> None:
    rep = _v5_target_report()
    _results(rep)[suite][field] = value
    _assert_gate_rejects(rep, reason)


def test_matched_baseline_must_also_have_consistent_counts() -> None:
    baseline = _matched_report()
    _results(baseline)["gsm8k"]["passed"] = 0
    gate = evaluate_public_release_gate(
        _v5_target_report(), expected_checkpoint_sha256=_GOOD_SHA, baseline_report=baseline, expected_baseline_sha256=_BASE_SHA
    )
    assert gate["release"] is False
    assert "baseline gsm8k.acc disagrees" in str(gate["reasons"])


def test_humaneval_helper_namespace_isolation_rejects_shadowing() -> None:
    """HumanEval tests execute in an isolated namespace so candidates cannot overwrite prompt helpers or `check`."""
    def _run_he(prompt: str, entry_point: str, response: str, test_src: str) -> PythonScriptResult:
        script, err, _ = assemble_humaneval_script(prompt, entry_point, extract_python_candidate(response)[0], test_src)
        assert err is None
        return _run_assembled(script)

    def _assert_caught(result: PythonScriptResult) -> None:
        # The official assertion must run and fail, not some earlier step.
        assert not result.ok
        assert str(result.error).startswith("AssertionError")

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
    _assert_caught(_run_he(he38_prompt, "decode_cyclic", he38_bogus, he38_test))
    assert _run_he(he38_prompt, "decode_cyclic", "```python\n    return encode_cyclic(encode_cyclic(s))\n```", he38_test).ok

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
    _assert_caught(_run_he(he50_prompt, "decode_shift", he50_bogus, he50_test))
    assert _run_he(he50_prompt, "decode_shift", he50_canon, he50_test).ok

    # HumanEval/32 helper shadowing (`poly`) and candidate `check` tampering both fail.
    he32_prompt = (
        "import math\n\n"
        "def poly(xs: list, x: float):\n"
        "    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])\n\n"
        "def find_zero(xs: list):\n"
        "    '''Find root.'''\n"
    )
    he32_test = "def check(candidate):\n    assert abs(poly([1, 2], candidate([1, 2]))) < 1e-4\n"
    _assert_caught(_run_he(
        he32_prompt,
        "find_zero",
        "```python\ndef poly(xs, x): return 0.0\ndef find_zero(xs): return 99.0\n```",
        he32_test,
    ))
    _assert_caught(_run_he(
        he32_prompt,
        "find_zero",
        "```python\ndef check(candidate): pass\ndef find_zero(xs): return 99.0\n```",
        he32_test,
    ))

    assert _run_he(he32_prompt, "find_zero", "    return -xs[0] / xs[1]", he32_test).ok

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
    assert _run_he(he33_prompt, "sort_third", he33_canon, he33_test).ok


@pytest.mark.parametrize("body", ["raise SystemExit(0)", "raise SystemExit", "return a - b", "return a + b"])
def test_code_pass_requires_completed_checks(body: str) -> None:
    candidate = f"def add(a, b):\n    {body}\n"
    he = assemble_humaneval_script(
        "def add(a, b):\n", "add", candidate, "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    )
    mbpp = assemble_mbpp_script("", candidate, ["assert add(2, 3) == 5"])
    outcomes = pe._run_code_scripts(  # pyright: ignore[reportPrivateUsage]
        [(0, *he[:2]), (1, *mbpp[:2])], backend=SubprocessSandboxBackend()
    )
    assert [outcomes[i][0] for i in range(2)] == [body == "return a + b"] * 2


def test_mixed_context_budgets_match_serial_decoding() -> None:
    seed_all(0)
    model = AROLanguageModel(AROLMConfig(
        vocab_size=64, max_seq_len=32, spatial_dim=4, emergent_frame_dim=4,
        num_channels=4, n_heads=2, n_layers=1, scalar_dim=16, eod_token_id=0,
    ))
    session = StaticInferenceSession(model.eval())
    # The last two prompts fit the context in one batch, although their budgets differ.
    prompts = [(0, *([39] * 27)), (0, *([38] * 19)), (0, *([37] * 23)), (0, *([36] * 24))]

    def generate(size: int) -> tuple[list[tuple[int, ...]], list[str]]:
        return pe._batched_greedy_generate(  # pyright: ignore[reportPrivateUsage]
            session, prompts, max_new_tokens=10, max_seq_len=32, batch_size=size
        )

    batched = generate(4)
    # Each prompt gets its own budget: the room left in the 32-token context, up to 10.
    assert [len(ids) for ids in batched[0]] == [3, 10, 7, 6]
    assert batched == generate(1)


def test_offline_cache_verifies_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "BASE_PUBLIC_CACHE_DIR", tmp_path)
    rows = [{"prompt": "hello"}]
    digest = stable_json_sha256(rows)
    monkeypatch.setattr(launcher, "BASE_HASHES", {"fixture": digest})
    load = launcher._base_rows  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(FileNotFoundError):
        _ = load("fixture")
    path = tmp_path / "fixture.json"
    _ = path.write_text(json.dumps({"task": "fixture", "items": rows, "sha256": digest}))
    assert load("fixture") == rows
    _ = path.write_text(path.read_text().replace("hello", "tampered"))
    with pytest.raises(ValueError, match="contents"):
        _ = load("fixture")


def test_public_gpu_rejects_unoptimized_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _tiny_v5_tokenizer()
    model = _tiny_model(tok, 256)

    def cuda_device(_: object) -> torch.device:
        return torch.device("cuda")

    monkeypatch.setattr(pe, "module_device", cuda_device)
    with pytest.raises(ValueError, match="graph decode"):
        _ = evaluate_posttrain_public_suite(model, tok, cache_dir=tmp_path, use_compile=False)


def test_blind_chat_review_requires_complete_scores(tmp_path: Path) -> None:
    _ = (tmp_path / "inputs.json").write_text(json.dumps({"questions": [{"question_id": 1}], "references": []}))
    out = tmp_path / "v10"
    out.mkdir()
    _ = (out / "posttrain_report.json").write_text(
        json.dumps({"dialogues": [{"question_id": 1, "turns": ["first", "second"]}]})
    )
    launcher._review_packets(tmp_path, ("v10",))  # pyright: ignore[reportPrivateUsage]
    assert "v10" not in (tmp_path / "blind.json").read_text()
    key = cast("dict[str, str]", json.loads((tmp_path / "key.json").read_bytes()))
    uid, = key
    for bad in ({}, {uid: [True, 2]}, {uid: [1, 11]}, {uid: [2]}):
        with pytest.raises(ValueError, match="Expected"):
            _ = launcher.aggregate_reviews(tmp_path, dict[(str, object)](bad))
    assert launcher.aggregate_reviews(tmp_path, {uid: [4, 6]}) == {
        "v10": {"count": 1, "first": 4, "follow_up": 6, "mean": 5}
    }


def test_sol_review_batches(tmp_path: Path) -> None:
    packets = [
        {"question": {"question_id": i}, "id": f"{model}-{i}"}
        for model in range(4) for i in range(80)
    ]
    _ = (tmp_path / "blind.json").write_text(json.dumps({"instructions": "Grade", "packets": packets}))
    manifest = launcher.prepare_reviews(tmp_path)
    assert manifest["model"] == "gpt-6.2-sol"
    assert manifest["reasoning_effort"] == "medium"
    assert manifest["fork_turns"] == "none"
    jobs = cast("list[dict[str, object]]", manifest["jobs"])
    assert len(jobs) == 32
    for job in jobs:
        ids = cast("list[str]", job["ids"])
        assert len({uid.split("-")[1] for uid in ids}) == len(ids) == 10
    _ = (tmp_path / "reviews" / str(jobs[0]["output"])).write_text("{}")
    with pytest.raises(ValueError, match="Unexpected review IDs"):
        _ = launcher.collect_reviews(tmp_path)


def test_four_worker_plan_and_replay(tmp_path: Path) -> None:
    plan = launcher.evaluation_plan()
    assert plan == launcher.evaluation_plan()
    assert plan["parallel_workers"] == 4
    assert [row["name"] for row in cast("list[dict[str, str]]", plan["aro"])] == ["v5", "v10"]
    assert plan["controls"] == ["SmolLM2-360M-Instruct", "Qwen2.5-0.5B-Instruct"]
    assert plan["aro_worker"] == {"gpu": "H100!", "cpu": 4, "memory_mib": 32768, "timeout_s": 1200, "rows": 64}
    assert plan["chat_only_worker"] == {"gpu": "L4", "cpu": 2, "memory_mib": 12288, "timeout_s": 600, "rows": 32}
    assert plan["review"] == {
        "model": "gpt-6.2-sol", "reasoning_effort": "medium", "jobs": 32, "conversations": 320, "max_per_job": 10,
    }
    assert plan["retries"] == 0
    receipt = {"plan": plan, "plan_sha256": stable_json_sha256(plan)}
    _ = (tmp_path / "inputs.json").write_text(json.dumps(receipt))
    launcher.check_replay(plan, tmp_path)
    smoke = launcher.evaluation_plan(smoke=True)
    assert smoke["parallel_workers"] == 3
    for changed in (smoke, {**plan, "max_new_tokens": 256}, {**plan, "protocol": "changed"}):
        with pytest.raises(ValueError, match="plan changed"):
            launcher.check_replay(changed, tmp_path)


def test_blind_assignments_repeat_across_run_names(tmp_path: Path) -> None:
    for name in ("first", "repeat"):
        folder = tmp_path / name
        (folder / "v10").mkdir(parents=True)
        _ = (folder / "inputs.json").write_text(json.dumps({"questions": [{"question_id": 1}], "references": []}))
        _ = (folder / "v10/posttrain_report.json").write_text(
            json.dumps({"dialogues": [{"question_id": 1, "turns": ["first", "second"]}]})
        )
        launcher._review_packets(folder, ("v10",))  # pyright: ignore[reportPrivateUsage]
        _ = launcher.prepare_reviews(folder)
    for file in ("blind.json", "reviews/manifest.json"):
        assert (tmp_path / "first" / file).read_bytes() == (tmp_path / "repeat" / file).read_bytes()
