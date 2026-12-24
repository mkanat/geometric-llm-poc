"""Tests for deterministic Math, Tools, Grounding, and Code hidden-case verifiers (`POST_TRAINING.md` §4)."""

from __future__ import annotations

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    V5_SPECIAL_TOKENS,
    ToolDeclaration,
    parse_assistant_turn_ids,
)
from aro.train.posttrain_rewards import (
    compare_cases,
    strict_json_equal,
    verify_grounded,
    verify_math,
    verify_tool_turn,
)


def _tiny_tok() -> tuple[Tokenizer, list[bytes]]:
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        ['{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":3,"ok":true}}'],
        trainer=BpeTrainer(
            vocab_size=320,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    bt = [tok.decode([i], skip_special_tokens=False).encode("utf-8") for i in range(tok.get_vocab_size())]
    return tok, bt


def test_verify_math_adversarial_and_exact_algebra() -> None:
    """Bounded exact math parser handles rationals, decimals, sets, polynomials, and rejects attacks."""
    assert verify_math(r"Work: \boxed{3/2}", "1.5").passed
    assert verify_math(r"\boxed{\frac{6}{4}}", "3/2").passed
    assert verify_math(r"\boxed{2/\frac{1}{2}}", "4").passed
    assert verify_math(r"\boxed{1,200}", "1200").passed
    assert verify_math(r"Final Answer: (x + 1)^2", "x^2 + 2x + 1").passed
    assert verify_math(r"\boxed{2(x - 1) - x + 2}", "x").passed
    assert verify_math(r"\boxed{-(-3 + 1)}", "+2").passed
    assert verify_math(r"\boxed{{3, 1, 2}}", "{1, 2, 3}").passed
    assert verify_math(r"\boxed{{}}", "{}").passed
    assert verify_math(r"\boxed{3.1416}", "3.14159", abs_tol=1e-3).passed
    assert not verify_math(r"\boxed{3.1416}", "3.14159").passed

    # Requested think scoring: 0.95 without valid think, 1.0 with valid think.
    assert verify_math(r"\boxed{42}", "42", require_think=True, valid_think=False).reward == pytest.approx(0.95)
    assert verify_math(r"\boxed{42}", "42", require_think=True, valid_think=True).reward == pytest.approx(1.0)

    # Adversarial / malformed / ambiguous inputs must fail closed with reward 0 (#27, Round 2 #14, Round 3 #18).
    assert verify_math(r"\boxed{4} is wrong. It should be 5.", "4").failure_reason == "trailing_text_after_boxed"
    assert verify_math(r"\boxed{4} \boxed{", "4").failure_reason == "unclosed_boxed"
    assert verify_math(r"Final Answer: \boxed{4}", "4").passed
    assert verify_math("Final Answer: 5\n\\boxed{4}", "4").failure_reason == "conflicting_final_answers"
    assert verify_math("Final Answer: 4\nFinal Answer: 5", "4").failure_reason == "multiple_final_answers"
    assert verify_math("Answer: 12\nActually 13", "12").failure_reason == "trailing_text_after_final_answer"
    assert verify_math(r"Final answer: 99 or \boxed{12}", "12").failure_reason == "conflicting_final_answers"
    assert verify_math(r"\boxed{1 2}", "12").failure_reason == "adjacent_numbers_without_operator"
    assert verify_math(r"\boxed{12}\boxed{12}", "12").failure_reason == "multiple_boxed_answers"
    assert verify_math(r"\boxed{12}. Final answer: 13", "12").failure_reason == "trailing_text_after_boxed"
    assert verify_math(r"\boxed{4}.", "4").passed
    assert verify_math(r"$\boxed{4}$!", "4").passed
    assert not verify_math(r"\boxed{7}. Final answer: 9", "7").passed
    assert not verify_math(r"\boxed{1,2}", "12").passed
    assert not verify_math(r"\boxed{1,2345}", "12345").passed
    assert not verify_math(r"\boxed{y + 1}", "x + 1").passed
    assert not verify_math(r"\boxed{((10^8)^8)^8}", "1").passed
    assert not verify_math(r"\boxed{\frac{1}{2}", "1/2").passed
    assert not verify_math(r"\boxed{\frac 1 2}", "1/2").passed
    assert not verify_math(r"\boxed{\frac{1}2}", "1/2").passed
    assert not verify_math(r"\boxed{x^5 * x^5}", "1").passed
    for bad in (
        "no answer here",
        r"\boxed{1} and \boxed{2}",
        r"\boxed{__import__('os').system('echo hi')}",
        r"\boxed{10^99}",
        r"\boxed{x^9}",
        r"\boxed{1/0}",
        r"\boxed{1/x}",
        r"\boxed{x + y}",
        r"\boxed{2^(1/2)}",
        r"\boxed{(1 + 2}",
        r"\boxed{1 + 2)}",
        r"\boxed{1 +}",
        r"\boxed{12345678901234567890123456789012345}",
        r"\boxed{" + "+".join(["1"] * 40) + "}",
        r"\boxed{*}",
        r"\boxed{1}",
    ):
        if bad == r"\boxed{1}":
            res = verify_math(bad, "{1}")
            assert res.failure_reason == "answer_kind_mismatch"
        else:
            res = verify_math(bad, "1")
            assert not res.passed
            assert res.reward == pytest.approx(0.0)


def test_verify_tool_turn_strict_types_and_transitions() -> None:
    """Tool verifier distinguishes bool vs int, enforces schema/fresh IDs/transitions, and checks no-call."""
    tok, bt = _tiny_tok()
    decl = ToolDeclaration(
        name="lookup",
        description="Look up",
        parameters={
            "type": "object",
            "properties": {
                "sku": {"type": "string"},
                "qty": {"type": "integer"},
                "rate": {"type": "number"},
                "ok": {"type": "boolean"},
                "tags": {"type": "array"},
                "meta": {"type": "object"},
                "any_field": {},
            },
            "required": ["sku", "qty"],
        },
    )

    def _call_ids(js: str) -> list[int]:
        return [TOOL_CALL_OPEN_ID, *tok.encode(js, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]

    good_js = '{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":3,"rate":1.5,"ok":true,"tags":[],"meta":{},"any_field":null}}'
    good_call_ids = _call_ids(good_js)
    res_ok = verify_tool_turn(
        good_call_ids,
        bt,
        [decl],
        expected_calls=[("lookup", {"sku": "SKU-1", "qty": 3, "rate": 1.5, "ok": True, "tags": [], "meta": {}, "any_field": None})],
    )
    assert res_ok.passed
    preparsed = parse_assistant_turn_ids(good_call_ids, bt)
    res_preparsed = verify_tool_turn(
        good_call_ids,
        bt,
        [decl],
        expected_calls=[("lookup", {"sku": "SKU-1", "qty": 3, "rate": 1.5, "ok": True, "tags": [], "meta": {}, "any_field": None})],
        parsed=preparsed,
    )
    assert res_preparsed == res_ok

    # Boolean is NOT an integer (`qty: true` fails schema check AND strict_json_equal).
    assert not strict_json_equal(a=True, b=1)
    assert not strict_json_equal(1, 1.0)
    bool_qty = '{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":true}}'
    assert verify_tool_turn(_call_ids(bool_qty), bt, [decl], expected_calls=[("lookup", {"sku": "SKU-1", "qty": 1})]).failure_reason == "wrong_arg_type:qty"
    # Missing required, extra arg, reused ID, undeclared tool, wrong count, bad stop, mismatch.
    assert verify_tool_turn(_call_ids('{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1"}}'), bt, [decl], expected_calls=[("lookup", {})]).failure_reason == "missing_required_arg:qty"
    assert verify_tool_turn(_call_ids('{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":1,"z":2}}'), bt, [decl], expected_calls=[("lookup", {})]).failure_reason == "extra_arg:z"
    assert verify_tool_turn(_call_ids('{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":1}}'), bt, [decl], prior_call_ids=frozenset({"c0"}), expected_calls=[("lookup", {})]).failure_reason == "reused_call_id"
    assert verify_tool_turn(_call_ids('{"id":"c0","name":"ghost","arguments":{}}'), bt, [decl], expected_calls=[("ghost", {})]).failure_reason == "undeclared_tool:ghost"
    assert verify_tool_turn(_call_ids('{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":2}}'), bt, [decl], expected_calls=[("lookup", {"sku": "SKU-1", "qty": 1})]).failure_reason == "call_mismatch"
    assert verify_tool_turn(_call_ids('{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":1}}'), bt, [decl], expected_calls=[]).failure_reason == "wrong_call_count"
    assert verify_tool_turn([EOD_ID], bt, [decl]).failure_reason == "bad_stop:eod_error"
    assert verify_tool_turn(_call_ids('{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":1}}'), bt, [decl]).failure_reason == "expected_final_answer"

    # Terminal text and JSON + transition checks.
    txt_ids = [*tok.encode("Clarification needed.", add_special_tokens=False).ids, IM_END_ID]
    assert verify_tool_turn(txt_ids, bt, [decl]).passed
    fin_ids = [*tok.encode('{"total_cost":100,"within_budget":true}', add_special_tokens=False).ids, IM_END_ID]
    assert verify_tool_turn(
        fin_ids,
        bt,
        [decl],
        expected_final_json={"total_cost": 100, "within_budget": True},
        required_transitions=["lookup"],
        completed_transitions=["lookup"],
    ).passed
    assert str(
        verify_tool_turn(
            fin_ids,
            bt,
            [decl],
            expected_final_json={"total_cost": 100, "within_budget": True},
            required_transitions=["lookup", "quote"],
            completed_transitions=["lookup"],
        ).failure_reason
    ).startswith("transition_sequence_mismatch")
    # Out-of-order or extra transitions must fail (#25 & Round 3 #17).
    assert str(
        verify_tool_turn(
            fin_ids,
            bt,
            [decl],
            expected_final_json={"total_cost": 100, "within_budget": True},
            required_transitions=["lookup", "quote"],
            completed_transitions=["quote", "lookup"],
        ).failure_reason
    ).startswith("transition_sequence_mismatch")
    assert str(
        verify_tool_turn(
            fin_ids,
            bt,
            [decl],
            expected_final_json={"total_cost": 100, "within_budget": True},
            required_transitions=["lookup", "quote"],
            completed_transitions=["extra", "lookup", "quote"],
        ).failure_reason
    ).startswith("transition_sequence_mismatch")
    # Deeply nested JSON and unpaired surrogates fail closed without crashing (#19).
    deep_json = '{"a":' * 40 + "1" + "}" * 40
    assert verify_grounded(deep_json, expected_answer=1, expected_evidence_ids=[]).failure_reason == "invalid_grounded_json"
    assert verify_grounded('{"answer": "\\ud800", "evidence_ids": []}', expected_answer="x", expected_evidence_ids=[]).failure_reason == "invalid_grounded_json"
    assert verify_tool_turn(fin_ids, bt, [decl], expected_final_json={"total_cost": 99, "within_budget": True}).failure_reason == "final_json_mismatch"
    assert verify_tool_turn(txt_ids, bt, [decl], expected_final_json={"total_cost": 100}).failure_reason == "invalid_final_json"


def test_verify_grounded_and_compare_cases() -> None:
    """Grounded verifier checks exact answers, minimal evidence sets, abstention, and hidden code cases."""
    assert verify_grounded('{"answer": 42, "evidence_ids": ["DOC-01", "DOC-03"]}', expected_answer=42, expected_evidence_ids=["DOC-03", "DOC-01"]).passed
    assert verify_grounded('{"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": []}', expected_answer="INSUFFICIENT_EVIDENCE", expected_evidence_ids=[], insufficient=True).passed
    assert verify_grounded('{"answer": 42, "answer": 42, "evidence_ids": []}', expected_answer=42, expected_evidence_ids=[]).failure_reason == "invalid_grounded_json"
    assert verify_grounded("[]", expected_answer=42, expected_evidence_ids=[]).failure_reason == "invalid_grounded_json"
    assert verify_grounded('{"answer": 42, "evidence_ids": [], "extra": 1}', expected_answer=42, expected_evidence_ids=[]).failure_reason == "invalid_grounded_keys"
    assert verify_grounded('{"answer": 42, "evidence_ids": [1]}', expected_answer=42, expected_evidence_ids=[]).failure_reason == "invalid_evidence_ids_type"
    assert verify_grounded('{"answer": 42, "evidence_ids": ["DOC-01", "DOC-01"]}', expected_answer=42, expected_evidence_ids=["DOC-01"]).failure_reason == "duplicate_evidence_ids"
    assert verify_grounded('{"answer": 42, "evidence_ids": ["DOC-01"]}', expected_answer="INSUFFICIENT_EVIDENCE", expected_evidence_ids=[], insufficient=True).failure_reason == "failed_abstention"
    assert verify_grounded('{"answer": true, "evidence_ids": ["DOC-01"]}', expected_answer=1, expected_evidence_ids=["DOC-01"]).failure_reason == "wrong_grounded_answer"
    assert verify_grounded('{"answer": 42, "evidence_ids": ["DOC-02"]}', expected_answer=42, expected_evidence_ids=["DOC-01"]).failure_reason == "wrong_evidence_set"

    assert compare_cases([1, [2, 3], {"a": True}], [1, [2, 3], {"a": True}]).passed
    assert compare_cases([1], [1, 2]).failure_reason == "case_count_mismatch"
    assert compare_cases([1], [True]).failure_reason == "case_mismatch:0"


def test_verify_math_answer_format_and_delimiters() -> None:
    """Math verifier rejects embedded `$`, unanchored `nonanswer:`, and unsolved expressions when format is strict."""
    assert verify_math(r"\boxed{1$2}", "12").passed is False
    assert verify_math("nonanswer: 12", "12").passed is False
    assert verify_math(r"\boxed{6/5 + 7/6}", "71/30", answer_format="reduced_rational").passed is False
    unred_ok = verify_math(r"\boxed{142/60}", "71/30", answer_format="reduced_rational")
    assert unred_ok.passed is False
    assert unred_ok.failure_reason == "unreduced_rational_answer"
    assert unred_ok.diagnostics == {
        "value_correct": True,
        "reduced_form": False,
        "exact_num_den": False,
        "final_correct": False,
    }
    wrong_unred = verify_math(r"\boxed{18/42}", "67/42", answer_format="reduced_rational")
    assert wrong_unred.passed is False
    assert wrong_unred.failure_reason == "wrong_answer"
    assert wrong_unred.diagnostics == {
        "value_correct": False,
        "reduced_form": False,
        "exact_num_den": False,
        "final_correct": False,
    }
    zero_den = verify_math(r"\boxed{3/0}", "3/2", answer_format="reduced_rational")
    assert zero_den.passed is False
    assert zero_den.failure_reason == "unsolved_rational_answer"
    exact_red = verify_math(r"\boxed{71/30}", "71/30", answer_format="reduced_rational")
    assert exact_red.passed is True
    assert exact_red.diagnostics == {
        "value_correct": True,
        "reduced_form": True,
        "exact_num_den": True,
        "final_correct": True,
    }
    assert verify_math(r"\boxed{\frac{71}{30}}", "71/30", answer_format="reduced_rational").passed is True
    assert verify_math(r"\boxed{-\frac{3}{4}}", "-3/4", answer_format="reduced_rational").passed is True
    assert verify_math(r"\boxed{\frac{6}{4}}", "3/2", answer_format="reduced_rational").passed is False
    assert verify_math(r"\boxed{\frac{1}{2} + 1}", "3/2", answer_format="reduced_rational").passed is False
    assert verify_math(r"\boxed{\frac{a}{2}}", "1/2", answer_format="reduced_rational").passed is False
    assert verify_math(r"\boxed{\frac{1}{2}", "1/2", answer_format="reduced_rational").passed is False
    assert verify_math(r"\boxed{1,2}", "12", answer_format="integer").passed is False
    assert verify_math(r"\boxed{1$2}", "12", answer_format="integer").passed is False
    assert verify_math(r"\boxed{6 + 6}", "12", answer_format="integer").passed is False
    assert verify_math(r"\boxed{12}", "12", answer_format="integer").passed is True
    # Balanced outer delimiters (`$..$`, `$$..$$`, `\(..\)`, `\[..\]`) strip cleanly; nested/unclosed fracs, bad commas, empty expr fail closed.
    assert verify_math(r"\boxed{$12$}", "12").passed is True
    assert verify_math(r"\boxed{$$12$$}", "12").passed is True
    assert verify_math(r"\boxed{\(12\)}", "12").passed is True
    assert verify_math(r"\boxed{\frac{\frac{1}{2}}{ 2 }}", "1/4").passed is True
    assert verify_math(r"\boxed{\frac{1}{\frac{1}{2}}}", "2").passed is True
    assert verify_math(r"\boxed{\frac{1}{2", "1/2").passed is False
    assert verify_math(r"\boxed{" + r"\frac{1}{" * 17 + "1" + "}" * 17 + "}", "1").passed is False
    assert verify_math(r"\boxed{1,a}", "1").passed is False
    assert verify_math(r"\boxed{ }", "1").passed is False
    assert verify_math(r"\boxed{12 }", "12").passed is True

    # Round 5 P2-1: oversized 4,301-digit rational/integer answers fail closed without raising ValueError!
    from typing import Literal  # noqa: PLC0415

    huge_num = "9" * 4301
    huge_cases: tuple[tuple[str, Literal["integer", "reduced_rational"]], ...] = (
        (rf"\boxed{{{huge_num}/2}}", "reduced_rational"),
        (rf"\boxed{{\frac{{{huge_num}}}{{2}}}}", "reduced_rational"),
        (rf"\boxed{{{huge_num}}}", "integer"),
    )
    for huge_expr, fmt in huge_cases:
        res_huge = verify_math(huge_expr, "1/2" if fmt == "reduced_rational" else "1", answer_format=fmt)
        assert res_huge.passed is False
        assert res_huge.reward == pytest.approx(0.0)
        assert res_huge.failure_reason == "integer_magnitude_exceeded"
