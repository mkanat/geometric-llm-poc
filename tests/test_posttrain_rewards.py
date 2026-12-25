"""Tests for deterministic Math, Tools, Grounding, and Code hidden-case verifiers (`POST_TRAINING.md` §4)."""

from __future__ import annotations

from typing import Literal, cast

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    V5_SPECIAL_TOKENS,
    ChatConversation,
    ChatTurn,
    ToolDeclaration,
    parse_assistant_turn_ids,
    render_training_record,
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


def test_grounded_missing_abstention_with_think_roundtrip() -> None:
    """Rendered-token round-trip accepts `<think>` + empty-evidence abstention and rejects non-empty evidence."""
    tok, bt = _tiny_tok()
    think_trace = (
        "Target: Solstice, Boston.\n"
        "Assignment: DOC-11. Units: DOC-19, 10.\n"
        "Price: DOC-17, Meridian, Portland. Mismatch.\n"
        "No active price for Solstice at Boston."
    )

    def _roundtrip(content: str) -> tuple[tuple[int, ...], str | None, str, str]:
        conv = ChatConversation(
            (
                ChatTurn("user", "Compute total for Solstice at Boston."),
                ChatTurn("assistant", content=content, think=think_trace),
            )
        )
        rec = render_training_record(tok, conv)
        start, end = rec.assistant_spans[-1]
        asst_ids = rec.record.body_ids[start:end]
        parsed = parse_assistant_turn_ids(asst_ids, bt)
        return asst_ids, parsed.think, parsed.content, parsed.stop_reason

    ok_ids, ok_think, ok_content, ok_stop = _roundtrip('{"answer":"INSUFFICIENT_EVIDENCE","evidence_ids":[]}')
    assert ok_ids[0] == THINK_OPEN_ID
    assert THINK_CLOSE_ID in ok_ids
    assert ok_ids[-1] == IM_END_ID
    assert ok_stop == "im_end"
    assert ok_think == think_trace
    ok_verdict = verify_grounded(
        ok_content,
        expected_answer="INSUFFICIENT_EVIDENCE",
        expected_evidence_ids=[],
        insufficient=True,
    )
    assert ok_verdict.passed is True
    assert ok_verdict.reward == pytest.approx(1.0)
    assert ok_verdict.failure_reason is None

    _, bad_think, bad_content, bad_stop = _roundtrip('{"answer":"INSUFFICIENT_EVIDENCE","evidence_ids":["DOC-11"]}')
    assert bad_stop == "im_end"
    assert bad_think == think_trace
    bad_verdict = verify_grounded(
        bad_content,
        expected_answer="INSUFFICIENT_EVIDENCE",
        expected_evidence_ids=[],
        insufficient=True,
    )
    assert bad_verdict.passed is False
    assert bad_verdict.reward == pytest.approx(0.0)
    assert bad_verdict.failure_reason == "failed_abstention"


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


# ---------------------------------------------------------------------------
# SFT v5 Part 2 §2 tests: base-10 arithmetic renderer + expanded generators
# ---------------------------------------------------------------------------


def _eval_arith_expr(expr: str) -> object:
    """Safely evaluate one pure integer/rational/gcd arithmetic expression via AST."""
    import ast  # noqa: PLC0415
    import math  # noqa: PLC0415
    from fractions import Fraction  # noqa: PLC0415

    node = ast.parse(expr.strip(), mode="eval").body

    def _ev(n: ast.AST) -> Fraction:  # noqa: PLR0911
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return Fraction(n.value)
        if isinstance(n, ast.UnaryOp):
            v = _ev(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            raise AssertionError(f"Unsupported unary op in {expr!r}")
        if isinstance(n, ast.BinOp):
            lv, rv = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Add):
                return lv + rv
            if isinstance(n.op, ast.Sub):
                return lv - rv
            if isinstance(n.op, ast.Mult):
                return lv * rv
            if isinstance(n.op, ast.Div):
                return lv / rv
            raise AssertionError(f"Unsupported binary op in {expr!r}")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "gcd":
            args = [_ev(a) for a in n.args]
            assert len(args) == 2
            assert args[0].denominator == 1
            assert args[1].denominator == 1
            return Fraction(math.gcd(args[0].numerator, args[1].numerator))
        raise AssertionError(f"Unsupported AST node {type(n).__name__} in {expr!r}")

    return _ev(node)


def _assert_trace_equalities_valid(trace: str) -> int:
    """Parse and replay EVERY arithmetic equality/comparison in `trace`; return count of verified equalities."""
    import re  # noqa: PLC0415

    checked = 0
    eq_pat = re.compile(
        r"(?:gcd\(\s*-?\d+\s*,\s*-?\d+\s*\)|(?:\(\s*-?\d+\s*\)|-?\d+|\([^()=]+\))"
        + r"(?:\s*[+\-*/]\s*(?:\(\s*-?\d+\s*\)|-?\d+|\([^()=]+\)))*)"
        + r"\s*=\s*"
        + r"(?:(?:\(\s*-?\d+\s*\)|-?\d+|\([^()=]+\))"
        + r"(?:\s*[+\-*/]\s*(?:\(\s*-?\d+\s*\)|-?\d+|\([^()=]+\)))*)"
    )
    cmp_pat = re.compile(r"(-?\d+)\s*(<=|>=|==|<|>)\s*(-?\d+)(?:\s+is\s+(true|false))?")

    for raw_line in trace.splitlines():
        line = raw_line.strip().rstrip(".")
        if not line:
            continue
        # Skip linear-equation variable statements like `14x = -28`, `x = -2`, `Total = 500`, `within_budget = true`.
        if re.match(r"^(?:within_budget|Total|Verify x)\b", line) or re.search(r"\b\d*x\s*=", line):
            continue
        # Verify explicit integer comparisons (`a <= b is true/false` or `so a < b`).
        for cm in cmp_pat.finditer(line):
            lhs_i, op, rhs_i, truth = int(cm.group(1)), cm.group(2), int(cm.group(3)), cm.group(4)
            actual = (
                lhs_i <= rhs_i
                if op == "<="
                else (
                    lhs_i >= rhs_i
                    if op == ">="
                    else (lhs_i == rhs_i if op == "==" else (lhs_i < rhs_i if op == "<" else lhs_i > rhs_i))
                )
            )
            if truth is not None:
                assert actual is (truth == "true"), f"False comparison truth in {raw_line!r}"
            else:
                assert actual, f"False bare comparison in {raw_line!r}"
            checked += 1
        # Replay all arithmetic equalities in the line (avoiding `==` / `<=` / `>=`).
        no_cmp = re.sub(r"==|<=|>=", "  ", line)
        for em in eq_pat.finditer(no_cmp):
            seg = em.group(0)
            parts = [p.strip() for p in seg.split("=")]
            assert len(parts) == 2
            lv = _eval_arith_expr(parts[0])
            rv = _eval_arith_expr(parts[1])
            assert lv == rv, f"False arithmetic equality {seg!r} ({lv} != {rv}) in line {raw_line!r}"
            checked += 1
    return checked


def test_base10_arithmetic_trace_renderers_zero_false_equalities() -> None:
    """Every line emitted by base-10 add/sub/mul/div/gcd/reduce/cmp renderers replays with zero false equalities."""
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        render_add_steps,
        render_cmp_steps,
        render_div_steps,
        render_gcd_steps,
        render_mul_steps,
        render_reduce_fraction_steps,
        render_sub_steps,
    )

    add_cases = [
        (0, 0),
        (0, 7),
        (7, 0),
        (4, 5),
        (9, 8),
        (344, 860),
        (999, 1),
        (888, 999),
        (7, 60),
        (-15, -27),
        (-15, 27),
        (15, -27),
        (-15, 15),
        (27, -15),
        (-50, 12),
    ]
    for a, b in add_cases:
        tr = render_add_steps(a, b)
        assert _assert_trace_equalities_valid(tr) >= 1
        assert f"= {a + b}" in tr or f"-> {a + b}" in tr
    assert "carry 1" in render_add_steps(344, 860)
    assert len(render_add_steps(4, 5).splitlines()) == 1

    sub_cases = [
        (0, 0),
        (10, 0),
        (0, 15),
        (42, 42),
        (9, 4),
        (43, 18),
        (1000, 1),
        (1204, 226),
        (2005, 37),
        (3000, 1456),
        (3, 12),
        (45, 100),
        (-12, 5),
        (12, -5),
        (-12, -5),
        (-5, -12),
    ]
    for a, b in sub_cases:
        tr = render_sub_steps(a, b)
        assert _assert_trace_equalities_valid(tr) >= 1
        assert f"= {a - b}" in tr or f"-> {a - b}" in tr
    assert "borrow 1" in render_sub_steps(1000, 1)
    assert "borrow 1" in render_sub_steps(1204, 226)
    assert len(render_sub_steps(9, 4).splitlines()) == 1

    mul_cases = [
        (0, 5),
        (5, 0),
        (7, 8),
        (-3, 4),
        (1, 345),
        (10, 364),
        (100, 47),
        (1000, 12),
        (364, 10),
        (7, 957),
        (3, 936),
        (43, 28),
        (20, 25),
        (99, 99),
        (12, 368),
        (122, 50),
        (150, 42),
        (247, 318),
        (305, 204),
        (-24, 35),
        (-12, -13),
    ]
    for a, b in mul_cases:
        tr = render_mul_steps(a, b)
        assert _assert_trace_equalities_valid(tr) >= 1
        assert f"= {a * b}" in tr
    # Direct single line ONLY for single-digit table facts and powers of ten.
    assert len(render_mul_steps(7, 8).splitlines()) == 1
    assert len(render_mul_steps(10, 364).splitlines()) == 1
    assert len(render_mul_steps(100, 47).splitlines()) == 1
    # 2+ digit x 2+ digit always decomposes digit-by-digit with explicit shift/carry.
    tr_43_28 = render_mul_steps(43, 28)
    assert len(tr_43_28.splitlines()) >= 4
    assert "carry" in tr_43_28
    assert "* 10 =" in tr_43_28

    div_cases = [(0, 5), (3, 7), (368, 16), (522, 18), (-28, 14), (28, -14), (-28, -14), (103, 5), (999, 17), (-31, 7)]
    for dv, ds in div_cases:
        tr = render_div_steps(dv, ds)
        assert _assert_trace_equalities_valid(tr) >= 2
        assert "check:" in tr
    with pytest.raises(ValueError, match="nonzero"):
        _ = render_div_steps(10, 0)

    gcd_tr = render_gcd_steps(67, 42)
    assert _assert_trace_equalities_valid(gcd_tr) >= 5
    for rem_tok in ("+ 25", "+ 17", "+ 8", "+ 1", "+ 0"):
        assert rem_tok in gcd_tr
    assert _assert_trace_equalities_valid(render_gcd_steps(0, 5)) == 1
    for num, den in ((244, 60), (180, 60), (67, 42), (0, 5), (7, 1), (-18, 24), (18, -24)):
        r_tr = render_reduce_fraction_steps(num, den)
        assert _assert_trace_equalities_valid(r_tr) >= 1
    with pytest.raises(ValueError, match="nonzero"):
        _ = render_reduce_fraction_steps(3, 0)

    cmp_cases = [(520, 520), (521, 520), (520, 521), (99, 100), (1000, 999), (-5, 3), (3, -5), (-10, -2), (-15, -12), (-12, -15)]
    for a, b in cmp_cases:
        c_tr = render_cmp_steps(a, b)
        assert _assert_trace_equalities_valid(c_tr) >= 2
        assert f"({a} <= {b} is {'true' if a <= b else 'false'})" in c_tr


def test_primitive_math_word_problems_grounded_and_tool_world_traces() -> None:  # noqa: PLR0914, PLR0915
    """Primitive math, 15-family word problems, math L1-L3, grounded, and tool worlds replay cleanly within token caps."""
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_grounded,
        make_math,
        make_primitive_math,
        make_tool_world,
        make_tool_world_reference_conversation,
        make_word_problem,
    )

    tok, _ = _tiny_tok()

    # 1. `make_primitive_math`: equal 4-op coverage, split-disjoint, verified answers, valid trace equalities.
    op_counts: dict[str, int] = {}
    for s in range(160):
        t = make_primitive_math(s, split="train")
        assert t.domain == "math"
        assert t.max_new_tokens == 384
        assert t.reference_conversation is not None
        asst = t.reference_conversation.turns[-1]
        assert asst.think is None
        op_name = str(t.private_key["primitive_op"])
        op_counts[op_name] = op_counts.get(op_name, 0) + 1
        assert _assert_trace_equalities_valid(asst.content) >= 1
        exp = str(t.private_key["expected_answer"])
        if op_name == "compare":
            assert f"\\boxed{{{exp}}}" in asst.content
        else:
            fmt = cast("Literal['integer', 'reduced_rational']", t.private_key["answer_format"])
            assert verify_math(asst.content, exp, answer_format=fmt).passed
    assert set(op_counts) == {"mul", "add_sub", "div_reduce", "compare"}
    assert all(c >= 20 for c in op_counts.values())
    tr_keys = {str(make_primitive_math(i, split="train").private_key["canonical_key"]) for i in range(80)}
    dv_keys = {str(make_primitive_math(i, split="dev").private_key["canonical_key"]) for i in range(40)}
    lk_keys = {str(make_primitive_math(i, split="locked").private_key["canonical_key"]) for i in range(40)}
    assert tr_keys.isdisjoint(dv_keys)
    assert tr_keys.isdisjoint(lk_keys)
    assert dv_keys.isdisjoint(lk_keys)
    with pytest.raises(ValueError, match="Unsupported primitive math op"):
        _ = make_primitive_math(0, op="pow")  # pyright: ignore[reportArgumentType]

    # 2. Expanded `make_word_problem`: all 15 families, base-10 steps, exact answers, split disjoint.
    wp_fams: set[str] = set()
    for s in range(360):
        diff = ("c1", "c2", "c3")[s % 3]
        wp = make_word_problem(s, split="train", difficulty=diff)
        assert wp.max_new_tokens == 512
        assert wp.reference_conversation is not None
        asst = wp.reference_conversation.turns[-1]
        assert asst.think is None
        exp = str(wp.private_key["expected_answer"])
        assert asst.content.endswith(f"\nThe answer is \\boxed{{{exp}}}.")
        assert verify_math(asst.content, exp, answer_format="integer").passed
        assert _assert_trace_equalities_valid(asst.content) >= 2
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
    wp_tr = {str(make_word_problem(i, split="train").private_key["canonical_key"]) for i in range(80)}
    wp_dv = {str(make_word_problem(i, split="dev").private_key["canonical_key"]) for i in range(40)}
    wp_lk = {str(make_word_problem(i, split="locked").private_key["canonical_key"]) for i in range(40)}
    assert wp_tr.isdisjoint(wp_dv)
    assert wp_tr.isdisjoint(wp_lk)
    assert wp_dv.isdisjoint(wp_lk)

    # 3. Updated `make_math`, `make_grounded`, `make_tool_world_reference_conversation`.
    for lvl in (1, 2, 3):
        for s in range(15):
            mt = make_math(s, level=lvl, request_think=(s % 4 == 0), split="train")
            assert mt.max_new_tokens == (640 if lvl == 2 else 384)
            assert mt.reference_conversation is not None
            turn = mt.reference_conversation.turns[-1]
            trace_text = turn.think if turn.think is not None else turn.content
            assert _assert_trace_equalities_valid(trace_text) >= 2
            fmt = cast("Literal['integer', 'reduced_rational']", mt.private_key["answer_format"])
            assert verify_math(turn.content, str(mt.private_key["expected_answer"]), answer_format=fmt).passed
    assert make_math(2307637, level=2, split="train").max_new_tokens == 640

    for var in ("normal", "swapped", "reordered", "missing"):
        gt = make_grounded(12, tok, 384, variant=var, split="train")
        assert gt.max_new_tokens == 384
        assert gt.reference_conversation is not None
        g_turn = gt.reference_conversation.turns[-1]
        assert g_turn.think is not None
        assert "Target:" in g_turn.think
        if var == "missing":
            assert "Mismatch." in g_turn.think
            assert "No active price" in g_turn.think
        else:
            assert "Match." in g_turn.think
            assert _assert_trace_equalities_valid(g_turn.think) >= 1
        assert verify_grounded(
            g_turn.content,
            expected_answer=gt.private_key["answer"],
            expected_evidence_ids=cast("list[str]", gt.private_key["evidence_ids"]),
            insufficient=bool(gt.private_key["insufficient"]),
        ).passed

    margins_seen: set[int] = set()
    for s in range(120):
        turns_n = 4 + (s % 5)
        w = make_tool_world(s, turns=turns_n, split="train")
        assert w.to_task().max_new_tokens == (512 if turns_n <= 4 else 768)
        margin = w.budget_limit - w.expected_final_total
        if margin in {-1, 0, 1}:
            margins_seen.add(margin)
        if s < 25:
            conv = make_tool_world_reference_conversation(w)
            fin = conv.turns[-1]
            assert fin.think is not None
            assert _assert_trace_equalities_valid(fin.think) >= 5
            assert f"Total = {w.expected_final_total}." in fin.think
            assert f"within_budget = {'true' if w.within_budget else 'false'}." in fin.think
    assert margins_seen == {-1, 0, 1}
    assert make_tool_world(1500530, turns=4, split="train").to_task().max_new_tokens == 512
    assert make_tool_world(1500916, turns=8, split="train").to_task().max_new_tokens == 768


def test_expanded_compositional_chat_and_verified_if_cross_checked() -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """Train KV chat hits ~50% bare KV with dev/locked untouched; every `make_verified_if` passes `check_ifeval_instruction`."""
    from aro.data.ifeval_verifier import check_ifeval_instruction  # noqa: PLC0415
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_compositional_chat,
        make_verified_if,
        verify_compositional_chat,
    )
    from aro.train.posttrain_public_eval import score_ifeval_item  # noqa: PLC0415

    # 1. Expanded `make_compositional_chat`: bare KV ~50% of train KV, 2-6 fields, dev tuple held out, dev/locked intact.
    kv_bare = 0
    kv_headed = 0
    kv_lengths: set[int] = set()
    kv_standalone_stat = 0
    kv_attached_stat = 0
    for s in range(400):
        t = make_compositional_chat(s, split="train")
        assert t.reference_conversation is not None
        golden = t.reference_conversation.turns[-1].content
        assert verify_compositional_chat(t, golden) == (True, None)
        c = cast("dict[str, object]", t.private_key["constraints"])
        if c.get("list_kind") == "kv":
            keys = [str(k) for k in cast("list[object]", c["kv_keys"])]
            assert tuple(keys) != ("Subject", "Owner", "Zone", "Status")
            kv_lengths.add(len(keys))
            if c.get("list_start_line") == 0:
                assert "first_line" not in c
                kv_bare += 1
            else:
                assert isinstance(c.get("first_line"), str)
                kv_headed += 1
            if any(k in {"State", "Condition", "Status"} for k in keys):
                kv_standalone_stat += 1
            else:
                kv_attached_stat += 1
    total_kv = kv_bare + kv_headed
    assert total_kv >= 40
    assert 0.30 <= kv_bare / total_kv <= 0.70
    assert kv_lengths == {2, 3, 4, 5, 6}
    assert kv_standalone_stat >= 10
    assert kv_attached_stat >= 10

    # Dev and locked families remain untouched and 100% self-verified.
    dev_fams = {str(make_compositional_chat(s, split="dev").private_key["family"]) for s in range(80)}
    locked_fams = {str(make_compositional_chat(s, split="locked").private_key["family"]) for s in range(80)}
    assert dev_fams == {
        "dev_header_star_bullets",
        "dev_bare_numbered",
        "dev_kv_bare_subject_owner",
        "dev_multiturn_dash_to_star",
    }
    assert locked_fams == {
        "locked_header_dot_bullets",
        "locked_kv_header_record",
        "locked_single_para_4_5",
        "locked_multiturn_numbered_to_dot",
    }

    # 2. `make_verified_if`: cross-verify every single example across all 6 categories, single-topic coherence, & cardinality!
    from aro.data import posttrain_tasks as pt_tasks  # noqa: PLC0415
    from aro.data.posttrain_data import normalize_fingerprint  # noqa: PLC0415

    sent_owner: dict[str, str] = {
        sent.lower(): tp.topic_id
        for tp in pt_tasks._IF_TOPICS  # pyright: ignore[reportPrivateUsage]
        for sent in (*tp.sentences, *tp.alt_sentences, *tp.deep_sentences)
    }
    all_cats = ("combo", "paragraphs", "keywords_case", "placeholders_lists", "lengths", "format_endings")
    multi_constraint_count = 0
    total_checked = 0
    for cat in all_cats:
        cat_fps: set[str] = set()
        cat_canons: set[str] = set()
        for s in range(120):
            vt = make_verified_if(s, category=cat, split="train")
            assert vt.domain == "chat"
            assert vt.private_key["category"] == cat
            cat_fps.add(normalize_fingerprint(vt.prompt_turns[0].content))
            cat_canons.add(str(vt.private_key["canonical_key"]))
            assert vt.reference_conversation is not None
            asst = vt.reference_conversation.turns[-1]
            assert asst.think is None
            assert asst.content.strip()
            # Zero cross-topic sentence mixing (even on medium/long responses).
            my_tid = str(vt.private_key["topic_id"])
            resp_low = asst.content.lower()
            for sent_low, owner in sent_owner.items():
                if owner != my_tid:
                    assert sent_low not in resp_low, f"Cross-topic filler ({owner} in {my_tid}) on {vt.task_id}"
            raw_checks = cast("list[list[object]]", vt.private_key["ifeval_checks"])
            assert len(raw_checks) >= 1
            if s < 40:
                if len(raw_checks) >= 2:
                    multi_constraint_count += 1
                total_checked += 1
                iids: list[str] = []
                kws: list[dict[str, object]] = []
                for pair in raw_checks:
                    iid = str(pair[0])
                    kw = cast("dict[str, object]", pair[1])
                    assert check_ifeval_instruction(asst.content, iid, kw), f"Failed {iid} ({kw}) on {vt.task_id}"
                    iids.append(iid)
                    kws.append(kw)
                sp, _, lp, _ = score_ifeval_item(asst.content, iids, kws)
                assert sp is True
                assert lp is True
        assert len(cat_fps) >= 118, f"Category {cat} exhausted prompt cardinality: {len(cat_fps)}/120"
        assert len(cat_canons) >= 118, f"Category {cat} exhausted canon cardinality: {len(cat_canons)}/120"
    assert 0.25 <= multi_constraint_count / total_checked <= 0.80

    # Weighted sampling (`category=None`), split disjointness, and invalid category rejection.
    sampled_cats: set[str] = set()
    for s in range(150):
        vt = make_verified_if(s, split="train")
        sampled_cats.add(str(vt.private_key["category"]))
        assert vt.reference_conversation is not None
        resp = vt.reference_conversation.turns[-1].content
        for pair in cast("list[list[object]]", vt.private_key["ifeval_checks"]):
            assert check_ifeval_instruction(resp, str(pair[0]), cast("dict[str, object]", pair[1]))
    assert sampled_cats == set(all_cats)
    vif_tr = {str(make_verified_if(i, split="train").private_key["canonical_key"]) for i in range(60)}
    vif_dv = {str(make_verified_if(i, split="dev").private_key["canonical_key"]) for i in range(30)}
    assert vif_tr.isdisjoint(vif_dv)
    with pytest.raises(ValueError, match="Unsupported verified IF category"):
        _ = make_verified_if(0, category="nonexistent")  # pyright: ignore[reportArgumentType]


def test_expanded_broad_code_and_contract_code_execution() -> None:  # noqa: PLR0912, PLR0914, PLR0915
    """`make_broad_code(family=16)` yields >=100 unique train contracts; `make_contract_code` executes all 14 families cleanly."""
    from aro.data.posttrain_tasks import make_broad_code, make_contract_code  # noqa: PLC0415

    # 1. Expanded broad code: family=16 yields >= 150 unique train contracts, every golden passes & mutation fails.
    fam16_canons: set[str] = set()
    fam16_bases: set[str] = set()
    fam16_aggs: set[str] = set()
    for s in range(250):
        t = make_broad_code(s, split="train", family=16)
        fam16_canons.add(str(t.private_key["canonical_key"]))
        fam16_aggs.add(str(t.private_key["function_name"]))
        prompt_txt = t.prompt_turns[0].content
        fam16_bases.add("base 8" if "base 8" in prompt_txt else "base 10")
        if s < 60:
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
    assert len(fam16_canons) >= 150
    assert fam16_bases == {"base 8", "base 10"}
    assert fam16_aggs == {"sum_digit_div", "count_digit_div", "max_digit_div"}

    # Family=1 covers `#` delimiter evenly, and ALL 18 train families have high prompt cardinality + clean pass/separation.
    from aro.data.posttrain_data import normalize_fingerprint  # noqa: PLC0415

    saw_hash = 0
    for s in range(120):
        t1 = make_broad_code(s, split="train", family=1)
        if "#" in t1.prompt_turns[0].content:
            saw_hash += 1
    assert saw_hash >= 5
    for fam_id in range(18):
        uniq_c: set[str] = set()
        uniq_fp: set[str] = set()
        for s in range(180):
            tf = make_broad_code(s, split="train", family=fam_id)
            uniq_c.add(str(tf.private_key["canonical_key"]))
            uniq_fp.add(normalize_fingerprint(tf.prompt_turns[0].content))
            if s < 20:
                fn_name = str(tf.private_key["function_name"])
                ns_g = {}
                ns_w = {}
                exec(str(tf.private_key["golden_solution"]), ns_g)  # noqa: S102
                exec(str(tf.private_key["wrong_mutation"]), ns_w)  # noqa: S102
                g_fn = ns_g[fn_name]
                w_fn = ns_w[fn_name]
                assert callable(g_fn)
                assert callable(w_fn)
                diffs = 0
                for case in cast("list[dict[str, object]]", tf.private_key["cases"]):
                    args = cast("list[object]", case["args"])
                    exp = case["expected"]
                    assert g_fn(*args) == exp
                    if w_fn(*args) != exp:
                        diffs += 1
                assert diffs >= 1
        assert len(uniq_c) >= 165, f"Family {fam_id} yielded only {len(uniq_c)} unique train contracts"
        assert len(uniq_fp) >= 165, f"Family {fam_id} yielded only {len(uniq_fp)} unique train prompts"
    with pytest.raises(ValueError, match="Broad code family"):
        _ = make_broad_code(0, split="train", family=18)

    # 2. `make_contract_code`: all 15 families & 3 styles, high prose/docstring/examples cardinality, 100% exec pass!
    seen_fams: set[str] = set()
    style_counts: dict[str, int] = {}
    for s in range(300):
        ct = make_contract_code(s, split="train")
        assert ct.domain == "code"
        assert ct.private_key["code_kind"] == "contract"
        assert ct.reference_conversation is not None
        asst = ct.reference_conversation.turns[-1]
        assert asst.think is None
        assert asst.content.startswith("```python\n")
        assert asst.content.endswith("```")
        assert asst.content.count("```") == 2
        g_src = str(ct.private_key["golden_solution"])
        assert "Example usage" not in g_src
        assert "\nprint(" not in g_src
        assert "\nassert " not in g_src
        seen_fams.add(str(ct.private_key["family"]))
        st = str(ct.private_key["style"])
        style_counts[st] = style_counts.get(st, 0) + 1
        if st == "docstring":
            assert ">>> " in ct.prompt_turns[0].content
        elif st == "examples":
            assert "assert " in ct.prompt_turns[0].content
        ns: dict[str, object] = {}
        exec(g_src, ns)  # noqa: S102
        fn = ns[str(ct.private_key["function_name"])]
        assert callable(fn)
        for case in cast("list[dict[str, object]]", ct.private_key["cases"]):
            args = cast("list[object]", case["args"])
            assert fn(*args) == case["expected"], f"Failed case {case} on {ct.task_id}"
    assert len(seen_fams) == 15
    assert "stack_bracket_depth" in seen_fams
    assert set(style_counts) == {"prose", "docstring", "examples"}
    assert style_counts["prose"] >= 85
    assert style_counts["docstring"] >= 60
    assert style_counts["examples"] >= 60

    for style_name in ("prose", "docstring", "examples"):
        style_fps = {
            normalize_fingerprint(make_contract_code(s, style=style_name, split="train").prompt_turns[0].content)
            for s in range(250)
        }
        assert len(style_fps) >= 240, f"Contract style {style_name} yielded only {len(style_fps)}/250 unique prompts"

    cc_tr = {str(make_contract_code(i, split="train").private_key["canonical_key"]) for i in range(60)}
    cc_dv = {str(make_contract_code(i, split="dev").private_key["canonical_key"]) for i in range(30)}
    assert cc_tr.isdisjoint(cc_dv)
    with pytest.raises(ValueError, match="Unsupported contract code style"):
        _ = make_contract_code(0, style="yaml")  # pyright: ignore[reportArgumentType]
