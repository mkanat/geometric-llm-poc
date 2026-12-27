"""Tests for deterministic Math, Tools, Grounding, and Code hidden-case verifiers (`POST_TRAINING.md` §4)."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, cast

import pytest

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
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
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue, ParsedAssistantTurn
    from aro.train.posttrain_rewards import RewardOutcome

_PRIMITIVE_OPS: tuple[Literal["mul", "add_sub", "div_reduce", "compare"], ...] = (
    "mul",
    "add_sub",
    "div_reduce",
    "compare",
)
_CONTRACT_STYLES: tuple[Literal["prose", "docstring", "examples"], ...] = ("prose", "docstring", "examples")


def _tiny_tok() -> tuple[Tokenizer, list[bytes]]:
    tok = train_tiny_tokenizer(
        ['{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":3,"ok":true}}'], vocab_size=320
    )
    bt = [tok.decode([i], skip_special_tokens=False).encode("utf-8") for i in range(tok.get_vocab_size())]
    return tok, bt


def _assistant_token_count(tok: Tokenizer, conv: ChatConversation) -> int:
    rec = render_training_record(tok, conv)
    return sum(end - start for start, end in rec.assistant_spans)


def _assert_rejected(res: RewardOutcome, reason: str) -> None:
    assert not res.passed
    assert res.reward == pytest.approx(0.0)
    assert res.failure_reason == reason


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (r"Work: \boxed{3/2}", "1.5"),
        (r"\boxed{\frac{6}{4}}", "3/2"),
        (r"\boxed{2/\frac{1}{2}}", "4"),
        (r"\boxed{\frac{\frac{1}{2}}{ 2 }}", "1/4"),
        (r"\boxed{\frac{1}{\frac{1}{2}}}", "2"),
        (r"\boxed{1,200}", "1200"),
        (r"Final Answer: (x + 1)^2", "x^2 + 2x + 1"),
        (r"\boxed{2(x - 1) - x + 2}", "x"),
        (r"\boxed{-(-3 + 1)}", "+2"),
        (r"\boxed{{3, 1, 2}}", "{1, 2, 3}"),
        (r"\boxed{{}}", "{}"),
        (r"Final Answer: \boxed{4}", "4"),
        (r"\boxed{4}.", "4"),
        (r"$\boxed{4}$!", "4"),
        # Balanced outer delimiters strip cleanly.
        (r"\boxed{$12$}", "12"),
        (r"\boxed{$$12$$}", "12"),
        (r"\boxed{\(12\)}", "12"),
        (r"\boxed{12 }", "12"),
    ],
)
def test_verify_math_accepts_exactly_equal_answers(candidate: str, expected: str) -> None:
    res = verify_math(candidate, expected)
    assert res.passed
    assert res.reward == pytest.approx(1.0)


def test_verify_math_reward_includes_requested_think_bonus() -> None:
    assert verify_math(r"\boxed{42}", "42", require_think=True, valid_think=False).reward == pytest.approx(0.95)
    assert verify_math(r"\boxed{42}", "42", require_think=True, valid_think=True).reward == pytest.approx(1.0)
    _assert_rejected(verify_math(r"\boxed{41}", "42", require_think=True, valid_think=True), "wrong_answer")


@pytest.mark.parametrize(
    ("candidate", "expected", "reason"),
    [
        (r"\boxed{4} \boxed{", "4", "unclosed_boxed"),
        ("Final Answer: 5\n\\boxed{4}", "4", "conflicting_final_answers"),
        (r"Final answer: 99 or \boxed{12}", "12", "conflicting_final_answers"),
        ("Final Answer: 4\nFinal Answer: 5", "4", "multiple_final_answers"),
        ("Answer: 12\nActually 13", "12", "trailing_text_after_final_answer"),
        (r"\boxed{4} is wrong. It should be 5.", "4", "trailing_text_after_boxed"),
        (r"\boxed{12}. Final answer: 13", "12", "trailing_text_after_boxed"),
        (r"\boxed{12}\boxed{12}", "12", "multiple_boxed_answers"),
        (r"\boxed{1} and \boxed{2}", "1", "multiple_boxed_answers"),
        ("no answer here", "1", "missing_final_answer"),
        ("nonanswer: 12", "12", "missing_final_answer"),
        (r"\boxed{3.1416}", "3.14159", "wrong_answer"),
        (r"\boxed{y + 1}", "x + 1", "wrong_answer"),
        (r"\boxed{1}", "{1}", "answer_kind_mismatch"),
        (r"\boxed{1 2}", "12", "adjacent_numbers_without_operator"),
        (r"\boxed{1,2}", "12", "invalid_numeric_grouping"),
        (r"\boxed{1,2345}", "12345", "invalid_numeric_grouping"),
        (r"\boxed{1,a}", "1", "invalid_numeric_grouping"),
        (r"\boxed{1$2}", "12", "invalid_embedded_math_delimiter"),
        (r"\boxed{\frac{1}{2}", "1/2", "unclosed_boxed"),
        (r"\boxed{\frac{1}{2", "1/2", "unclosed_boxed"),
        (r"\boxed{\frac 1 2}", "1/2", "malformed_frac"),
        (r"\boxed{\frac{1}2}", "1/2", "malformed_frac"),
        (r"\boxed{" + r"\frac{1}{" * 17 + "1" + "}" * 17 + "}", "1", "frac_nesting_exceeded"),
        (r"\boxed{((10^8)^8)^8}", "1", "rational_magnitude_exceeded"),
        (r"\boxed{x^5 * x^5}", "1", "polynomial_degree_exceeded"),
        (r"\boxed{10^99}", "1", "exponent_out_of_bounds"),
        (r"\boxed{x^9}", "1", "exponent_out_of_bounds"),
        (r"\boxed{2^(1/2)}", "1", "non_integer_exponent"),
        (r"\boxed{1/0}", "1", "invalid_division"),
        (r"\boxed{1/x}", "1", "invalid_division"),
        (r"\boxed{x + y}", "1", "multivariate_unsupported"),
        (r"\boxed{__import__('os').system('echo hi')}", "1", "invalid_math_token"),
        (r"\boxed{(1 + 2}", "1", "unclosed_paren"),
        (r"\boxed{1 + 2)}", "1", "trailing_math_tokens"),
        (r"\boxed{1 +}", "1", "unexpected_eof"),
        (r"\boxed{*}", "1", "unexpected_math_atom"),
        (r"\boxed{ }", "1", "expr_length_invalid"),
        (r"\boxed{12345678901234567890123456789012345}", "1", "integer_magnitude_exceeded"),
        (r"\boxed{" + "+".join(["1"] * 40) + "}", "1", "expr_token_cap_exceeded"),
    ],
)
def test_verify_math_rejects_ambiguous_malformed_or_unbounded_answers(
    candidate: str, expected: str, reason: str
) -> None:
    _assert_rejected(verify_math(candidate, expected), reason)


@pytest.mark.parametrize(
    ("candidate", "expected", "answer_format", "reason"),
    [
        (r"\boxed{71/30}", "71/30", "reduced_rational", None),
        (r"\boxed{\frac{71}{30}}", "71/30", "reduced_rational", None),
        (r"\boxed{-\frac{3}{4}}", "-3/4", "reduced_rational", None),
        (r"\boxed{12}", "12", "integer", None),
        (r"\boxed{6/5 + 7/6}", "71/30", "reduced_rational", "unsolved_rational_answer"),
        (r"\boxed{\frac{1}{2} + 1}", "3/2", "reduced_rational", "unsolved_rational_answer"),
        (r"\boxed{\frac{a}{2}}", "1/2", "reduced_rational", "unsolved_rational_answer"),
        (r"\boxed{3/0}", "3/2", "reduced_rational", "unsolved_rational_answer"),
        (r"\boxed{142/60}", "71/30", "reduced_rational", "unreduced_rational_answer"),
        (r"\boxed{\frac{6}{4}}", "3/2", "reduced_rational", "unreduced_rational_answer"),
        # A wrong value is reported before a missing reduction.
        (r"\boxed{18/42}", "67/42", "reduced_rational", "wrong_answer"),
        (r"\boxed{\frac{1}{2}", "1/2", "reduced_rational", "unclosed_boxed"),
        (r"\boxed{1,2}", "12", "integer", "invalid_numeric_grouping"),
        (r"\boxed{1$2}", "12", "integer", "invalid_embedded_math_delimiter"),
        (r"\boxed{6 + 6}", "12", "integer", "unsolved_integer_answer"),
        # Python refuses to parse integers of more than 4,300 digits.
        (rf"\boxed{{{'9' * 4301}/2}}", "1/2", "reduced_rational", "integer_magnitude_exceeded"),
        (rf"\boxed{{\frac{{{'9' * 4301}}}{{2}}}}", "1/2", "reduced_rational", "integer_magnitude_exceeded"),
        (rf"\boxed{{{'9' * 4301}}}", "1", "integer", "integer_magnitude_exceeded"),
    ],
)
def test_verify_math_enforces_required_answer_format(
    candidate: str, expected: str, answer_format: Literal["integer", "reduced_rational"], reason: str | None
) -> None:
    res = verify_math(candidate, expected, answer_format=answer_format)
    if reason is None:
        assert res.passed
    else:
        _assert_rejected(res, reason)


def test_strict_json_equal_distinguishes_json_types() -> None:
    assert strict_json_equal({"a": [1, "x", None], "b": 1.5}, {"b": 1.5, "a": [1, "x", None]})
    assert not strict_json_equal(a=True, b=1)
    assert not strict_json_equal(1, 1.0)
    assert not strict_json_equal([1, 2], [2, 1])
    assert not strict_json_equal([1], [1, 2])
    assert not strict_json_equal({"a": {"b": 1}}, {"a": {"b": True}})
    assert not strict_json_equal({"a": 1}, {"a": 1, "b": 2})


_LOOKUP = ToolDeclaration(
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


def _call(js: str) -> ParsedAssistantTurn:
    tok, bt = _tiny_tok()
    ids = [TOOL_CALL_OPEN_ID, *tok.encode(js, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID]
    return parse_assistant_turn_ids(ids, bt)


def _text(text: str) -> ParsedAssistantTurn:
    tok, bt = _tiny_tok()
    return parse_assistant_turn_ids([*tok.encode(text, add_special_tokens=False).ids, IM_END_ID], bt)


def test_verify_tool_turn_accepts_matching_call() -> None:
    arguments: dict[str, JsonValue] = {
        "sku": "SKU-1", "qty": 3, "rate": 1.5, "ok": True, "tags": [], "meta": {}, "any_field": None
    }
    call = _call(json.dumps({"id": "c0", "name": "lookup", "arguments": arguments}))
    assert verify_tool_turn(
        call, [_LOOKUP], prior_call_ids=frozenset({"c1"}), expected_calls=[("lookup", arguments)]
    ).passed


@pytest.mark.parametrize(
    ("name", "arguments", "reason"),
    [
        ("lookup", {"sku": "SKU-1", "qty": True}, "wrong_arg_type:qty"),
        ("lookup", {"sku": 7, "qty": 1}, "wrong_arg_type:sku"),
        ("lookup", {"sku": "SKU-1", "qty": 1, "rate": "1.5"}, "wrong_arg_type:rate"),
        ("lookup", {"sku": "SKU-1", "qty": 1, "ok": 1}, "wrong_arg_type:ok"),
        ("lookup", {"sku": "SKU-1", "qty": 1, "tags": {}}, "wrong_arg_type:tags"),
        ("lookup", {"sku": "SKU-1", "qty": 1, "meta": []}, "wrong_arg_type:meta"),
        ("lookup", {"sku": "SKU-1"}, "missing_required_arg:qty"),
        ("lookup", {"sku": "SKU-1", "qty": 1, "z": 2}, "extra_arg:z"),
        ("ghost", {}, "undeclared_tool:ghost"),
    ],
)
def test_verify_tool_turn_rejects_schema_violations(name: str, arguments: dict[str, JsonValue], reason: str) -> None:
    """The call equals the expected call, so only the declared schema can reject it."""
    call = _call(json.dumps({"id": "c0", "name": name, "arguments": arguments}))
    _assert_rejected(verify_tool_turn(call, [_LOOKUP], expected_calls=[(name, arguments)]), reason)


def test_verify_tool_turn_rejects_unexpected_or_reused_calls() -> None:
    call = _call('{"id":"c0","name":"lookup","arguments":{"sku":"SKU-1","qty":2}}')
    same: tuple[str, dict[str, JsonValue]] = ("lookup", {"sku": "SKU-1", "qty": 2})
    assert verify_tool_turn(call, [_LOOKUP], expected_calls=[same]).passed
    _assert_rejected(
        verify_tool_turn(call, [_LOOKUP], prior_call_ids=frozenset({"c0"}), expected_calls=[same]), "reused_call_id"
    )
    _assert_rejected(
        verify_tool_turn(call, [_LOOKUP], expected_calls=[("lookup", {"sku": "SKU-1", "qty": 1})]), "call_mismatch"
    )
    _assert_rejected(verify_tool_turn(call, [_LOOKUP], expected_calls=[]), "wrong_call_count")
    _assert_rejected(verify_tool_turn(call, [_LOOKUP], expected_calls=[same, same]), "wrong_call_count")
    _assert_rejected(verify_tool_turn(call, [_LOOKUP]), "expected_final_answer")


def test_verify_tool_turn_checks_final_answer_and_transitions() -> None:
    _, bt = _tiny_tok()
    _assert_rejected(verify_tool_turn(parse_assistant_turn_ids([EOD_ID], bt), [_LOOKUP]), "bad_stop:eod_error")

    txt = _text("Clarification needed.")
    assert verify_tool_turn(txt, [_LOOKUP]).passed
    _assert_rejected(verify_tool_turn(txt, [_LOOKUP], expected_final_json={"total_cost": 100}), "invalid_final_json")

    fin = _text('{"total_cost":100,"within_budget":true}')
    final_json: dict[str, JsonValue] = {"total_cost": 100, "within_budget": True}
    assert verify_tool_turn(
        fin,
        [_LOOKUP],
        expected_final_json=final_json,
        required_transitions=["lookup", "quote"],
        completed_transitions=["lookup", "quote"],
    ).passed
    for bad_transitions in (["lookup"], ["quote", "lookup"], ["extra", "lookup", "quote"]):
        tr_res = verify_tool_turn(
            fin,
            [_LOOKUP],
            expected_final_json=final_json,
            required_transitions=["lookup", "quote"],
            completed_transitions=bad_transitions,
        )
        _assert_rejected(tr_res, f"transition_sequence_mismatch:{bad_transitions}")
    _assert_rejected(
        verify_tool_turn(fin, [_LOOKUP], expected_final_json={"total_cost": 99, "within_budget": True}),
        "final_json_mismatch",
    )


@pytest.mark.parametrize(
    ("text", "answer", "evidence_ids", "reason"),
    [
        ('{"answer": 42, "evidence_ids": ["DOC-01", "DOC-03"]}', 42, ["DOC-03", "DOC-01"], None),
        ('{"answer": 42, "answer": 42, "evidence_ids": []}', 42, [], "invalid_grounded_json"),
        ("[]", 42, [], "invalid_grounded_json"),
        ('{"a":' * 40 + "1" + "}" * 40, 1, [], "invalid_grounded_json"),
        ('{"answer": "\\ud800", "evidence_ids": []}', "x", [], "invalid_grounded_json"),
        ('{"answer": 42, "evidence_ids": [], "extra": 1}', 42, [], "invalid_grounded_keys"),
        ('{"answer": 42, "evidence_ids": [1]}', 42, [], "invalid_evidence_ids_type"),
        ('{"answer": 42, "evidence_ids": ["DOC-01", "DOC-01"]}', 42, ["DOC-01"], "duplicate_evidence_ids"),
        ('{"answer": true, "evidence_ids": ["DOC-01"]}', 1, ["DOC-01"], "wrong_grounded_answer"),
        ('{"answer": 42, "evidence_ids": ["DOC-02"]}', 42, ["DOC-01"], "wrong_evidence_set"),
        ('{"answer": 42, "evidence_ids": ["DOC-01", "DOC-02"]}', 42, ["DOC-01"], "wrong_evidence_set"),
    ],
)
def test_verify_grounded_requires_exact_answer_and_evidence(
    text: str, answer: JsonValue, evidence_ids: list[str], reason: str | None
) -> None:
    res = verify_grounded(text, expected_answer=answer, expected_evidence_ids=evidence_ids)
    if reason is None:
        assert res.passed
    else:
        _assert_rejected(res, reason)


def test_verify_grounded_abstention_requires_marker_and_no_evidence() -> None:
    def _abstain(text: str) -> RewardOutcome:
        return verify_grounded(
            text, expected_answer="INSUFFICIENT_EVIDENCE", expected_evidence_ids=[], insufficient=True
        )

    assert _abstain('{"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": []}').passed
    _assert_rejected(_abstain('{"answer": 42, "evidence_ids": []}'), "failed_abstention")
    _assert_rejected(_abstain('{"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": ["DOC-01"]}'), "failed_abstention")


def test_compare_cases_is_strict_about_count_and_types() -> None:
    assert compare_cases([1, [2, 3], {"a": True}], [1, [2, 3], {"a": True}]).passed
    _assert_rejected(compare_cases([1], [1, 2]), "case_count_mismatch")
    _assert_rejected(compare_cases([0, 1], [0, True]), "case_mismatch:1")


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
    _assert_rejected(bad_verdict, "failed_abstention")


# ---------------------------------------------------------------------------
# SFT v5 Part 2 §2 tests: base-10 arithmetic renderer + expanded generators
# ---------------------------------------------------------------------------


def _eval_arith_expr(expr: str) -> object:
    """Safely evaluate one pure integer/rational/gcd arithmetic expression via AST."""
    import ast  # noqa: PLC0415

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


def test_base10_arithmetic_trace_renderers_zero_false_equalities() -> None:  # noqa: PLR0914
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

    div_cases = [(0, 5), (3, 7), (368, 16), (522, 18), (-28, 14), (28, -14), (-28, -14), (103, 5), (999, 17), (-31, 7)]
    for dv, ds in div_cases:
        tr = render_div_steps(dv, ds)
        assert _assert_trace_equalities_valid(tr) >= 2
        # The quotient truncates toward zero, so the remainder takes the dividend's sign.
        quotient = math.trunc(Fraction(dv, ds))
        remainder = dv - ds * quotient
        signed_q, signed_r = (f"({v})" if v < 0 else str(v) for v in (quotient, remainder))
        assert f"(check: {ds} * {signed_q} + {signed_r} = {dv})" in tr

    for ga, gb in ((67, 42), (48, 18)):
        gcd_tr = render_gcd_steps(ga, gb)
        assert _assert_trace_equalities_valid(gcd_tr) >= 1
        assert f"= {math.gcd(ga, gb)}" in gcd_tr

    for num, den in ((244, 60), (180, 60), (67, 42)):
        r_tr = render_reduce_fraction_steps(num, den)
        assert _assert_trace_equalities_valid(r_tr) >= 1
        frac = Fraction(num, den)
        conclusion = f"{num}/{den} = {frac}" if frac.denominator != den else f"{num}/{den} is already reduced."
        assert r_tr.splitlines()[-1] == conclusion

    cmp_cases = [(520, 520), (521, 520), (520, 521), (99, 100), (1000, 999), (-5, 3), (3, -5), (-10, -2), (-15, -12), (-12, -15)]
    for a, b in cmp_cases:
        c_tr = render_cmp_steps(a, b)
        assert _assert_trace_equalities_valid(c_tr) >= 2
        rel = "==" if a == b else ("<" if a < b else ">")
        assert f"{a} {rel} {b}" in c_tr
        assert f"({a} <= {b} is {'true' if a <= b else 'false'})" in c_tr


@pytest.fixture(scope="module")
def domain_tok() -> Tokenizer:
    """Train a tokenizer on the generated domains, so reference turns get realistic token counts."""
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_math,
        make_primitive_math,
        make_tool_world,
        make_tool_world_reference_conversation,
        make_word_problem,
    )

    bpe_samples: list[str] = []
    for s in range(40):
        pm_s = make_primitive_math(s, op=_PRIMITIVE_OPS[s % 4], split="train").reference_conversation
        wp_s = make_word_problem(s, split="train", difficulty=("c1", "c2", "c3")[s % 3]).reference_conversation
        if pm_s is not None:
            bpe_samples.append(pm_s.turns[-1].content)
        if wp_s is not None:
            bpe_samples.append(wp_s.turns[-1].content)
        for lvl in (1, 2, 3):
            mt_s = make_math(s, level=lvl, request_think=(s % 4 == 0), split="train").reference_conversation
            if mt_s is not None:
                trn = mt_s.turns[-1]
                bpe_samples.append((trn.think or "") + "\n" + trn.content)
    for s in range(15):
        tw_s = make_tool_world_reference_conversation(make_tool_world(s, turns=4 + (s % 5), split="train"))
        for trn in tw_s.turns:
            bpe_samples.append((trn.think or "") + "\n" + trn.content)
    return train_tiny_tokenizer(bpe_samples, vocab_size=1024, min_frequency=2)


def test_primitive_math_traces_reach_verified_answers_within_token_cap(domain_tok: Tokenizer) -> None:
    from aro.data.posttrain_tasks import make_primitive_math  # noqa: PLC0415

    for s in range(160):
        op_name = _PRIMITIVE_OPS[s % 4]
        t = make_primitive_math(s, op=op_name, split="train")
        assert t.domain == "math"
        assert t.reference_conversation is not None
        assert _assistant_token_count(domain_tok, t.reference_conversation) <= t.max_new_tokens
        asst = t.reference_conversation.turns[-1]
        assert asst.think is None
        assert t.private_key["primitive_op"] == op_name
        assert _assert_trace_equalities_valid(asst.content) >= 1
        exp = str(t.private_key["expected_answer"])
        if op_name == "compare":
            assert f"\\boxed{{{exp}}}" in asst.content
        else:
            fmt = cast("Literal['integer', 'reduced_rational']", t.private_key["answer_format"])
            assert verify_math(asst.content, exp, answer_format=fmt).passed
    tr_keys = {str(make_primitive_math(i, op=_PRIMITIVE_OPS[i % 4], split="train").private_key["canonical_key"]) for i in range(80)}
    dv_keys = {str(make_primitive_math(i, op=_PRIMITIVE_OPS[i % 4], split="dev").private_key["canonical_key"]) for i in range(40)}
    lk_keys = {str(make_primitive_math(i, op=_PRIMITIVE_OPS[i % 4], split="locked").private_key["canonical_key"]) for i in range(40)}
    assert tr_keys.isdisjoint(dv_keys)
    assert tr_keys.isdisjoint(lk_keys)
    assert dv_keys.isdisjoint(lk_keys)


def test_word_problem_traces_reach_verified_answers_within_token_cap(domain_tok: Tokenizer) -> None:
    from aro.data.posttrain_tasks import make_word_problem  # noqa: PLC0415

    for s in range(360):
        diff = ("c1", "c2", "c3")[s % 3]
        wp = make_word_problem(s, split="train", difficulty=diff)
        assert wp.reference_conversation is not None
        if s < 120:
            assert _assistant_token_count(domain_tok, wp.reference_conversation) <= wp.max_new_tokens
        asst = wp.reference_conversation.turns[-1]
        assert asst.think is None
        exp = str(wp.private_key["expected_answer"])
        assert verify_math(asst.content, exp, answer_format="integer").passed
        assert _assert_trace_equalities_valid(asst.content) >= 2
    wp_tr = {str(make_word_problem(i, split="train").private_key["canonical_key"]) for i in range(80)}
    wp_dv = {str(make_word_problem(i, split="dev").private_key["canonical_key"]) for i in range(40)}
    wp_lk = {str(make_word_problem(i, split="locked").private_key["canonical_key"]) for i in range(40)}
    assert wp_tr.isdisjoint(wp_dv)
    assert wp_tr.isdisjoint(wp_lk)
    assert wp_dv.isdisjoint(wp_lk)


def test_math_traces_reach_verified_answers_within_token_cap(domain_tok: Tokenizer) -> None:
    from aro.data.posttrain_tasks import make_math  # noqa: PLC0415

    for lvl in (1, 2, 3):
        for s in range(15):
            mt = make_math(s, level=lvl, request_think=(s % 4 == 0), split="train")
            assert mt.reference_conversation is not None
            assert _assistant_token_count(domain_tok, mt.reference_conversation) <= mt.max_new_tokens
            turn = mt.reference_conversation.turns[-1]
            trace_text = turn.think if turn.think is not None else turn.content
            assert _assert_trace_equalities_valid(trace_text) >= 2
            fmt = cast("Literal['integer', 'reduced_rational']", mt.private_key["answer_format"])
            assert verify_math(turn.content, str(mt.private_key["expected_answer"]), answer_format=fmt).passed


def test_grounded_reference_answers_verify_within_token_cap(domain_tok: Tokenizer) -> None:
    from aro.data.posttrain_tasks import make_grounded  # noqa: PLC0415

    for var in ("normal", "swapped", "reordered", "missing"):
        gt = make_grounded(12, domain_tok, 384, variant=var, split="train")
        assert gt.reference_conversation is not None
        assert _assistant_token_count(domain_tok, gt.reference_conversation) <= gt.max_new_tokens
        g_turn = gt.reference_conversation.turns[-1]
        assert g_turn.think is not None
        assert g_turn.think.strip()
        assert gt.private_key["insufficient"] is (var == "missing")
        if var != "missing":
            assert _assert_trace_equalities_valid(g_turn.think) >= 1
        assert verify_grounded(
            g_turn.content,
            expected_answer=gt.private_key["answer"],
            expected_evidence_ids=cast("list[str]", gt.private_key["evidence_ids"]),
            insufficient=bool(gt.private_key["insufficient"]),
        ).passed


def test_tool_world_references_reach_expected_totals_within_token_cap(domain_tok: Tokenizer) -> None:
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_tool_world,
        make_tool_world_reference_conversation,
    )

    margins_seen: set[int] = set()
    for s in range(120):
        turns_n = 4 + (s % 5)
        w = make_tool_world(s, turns=turns_n, split="train")
        margin = w.budget_limit - w.expected_final_total
        assert w.within_budget is (margin >= 0)
        if margin in {-1, 0, 1}:
            margins_seen.add(margin)
        if s < 25:
            conv = make_tool_world_reference_conversation(w)
            assert _assistant_token_count(domain_tok, conv) <= w.to_task().max_new_tokens
            fin = conv.turns[-1]
            assert fin.think is not None
            assert _assert_trace_equalities_valid(fin.think) >= 5
            fin_obj = cast("dict[str, object]", json.loads(fin.content))
            assert fin_obj["total_cost"] == w.expected_final_total
            assert fin_obj["within_budget"] is w.within_budget
    assert margins_seen == {-1, 0, 1}


def test_compositional_chat_references_verify_and_splits_are_disjoint() -> None:  # noqa: PLR0914
    """Train KV chat covers bare and headed formats of 2-6 fields and holds out the dev field tuple."""
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_compositional_chat,
        verify_compositional_chat,
    )

    kv_bare = 0
    kv_headed = 0
    kv_lengths: set[int] = set()
    kv_standalone_stat = 0
    kv_attached_stat = 0
    train_chat_keys: set[str] = set()
    for s in range(400):
        t = make_compositional_chat(s, split="train")
        assert t.reference_conversation is not None
        golden = t.reference_conversation.turns[-1].content
        assert verify_compositional_chat(t, golden) == (True, None)
        train_chat_keys.add(str(t.private_key["canonical_key"]))
        c = cast("dict[str, object]", t.private_key["constraints"])
        if c.get("list_kind") == "kv":
            keys = [str(k) for k in cast("list[object]", c["kv_keys"])]
            assert tuple(keys) != ("Subject", "Owner", "Zone", "Status")
            kv_lengths.add(len(keys))
            first_line = golden.splitlines()[0]
            if first_line.startswith(f"{keys[0]}:"):
                kv_bare += 1
            else:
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

    # Dev and locked goldens self-verify cleanly and are split-disjoint from train and each other.
    dev_chat_keys: set[str] = set()
    locked_chat_keys: set[str] = set()
    for s in range(80):
        td = make_compositional_chat(s, split="dev")
        assert td.reference_conversation is not None
        assert verify_compositional_chat(td, td.reference_conversation.turns[-1].content) == (True, None)
        dev_chat_keys.add(str(td.private_key["canonical_key"]))

        tl = make_compositional_chat(s, split="locked")
        assert tl.reference_conversation is not None
        assert verify_compositional_chat(tl, tl.reference_conversation.turns[-1].content) == (True, None)
        locked_chat_keys.add(str(tl.private_key["canonical_key"]))
    assert train_chat_keys.isdisjoint(dev_chat_keys)
    assert train_chat_keys.isdisjoint(locked_chat_keys)
    assert dev_chat_keys.isdisjoint(locked_chat_keys)


def test_verified_if_references_pass_ifeval_checks_and_splits_are_disjoint() -> None:  # noqa: PLR0914
    """Every category's references pass the IFEval verifier, with high prompt cardinality."""
    from aro.data.ifeval_verifier import check_ifeval_instruction  # noqa: PLC0415
    from aro.data.posttrain_data import normalize_fingerprint  # noqa: PLC0415
    from aro.data.posttrain_tasks import make_verified_if  # noqa: PLC0415
    from aro.train.posttrain_public_eval import score_ifeval_item  # noqa: PLC0415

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

    # Split disjointness.
    vif_tr = {str(make_verified_if(i, category=all_cats[i % 6], split="train").private_key["canonical_key"]) for i in range(60)}
    vif_dv = {str(make_verified_if(i, category=all_cats[i % 6], split="dev").private_key["canonical_key"]) for i in range(30)}
    assert vif_tr.isdisjoint(vif_dv)


def test_broad_code_families_separate_golden_from_mutated_solutions() -> None:
    """All 18 train families have high cardinality, passing golden solutions, and failing mutations."""
    from aro.data.posttrain_data import normalize_fingerprint  # noqa: PLC0415
    from aro.data.posttrain_tasks import make_broad_code  # noqa: PLC0415

    for fam_id in range(18):
        uniq_c: set[str] = set()
        uniq_fp: set[str] = set()
        for s in range(180):
            tf = make_broad_code(s, split="train", family=fam_id)
            uniq_c.add(str(tf.private_key["canonical_key"]))
            uniq_fp.add(normalize_fingerprint(tf.prompt_turns[0].content))
            if s < 20:
                fn_name = str(tf.private_key["function_name"])
                ns_g: dict[str, object] = {}
                ns_w: dict[str, object] = {}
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


def test_contract_code_golden_solutions_pass_and_splits_are_disjoint() -> None:
    from aro.data.posttrain_data import normalize_fingerprint  # noqa: PLC0415
    from aro.data.posttrain_tasks import make_contract_code  # noqa: PLC0415

    for s in range(300):
        ct = make_contract_code(s, style=_CONTRACT_STYLES[s % 3], split="train")
        assert ct.domain == "code"
        assert ct.reference_conversation is not None
        asst = ct.reference_conversation.turns[-1]
        assert asst.think is None
        assert asst.content.startswith("```python\n")
        assert asst.content.endswith("```")
        assert asst.content.count("```") == 2
        g_src = str(ct.private_key["golden_solution"])
        assert "\nprint(" not in g_src
        assert "\nassert " not in g_src
        ns: dict[str, object] = {}
        exec(g_src, ns)  # noqa: S102
        fn = ns[str(ct.private_key["function_name"])]
        assert callable(fn)
        for case in cast("list[dict[str, object]]", ct.private_key["cases"]):
            args = cast("list[object]", case["args"])
            assert fn(*args) == case["expected"], f"Failed case {case} on {ct.task_id}"

    for style_name in _CONTRACT_STYLES:
        style_fps = {
            normalize_fingerprint(make_contract_code(s, style=style_name, split="train").prompt_turns[0].content)
            for s in range(250)
        }
        assert len(style_fps) >= 240, f"Contract style {style_name} yielded only {len(style_fps)}/250 unique prompts"

    cc_tr = {str(make_contract_code(i, style=_CONTRACT_STYLES[i % 3], split="train").private_key["canonical_key"]) for i in range(60)}
    cc_dv = {str(make_contract_code(i, style=_CONTRACT_STYLES[i % 3], split="dev").private_key["canonical_key"]) for i in range(30)}
    assert cc_tr.isdisjoint(cc_dv)
