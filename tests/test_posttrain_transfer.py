"""Panel contracts, adversarial grading and matched family comparisons."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    ChatTurn,
    ToolResponse,
    encode_literal,
    render_tool_continuation,
)
from aro.data.scaling_corpus import token_id_byte_table
from aro.train import posttrain_transfer as t
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from tokenizers import Tokenizer


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return train_tiny_tokenizer(["user assistant Answer Two Monday three"])


def _literal(tok: Tokenizer, answer: str) -> tuple[int, ...]:
    return (*encode_literal(tok, answer), IM_END_ID)


def _call(tok: Tokenizer, raw: str) -> tuple[int, ...]:
    return (TOOL_CALL_OPEN_ID, *encode_literal(tok, raw), TOOL_CALL_CLOSE_ID, IM_END_ID)


def test_hidden_observations_and_full_chain(tokenizer: Tokenizer) -> None:
    tok = tokenizer
    bt = token_id_byte_table(tok)
    case = t.TransferCase("a", "tools", "exact", "Monday", steps=(
        t.ExpectedCall("next", {"a": 1}, {"venue": "Two"}),
        t.ExpectedCall("day", {"venue": "Two"}, {"day": "Monday"}),
    ))
    a = _call(tok, '{"id":"foo","arguments":{"a":1},"name":"next"}')
    b = _call(tok, '{"name":"day","id":"bar","arguments":{"venue":"Two"}}')
    final = _literal(tok, "Monday")
    assert t.review_trace(tok, bt, case, [a, b, final]).state == "pass"
    assert t.review_trace(tok, bt, case, [a, final]).state == "fail"
    assert t.review_trace(tok, bt, case, [b]).state == "fail"
    assert t.review_trace(tok, bt, case, [a, b, a]).state == "fail"
    host = t.review_trace(tok, bt, case, [a])
    assert host.state == "continue"
    assert host.host_ids == render_tool_continuation(tok, ChatTurn("tool", tool_responses=(ToolResponse("foo", "next", {"venue": "Two"}),)))
    changed = replace(case, target="Tuesday", steps=(case.steps[0], replace(case.steps[1], observation={"day": "Tuesday"})))
    assert t.review_trace(tok, bt, changed, [a, b, final]).state == "fail"
    assert t.review_trace(tok, bt, changed, [a, b]).host_ids != t.review_trace(tok, bt, case, [a, b]).host_ids
    assert t.review_trace(tok, bt, changed, [a, b, _literal(tok, "Tuesday")]).state == "pass"
    for arg in ("true", "1.0", '"1"', '1,"a":1', '1,"b":1'):
        fail = t.review_trace(tok, bt, case, [_call(tok, '{"id":"foo","arguments":{"a":' + arg + '},"name":"next"}')])
        assert fail.state == "fail"
        assert not fail.host_ids
    with pytest.raises(ValueError, match="terminal"):
        _ = t.review_trace(tok, bt, case, [final, a])
    assert t.review_trace(tok, bt, replace(case, steps=()), [a]).state == "fail"


def test_incomplete_or_overlong_trace(tokenizer: Tokenizer) -> None:
    bt = token_id_byte_table(tokenizer)
    case = t.TransferCase("a", "combined", "exact", "abc")
    ok = _literal(tokenizer, "abc")
    for wrong in (ok[:-1], (*ok[:-1], EOD_ID), (*ok, IM_END_ID), (IM_END_ID,), _literal(tokenizer, "abc.")):
        assert t.review_trace(tokenizer, bt, case, [wrong]).state == "fail"
    assert t.review_trace(tokenizer, bt, case, [ok]).state == "pass"
    invalid: list[list[list[int]]] = [[], [[]], [[IM_END_ID] * (t.SINGLE_LIMIT + 1)], [[-1]], [[len(bt)]]]
    for actions in invalid:
        with pytest.raises(ValueError, match="Invalid"):
            _ = t.review_trace(tokenizer, bt, case, actions)


@pytest.mark.parametrize(("text", "success"), [
    ('{"k":"West","count":1}', True),
    ('{"count":1.0,"k":"West"}', True),
    ('{"count":true,"k":"West"}', False),
    ('{"count":1,"k":"West","k":"West"}', False),
    ('{"count":1,"k":"West","n":3}', False),
    ('{"count":1,"k":"west"}', False),
    ('{"count":1,"k":"West"} extra', False),
])
def test_json_contract(text: str, *, success: bool) -> None:
    case = t.TransferCase("a", "combined", "json", '{"count":1,"k":"West"}')
    assert (t.grade_text(case, text).state == "pass") is success


def test_math_needs_an_answer_and_blind_derivation() -> None:
    case = t.TransferCase("a", "math", "calculation", "unused", number=1234)
    for text in (r"\boxed{1234}", r"work \boxed{12}34", r"work \boxed{1,2,34}", r"x \boxed{0} \boxed{1234}"):
        assert t.grade_text(case, text).state == "fail"
    for text in (r"1233+1=1234. \boxed{1,234}", r"invalid derivation \boxed{1234.0}"):
        assert t.grade_text(case, text).state == "blind"


def test_python_only_routes_to_isolated_testing() -> None:
    case = t.TransferCase("p", "python", "python", "unused", signature="pair(xs, k)", checks=("assert pair([], 0)==0",))
    correct_form = "```python\ndef pair(xs, k):\n    return 0\n```"
    stage = t.grade_text(case, correct_form)
    assert stage.state == "python"
    assert stage.program == "def pair(xs, k):\n    return 0"
    for wrong in (
        correct_form * 2, correct_form + " text", correct_form.replace("xs, k", "k, xs"), correct_form.replace("pair", "other"),
        correct_form.replace("xs, k", "xs, *, k"), correct_form.replace(":", "bad"),
    ):
        assert t.grade_text(case, wrong).state == "fail"


def _models() -> tuple[t.TransferScores, t.TransferScores]:
    false = dict.fromkeys(t.transfer_ids(), False)
    return (t.TransferScores("a" * 64, "b" * 64, false), t.TransferScores("c" * 64, "b" * 64, false))


def test_stratified_bootstrap_and_family_cancellation() -> None:
    a, b = _models()
    improve = {k: k.endswith("a") for k in a.passed}
    regress = {k: k.endswith("b") for k in b.passed}
    matched = t.compare_transfer(replace(a, passed=improve), replace(b, passed=regress))
    assert matched.delta == matched.ci95_low == matched.ci95_high == 0
    assert not matched.eligible_on_transfer
    assert all(s.gains == s.losses == 128 and s.improved_families == s.worsened_families == 0 for s in matched.by_skill.values())
    partial = t.compare_transfer(replace(a, passed={**a.passed, next(iter(a.passed)): True}), b)
    assert partial.delta == pytest.approx(1 / 1536)
    assert partial.eligible_on_transfer
    assert partial.needs_confirmation
    better = t.compare_transfer(replace(a, passed=improve), b)
    assert better.eligible_on_transfer
    assert not better.needs_confirmation
    assert better.delta == better.ci95_low == better.ci95_high == pytest.approx(0.5)


def test_skill_regression_and_missing_rosters() -> None:
    a, b = _models()
    gains = {k: not k.startswith("transfer-python") for k in a.passed}
    losses = {k: k.startswith("transfer-python") and int(k[-4:-1]) < 3 for k in b.passed}
    report = t.compare_transfer(replace(a, passed=gains), replace(b, passed=losses))
    assert report.delta > 0
    assert not report.eligible_on_transfer
    assert report.by_skill["python"].delta == pytest.approx(-6 / 256)
    for invalid in (
        replace(a, passed={}), replace(a, passed={**a.passed, "extra": True}),
        replace(a, passed={**a.passed, next(iter(a.passed)): cast("bool", cast("object", 1))}),
        replace(a, protocol_sha256="c" * 64), replace(a, checkpoint_sha256=b.checkpoint_sha256),
    ):
        with pytest.raises(ValueError, match=r"protocol|verdicts"):
            _ = t.compare_transfer(invalid, b)


def test_readiness_counts_by_skill_and_difficulty() -> None:
    rows = [
        t.Readiness(f"ready-{s}-{i:03}a", s, "easy" if i < 136 else "hard", -1., -2., i % 2 == 0, (False, False, False, True))
        for s in t.SKILLS for i in range(128, 144)
    ]
    report = t.summarize_readiness(rows)
    assert report["math/hard"]["greedy"] == 4
    assert report["tools/easy"]["mixed"] == report["python/easy"]["ranked"] == 8
    for bad in (rows[1:], [*rows, rows[0]], [*rows[:-1], replace(rows[-1], samples=())]):
        with pytest.raises(ValueError, match="readiness"):
            _ = t.summarize_readiness(bad)
