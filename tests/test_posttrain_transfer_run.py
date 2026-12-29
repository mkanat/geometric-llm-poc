"""Ensure hidden observations, stop handling and independent replay survive batched inference."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, patch

import pytest

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    encode_literal,
)
from aro.data.scaling_corpus import token_id_byte_table
from aro.inference import ActionBatch
from aro.train import posttrain_transfer as t
from aro.train import posttrain_transfer_run as run
from aro.train.posttrain_sandbox import PythonScriptResult, SandboxInfraError
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tokenizers import Tokenizer

    from aro.inference import StaticInferenceSession

_STOP = 10**12


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return train_tiny_tokenizer(["day Monday Thursday answer user date foo next assistant"])


class _Canned:
    """Expose the exact prompt, budget and seed of each request to this test."""

    def __init__(self, outputs: list[tuple[int, ...]]) -> None:
        self.outputs: list[tuple[int, ...]] = outputs
        self.batches: list[tuple[tuple[int, ...], ...]] = []
        self.options: list[dict[str, object]] = []

    def sample_actions(self, prompts: Sequence[tuple[int, ...]], **kwargs: object) -> ActionBatch:
        self.batches.append(tuple(prompts))
        self.options.append(kwargs)
        actions = tuple(self.outputs.pop(0) for _ in prompts)
        return ActionBatch(tuple(prompts), actions, (), (), ())


def _answer(tok: Tokenizer, answer: str) -> tuple[int, ...]:
    return (*encode_literal(tok, answer), IM_END_ID)


def _tools() -> list[run.Item]:
    return [
        run.Item(
            t.TransferCase(f"transfer-tools-000{side}", "tools", "exact", day, steps=(
                t.ExpectedCall("next", {"a": 1}, {"day": day}),
            )), (EOD_ID, 120), {"split": "transfer" if side == "a" else "intervention"}, None,
        ) for side, day in zip("ac", ("Monday", "Thursday"), strict=True)
    ]


def _generate(canned: _Canned, tok: Tokenizer, items: list[run.Item], *, sampled: bool = False) -> list[run.Trajectory]:
    return run.generate(
        cast("StaticInferenceSession", cast("object", canned)), tok, token_id_byte_table(tok), items, sampled=sampled,
        stop=_STOP, on_batch=lambda _: None,
    )


def test_hidden_observations_and_replay(tok: Tokenizer) -> None:
    items = _tools()
    call = (TOOL_CALL_OPEN_ID, *encode_literal(tok, '{"id":"foo","arguments":{"a":1},"name":"next"}'),
            TOOL_CALL_CLOSE_ID, IM_END_ID)
    broker = _Canned([call, _answer(tok, "Monday"), _answer(tok, "Thursday")])
    trajectories = _generate(broker, tok, items)
    assert broker.batches[0] == (items[0].prefix,)
    assert len(broker.batches[1]) == 2
    assert broker.options[1]["max_new_tokens_per_prompt"] == [1024 - len(call)] * 2
    assert all(tr.actions[0] == call for tr in trajectories)
    assert trajectories[0].hosts[0] != trajectories[1].hosts[0]
    assert set(broker.batches[1]) == {items[0].prefix + call + tr.hosts[0] for tr in trajectories}
    table = token_id_byte_table(tok)
    records = {tr.item.case.case_id + "/0": tr.export(table) for tr in trajectories}
    body: run.Record = {
        "protocol_sha256": "p", "checkpoint_sha256": "c", "panel": "transfer",
        "results": records, "ranks": {}, "tests": {},
    }

    def replay() -> dict[str, bool | None]:
        panel = {i.case.case_id: i for i in items}
        return run.replay_results(tok, table, panel, body, digest="p", checkpoint="c", which="transfer")

    assert set(replay()) == set(records)
    records["transfer-tools-000c/0"]["hosts"] = ()
    with pytest.raises(ValueError, match="transcript"):
        _ = replay()


def test_no_earned_host_or_reference_leak(tok: Tokenizer) -> None:
    broker = _Canned([_answer(tok, "Monday")])
    a, b = _generate(broker, tok, _tools())
    assert a.hosts == b.hosts == [()]
    assert a.verdict.state == b.verdict.state == "fail"
    assert len(broker.batches) == 1
    with pytest.raises(ValueError, match="post-stop"):
        _ = _generate(_Canned([(IM_END_ID, 8)]), tok, _tools())
    with pytest.raises(ValueError, match="post-stop"):
        _ = _generate(_Canned([(33,)]), tok, _tools())
    with pytest.raises(TimeoutError):
        _ = run.generate(Mock(), tok, (), _tools(), sampled=False, stop=0, on_batch=lambda _: None)


def test_sampled_streams_matched_and_separate(tok: Tokenizer) -> None:
    broker = _Canned([(EOD_ID,)] * 8)
    first = _generate(broker, tok, _tools()[:1], sampled=True)
    second = _generate(broker, tok, _tools()[:1], sampled=True)
    assert [tr.sample for tr in first] == [1, 2, 3, 4]
    assert [tr.actions for tr in first] == [tr.actions for tr in second]
    assert broker.options[0] == broker.options[1]
    assert len(set(cast("list[int]", broker.options[0]["seeds"]))) == 4
    assert broker.options[0]["temperature"] == pytest.approx(1.0)
    assert broker.options[0]["top_k"] == 0


def test_repeat_and_require_completion_on_program(tok: Tokenizer) -> None:
    case = t.TransferCase("x", "python", "python", "x", signature="x(a)", checks=("assert x(0) == 0",))
    tr = run.Trajectory(run.Item(case, (EOD_ID,), {"split": "transfer"}, None), 0)
    tr.advance(tok, token_id_byte_table(tok), _answer(tok, "```python\ndef x(a):\n    return a\n```"))
    good = PythonScriptResult(ok=True, stdout="")
    bad = PythonScriptResult(ok=False, stdout="")
    with patch.object(run, "execute_python_script", return_value=good) as execute:
        result = run.verify_program(tr, Mock(), _STOP)
        assert result["runs"] == ["passed", "passed"]
        assert execute.call_count == 2
        assert execute.call_args.kwargs["require_completion"] is True
        assert "_candidate['x']" in execute.call_args.args[0]
    for pair in ((good, bad), (PythonScriptResult(ok=False, stdout="", infra_error=True), bad)):
        with patch.object(run, "execute_python_script", side_effect=pair), pytest.raises(SandboxInfraError):
            _ = run.verify_program(tr, Mock(), _STOP)


def test_missing_judgments_cannot_become_passes() -> None:
    with pytest.raises(ValueError, match="judgments"):
        _ = run.finalize({}, {}, {"a": None}, {})
    with pytest.raises(ValueError, match="judgments"):
        _ = run.finalize({}, {}, {"a": False}, {"a": True})
