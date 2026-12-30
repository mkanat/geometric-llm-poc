"""Regression tests for the paired retrieval controls and their denominators."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from tools.build_retrieval_panel import (
    ROOMS,
    WINDOW,
    Panel,
    Probe,
    at_distance,
    insert_book,
    qa_probe,
    shift_needle,
)
from tools.compare_retrieval import (
    depth_report,
    greedy_match,
    measure,
    paired_interval,
    render_report,
)
from tools.modal_context_eval import MATCHED, MODELS, WEIGHTS
from tools.modal_retrieval_eval import depth_parts, panel_digest, read_results, requests

if TYPE_CHECKING:
    from pathlib import Path

    from tools.modal_retrieval_eval import Output


def _case() -> Probe:
    return Probe(0, WINDOW + 1, [5] + [1] * WINDOW, [6] + [1] * WINDOW, [5, 7], [6, 8], "key")


def test_rolling_visibility_and_scored_positions() -> None:
    """Only the first token has exactly 2048 predecessors in the rolling control."""
    p = _case()
    panel = Panel((5, 6), [p], (7, 8))
    assert requests(panel) == [
        (0, [*p.prompt, 5, 7, 32], 3),
        (1, [*p.changed, 6, 8, 32], 3),
        (2, [1] * WINDOW + [5], 1),
    ]
    with pytest.raises(ValueError, match="leaks"):
        _ = replace(p, changed=[1, 6] + [1] * (WINDOW - 1))
    with pytest.raises(ValueError, match="Invalid retrieval pair"):
        _ = replace(p, other=[5, 8])
    inside = replace(p, distance=WINDOW, prompt=p.prompt[:-1], changed=p.changed[:-1])
    assert len(requests(replace(panel, probes=[inside]))) == 2


def test_whole_number_requires_correct_first_token_and_termination() -> None:
    """A correct suffix after a forced wrong first token cannot rescue a greedy failure."""
    assert greedy_match([5, 7, 32], [5, 7], (7, 8))
    assert not greedy_match([1, 7, 32], [5, 7], (7, 8))
    assert not greedy_match([5, 7, 8], [5, 7], (7, 8))
    assert not greedy_match([5, 7], [5, 7], (7, 8))
    assert greedy_match([5], [5], ())


def test_retrieval_causal_and_format_controls() -> None:
    """Score either answer against its opposite history and the identical recent tokens."""
    panel = Panel((5, 6), [_case()], (7, 8))
    outputs: list[Output] = [
        ([1, 7, 32], [-1.0, -5.0]),
        ([6, 8, 32], [-4.0, -0.5]),
        ([1], [-2.0, -3.0]),
    ]
    (obs,) = measure(panel, outputs)
    assert not obs.original
    assert obs.edited
    assert obs.both_formatted
    assert not obs.rolling_top
    assert obs.rolling_choice
    assert obs.benefit == pytest.approx(1.75)
    assert obs.causal == pytest.approx(3.75)
    outputs[0] = ([1, 7, 32], [-5.0, -1.0])
    assert not measure(panel, outputs)[0].both_formatted
    outputs[0] = ([1, 8, 32], [-1.0, -5.0])
    assert not measure(panel, outputs)[0].formatted
    with pytest.raises(ValueError, match="Extra"):
        _ = measure(panel, outputs * 2)


def test_room_probe_tracks_last_relevant_fact() -> None:
    """A later irrelevant fact cannot change the label. The control keeps the same word counts."""
    vocab = {s: i + 1 for i, s in enumerate((*ROOMS, "UNK"))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="UNK"))  # noqa: S106
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    rooms = tuple(vocab[s] for s in ROOMS)
    base = {
        "input": "John went to the garden. John moved to the kitchen. Mary moved to the office.",
        "question": "Where is John? ",
        "target": "kitchen",
    }
    item = {**base, "input": base["input"] + " Background mentions a garden."}
    p = qa_probe(tok, base, item, rooms, 42)
    assert p.edit == "swap"
    assert sorted(p.prompt) == sorted(p.changed)
    assert p.answer == [vocab["kitchen"]]
    assert p.other == [vocab["office"]]
    assert p.last_room == vocab["office"]
    assert p.prompt[-p.distance] == p.answer[0]
    assert p.changed[-p.distance] == p.other[0]
    with pytest.raises(ValueError, match="Misaligned"):
        _ = qa_probe(tok, base, {**item, "target": "garden"}, rooms, 42)


def test_book_background_and_bootstrap() -> None:
    """Preserve the key and its position while replacing only the two spans of filler."""
    p = Probe(0, 6, [9, 2, 9, 5, 9, 2, 2, 9, 1], [9, 2, 9, 6, 9, 2, 2, 9, 1], [5], [6], "key")
    book = insert_book(p, [10, 11, 12], 47, {9})
    assert book.prompt == [9, 10, 9, 5, 9, 11, 12, 9, 1]
    assert book.changed == [9, 10, 9, 6, 9, 11, 12, 9, 1]
    assert book.group == 47
    assert book.distance == p.distance
    with pytest.raises(ValueError, match="Insufficient"):
        _ = insert_book(p, [10], 47, {9})
    assert paired_interval([1.0, -1.0], ["same", "same"]) == pytest.approx([0, 0, 0])


def test_result_recovery(tmp_path: Path) -> None:
    """A changed prompt, missing row or invalid score invalidates a cached result."""
    p = _case()
    panel = Panel((5, 6), [p], (7, 8))
    path = tmp_path / "result.json"
    scores = [[[5, 7, 32], [-1.0, -5.0]], [[6, 8, 32], [-4.0, -0.5]], [[1], [-2.0, -3.0]]]
    model = MATCHED[0]
    metadata = {
        "name": model, "split": "test", "panel": panel_digest(panel), "weights": WEIGHTS[MODELS.index(model)],
    }
    _ = path.write_text(json.dumps({**metadata, "results": scores}), encoding="utf-8")
    assert len(read_results(path, model, "test", panel)) == 3
    with pytest.raises(ValueError, match="Stale"):
        _ = read_results(path, model, "test", replace(panel, probes=[replace(p, answer=[5, 8])]))
    _ = path.write_text(json.dumps({**metadata, "results": scores[:2]}), encoding="utf-8")
    with pytest.raises(ValueError, match="zip"):
        _ = read_results(path, model, "test", panel)
    scores[-1] = [[1], [0.1, -1.0]]
    _ = path.write_text(json.dumps({**metadata, "results": scores}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid result"):
        _ = read_results(path, model, "test", panel)


def test_offline_report() -> None:
    """Embed results as data even if a string contains an HTML tag."""
    page = render_report({"key": "</script><script>"})
    assert "__ARCHIVE__" not in page
    assert "</script><script>" not in page
    assert r"\u003c/script>" in page


@pytest.mark.parametrize("kind", ["single", "landmark", "prose"])
def test_needle_position_and_distance(kind: str) -> None:
    """Changing the gap preserves the key, answer, and exact common tail."""
    tail = [9] * 5 + [1] * 32762
    p = Probe(7, 32768, [4, 4, 4, 5, 7, *tail], [4, 4, 4, 6, 8, *tail], [5, 7], [6, 8], kind)
    shortened = at_distance(p, 3072)
    later = shift_needle(shortened, 1, [3] * WINDOW)
    for case in (shortened, later):
        assert case.prompt[-3073:-3071] == case.answer
        assert case.changed[-3073:-3071] == case.other
        assert case.prompt[-WINDOW:] == p.prompt[-WINDOW:]
        assert case.changed[-WINDOW:] == p.changed[-WINDOW:]
    assert len(later.prompt) == WINDOW + len(shortened.prompt)
    with pytest.raises(ValueError, match="outside"):
        _ = at_distance(shortened, 4096)
    panels = depth_parts("test", Panel((5, 6), [replace(p, group=i) for i in range(29)], (7, 8)))
    assert [len(x.probes) for x in panels.values()] == [8, 8, 8, 5]
    assert [row.group for part in panels.values() for row in part.probes] == list(range(29))


def test_depth_denominator_keeps_half_correct_pair(tmp_path: Path) -> None:
    """Count each answer when only one version of a pair is retrieved."""
    p = _case()
    panel = Panel((5, 6), [p], (7, 8))
    model = MATCHED[0]
    payload = {
        "name": model, "split": "test", "panel": panel_digest(panel), "weights": WEIGHTS[MODELS.index(model)],
        "results": [[[5, 7, 32], [-1.0, -5.0]], [[1, 8, 32], [-4.0, -1.5]], [[1], [-2.0, -3.0]]],
    }
    _ = (tmp_path / f"{model}-test.json").write_text(json.dumps(payload), encoding="utf-8")
    report = depth_report(tmp_path, {"test": panel})
    score = cast("dict[str, dict[str, object]]", report["splits"])["test"]
    assert score["correct"] == 1
    assert score["attempts"] == 2
    assert score["pairs"] == 1
    assert score["both"] == 0
    assert score["formatted"] == 2
    assert score["both_formatted"] == 1
