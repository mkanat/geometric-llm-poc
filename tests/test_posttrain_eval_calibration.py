"""Independent parity and timing checks on tiny inference fixtures."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.train.posttrain_eval_calibration import (
    decode_measurement,
    price_public_work,
    qualify_decoder,
)
from aro.train.posttrain_retention import public_case_counts

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from aro.inference import IncrementalDecodeState


def _model(seed: int) -> AROLanguageModel:
    seed_all(seed)
    return AROLanguageModel(AROLMConfig(
        vocab_size=48, max_seq_len=32, num_channels=4, spatial_dim=8,
        emergent_frame_dim=8, n_layers=2, n_heads=2, scalar_dim=16, scalar_ffn_hidden_dims=(32, 32),
        scalar_metric_head_dims=(8, 8), eod_token_id=0, readout_gap_version=2,
    )).eval()


def test_greedy_qualification_and_timing_include_left_fill_and_partial_batches() -> None:
    model = _model(97)
    session = StaticInferenceSession(model)
    prefixes = [(0, 7, 4, 5), (0, 22, 23, 0, 6, 7), (0, 18, 11)]
    result = qualify_decoder(model, session, prefixes, budget=12, steps=4)
    assert result["rows"] == 3
    assert result["top_choice_changes"] == 0
    assert result["capacity"] == 18
    with pytest.raises(ValueError, match="decoder parity"):
        _ = qualify_decoder(_model(98), session, prefixes, budget=12, steps=4)
    with pytest.raises(ValueError, match="context"):
        _ = qualify_decoder(model, session, prefixes, budget=30, steps=4)
    for sampling in (True, False):
        timing = decode_measurement(session, prefixes, cap=10, sampled=sampling, stop=time.time() + 30.0)
        assert timing["prompt_tokens"] == 13
        assert timing["steps"] in {8, 10}
        assert 0 < timing["generated"] <= timing["steps"] * 3
        assert timing["positions_per_s"] * timing["seconds"] == pytest.approx(timing["steps"] * 3)
    with pytest.raises(ValueError, match="deadline"):
        _ = decode_measurement(session, prefixes, cap=8, sampled=False, stop=1.0)


def test_qualification_must_exercise_replay_and_preserve_all_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(55)
    session = StaticInferenceSession(model)
    prompts = [(0, 1, 2), (0, 7)]
    monkeypatch.setattr(session, "graph_decode", True)
    with pytest.raises(ValueError, match="did not exercise"):
        _ = qualify_decoder(model, session, prompts, budget=10, steps=4)

    def incorrect(ids: Tensor, position: Tensor, state: IncrementalDecodeState) -> Callable[[], Tensor]:
        def replay() -> Tensor:
            points = session._decode_step_core(ids, position, state)  # pyright: ignore[reportPrivateUsage]
            return points + 0.01

        return replay

    monkeypatch.setattr(session, "_capture_action_step", incorrect)
    with pytest.raises(ValueError, match="replay changed probabilities at step 5"):
        _ = qualify_decoder(model, session, prompts, budget=10, steps=8)


def test_price_retention_uses_full_suite_weights() -> None:
    roster = tuple(public_case_counts())
    times = dict.fromkeys(roster, 2.0)
    result = price_public_work(times, roster)
    assert result["choice_examples_per_s"] == pytest.approx(64.0)
    assert result["wiki_documents_per_s"] == pytest.approx(29.0)
    times["hellaswag"] = 130.0
    result = price_public_work(times, roster)
    assert result["choice_examples_per_s"] == pytest.approx(26_118 / (26_118 / 64 + 10_042))
    del times["piqa"]
    with pytest.raises(ValueError, match="suite timing"):
        _ = price_public_work(times, roster)
