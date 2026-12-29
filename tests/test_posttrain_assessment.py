"""Assessment status, readback, telemetry coverage and strict public confirmation evidence."""

from __future__ import annotations

import gzip
import json
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, patch

import pytest

from aro.data.scaling_corpus import sha256_file
from aro.train import posttrain_assessment as assess
from aro.train.posttrain_probes import ProbePanel
from aro.train.posttrain_public_eval import (
    PUBLIC_GATE_EXPECTED_COUNTS,
    PUBLIC_GATE_TASK_SHAS,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _trial(directory: Path) -> assess.Assessment:
    panel = ProbePanel("t", "d", "b", 0, (7, 8, 10, 11), (1, 2, 1, 3), (1, 4))
    return assess.Assessment(directory, {
        "campaign_attempt": "abc", "parent_sha256": "d" * 64, "approval_sha256": "e" * 64,
        "parent_checkpoint": "a.pt", "tokenizer_path": "tok.json", "eval_panel": "public",
    }, panel, 10**12)


def _read(directory: Path) -> assess.Record:
    return cast("assess.Record", json.loads((directory / "telemetry.json").read_bytes()))


@pytest.mark.parametrize("stage", ["pref", "rl"])
def test_standalone_development_assessment(tmp_path: Path, stage: str) -> None:
    trial = _trial(tmp_path)
    del trial.payload["campaign_attempt"], trial.payload["approval_sha256"]
    trial.payload.update(eval_stage=stage, eval_panel="dev")
    trial.progress({"checking": trial.payload["parent_sha256"]})
    record = _read(tmp_path)
    assert record["schema"] == f"{stage}-eval-1"
    assert record["attempt"] == tmp_path.name
    assert record["approval_sha256"] is None
    assert record["panel_sha256"] == trial.panel.digest()


def test_failure_after_progress_is_preserved(tmp_path: Path) -> None:
    trial = _trial(tmp_path)
    trial.progress({"case": 1})
    with pytest.raises(ValueError, match="Missing"), trial.record_failures():
        trial.finish({})
    assert _read(tmp_path)["status"] == "failed"
    assert len(trial.history) == 2
    assert trial.history[0]["details"] == {"case": 1}
    trial.stop = 0
    with pytest.raises(TimeoutError), trial.record_failures():
        trial.progress({"case": 2})
    assert trial.history[-1]["details"] == {"type": "TimeoutError"}
    assert not (tmp_path / "assessment.json").exists()


def test_probe_before_finish(tmp_path: Path) -> None:
    trial = _trial(tmp_path)
    model = Mock(training=False, cfg=Mock(readout_gap_version=2))
    with patch.object(assess, "measure_probe", return_value={"qualified": False}), pytest.raises(ValueError, match="probe"):
        trial.qualify(model, "bad", check_decode=False)
    assert sha256_file(tmp_path / "probes/bad.json") == trial.probes["bad"]
    newer = _trial(tmp_path / "new")
    with patch.object(assess, "measure_probe", return_value={"qualified": True}):
        newer.qualify(model, "pass", check_decode=False)
    newer.finish({"case_count": 10})
    assert newer.history[-1]["details"] == {"assessment_sha256": sha256_file(newer.output / "assessment.json")}
    assert _read(newer.output)["status"] == "complete"
    assert _read(newer.output)["probes"] == newer.probes


def test_complete_public_archive(tmp_path: Path) -> None:
    trial = _trial(tmp_path)
    rows: list[assess.Record] = [
        {"task": name, "index": i} for name, count in PUBLIC_GATE_EXPECTED_COUNTS.items() for i in range(count)
    ]

    def _fake(*_args: object, **kwargs: object) -> tuple[assess.Record, dict[str, str], list[assess.Record]]:
        assert kwargs["max_new_tokens"] == 512
        for task in PUBLIC_GATE_EXPECTED_COUNTS:
            cast("Callable[[str], None]", kwargs["progress_fn"])(task)
        return {}, PUBLIC_GATE_TASK_SHAS, rows

    def _run() -> assess.Record:
        return assess.public_confirmation(
            Mock(), Mock(), assessment=trial, backend=Mock(), meta={"checkpoint_sha256": "a" * 64},
            cache=tmp_path, tokenizer_sha="t",
        )

    with (
        patch.object(assess, "qualify_sandbox_backend") as qualify,
        patch.object(assess, "evaluate_posttrain_public_suite", side_effect=_fake),
        patch("torch.cuda.get_device_name", return_value="cpu fixture"),
        patch.object(assess, "public_release_protocol", return_value={}),
    ):
        receipt = _run()
        qualify.assert_called_once()
        archive = tmp_path / "predictions.jsonl.gz"
        assert sha256_file(archive) == receipt["predictions_sha256"]
        assert sha256_file(tmp_path / "public_report.json") == receipt["public_report_sha256"]
        assert len(gzip.decompress(archive.read_bytes()).splitlines()) == len(rows)
        _ = rows.pop()
        with pytest.raises(ValueError, match="predictions"):
            _ = _run()
