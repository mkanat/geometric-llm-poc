"""CPU checks of the upstream OLMo pilot's batch equivalence and cost accounting."""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

import pytest
import torch

from aro.train.train_lm import BlockManifest, StridedBlock, StridedBlockReader, wsd_lr
from tools.modal_olmo_pilot import (
    PARAMS,
    RELEASES,
    forecast,
    packed_positions,
    pilot_batch,
    project,
)
from tools.modal_olmo_public import OlmoPredictor
from tools.modal_olmo_train import metrics, schedule, validate_history

if TYPE_CHECKING:
    from pathlib import Path


def test_packed_boundaries() -> None:
    positions, edges = packed_positions(torch.tensor([[1, 2, 0, 0, 4], [5, 0, 6, 7, 0]]))
    assert torch.equal(positions, torch.tensor([[0, 1, 0, 0, 0], [0, 0, 0, 1, 0]]))
    assert torch.equal(edges[:8], torch.tensor([0, 2, 3, 4, 5, 6, 7, 9]))
    assert (edges[8:] == 10).all()
    with pytest.raises(ValueError, match="too short"):
        _ = packed_positions(torch.zeros((2, 512), dtype=torch.long))
    _, dense = packed_positions(torch.zeros((2, 512), dtype=torch.long), slots=1024)
    assert torch.equal(dense, torch.arange(1025))


@pytest.mark.parametrize("length", [512, 2048])
def test_same_global_batch(tmp_path: Path, length: int) -> None:
    data = torch.arange(131073).to(torch.uint16).numpy().tobytes()
    path = tmp_path / "batch.bin"
    _ = path.write_bytes(data)
    block = StridedBlock(
        0,
        path.name,
        hashlib.sha256(data).hexdigest(),
        "1" * 64,
        "2" * 64,
        "test",
        "test",
        "test",
        token_count=131073,
        streams=65536 // length,
        seq_len=length,
    )
    reader = StridedBlockReader(tmp_path, BlockManifest((block,)))
    for micro in (16384, 32768):
        batches = [pilot_batch(reader, i, micro) for i in range(131072 // micro)]
        for side in (0, 1):
            expected = torch.cat([reader.batch(i)[side] for i in range(2)])
            assert torch.equal(expected, torch.cat([b[side] for b in batches]))


def test_project_uses_wall_time() -> None:
    phases: list[dict[str, object]] = [
        {"phase": "main", "length": 512, "tok_s": 131072, "eval_micro_s": 1},
        {"phase": "extension", "length": 2048, "tok_s": 65536, "eval_micro_s": 1},
    ]
    for item, name in zip(phases, ("main", "extension"), strict=True):
        _, item["manifest"], item["blocks"] = RELEASES[name]
    four = project(phases, 4, 16384)
    assert four["train_h"] == pytest.approx(176000 / 3600)
    assert four["eval_s"] == 320 * 8
    assert project(phases, 8, 16384)["train_usd"] == 2 * four["train_usd"]
    with pytest.raises(ValueError, match="topology"):
        _ = project(phases, 8, 32768)
    for phase in phases:
        phase["load_s"] = 2
    receipt: dict[str, object] = {
        "world": 4,
        "micro": 16384,
        "gpu": "H100",
        "params": PARAMS,
        "local_save_s": 5,
        "phases": phases,
    }
    plan = forecast(receipt)
    assert plan["total_h"] == pytest.approx((176000 + 2560 + 80 * 37 + 17 * 60) / 3600)
    assert plan["total_usd"] == pytest.approx(plan["total_h"] * four["train_usd"] / four["train_h"])
    phases[1]["manifest"] = RELEASES["main"][1]
    with pytest.raises(ValueError, match="phase"):
        _ = project(phases, 4, 32768)


def test_matched_checkpoint_replay() -> None:
    result = metrics(math.log(2) * 523769, 523769, 2407955)
    assert result["bpb"] == pytest.approx(523769 / 2407955)
    assert result["nll"] == pytest.approx(math.log(2))
    assert result["ppl"] == pytest.approx(2)
    with pytest.raises(ValueError, match="Invalid dev"):
        _ = metrics(1, 523768, 2407955)
    history: list[dict[str, object]] = []
    previous = 0
    for step in (1, 100, 250, 500, 750, *range(1000, 48001, 250)):
        entry: dict[str, object] = {"step": step, "interval": step - previous, "tokens": step * 131072, "peak": 0.0006}
        if step in {1, 750} or step % 500 == 0:
            entry.update(result)
        history.append(entry)
        previous = step
        if step == 750 or step % 4000 == 0:
            validate_history(history, step)
    history[-1]["ppl"] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_history(history, 48000)
    with pytest.raises(ValueError, match="cadence"):
        validate_history(history[1:], 48000)

    history[-1].update(result)
    sched = schedule(0.0006)
    assert wsd_lr(47999, sched) == pytest.approx(0.0006)
    assert wsd_lr(48000, sched) == pytest.approx(0.0005999)
    assert wsd_lr(53399, sched) == pytest.approx(0.00006)
    for step in (*range(48250, 53400, 250), 53400):
        entry = {
            "step": step,
            "tokens": step * 131072,
            "peak": 0.0006,
            "interval": step - previous,
            "lr": wsd_lr(step - 1, sched),
            "extension_steps": step - 48000,
        }
        if step % 500 == 0 or step == 53400:
            entry.update(result)
        history.append(entry)
        if step in {52000, 53400}:
            validate_history(history, step)
        previous = step
    history[-1]["extension_steps"] = 53400
    with pytest.raises(ValueError, match="cooldown"):
        validate_history(history, 53400)


def test_public_graph_keeps_target_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse a padded graph across different widths and read only the requested positions."""
    class Replay:
        def __init__(self, _net: torch.nn.Module, ids: torch.Tensor, width: int) -> None:
            self.ids: torch.Tensor = ids
            self.width: int = width
            self.values: torch.Tensor = ids[:, -width:].unsqueeze(-1)

        def replay(self, ids: torch.Tensor) -> None:
            _ = self.ids.copy_(ids)

    monkeypatch.setattr("tools.modal_olmo_public._Replay", Replay)
    net = torch.nn.Module()
    base = torch.nn.Module()
    base.add_module("embed_tokens", torch.nn.Embedding(256, 2))
    net.add_module("model", base)
    predictor = OlmoPredictor(net)
    for length, count in ((81, 3), (96, 17), (94, 85), (17, 1)):
        ids = torch.arange(1, length * 2 + 1).view(2, length)
        ids[(1, -1)] = 0
        actual = predictor.forward_tail_log_probs(ids, n_tail=count)
        assert torch.equal(actual.squeeze(-1), ids[:, -count:])
    with pytest.raises(ValueError, match="boundary"):
        _ = predictor.forward_tail_log_probs(torch.tensor([[1, 0, 3]]), n_tail=1)
