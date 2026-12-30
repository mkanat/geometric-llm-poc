"""CPU checks of the upstream OLMo pilot's batch equivalence and cost accounting."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest
import torch

from aro.train.train_lm import BlockManifest, StridedBlock, StridedBlockReader
from tools.modal_olmo_pilot import (
    PARAMS,
    RELEASES,
    forecast,
    packed_positions,
    pilot_batch,
    project,
)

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
