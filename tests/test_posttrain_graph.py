"""Check the fixed-shape backward against independently gathered action log-probabilities."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from aro.train.posttrain_graph import FixedActionGraph, fixed_action_nll
from aro.train.posttrain_observability import validate_graph_reports


def _model() -> AROLanguageModel:
    seed_all(138)
    return AROLanguageModel(
        AROLMConfig(
            vocab_size=48,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=8,
            n_layers=2,
            n_heads=2,
            scalar_dim=16,
            scalar_ffn_hidden_dims=(32, 32),
            scalar_metric_head_dims=(8, 8),
            readout_gap_version=2,
        )
    )


def test_fixed_shape_sums_shifted_actions_and_preserves_accumulation() -> None:
    model = _model().double()
    model.cfg = replace(model.cfg, eod_token_id=0)
    stream = torch.tensor(
        [[0, 5, 6, 8, 2, 0, 7, 8, 9, 2], [0, 7, 6, 8, 7, 4, 9, 2, 0, 1]]
    )
    x, y = stream[:, :-1], stream[:, 1:]
    mask = torch.tensor(
        [[0, 0, 1, 1, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1, 0, 0]], dtype=torch.bool
    )
    scores = model.forward_action_log_probs(x, y, mask, chunk_size=5)
    backward_loss(-scores.sum())
    ref = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none=False)
    for row in range(2):
        m = mask[row : row + 1]
        loss, values = fixed_action_nll(
            model, x[row : row + 1], y[row : row + 1], m, chunk_size=4
        )
        backward_loss(loss)
        assert torch.allclose(values[m].sum(), loss, rtol=1e-14, atol=1e-14)
        changed = y[row : row + 1].masked_fill(~m, 17)
        other, _ = fixed_action_nll(model, x[row : row + 1], changed, m, chunk_size=4)
        assert torch.equal(loss, other)
    for name, param in model.named_parameters():
        assert param.grad is not None
        torch.testing.assert_close(param.grad, ref[name], atol=2e-10, rtol=2e-10)
    empty, _ = fixed_action_nll(model, x, y, torch.zeros_like(mask), chunk_size=4)
    assert empty.item() == 0
    with pytest.raises(ValueError, match="boolean action mask"):
        _ = fixed_action_nll(model, x, y, mask.long(), chunk_size=4)


def test_reject_unqualified_device_and_rank_receipts() -> None:
    model = _model()
    opt = torch.optim.AdamW(model.parameters())
    t = torch.zeros((1, 2048), dtype=torch.long)
    with pytest.raises(ValueError, match="strict CUDA"):
        _ = FixedActionGraph(model, opt, (t, t, t.bool(), t), chunk_size=2048)
    record: dict[str, object] = {
        "operand_elements": {"torch.float32": 64},
        "gradient_buffers": 10,
        "chunk_size": 2048,
        "microbatch_shape": [1, 2048],
        "direct_vs_replay_exact": True,
        "consecutive_replays": 2,
        "zero_grad": "once_before_accumulation",
        "checkpoint_compiled_layers": True,
    }
    validate_graph_reports([record] * 4)
    with pytest.raises(ValueError, match="accumulation"):
        validate_graph_reports([record] * 3 + [{**record, "checkpoint_compiled_layers": False}])
    with pytest.raises(ValueError, match="four SFT"):
        validate_graph_reports([record] * 3)
    with pytest.raises(ValueError, match="operands"):
        validate_graph_reports(
            [
                record,
                record,
                {**record, "operand_elements": {"torch.bfloat16": 12}},
                record,
            ]
        )
    with pytest.raises(ValueError, match="accumulation"):
        validate_graph_reports(
            [record, record, record, {**record, "consecutive_replays": 1}]
        )
