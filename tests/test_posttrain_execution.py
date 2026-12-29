"""SFT must use the Hopper training path and isolate its FP32 evaluation probes."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch

from aro.kernels import (
    fast_hopper_enabled,
    flash_alg_attn_mode,
    geom_block_fusion_mode,
    get_flash_alg_attn,
    get_geom_block_fusion,
    hopper_fp8_safe_enabled,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from aro.train.posttrain_config import sft_execution_policy
from aro.train.posttrain_execution import (
    check_sft_execution,
    evaluation_numerics,
    microbatch_rows,
    training_numerics,
)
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


def test_batched_actions_match_full_loss_and_per_row_gradients() -> None:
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
        values = model.forward_token_nll(x[row : row + 1], y[row : row + 1], max_chunk_tokens=4)
        loss = values[m].sum()
        backward_loss(loss)
        changed = y[row : row + 1].masked_fill(~m, 17)
        other = model.forward_token_nll(x[row : row + 1], changed, max_chunk_tokens=4)
        assert torch.equal(loss, other[m].sum())
    for name, param in model.named_parameters():
        assert param.grad is not None
        torch.testing.assert_close(param.grad, ref[name], atol=2e-10, rtol=2e-10)
    empty = model.forward_action_log_probs(x, y, torch.zeros_like(mask))
    assert empty.numel() == 0


def test_hopper_policy_and_microbatch_budget() -> None:
    gpu = torch.device("cuda")
    assert microbatch_rows(2048, 8, gpu) == 8
    assert microbatch_rows(1024, 32, gpu) == 16
    assert microbatch_rows(4096, 8, gpu) == 2
    assert microbatch_rows(8192, 8, gpu) == 1
    assert microbatch_rows(2048, 3, gpu) == 3
    assert sft_execution_policy("off").startswith("hopper-bf16-")
    assert sft_execution_policy("off") != sft_execution_policy("safe")
    with pytest.raises(ValueError, match="Unsupported SFT"):
        _ = sft_execution_policy("strict")


@pytest.mark.parametrize("fp8", [False, True])
def test_training_and_probe_scopes_restore_each_other(*, fp8: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = torch.device("cuda")
    monkeypatch.setenv("TORCHINDUCTOR_NUMERICS", "strict")
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "0")
    with training_numerics(gpu, fp8=fp8):
        assert fast_hopper_enabled()
        assert get_flash_alg_attn()
        assert get_geom_block_fusion()
        assert hopper_fp8_safe_enabled() is fp8
        assert os.environ["TORCHINDUCTOR_NUMERICS"] == "default"
        assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "1"
        with evaluation_numerics(gpu):
            assert not fast_hopper_enabled()
            assert not get_flash_alg_attn()
            assert not get_geom_block_fusion()
            assert not hopper_fp8_safe_enabled()
            assert os.environ["TORCHINDUCTOR_NUMERICS"] == "strict"
            assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "0"
        assert fast_hopper_enabled()
        assert get_flash_alg_attn()
        assert get_geom_block_fusion()
        assert hopper_fp8_safe_enabled() is fp8
    assert os.environ["TORCHINDUCTOR_NUMERICS"] == "strict"
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "0"


def test_cuda_sft_guard_rejects_slow_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise worker admission on a CPU builder, including FP8-off production."""
    model = _model()
    bad_masters = _model().bfloat16()
    gpu = torch.device("cuda")
    policy = sft_execution_policy("off")
    # The guard only reads the embedding device to select its CUDA checks.
    monkeypatch.setattr(torch.nn.Parameter, "device", gpu)
    with training_numerics(gpu, fp8=False):
        with pytest.raises(ValueError, match="compiled fast Hopper"):
            check_sft_execution(model, policy)
        monkeypatch.setattr(AROLanguageModel, "compiled_backbone_active", True)
        check_sft_execution(model, policy)
        with pytest.raises(ValueError, match="compiled fast Hopper"):
            check_sft_execution(model, sft_execution_policy("safe"))
        with flash_alg_attn_mode(enabled=False), pytest.raises(ValueError, match="compiled fast Hopper"):
            check_sft_execution(model, policy)
        with geom_block_fusion_mode(enabled=False), pytest.raises(ValueError, match="compiled fast Hopper"):
            check_sft_execution(model, policy)
        with evaluation_numerics(gpu), pytest.raises(ValueError, match="compiled fast Hopper"):
            check_sft_execution(model, policy)
        check_sft_execution(model, policy)
        with pytest.raises(ValueError, match="FP32 master"):
            check_sft_execution(bad_masters, policy)
        model.cfg = replace(model.cfg, readout_gap_version=1)
        with pytest.raises(ValueError, match="readout v2"):
            check_sft_execution(model, policy)


def test_reject_unqualified_legacy_rank_receipts() -> None:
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
