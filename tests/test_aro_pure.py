from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_weights,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    inv_alg_positive,
    random_orthogonal,
)
from aro.layers import MetricGapAttention
from aro.models.aro_lm import (
    AROLanguageModel,
    AROLMConfig,
    lm_log_probs,
)
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import (
    ModelOptimizerConfig,
    backward_loss,
    build_model_optimizer,
    clip_and_step_optimizer,
    seed_all,
)
from aro.train.train_lm import (
    measure_lm_sim_invariance,
    measure_sim_invariance_breakdown,
    save_model_checkpoint,
)
from tests.invariant_checks import audit_pure_forward_ops

if TYPE_CHECKING:
    from pathlib import Path


def test_algebraic_squashers_match_right_triangle_values() -> None:
    z = torch.tensor([-8.0, -4.0 / 3.0, 0.0, 0.75, 4.0 / 3.0], dtype=torch.float64)
    tanh = torch.tensor([-8.0 / math.sqrt(65.0), -0.8, 0.0, 0.6, 0.8], dtype=torch.float64)
    torch.testing.assert_close(alg_tanh(z), tanh, rtol=1e-14, atol=0)
    torch.testing.assert_close(alg_sigmoid(z), (1.0 + tanh) / 2.0, rtol=1e-14, atol=0)


def test_alg_positive_inverts_exactly() -> None:
    raw = torch.tensor([-0.75, 0.0, 0.75], dtype=torch.float64)
    expected = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64)
    torch.testing.assert_close(alg_positive(raw), expected, rtol=1e-14, atol=0)
    for target in (0.1, 0.5, 1.0, 4.0, 16.0):
        recovered = float(
            alg_positive(
                torch.tensor(inv_alg_positive(target), dtype=torch.float64)
            ).item()
        )
        assert abs(recovered - target) < 1e-12


def test_alg_gap_weights_values_shift_invariance_and_masking() -> None:
    # Gaps 0, 1 and 2 at gamma = power = 2 weigh 1, 1/4 and 1/9.
    simple = alg_gap_weights(
        torch.tensor([5.0, 6.0, 7.0], dtype=torch.float64),
        torch.tensor(2.0, dtype=torch.float64),
        log2_power=1,
    )
    expected = torch.tensor([36.0, 9.0, 4.0], dtype=torch.float64) / 49.0
    torch.testing.assert_close(simple, expected, rtol=1e-14, atol=0)

    d2 = torch.tensor([[0.4, 1.2, 0.4, 2.7], [3.1, 1.0, 0.5, 2.0]], dtype=torch.float64)
    gamma = torch.tensor(6.0, dtype=torch.float64)
    w_base = alg_gap_weights(d2, gamma, log2_power=5)
    w_shifted = alg_gap_weights(d2 + 123.45, gamma, log2_power=5)
    assert float((w_base - w_shifted).abs().max().item()) < 1e-14

    lp = alg_gap_log_probs(d2, gamma, log2_power=5)
    assert float((lp - torch.log(w_base)).abs().max().item()) < 1e-12

    # The second row masks out its nearest point.
    mask = torch.tensor([[True, True, False, False], [True, True, False, True]])
    w_masked = alg_gap_weights(d2, gamma, log2_power=4, mask=mask)
    assert not w_masked[~mask].any()
    for row in range(2):
        kept = alg_gap_weights(d2[row][mask[row]], gamma, log2_power=4)
        torch.testing.assert_close(w_masked[row][mask[row]], kept, rtol=1e-14, atol=0)


def test_aro_pure_sim_invariance_and_causality() -> None:
    seed_all(17)
    for dim, frame_dim, eod_id in (
        (8, None, None),
        (6, 4, 0),
        (5, 3, None),
    ):
        cfg = AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=dim,
            emergent_frame_dim=frame_dim,
            n_layers=2,
            n_heads=2,
            scalar_dim=16,
            scalar_mult=2,
            attn_log2_power=4,
            readout_log2_power=5,
            eod_token_id=eod_id,
        )
        model = AROLanguageModel(cfg).double()
        _ = model.eval()
        ids = torch.tensor([[1, 5, 9, 2, 14, 7]], dtype=torch.long)

        # 1. Exact Sim(N) invariance (scale * 37, random O(N) rotation/reflection, +50 shift)
        with torch.no_grad():
            lp_base = model.forward(ids)
            probs_base = model.forward_pure_probs(ids)
            rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
            shift = torch.randn((1, 1, dim), dtype=torch.float64) * 50.0
            emb_t = (model.token_emb * 37.0) @ rot.T + shift
            lp_trans = model.forward(ids, emb_override=emb_t)
            probs_trans = model.forward_pure_probs(ids, emb_override=emb_t)

        assert float((lp_base - lp_trans).abs().max().item()) < 1e-9
        assert float((probs_base - probs_trans).abs().max().item()) < 1e-10
        assert float((probs_base.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12
        breakdown = measure_sim_invariance_breakdown(model, ids, seed=17 + dim)
        assert breakdown.ortho_matrix_error < 1e-12
        assert breakdown.max_error < 1e-10

        # 2. Strict sec. 10 causality (modifying future token must leave prefix unchanged)
        ids_mod = ids.clone()
        ids_mod[(0, 4)] = 23
        with torch.no_grad():
            out_a = model.forward(ids)
            out_b = model.forward(ids_mod)
        assert float((out_a[:, :4, :] - out_b[:, :4, :]).abs().max().item()) < 1e-12


def test_aro_pure_train_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    seed_all(23)
    pure_cfg = AROLMConfig(
        vocab_size=64,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        attn_log2_power=4,
        readout_log2_power=5,
        eod_token_id=0,
    )
    model = AROLanguageModel(pure_cfg).double()
    opt = build_model_optimizer(
        model,
        ModelOptimizerConfig(optimizer_mode="adamw", lr=1e-2, use_fused=False),
    )
    xb = torch.tensor(
        [[1, 5, 9, 2, 0, 14, 7, 3, 11, 4, 8, 6], [2, 8, 3, 12, 5, 9, 0, 1, 7, 13, 6, 4]],
        dtype=torch.long,
    )
    yb = torch.tensor(
        [[5, 9, 2, 0, 14, 7, 3, 11, 4, 8, 6, 1], [8, 3, 12, 5, 9, 0, 1, 7, 13, 6, 4, 2]],
        dtype=torch.long,
    )

    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = model.forward_loss(xb, yb)
        losses.append(float(loss.detach()))
        backward_loss(loss)
        _ = clip_and_step_optimizer(opt, list(model.parameters()), 1.0)
    assert losses[0] > losses[1] > losses[2]

    assert measure_lm_sim_invariance(model, xb[:1]) < 1e-10

    ckpt = tmp_path / "aro_pure.pt"
    save_model_checkpoint(ckpt, model, model_kind="aro", step=3)
    loaded = load_checkpoint(ckpt).model
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg == pure_cfg

    _ = model.eval()
    _ = loaded.eval()
    with torch.no_grad():
        expected = model.forward(xb[:1])
        actual = loaded.forward(xb[:1])
        direct_loss = loaded.forward_loss(xb, yb)
        nll_loss = torch.nn.functional.nll_loss(
            loaded.forward(xb).reshape(-1, pure_cfg.vocab_size),
            yb.reshape(-1),
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(direct_loss, nll_loss, rtol=1e-12, atol=1e-12)


def test_aro_pure_probs_use_no_transcendentals() -> None:
    seed_all(31)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=6,
        n_layers=2,
        n_heads=2,
        scalar_dim=24,
        scalar_mult=2,
        attn_log2_power=4,
        readout_log2_power=5,
        eod_token_id=None,
    )
    model = AROLanguageModel(cfg).double()
    _ = model.eval()
    ids = torch.tensor([[1, 5, 9, 2, 14, 7]], dtype=torch.long)

    # Audit forward_pure_probs at the dispatcher level in FP64 and FP32.
    with torch.no_grad():
        probs_base = model.forward_pure_probs(ids)
        probs_pure, audit64 = audit_pure_forward_ops(
            lambda: model.forward_pure_probs(ids), expected_dtype=torch.float64
        )
        assert audit64.transcendental_ops == ()
        assert torch.equal(probs_pure, probs_base)
        model = model.float()
        probs_f32, audit32 = audit_pure_forward_ops(
            lambda: model.forward_pure_probs(ids), expected_dtype=torch.float32
        )
    assert audit32.transcendental_ops == ()
    assert audit32.unexpected_dtypes == ()
    assert float((probs_f32.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


_TILED_CFG = AROLMConfig(
    vocab_size=64,
    max_seq_len=32,
    num_channels=4,
    spatial_dim=4,
    emergent_frame_dim=4,
    scalar_dim=8,
    n_layers=2,
    n_heads=4,
    scalar_ffn_hidden_dims=(16, 16),
    scalar_metric_head_dims=(4, 4),
    readout_log2_power=4,
    eod_token_id=0,
)


def _tiled_ids() -> torch.Tensor:
    ids = torch.randint(1, 64, (2, 33), dtype=torch.long)
    ids[(0, 11)] = 0
    ids[(1, 19)] = 0
    return ids


@pytest.mark.parametrize("eod_token_id", [0, None])
def test_tiled_reference_attention_matches_quadratic_attention(
    monkeypatch: pytest.MonkeyPatch, eod_token_id: int | None
) -> None:
    """Match the loss, every gradient and the no-grad outputs of the materialized attention."""
    seed_all(123)
    ids = _tiled_ids()
    ids_x, targets = ids[:, :-1], ids[:, 1:]
    model = AROLanguageModel(replace(_TILED_CFG, eod_token_id=eod_token_id)).double()
    params = dict(model.named_parameters())

    def run() -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
        loss = model.forward_loss(ids_x, targets)
        grads = torch.autograd.grad(loss, tuple(params.values()))
        with torch.no_grad():
            return loss.detach(), grads, lm_log_probs(model, ids_x)

    loss_q, grads_q, lp_q = run()
    monkeypatch.setattr(MetricGapAttention, "_TILED_REF_SEQ_THRESHOLD", 16)
    monkeypatch.setattr(MetricGapAttention, "_TILED_REF_Q_CHUNK", 7)
    loss_t, grads_t, lp_t = run()
    torch.testing.assert_close(loss_t, loss_q, rtol=1e-12, atol=0)
    torch.testing.assert_close(lp_t, lp_q, rtol=1e-11, atol=1e-12)
    for name, got, want in zip(params, grads_t, grads_q, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-13, msg=name)


@pytest.mark.parametrize("max_chunk_tokens", [1, 11, 1024])
def test_chunked_token_nll_matches_full_log_probs(max_chunk_tokens: int) -> None:
    seed_all(123)
    ids = _tiled_ids()
    ids_x, targets = ids[:, :-1], ids[:, 1:]
    model = AROLanguageModel(_TILED_CFG).double().eval()
    with torch.no_grad():
        expected = -lm_log_probs(model, ids_x).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        nll = model.forward_token_nll(ids_x, targets, max_chunk_tokens=max_chunk_tokens)
    torch.testing.assert_close(nll, expected, rtol=1e-12, atol=1e-12)
