from __future__ import annotations

import math
from typing import TYPE_CHECKING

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
    compute_lm_loss,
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

    import pytest


def test_algebraic_primitives_exact_identities() -> None:
    z = torch.linspace(-8.0, 8.0, 33, dtype=torch.float64)
    th = alg_tanh(z)
    sg = alg_sigmoid(z)
    assert bool(((th > -1.0) & (th < 1.0)).all().item())
    assert bool(((sg > 0.0) & (sg < 1.0)).all().item())
    assert float((alg_tanh(-z) + th).abs().max().item()) < 1e-14
    assert math.isclose(float(alg_sigmoid(torch.tensor(0.0)).item()), 0.5)

    for target in (0.1, 0.5, 1.0, 4.0, 16.0):
        recovered = float(
            alg_positive(
                torch.tensor(inv_alg_positive(target), dtype=torch.float64)
            ).item()
        )
        assert abs(recovered - target) < 1e-12

    d2 = torch.tensor([[0.4, 1.2, 0.4, 2.7], [3.1, 1.0, 0.5, 2.0]], dtype=torch.float64)
    gamma = torch.tensor(6.0, dtype=torch.float64)
    w_base = alg_gap_weights(d2, gamma, log2_power=5)
    w_shifted = alg_gap_weights(d2 + 123.45, gamma, log2_power=5)
    assert float((w_base - w_shifted).abs().max().item()) < 1e-14
    assert float((w_base.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14

    lp = alg_gap_log_probs(d2, gamma, log2_power=5)
    assert float((lp - torch.log(w_base)).abs().max().item()) < 1e-12

    mask = torch.tensor([[True, True, False, False], [True, False, True, True]])
    w_masked = alg_gap_weights(d2, gamma, log2_power=4, mask=mask)
    assert float(w_masked[~mask].abs().max().item()) < 1e-15
    assert float((w_masked.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14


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

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = model.forward_loss(xb, yb)
        assert bool(torch.isfinite(loss).item())
        backward_loss(loss)
        _ = clip_and_step_optimizer(opt, list(model.parameters()), 1.0)

    assert measure_lm_sim_invariance(model, xb[:1]) < 1e-10

    ckpt = tmp_path / "aro_pure.pt"
    save_model_checkpoint(ckpt, model, model_kind="aro", step=2)
    loaded_ckpt = load_checkpoint(ckpt)
    loaded, kind = loaded_ckpt.model, loaded_ckpt.kind
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg == pure_cfg

    _ = model.eval()
    _ = loaded.eval()
    with torch.no_grad():
        expected = model.forward(xb[:1])
        actual = loaded.forward(xb[:1])
        direct_loss = loaded.forward_loss(xb, yb)
        nll_loss = compute_lm_loss(
            loaded.forward(xb).reshape(-1, pure_cfg.vocab_size),
            yb.reshape(-1),
            already_log_probs=True,
        )
    assert bool(torch.isfinite(actual).all().item())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(direct_loss, nll_loss, rtol=1e-12, atol=1e-12)


def test_aro_arm_c_zero_transcendentals_and_exact_sim_invariance() -> None:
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

    # 1. Exact Sim(N) invariance & strict causality in fp64
    with torch.no_grad():
        probs_base = model.forward_pure_probs(ids)
        rot = random_orthogonal(6, include_reflection=True, dtype=torch.float64)
        shift = torch.randn((1, 1, 6), dtype=torch.float64) * 50.0
        emb_t = (model.token_emb * 29.0) @ rot.T + shift
        probs_trans = model.forward_pure_probs(ids, emb_override=emb_t)
    assert float((probs_base - probs_trans).abs().max().item()) < 1e-10
    assert float((probs_base.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12

    ids_mod = ids.clone()
    ids_mod[(0, 4)] = 23
    with torch.no_grad():
        probs_mod = model.forward_pure_probs(ids_mod)
    assert (
        float((probs_base[:, :4, :] - probs_mod[:, :4, :]).abs().max().item()) < 1e-12
    )

    # 2. Zero transcendental ops at the dispatcher level on forward_pure_probs (FP64 & FP32).
    with torch.no_grad():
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


def test_tiled_reference_attention_and_chunked_nll_exact_parity(  # noqa: PLR0914
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P0-9 tiled reference attention & chunked NLL match exact quadratic forward/backward."""
    seed_all(123)
    cfg = AROLMConfig(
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
    ids = torch.randint(1, 64, (2, 33), dtype=torch.long)
    ids[(0, 11)] = 0
    ids[(1, 19)] = 0

    # 1. Compare materialized quadratic attention vs tiled reference attention (forward + ALL grads)!
    m_quad = AROLanguageModel(cfg)
    m_tiled = AROLanguageModel(cfg)
    _ = m_tiled.load_state_dict(m_quad.state_dict())

    ids_x = ids[:, :-1]
    targets = ids[:, 1:]
    loss_q = m_quad.forward_loss(ids_x, targets)
    backward_loss(loss_q)
    grads_q = {
        name: p.grad.detach().clone()
        for name, p in m_quad.named_parameters()
        if p.grad is not None
    }

    monkeypatch.setattr(MetricGapAttention, "_TILED_REF_SEQ_THRESHOLD", 16)
    monkeypatch.setattr(MetricGapAttention, "_TILED_REF_Q_CHUNK", 7)
    loss_t = m_tiled.forward_loss(ids_x, targets)
    backward_loss(loss_t)
    assert abs(float(loss_q.item()) - float(loss_t.item())) < 1e-5
    for name, p in m_tiled.named_parameters():
        assert p.grad is not None
        diff = float((p.grad - grads_q[name]).abs().max().item())
        assert diff < 1e-5, f"Tiled ref grad mismatch on {name}: {diff}"

    # 2. Exercise no_grad tiled path (use_ckpt=False) AND starts=None (no EOD) path!
    _ = m_tiled.eval()
    cfg_noeod = AROLMConfig(
        vocab_size=64, max_seq_len=32, num_channels=4, spatial_dim=4,
        emergent_frame_dim=4, scalar_dim=8, n_layers=1, n_heads=4,
        scalar_ffn_hidden_dims=(16,), scalar_metric_head_dims=(4,),
        readout_log2_power=4, eod_token_id=None,
    )
    m_ne_q = AROLanguageModel(cfg_noeod).eval()
    m_ne_t = AROLanguageModel(cfg_noeod).eval()
    _ = m_ne_t.load_state_dict(m_ne_q.state_dict())
    with torch.no_grad():
        monkeypatch.setattr(MetricGapAttention, "_TILED_REF_SEQ_THRESHOLD", 999)
        lp_ne_q = lm_log_probs(m_ne_q, ids_x)
        monkeypatch.setattr(MetricGapAttention, "_TILED_REF_SEQ_THRESHOLD", 16)
        lp_ne_t = lm_log_probs(m_ne_t, ids_x)
        assert float((lp_ne_q - lp_ne_t).abs().max().item()) < 1e-5

        # 3. Chunked `forward_token_nll(max_chunk_tokens=11)` matches full `lm_log_probs`!
        full_lp = lm_log_probs(m_tiled, ids_x)
        expected_nll = -full_lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        chunked_nll = m_tiled.forward_token_nll(ids_x, targets, max_chunk_tokens=11)
        unchunked_nll = m_tiled.forward_token_nll(ids_x, targets, max_chunk_tokens=1024)
        assert float((chunked_nll - expected_nll).abs().max().item()) < 1e-5
        assert float((unchunked_nll - expected_nll).abs().max().item()) < 1e-5
