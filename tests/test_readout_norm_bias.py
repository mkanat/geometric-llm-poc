"""Tests for Stage 6 Rank 5 B1 vocabulary norm-bias cancellation across all ARO paths."""

from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch

from aro.geometry import (
    alg_gap_weights,
    alg_positive,
    random_orthogonal,
    vocab_rms_scale,
)
from aro.inference import StaticInferenceSession
from aro.kernels import aro_runtime_mode, fused_vocab_alg_gap_nll
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from tests.invariant_checks import audit_pure_forward_ops


def _make_pure_cfg(
    *, norm_bias_lambda: float = 0.0, readout_mode: str = "alg_gap"
) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=32,
        max_seq_len=32,
        num_channels=4,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_weight_norm="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        readout_mode="alg_gap" if readout_mode == "alg_gap" else "softmax",
        readout_log2_power=5,
        readout_norm_bias_lambda=norm_bias_lambda,
        scalar_separate_qk=True,
        scalar_metric_head_dims=(8, 8),
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=2,
        witness_window=4,
        emergent_frame_dim=4,
        emergent_frame_method="qr",
    )


def _manual_b1_probs(
    model: AROLanguageModel, pred_pts: torch.Tensor, lam: float
) -> tuple[torch.Tensor, torch.Tensor]:
    emb = model.token_emb
    mu = emb.mean(dim=0)
    d_scale = vocab_rms_scale(emb)
    u = (emb - mu) / d_scale
    u_sq = (u * u).sum(dim=(-2, -1)).view(1, 1, -1)
    diff = (pred_pts.unsqueeze(2) - emb.view(1, 1, -1, 4, 4)) / d_scale
    energy = (diff * diff).sum(dim=(-2, -1)) - lam * u_sq
    gamma = alg_positive(model.log_gamma.to(energy.dtype))
    probs = alg_gap_weights(energy, gamma, log2_power=model.cfg.readout_log2_power)
    return energy, probs


def test_readout_norm_bias_config_roundtrip_and_validation() -> None:
    cfg = _make_pure_cfg(norm_bias_lambda=0.5)
    raw = asdict(cfg)
    reloaded = AROLMConfig.from_dict(raw, strict=True)
    assert math.isclose(
        reloaded.readout_norm_bias_lambda, 0.5, rel_tol=0.0, abs_tol=0.0
    )

    del raw["readout_norm_bias_lambda"]
    legacy = AROLMConfig.from_dict(raw, strict=True)
    assert math.isclose(legacy.readout_norm_bias_lambda, 0.0, rel_tol=0.0, abs_tol=0.0)

    with pytest.raises(ValueError, match="finite"):
        _ = _make_pure_cfg(norm_bias_lambda=float("nan"))


def test_readout_fp32_reference_stage2b_and_static_paths_agree() -> None:
    seed_all(7)
    m0 = AROLanguageModel(_make_pure_cfg(norm_bias_lambda=0.5))
    _ = m0.eval()
    x = torch.tensor([[1, 5, 12, 3, 27, 8, 4, 19]], dtype=torch.long)
    y = torch.tensor([[5, 12, 3, 27, 8, 4, 19, 2]], dtype=torch.long)

    probs = m0.forward_pure_probs(x)
    lprobs = m0.forward(x)
    loss_ref = m0.forward_loss(x, y)
    with aro_runtime_mode("stage2b"):
        loss_s2b = m0.forward_loss(x, y)
    assert abs(float(loss_ref.item()) - float(loss_s2b.item())) < 1e-6
    assert float((lprobs.exp() - probs).abs().max().item()) < 1e-6

    sess = StaticInferenceSession(m0)
    tail_p = sess.forward_tail_probs(x, n_tail=4)
    tail_lp = sess.forward_tail_log_probs(x, n_tail=4)
    assert float((tail_p - probs[:, -4:]).abs().max().item()) < 1e-6
    assert float((tail_lp - lprobs[:, -4:]).abs().max().item()) < 1e-5


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_readout_norm_bias_formula_and_static_incremental_parity(lam: float) -> None:  # noqa: PLR0914
    seed_all(11)
    model = AROLanguageModel(_make_pure_cfg(norm_bias_lambda=lam)).double()
    with torch.no_grad():
        scales = torch.linspace(
            0.4, 3.0, model.cfg.vocab_size, dtype=torch.float64
        ).view(-1, 1, 1)
        _ = model.token_emb.mul_(scales)
    _ = model.eval()

    x = torch.tensor([[2, 9, 14, 1, 22, 6, 30, 31]], dtype=torch.long)
    y = torch.tensor([[9, 14, 1, 22, 6, 30, 31, 4]], dtype=torch.long)

    ws = model.forward_with_workspace(x)
    _, exp_probs = _manual_b1_probs(model, ws.predicted_points, lam)
    # A point coinciding with token v has energy exactly -lambda * |u_v|^2 (negative for lambda > 0).
    coinc_e = model.normalized_vocab_dist_sq(
        model.token_emb[-1:].unsqueeze(0),
        model.token_emb,
        ws.vocab_scale,
        norm_bias_lambda=lam,
    )
    u_last = (model.token_emb[-1] - model.token_emb.mean(dim=0)) / vocab_rms_scale(
        model.token_emb
    )
    expected_coinc = -lam * float(u_last.square().sum().item())
    assert float(coinc_e.reshape(-1)[-1].item()) == pytest.approx(
        expected_coinc, abs=1e-12
    )

    pure_probs = model.forward_pure_probs(x)
    log_probs = model.forward(x)
    assert float((pure_probs - exp_probs).abs().max().item()) < 1e-12
    assert float((ws.probs - exp_probs).abs().max().item()) < 1e-12
    assert float((log_probs - exp_probs.log()).abs().max().item()) < 1e-11
    assert (
        float(
            (model.points_to_log_probs(ws.predicted_points, ws.vocab_scale) - log_probs)
            .abs()
            .max()
            .item()
        )
        < 1e-12
    )

    manual_nll = float(
        (-log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).mean()).item()
    )
    assert abs(float(model.forward_loss(x, y).item()) - manual_nll) < 1e-12
    with aro_runtime_mode("stage2b"):
        assert abs(float(model.forward_loss(x, y).item()) - manual_nll) < 1e-12

    sess = StaticInferenceSession(model)
    assert (
        float(
            (sess.forward_tail_probs(x, n_tail=5) - pure_probs[:, -5:])
            .abs()
            .max()
            .item()
        )
        < 1e-12
    )
    assert (
        float(
            (sess.forward_tail_log_probs(x, n_tail=5) - log_probs[:, -5:])
            .abs()
            .max()
            .item()
        )
        < 1e-11
    )

    prefill_p, dec_state = sess.prefill(x[:, :5], max_capacity=12)
    assert float((prefill_p - pure_probs[:, 4]).abs().max().item()) < 1e-12
    for pos in range(5, x.shape[1]):
        step_p = sess.decode_step_probs(x[:, pos : pos + 1], dec_state)
        assert float((step_p - pure_probs[:, pos]).abs().max().item()) < 1e-12


@pytest.mark.parametrize("lam", [0.5, 1.0])
def test_readout_norm_bias_sim_invariance_and_pure_ops(lam: float) -> None:
    seed_all(19)
    model_f64 = AROLanguageModel(_make_pure_cfg(norm_bias_lambda=lam)).double()
    with torch.no_grad():
        scales = torch.linspace(
            0.5, 2.0, model_f64.cfg.vocab_size, dtype=torch.float64
        ).view(-1, 1, 1)
        _ = model_f64.token_emb.mul_(scales)
    _ = model_f64.eval()
    x = torch.tensor([[3, 7, 15, 2, 18, 25]], dtype=torch.long)

    q_orth = random_orthogonal(
        4, dtype=torch.float64, generator=torch.Generator().manual_seed(99)
    )
    q_orth[:, 0] = -q_orth[:, 0]
    shift = torch.tensor([1.7, -2.3, 0.9, 3.1], dtype=torch.float64)
    emb_tx = 2.75 * torch.matmul(model_f64.token_emb, q_orth) + shift

    p_base = model_f64.forward_pure_probs(x)
    p_tx = model_f64.forward_pure_probs(x, emb_override=emb_tx)
    assert float((p_base - p_tx).abs().max().item()) < 1e-12

    model_f32 = AROLanguageModel(_make_pure_cfg(norm_bias_lambda=lam))
    _ = model_f32.eval()
    _, audit = audit_pure_forward_ops(
        lambda: model_f32.forward_pure_probs(x), expected_dtype=torch.float32
    )
    assert len(audit.transcendental_ops) == 0


def test_fused_vocab_nll_matches_direct_energy_and_has_exact_grads() -> None:
    """The dot-product form of the fused NLL equals the direct |p - e|^2 - lambda |e|^2 energy NLL."""
    g = torch.Generator().manual_seed(23)
    p = torch.randn(6, 8, dtype=torch.float64, generator=g)
    e = torch.randn(12, 8, dtype=torch.float64, generator=g)
    denom = torch.tensor(4.5, dtype=torch.float64)
    gamma = torch.tensor(12.0, dtype=torch.float64)
    targets = torch.tensor([0, 3, 5, 7, 1, 9], dtype=torch.long)
    lam = 0.5

    def _fused(
        p_: torch.Tensor, e_: torch.Tensor, d_: torch.Tensor, g_: torch.Tensor
    ) -> torch.Tensor:
        return fused_vocab_alg_gap_nll(
            torch.matmul(p_, e_.transpose(0, 1)),
            (p_ * p_).sum(dim=-1),
            (e_ * e_).sum(dim=-1),
            d_,
            targets=targets,
            gamma=g_,
            log2_power=5,
            norm_bias_lambda=lam,
        )

    energy = (
        (p.unsqueeze(1) - e.unsqueeze(0)).square().sum(-1) - lam * e.square().sum(-1)
    ) / denom
    probs = alg_gap_weights(energy, gamma, log2_power=5)
    direct_nll = -probs.gather(-1, targets.unsqueeze(-1)).log().mean()
    assert (
        abs(float(_fused(p, e, denom, gamma).item()) - float(direct_nll.item())) < 1e-12
    )

    inputs = tuple(t.clone().requires_grad_() for t in (p, e, denom, gamma))
    assert torch.autograd.gradcheck(_fused, inputs, eps=1e-6, atol=1e-6)


def test_softmax_readout_loss_is_cross_entropy_of_logits() -> None:
    seed_all(23)
    m_sm = AROLanguageModel(
        _make_pure_cfg(norm_bias_lambda=0.5, readout_mode="softmax")
    ).double()
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    y = torch.tensor([[2, 3, 4, 5]], dtype=torch.long)
    l_sm = m_sm.forward_loss(x, y)
    l_ce = torch.nn.functional.cross_entropy(
        m_sm.forward(x).reshape(-1, 32), y.reshape(-1)
    )
    assert abs(float(l_sm.item()) - float(l_ce.item())) < 1e-12
