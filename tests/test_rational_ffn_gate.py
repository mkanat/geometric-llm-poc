"""Tests for Stage 6b pure-algebraic rational scalar FFN gate and p=128 readout."""

from __future__ import annotations

from dataclasses import asdict

import torch

from aro.geometry import alg_gap_weights, random_orthogonal, rational_sigmoid
from aro.inference import StaticInferenceSession
from aro.kernels import rational_swiglu_packed
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from tests.invariant_checks import audit_pure_forward_ops


def _make_cfg(*, readout_log2_power: int = 5) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=32,
        max_seq_len=32,
        num_channels=4,
        spatial_dim=4,
        emergent_frame_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        attn_log2_power=4,
        readout_log2_power=readout_log2_power,
        scalar_metric_head_dims=(8, 8),
    )


def test_rational_sigmoid_values_symmetry_and_smooth_derivative() -> None:
    # Exact values and smooth derivatives at 0 and in both tails
    pts = torch.tensor(
        [
            -1000.0,
            -100.0,
            -20.0,
            -5.0,
            -1.0,
            -1e-6,
            0.0,
            1e-6,
            1.0,
            5.0,
            20.0,
            100.0,
            1000.0,
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    g = rational_sigmoid(pts)
    assert bool(torch.isfinite(g).all().item())
    assert float(g.min().item()) >= 0.0
    assert float(g.max().item()) <= 1.0
    # g(0) = 0.5 and symmetry g(-z) = 1 - g(z)
    assert abs(float(g[6].item()) - 0.5) < 1e-15
    # g(1) = 1 - 1 / (2 + 1 + 1/2 + 1/6 + 1/24)
    assert abs(float(g[8].item()) - 65.0 / 89.0) < 1e-15
    assert float((g + g.flip(0) - 1.0).abs().max().item()) < 1e-15

    # Exact smooth derivative g'(0) = 0.25 and g'(+-1e-6) ~= 0.25 (zero kink!)
    backward_loss(g.sum())
    assert pts.grad is not None
    assert bool(torch.isfinite(pts.grad).all().item())
    assert abs(float(pts.grad[6].item()) - 0.25) < 1e-15
    assert abs(float(pts.grad[5].item()) - 0.25) < 1e-10
    assert abs(float(pts.grad[7].item()) - 0.25) < 1e-10
    # Monotone strictly positive derivative everywhere finite
    assert float(pts.grad[2:-2].min().item()) > 0.0


def test_rational_sigmoid_fp32_tails_match_fp64() -> None:
    # t**4 / 24 overflows FP32 at 1e12.
    pts32 = torch.tensor(
        [-1e12, -1000.0, -50.0, -5.0, 0.0, 5.0, 50.0, 1000.0, 1e12],
        dtype=torch.float32,
        requires_grad=True,
    )
    pts64 = pts32.detach().double().requires_grad_()
    g32, g64 = rational_sigmoid(pts32), rational_sigmoid(pts64)
    (d32,) = torch.autograd.grad(g32.sum(), pts32)
    (d64,) = torch.autograd.grad(g64.sum(), pts64)
    torch.testing.assert_close(g32.double(), g64, rtol=1e-6, atol=1e-30)
    torch.testing.assert_close(d32.double(), d64, rtol=1e-6, atol=1e-30)


def test_rational_swiglu_packed_gradcheck_including_zero() -> None:
    ab64 = torch.tensor(
        [[0.0, -2.5, 3.1, 0.7, 1.5, -0.4, 2.0, -1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(
        rational_swiglu_packed, (ab64,), eps=1e-6, atol=1e-6
    )


def test_rational_silu_model_purity_sim_invariance_and_static_decode() -> None:
    seed_all(42)
    m_rat = AROLanguageModel(_make_cfg()).eval()
    assert AROLMConfig.from_dict(asdict(m_rat.cfg)) == m_rat.cfg

    # Zero pure-forward transcendentals
    x = torch.tensor([[1, 5, 12, 3, 27, 8, 4, 19]], dtype=torch.long)
    probs, audit = audit_pure_forward_ops(
        lambda: m_rat.forward_pure_probs(x), expected_dtype=torch.float32
    )
    assert len(audit.transcendental_ops) == 0
    assert len(audit.unexpected_dtypes) == 0
    assert abs(float((probs.sum(dim=-1) - 1.0).abs().max().item())) < 1e-6

    # Exact Sim(N) invariance & StaticInferenceSession prefill + incremental decode parity in FP64
    m64 = AROLanguageModel(_make_cfg()).double().eval()
    q_orth = random_orthogonal(
        4, dtype=torch.float64, generator=torch.Generator().manual_seed(77)
    )
    q_orth[:, 0] = -q_orth[:, 0]
    shift = torch.tensor([1.5, -2.0, 0.7, 3.3], dtype=torch.float64)
    p_base = m64.forward_pure_probs(x)
    p_tx = m64.forward_pure_probs(
        x, emb_override=2.5 * torch.matmul(m64.token_emb, q_orth) + shift
    )
    assert float((p_base - p_tx).abs().max().item()) < 1e-12

    sess = StaticInferenceSession(m64)
    assert (
        float(
            (sess.probs_from_points(sess.forward_tail_points(x, n_tail=4)) - p_base[:, -4:]).abs().max().item()
        )
        < 1e-12
    )
    p_last, st = sess.prefill(x[:, :5], max_capacity=12)
    assert float((p_last - p_base[:, 4]).abs().max().item()) < 1e-12
    for pos in range(5, x.shape[1]):
        assert (
            float(
                (sess.decode_step_probs(x[:, pos : pos + 1], st) - p_base[:, pos])
                .abs()
                .max()
                .item()
            )
            < 1e-12
        )


def test_p128_readout_purity_extreme_gaps_and_static_decode() -> None:
    seed_all(42)
    m = AROLanguageModel(_make_cfg(readout_log2_power=7)).eval()
    x = torch.tensor([[2, 9, 14, 1, 22, 6, 30, 31]], dtype=torch.long)

    probs, audit = audit_pure_forward_ops(
        lambda: m.forward_pure_probs(x), expected_dtype=torch.float32
    )
    assert len(audit.transcendental_ops) == 0
    assert abs(float((probs.sum(dim=-1) - 1.0).abs().max().item())) < 1e-6

    # Extreme gaps vanish instead of overflowing with log2_power=7 (p=128)
    w = alg_gap_weights(
        torch.tensor([[0.0, 1.0, 1e3, 1e6, 1e9]], dtype=torch.float32),
        torch.tensor(16.0, dtype=torch.float32),
        log2_power=7,
    )
    near = (1.0 + 16.0 / 128.0) ** -128
    expected = torch.tensor([[1.0, near, 0.0, 0.0, 0.0]]) / (1.0 + near)
    torch.testing.assert_close(w, expected, rtol=1e-5, atol=0)

    m64 = m.double().eval()
    p_base = m64.forward_pure_probs(x)
    sess = StaticInferenceSession(m64)
    p_last, st = sess.prefill(x[:, :5], max_capacity=12)
    assert float((p_last - p_base[:, 4]).abs().max().item()) < 1e-12
    for pos in range(5, x.shape[1]):
        p_step = sess.decode_step_probs(x[:, pos : pos + 1], st)
        assert float((p_step - p_base[:, pos]).abs().max().item()) < 1e-12
