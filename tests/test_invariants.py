from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch

from aro.geometry import (
    bipolar_pair_dist_sq,
    build_emergent_spatial_frame,
    channel_pairwise_dist_sq,
    clear_static_geometry_cache,
    document_starts,
    frame_role_axes,
    measure_embedding_geometry,
    prewarm_static_geometry_cache,
    random_orthogonal,
    safe_div,
    safe_sqrt,
    time_ruler_matrix,
    zero_sum_contrast_matrix,
)
from aro.kernels import fused_causal_prefix_rms_scale
from aro.layers import AROLayer, AROLayerConfig
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from tests.invariant_checks import pairwise_rms_scale_oracle


@pytest.mark.parametrize("spatial_dim", [2, 3, 17])
def test_aro_layer_sim_equivariance_arbitrary_n(spatial_dim: int) -> None:
    seed_all(10 + spatial_dim)
    cfg = AROLayerConfig(
        num_channels=8,
        n_heads=4,
        head_channels=2,
        hidden_channels=12,
        scalar_dim=16,
    )
    layers = [AROLayer(cfg).double() for _ in range(2)]
    emb = torch.randn(32, 8, spatial_dim, dtype=torch.float64)
    contrasts = zero_sum_contrast_matrix(spatial_dim, 32).double()
    x = emb[:5].unsqueeze(0)
    s = torch.randn(1, 5, 16, dtype=torch.float64)

    def run(
        x_in: torch.Tensor, s_in: torch.Tensor, emb_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        frame = build_emergent_spatial_frame(emb_in, contrasts)
        roles = frame_role_axes(frame, cfg.num_channels)
        cur_x, cur_s = x_in, s_in
        for layer in layers:
            cur_x, cur_s = layer.forward(
                cur_x,
                cur_s,
                ref_scale=frame.vocab_scale,
                frame_axes=roles,
            )
        return cur_x, cur_s

    y_base, s_base = run(x, s, emb)

    # Translation equivariance
    shift = torch.randn(1, 1, spatial_dim, dtype=torch.float64) * 250.0
    y_out, s_out = run(x + shift.unsqueeze(1), s, emb + shift)
    assert float((y_out - (y_base + shift.unsqueeze(1))).abs().max().item()) < 1e-11
    assert float((s_out - s_base).abs().max().item()) < 1e-11

    # O(N) rotation/reflection equivariance (sec. 23 Roundness)
    rot = random_orthogonal(spatial_dim, include_reflection=True, dtype=torch.float64)
    y_out, s_out = run(x @ rot.T, s, emb @ rot.T)
    assert float((y_out - (y_base @ rot.T)).abs().max().item()) < 1e-11
    assert float((s_out - s_base).abs().max().item()) < 1e-11

    # Positive scale equivariance across 10 orders of magnitude (sec. 22 Flatness)
    for lam in (1e-4, 10.0, 1e5):
        y_out, s_out = run(x * lam, s, emb * lam)
        rel_err = float((y_out - y_base * lam).abs().max().item()) / (
            lam * float(y_base.abs().max().item())
        )
        assert rel_err < 1e-11
        assert float((s_out - s_base).abs().max().item()) < 1e-11


def _triangle_inequality_defect(d_mat: torch.Tensor) -> float:
    """Return max violation max_{i,j,k}(D_ik - D_ij - D_jk), <= 0 for an exact metric."""
    diff = d_mat.unsqueeze(1) - (d_mat.unsqueeze(2) + d_mat.unsqueeze(0))
    return float(diff.max().clamp_min(0.0).item())


def test_pairwise_metric_symmetry_triangle_inequality_and_layer_grads() -> None:
    seed_all(7)
    cfg = AROLayerConfig(num_channels=8, n_heads=4, scalar_dim=16)
    layer = AROLayer(cfg).double()
    _ = layer.train(mode=True)
    emb = torch.randn(24, 8, 6, dtype=torch.float64)
    contrasts = zero_sum_contrast_matrix(6, 24).double()
    frame = build_emergent_spatial_frame(emb, contrasts)
    roles = frame_role_axes(frame, cfg.num_channels)

    x = torch.randn(2, 7, 8, 6, dtype=torch.float64, requires_grad=True)
    s = torch.randn(2, 7, 16, dtype=torch.float64, requires_grad=True)
    d_mat = safe_sqrt(channel_pairwise_dist_sq(x.detach()))[0]
    assert float((d_mat - d_mat.T).abs().max().item()) < 1e-12
    assert _triangle_inequality_defect(d_mat) < 1e-12

    starts = document_starts(torch.tensor([[1, 2, 0, 3, 4, 5, 6], [2, 3, 4, 0, 5, 6, 7]]), 0)
    y, s_out = layer.forward(
        x, s, ref_scale=frame.vocab_scale, frame_axes=roles, starts=starts
    )
    backward_loss(y.pow(2).sum() + s_out.pow(2).sum())
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert s.grad is not None
    assert torch.isfinite(s.grad).all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_channels": 0}, "num_channels"),
        ({"n_heads": 3}, "even"),
        ({"n_heads": 0}, "positive"),
        ({"scalar_dim": 0}, "scalar_dim"),
        ({"scalar_metric_head_dim": 0}, "scalar_metric_head_dim"),
        ({"scalar_ffn_hidden_dim": 0}, "scalar_ffn_hidden_dim"),
    ],
)
def test_aro_layer_config_validation(kwargs: dict[str, int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _ = AROLayerConfig(**kwargs)


def test_frame_contrast_rounding_and_config_compatibility() -> None:
    cfg = AROLMConfig(
        vocab_size=4096,
        spatial_dim=64,
        num_channels=2,
        n_layers=1,
        n_heads=2,
        scalar_dim=8,
    )
    raw = asdict(cfg)
    assert AROLMConfig.from_dict(raw) == cfg
    # Retired keys with inert Arm C values still load cleanly; non-inert values fail.
    assert AROLMConfig.from_dict({**raw, "legacy_frame_sqrt": False, "use_witness": False}) == cfg
    with pytest.raises(ValueError, match="legacy_frame_sqrt"):
        _ = AROLMConfig.from_dict({**raw, "legacy_frame_sqrt": True})
    with pytest.raises(ValueError, match="use_witness"):
        _ = AROLMConfig.from_dict({**raw, "use_witness": True})
    with pytest.raises(ValueError, match="Missing required"):
        _ = AROLMConfig.from_dict({"spatial_dim": 8})
    with pytest.raises(TypeError, match="integer"):
        _ = AROLMConfig.from_dict({**raw, "spatial_dim": True})

    weights = torch.randn((64, 4096), generator=torch.Generator().manual_seed(777))
    centered = weights - weights.mean(-1, keepdim=True)
    squared = centered.square().sum(-1, keepdim=True)
    model = AROLanguageModel(cfg)
    state = model.state_dict()
    assert "frame_contrasts" not in state
    # Independent scalar reference, rounded to FP32 before division.
    roots = torch.tensor([math.sqrt(x.item()) for x in squared], dtype=torch.float32)
    assert torch.equal(model.frame_contrasts, centered / roots[:, None])
    reloaded = AROLanguageModel(cfg)
    _ = reloaded.load_state_dict(state, strict=True)
    assert torch.equal(reloaded.frame_contrasts, model.frame_contrasts)


def test_emergent_frame_and_cross_dist() -> None:
    seed_all(123)
    with pytest.raises(ValueError, match="emergent spatial reference frame"):
        _ = zero_sum_contrast_matrix(num_axes=7, num_points=7)

    emb = torch.randn(32, 8, 7, dtype=torch.float64)
    contrasts = zero_sum_contrast_matrix(7, 32).double()
    frame = build_emergent_spatial_frame(emb, contrasts)
    assert (
        float(
            (frame.q_axes @ frame.q_axes.T - torch.eye(7, dtype=torch.float64))
            .abs()
            .max()
            .item()
        )
        < 1e-12
    )

    rot = random_orthogonal(7, include_reflection=True, dtype=torch.float64)
    shift = torch.randn(1, 1, 7, dtype=torch.float64) * 50.0
    frame_t = build_emergent_spatial_frame((emb * 13.5) @ rot.T + shift, contrasts)
    assert float((frame_t.q_axes - frame.q_axes @ rot.T).abs().max().item()) < 1e-11
    assert math.isclose(
        float(frame_t.coord_scale.item()),
        float(frame.coord_scale.item()) * 13.5,
        rel_tol=1e-11,
    )
    roles_t = frame_role_axes(frame_t, 8)
    roles_expected = (frame_role_axes(frame, 8) * 13.5) @ rot.T
    assert float((roles_t - roles_expected).abs().max().item()) < 1e-11

    u = torch.randn(2, 2, 4, 3, 5, dtype=torch.float64)
    r = torch.randn(1, 2, 1, 3, 5, dtype=torch.float64)
    d2_pair = bipolar_pair_dist_sq(channel_pairwise_dist_sq(u), u, r)
    d2_pos_ref = ((u.unsqueeze(-4) - (u + r).unsqueeze(-3)) ** 2).sum(dim=(-2, -1))
    d2_neg_ref = ((u.unsqueeze(-4) - (u - r).unsqueeze(-3)) ** 2).sum(dim=(-2, -1))
    assert float((d2_pair[:, 0::2] - d2_pos_ref).abs().max().item()) < 1e-12
    assert float((d2_pair[:, 1::2] - d2_neg_ref).abs().max().item()) < 1e-12
    # Exact Lean theorem `bipolarHeadDist_reversal`: twin bipolar pairs reverse identically.
    assert float((d2_pair[:, 0::2] - d2_pair[:, 1::2].transpose(-1, -2)).abs().max().item()) < 1e-12


def test_bipolar_role_equivariance_with_and_without_eod() -> None:
    seed_all(124)
    emb = torch.randn(24, 8, 7, dtype=torch.float64)
    contrasts = zero_sum_contrast_matrix(7, 24).double()
    frame = build_emergent_spatial_frame(emb, contrasts)
    layer = AROLayer(AROLayerConfig(num_channels=8, n_heads=4, scalar_dim=16)).double()
    x = emb[:6].unsqueeze(0)
    s = torch.randn(1, 6, 16, dtype=torch.float64)
    starts = document_starts(torch.tensor([[1, 2, 0, 3, 4, 5]]), 0)

    rot = random_orthogonal(7, include_reflection=True, dtype=torch.float64)
    shift = torch.randn(1, 1, 7, dtype=torch.float64) * 50.0
    frame_t = build_emergent_spatial_frame((emb * 13.5) @ rot.T + shift, contrasts)
    for cur_starts in (None, starts):
        y, s_out = layer.forward(
            x,
            s,
            ref_scale=frame.vocab_scale,
            frame_axes=frame_role_axes(frame, 8),
            starts=cur_starts,
        )
        y_t, s_t = layer.forward(
            (x * 13.5) @ rot.T + shift.unsqueeze(1),
            s,
            ref_scale=frame_t.vocab_scale,
            frame_axes=frame_role_axes(frame_t, 8),
            starts=cur_starts,
        )
        assert (
            float((y_t - ((y * 13.5) @ rot.T + shift.unsqueeze(1))).abs().max().item())
            < 1e-10
        )
        assert float((s_t - s_out).abs().max().item()) < 1e-10


def test_aro_lm_end_to_end_sim_invariance_arbitrary_n() -> None:
    seed_all(21)
    for spatial_dim, frame_dim, eod_id in (
        (6, 6, 0),
        (10, 6, None),
        (14, None, 0),
    ):
        cfg = AROLMConfig(
            vocab_size=24,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=spatial_dim,
            emergent_frame_dim=frame_dim,
            n_layers=2,
            n_heads=4,
            scalar_dim=16,
            eod_token_id=eod_id,
        )
        lm = AROLanguageModel(cfg).double()
        ids = torch.randint(0, 24, (2, 8))
        pts_base, _ = lm._forward_points(ids)  # pyright: ignore[reportPrivateUsage]
        lp_base = lm.forward(ids)
        probs_base = lm.forward_pure_probs(ids)

        rot = random_orthogonal(spatial_dim, include_reflection=True, dtype=torch.float64)
        shift = torch.randn(1, 1, spatial_dim, dtype=torch.float64) * 100.0
        lam = 25.0
        emb_t = (lm.token_emb * lam) @ rot.T + shift
        pts_t, _ = lm._forward_points(ids, emb_override=emb_t)  # pyright: ignore[reportPrivateUsage]
        lp_t = lm.forward(ids, emb_override=emb_t)
        probs_t = lm.forward_pure_probs(ids, emb_override=emb_t)
        assert float((lp_base - lp_t).abs().max().item()) < 1e-10
        assert float((probs_base - probs_t).abs().max().item()) < 1e-10
        expected_pts = (pts_base * lam) @ rot.T + shift.unsqueeze(1)
        assert float((pts_t - expected_pts).abs().max().item()) < 1e-10


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"vocab_size": 16, "spatial_dim": 4, "eod_token_id": 16}, "eod_token_id"),
        (
            {"vocab_size": 16, "spatial_dim": 4, "n_layers": 2, "scalar_ffn_hidden_dims": (8,)},
            "scalar_ffn_hidden_dims",
        ),
        (
            {"vocab_size": 16, "spatial_dim": 4, "n_layers": 2, "scalar_metric_head_dims": (4,)},
            "scalar_metric_head_dims",
        ),
        ({"vocab_size": 4, "spatial_dim": 4}, "must exceed"),
        ({"vocab_size": 16, "spatial_dim": 4, "emergent_frame_dim": 5}, "emergent_frame_dim"),
        ({"vocab_size": 16, "spatial_dim": 4, "emergent_frame_dim": 0}, "emergent_frame_dim"),
    ],
)
def test_aro_lm_config_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _ = AROLMConfig.from_dict(kwargs)


def test_geometry_safe_ops_prefix_scale_and_diagnostics() -> None:
    zeros = torch.zeros(3, requires_grad=True)
    sq = safe_sqrt(zeros)
    assert float(sq.sum().item()) <= 1e-15
    backward_loss(sq.sum())
    assert zeros.grad is not None
    assert float(zeros.grad.abs().sum().item()) <= 1e-15

    res_div = safe_div(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 4.0]))
    assert math.isclose(float(res_div[0].item()), 0.0)
    assert math.isclose(float(res_div[1].item()), 0.5)

    sc = pairwise_rms_scale_oracle(
        torch.zeros(2, 3, 3), ref_scale=torch.tensor(2.0), ref_weight=1.0
    )
    torch.testing.assert_close(sc, torch.full_like(sc, 2.0))

    # O(L) causal prefix RMS scale matches O(L^2) oracle and passes gradcheck.
    seed_all(55)
    for seq_len in (1, 5):
        u = torch.randn(1, 2, seq_len, 2, 3, dtype=torch.float64, requires_grad=True)
        d2 = channel_pairwise_dist_sq(u)
        ref = pairwise_rms_scale_oracle(
            d2, ref_scale=torch.tensor(1.5, dtype=torch.float64), ref_weight=1e-3
        )
        got = fused_causal_prefix_rms_scale(
            u, ref_scale=torch.tensor(1.5, dtype=torch.float64), ref_weight=1e-3
        )
        torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)

        def _scale_fn(t: torch.Tensor) -> torch.Tensor:
            return fused_causal_prefix_rms_scale(
                t, ref_scale=torch.tensor(1.5, dtype=torch.float64), ref_weight=1e-3
            )

        assert torch.autograd.gradcheck(_scale_fn, (u,))

    # Embedding geometry diagnostics cover zero-delta, nonzero-delta, and degenerate-zero branches.
    emb = torch.randn(16, 4, 5, dtype=torch.float64)
    g0 = measure_embedding_geometry(emb)
    assert g0["vocab_scale"] > 0.0
    assert g0["cov_eff_rank"] > 1.0
    g_same = measure_embedding_geometry(emb, prev_emb=emb)
    assert g_same["radial_update_frac"] == pytest.approx(0.0)
    g_step = measure_embedding_geometry(emb + 0.1 * torch.randn_like(emb), prev_emb=emb)
    assert g_step["rel_step_rho"] > 0.0
    g_zero = measure_embedding_geometry(torch.zeros_like(emb))
    assert g_zero["vocab_scale"] == pytest.approx(0.0)
    assert g_zero["centroid_norm_ratio"] == pytest.approx(0.0)
    assert g_zero["cov_eff_rank"] == pytest.approx(0.0)

    clear_static_geometry_cache()
    prewarm_static_geometry_cache(8, torch.device("cpu"), torch.float32)


def test_time_ruler_is_a_function_of_token_separation() -> None:
    pos = torch.arange(5, dtype=torch.float64)
    sep = (pos[:, None] - pos[None, :]).abs()
    assert torch.equal(time_ruler_matrix(5, dtype=torch.float64), sep)


def test_random_orthogonal_reflections_and_rotations() -> None:
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        rot_no_ref = random_orthogonal(4, include_reflection=False, generator=gen)
        assert (
            float((rot_no_ref @ rot_no_ref.T - torch.eye(4)).abs().max().item()) < 1e-5
        )
        assert float(torch.det(rot_no_ref).item()) == pytest.approx(1.0, abs=1e-5)
    dets = [
        float(
            torch.det(
                random_orthogonal(
                    4,
                    include_reflection=True,
                    generator=torch.Generator().manual_seed(seed),
                )
            ).item()
        )
        for seed in range(20)
    ]
    assert any(d < 0.0 for d in dets)
    assert any(d > 0.0 for d in dets)
