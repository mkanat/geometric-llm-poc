from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch

from aro.geometry import (
    bipolar_pair_dist_sq,
    build_emergent_spatial_frame,
    document_starts,
    frame_role_axes,
    random_orthogonal,
    safe_div,
    safe_sqrt,
    zero_sum_contrast_matrix,
)
from aro.kernels import document_distances
from aro.layers import AROLayer, AROLayerConfig
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from tests.invariant_checks import (
    anchored_prefix_rms_scale,
    channel_pairwise_dist_sq,
    pairwise_rms_scale_oracle,
)


@pytest.mark.parametrize("spatial_dim", [2, 3, 17])
def test_aro_layer_sim_equivariance_arbitrary_n(spatial_dim: int) -> None:
    seed_all(10 + spatial_dim)
    cfg = AROLayerConfig(
        num_channels=8,
        n_heads=4,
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


def test_document_distances_form_a_metric() -> None:
    seed_all(7)
    x = torch.randn(1, 1, 7, 8, 6, dtype=torch.float64)
    starts = torch.zeros((1, 7), dtype=torch.long)
    d_mat = safe_sqrt(document_distances(x, None, starts))[(0, 0)]
    assert torch.equal(d_mat > 0.0, ~torch.eye(7, dtype=torch.bool))
    assert float((d_mat - d_mat.T).abs().max().item()) < 1e-12
    assert _triangle_inequality_defect(d_mat) < 1e-12


def test_aro_layer_gradients_match_finite_differences_across_documents() -> None:
    seed_all(7)
    cfg = AROLayerConfig(num_channels=2, n_heads=2, scalar_dim=4, scalar_mult=1)
    layer = AROLayer(cfg).double()
    frame = build_emergent_spatial_frame(
        torch.randn(8, 2, 3, dtype=torch.float64), zero_sum_contrast_matrix(3, 8).double()
    )
    roles = frame_role_axes(frame, cfg.num_channels)
    starts = document_starts(torch.tensor([[1, 0, 3, 4]]), 0)
    x = torch.randn(1, 4, 2, 3, dtype=torch.float64, requires_grad=True)
    s = torch.randn(1, 4, 4, dtype=torch.float64, requires_grad=True)

    # gradcheck perturbs each listed tensor in place, so the layer sees its own weights change.
    def run(*_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return layer.forward(
            x, s, ref_scale=frame.vocab_scale, frame_axes=roles, starts=starts
        )

    assert torch.autograd.gradcheck(run, (x, s, *layer.parameters()))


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


def test_aro_lm_config_from_dict_round_trips_and_validates() -> None:
    cfg = AROLMConfig(vocab_size=4096, spatial_dim=64, num_channels=2, n_heads=2, scalar_dim=8)
    raw = asdict(cfg)
    assert AROLMConfig.from_dict(raw) == cfg
    with pytest.raises(ValueError, match="Missing required"):
        _ = AROLMConfig.from_dict({"spatial_dim": 8})
    with pytest.raises(TypeError, match="integer"):
        _ = AROLMConfig.from_dict({**raw, "spatial_dim": True})


def test_frame_contrasts_are_rebuilt_exactly_instead_of_saved() -> None:
    cfg = AROLMConfig(
        vocab_size=4096,
        spatial_dim=64,
        num_channels=2,
        n_layers=1,
        n_heads=2,
        scalar_dim=8,
    )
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


def test_emergent_frame_is_orthonormal_and_sim_equivariant() -> None:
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


def test_bipolar_pair_distances_match_shifted_points_and_reverse() -> None:
    seed_all(123)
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


def test_safe_sqrt_and_div_are_zero_with_zero_gradient_at_the_singularity() -> None:
    x = torch.tensor([0.0, 4.0], requires_grad=True)
    root = safe_sqrt(x)
    assert torch.equal(root, torch.tensor([0.0, 2.0]))
    (grad,) = torch.autograd.grad(root.sum(), x)
    assert torch.equal(grad, torch.tensor([0.0, 0.25]))

    num = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    den = torch.tensor([0.0, 4.0, -2.0], requires_grad=True)
    ratio = safe_div(num, den)
    assert torch.equal(ratio, torch.tensor([0.0, 0.5, -1.5]))
    g_num, g_den = torch.autograd.grad(ratio.sum(), (num, den))
    assert torch.equal(g_num, torch.tensor([0.0, 0.25, -0.5]))
    assert torch.equal(g_den, torch.tensor([0.0, -0.125, -0.75]))


@pytest.mark.parametrize("seq_len", [1, 5])
def test_causal_prefix_scale_matches_quadratic_oracle_and_gradcheck(seq_len: int) -> None:
    seed_all(55)
    ref_scale = torch.tensor(1.5, dtype=torch.float64)
    u = torch.randn(1, 2, seq_len, 2, 3, dtype=torch.float64, requires_grad=True)
    ref = pairwise_rms_scale_oracle(
        channel_pairwise_dist_sq(u), ref_scale=ref_scale, ref_weight=1e-3
    )

    def scale(t: torch.Tensor) -> torch.Tensor:
        return anchored_prefix_rms_scale(t, ref_scale=ref_scale)

    torch.testing.assert_close(scale(u), ref, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(scale, (u,))


def test_causal_prefix_scale_of_coincident_points_is_the_reference_scale() -> None:
    scale = anchored_prefix_rms_scale(
        torch.full((1, 1, 3, 2, 3), 7.5), ref_scale=torch.tensor(2.0), ref_weight=1.0
    )
    assert torch.equal(scale, torch.full((1, 1, 3, 1), 2.0))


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
