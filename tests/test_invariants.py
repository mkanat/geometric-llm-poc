from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch

from aro.geometry import (
    bipolar_pair_dist_sq,
    build_emergent_spatial_frame,
    build_equivariant_point_channels,
    channel_pairwise_dist,
    channel_pairwise_dist_sq,
    check_triangle_inequality_defect,
    effective_angle_deg,
    frame_role_axes,
    gram_schmidt_orthogonalize,
    pairwise_rms_scale,
    random_orthogonal,
    safe_div,
    safe_sqrt,
    time_ruler_matrix,
    zero_sum_contrast_matrix,
)
from aro.layers import AROLayer, AROLayerConfig, MetricGapAttention
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.aro_relational import (
    AROBipolarKG,
    AROEntityBinder,
    AROGeometricConstructor,
    AROSoupForestsModel,
    EntityBinderConfig,
    GeometricConstructorConfig,
)
from aro.models.baselines import (
    BilinearKGBaseline,
    StandardEntityBinder,
    StandardSoupForestsBaseline,
    TransformerGeometricBaseline,
)
from aro.nn_utils import backward_loss, seed_all


@pytest.mark.parametrize("spatial_dim", [2, 3, 17])
def test_aro_layer_sim_equivariance_arbitrary_n(spatial_dim: int) -> None:
    seed_all(10 + spatial_dim)
    cfg = AROLayerConfig(
        num_channels=8,
        n_heads=4,
        head_channels=2,
        hidden_channels=12,
        scalar_dim=16,
        use_time_ruler=True,
        causal=False,
    )
    layers = [AROLayer(cfg).double() for _ in range(2)]
    x = torch.randn(1, 5, 8, spatial_dim, dtype=torch.float64)
    s = torch.randn(1, 5, 16, dtype=torch.float64)

    def run(
        x_in: torch.Tensor, s_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur_x = x_in
        cur_s: torch.Tensor | None = s_in
        for layer in layers:
            cur_x, cur_s = layer.forward(cur_x, cur_s)
        assert cur_s is not None
        return cur_x, cur_s

    y_base, s_base = run(x, s)

    # Translation equivariance
    shift = torch.randn(1, 1, 1, spatial_dim, dtype=torch.float64) * 250.0
    y_tr, s_tr = run(x + shift, s)
    assert float((y_tr - (y_base + shift)).abs().max().item()) < 1e-11
    assert float((s_tr - s_base).abs().max().item()) < 1e-11

    # O(N) rotation/reflection equivariance (sec. 23 Roundness)
    rot = random_orthogonal(spatial_dim, include_reflection=True, dtype=torch.float64)
    y_rot, s_rot = run(x @ rot.T, s)
    assert float((y_rot - (y_base @ rot.T)).abs().max().item()) < 1e-11
    assert float((s_rot - s_base).abs().max().item()) < 1e-11

    # Positive scale equivariance across 10 orders of magnitude (sec. 22 Flatness)
    for lam in (1e-4, 10.0, 1e5):
        y_sc, s_sc = run(x * lam, s)
        rel_err = float((y_sc - y_base * lam).abs().max().item()) / (
            lam * float(y_base.abs().max().item())
        )
        assert rel_err < 1e-11
        assert float((s_sc - s_base).abs().max().item()) < 1e-11


def test_sec23_bisector_unbiasedness_vs_transformer() -> None:
    seed_all(42)
    dim, num_ch = 10, 8
    cfg = AROLayerConfig(num_channels=num_ch, n_heads=4, scalar_dim=0, causal=False)
    aro_stack = [AROLayer(cfg).double() for _ in range(4)]

    u = torch.randn(dim, dtype=torch.float64)
    u = safe_div(u, safe_sqrt((u * u).sum()))
    r_bis = torch.eye(dim, dtype=torch.float64) - 2.0 * torch.outer(u, u)

    pt_a = torch.randn(num_ch, dim, dtype=torch.float64)
    raw_pq = torch.randn(2, num_ch, dim, dtype=torch.float64)
    pq = raw_pq - (raw_pq @ u).unsqueeze(-1) * u
    pt_m = 0.5 * (pq[0] + pq[1])
    y = torch.stack([pt_a, pt_a @ r_bis.T, pq[0], pq[1], pt_m], dim=0).unsqueeze(0)

    for layer in aro_stack:
        y, _ = layer.forward(y)
    dists = channel_pairwise_dist(y)[0]
    assert abs(float(dists[(4, 0)].item()) - float(dists[(4, 1)].item())) < 1e-12


def test_metric_attention_symmetry_and_triangle_inequality() -> None:
    seed_all(7)
    cfg = AROLayerConfig(
        num_channels=8,
        n_heads=4,
        scalar_dim=16,
        use_time_ruler=True,
        time_ruler_mode="linear",
        causal=False,
        dropout=0.1,
    )
    layer = AROLayer(cfg).double()
    _ = layer.train(mode=True)
    x = torch.randn(2, 7, 8, 6, dtype=torch.float64, requires_grad=True)
    s = torch.randn(2, 7, 16, dtype=torch.float64, requires_grad=True)
    mask = torch.ones(2, 1, 7, 7, dtype=torch.bool)
    mask[:, :, :, -1] = False
    mask[:, :, -1, -1] = True

    y, s_out, diag = layer.forward_with_diagnostics(x, s, attn_mask=mask)
    assert s_out is not None
    for h in range(cfg.n_heads):
        d_mat = diag.d_sem[(0, h)]
        assert float((d_mat - d_mat.T).abs().max().item()) < 1e-12
        assert check_triangle_inequality_defect(d_mat) < 1e-12

    backward_loss(y.pow(2).sum() + s_out.pow(2).sum())
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert s.grad is not None
    assert torch.isfinite(s.grad).all()


def test_geometric_constructor_sim_equivariance_and_grads() -> None:
    seed_all(99)
    model = AROGeometricConstructor(
        GeometricConstructorConfig(
            num_channels=8, n_layers=2, n_heads=4, num_witnesses=2
        )
    ).double()
    pts = torch.randn(3, 4, 12, dtype=torch.float64, requires_grad=True)
    pred, res = model.forward(pts)
    _ = res
    backward_loss(pred.pow(2).sum())
    assert pts.grad is not None
    assert torch.isfinite(pts.grad).all()

    with torch.no_grad():
        rot = random_orthogonal(12, dtype=torch.float64)
        shift = torch.randn(1, 1, 12, dtype=torch.float64) * 50.0
        lam = 37.5
        pred_t, _ = model.forward((pts * lam) @ rot.T + shift)
        expected = (pred * lam) @ rot.T + shift.squeeze(1)
        assert float((pred_t - expected).abs().max().item()) < 1e-10


def test_frame_contrast_rounding_and_checkpoint_compatibility() -> None:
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
    archived = AROLMConfig.from_dict({**raw, "legacy_frame_sqrt": True})
    assert archived.legacy_frame_sqrt
    del raw["legacy_frame_sqrt"]
    assert not AROLMConfig.from_dict(raw).legacy_frame_sqrt
    with pytest.raises(TypeError, match="legacy_frame_sqrt"):
        _ = AROLMConfig.from_dict({**raw, "legacy_frame_sqrt": "false"})

    weights = torch.randn((64, 4096), generator=torch.Generator().manual_seed(777))
    centered = weights - weights.mean(-1, keepdim=True)
    squared = centered.square().sum(-1, keepdim=True)
    native = AROLanguageModel(archived)
    assert torch.equal(native.frame_contrasts, centered / squared.sqrt())
    state = native.state_dict()
    assert "frame_contrasts" not in state
    model = AROLanguageModel(cfg)
    _ = model.load_state_dict(state, strict=True)
    # Independent scalar reference, rounded to FP32 before division.
    roots = torch.tensor([math.sqrt(x.item()) for x in squared], dtype=torch.float32)
    assert torch.equal(model.frame_contrasts, centered / roots[:, None])
    _ = native.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(native.frame_contrasts, centered / squared.sqrt())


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


def test_bipolar_role_reversibility_and_equivariance() -> None:
    seed_all(124)
    with pytest.raises(ValueError, match="even n_heads"):
        _ = MetricGapAttention(
            AROLayerConfig(num_channels=8, n_heads=3, use_bipolar_roles=True)
        )

    emb = torch.randn(24, 8, 7, dtype=torch.float64)
    contrasts = zero_sum_contrast_matrix(7, 24).double()
    frame = build_emergent_spatial_frame(emb, contrasts)
    layer = AROLayer(
        AROLayerConfig(
            num_channels=8,
            n_heads=4,
            scalar_dim=16,
            use_bipolar_roles=True,
            use_time_ruler=False,
            causal=False,
        )
    ).double()
    x = emb[:6].unsqueeze(0)
    s = torch.randn(1, 6, 16, dtype=torch.float64)
    with pytest.raises(ValueError, match="frame_axes"):
        _ = layer.forward(x, s, frame_axes=None)
    y, s_out, diag = layer.forward_with_diagnostics(
        x, s, frame_axes=frame_role_axes(frame, 8)
    )
    assert s_out is not None
    # Exact Lean theorem `bipolarHeadDistSq_expansion` & `bipolarHeadDist_reversal`:
    # Vector twin bipolar pairs reverse identically (`d_sem[2k] == d_sem[2k+1]^T`)!
    for pair_idx in range(2):
        assert (
            float(
                (diag.d_sem[(0, 2 * pair_idx)] - diag.d_sem[(0, 2 * pair_idx + 1)].T)
                .abs()
                .max()
                .item()
            )
            < 1e-12
        )

    # Exact Sim(7) equivariance with paired bipolar roles
    rot = random_orthogonal(7, include_reflection=True, dtype=torch.float64)
    shift = torch.randn(1, 1, 7, dtype=torch.float64) * 50.0
    frame_t = build_emergent_spatial_frame((emb * 13.5) @ rot.T + shift, contrasts)
    y_t, s_t = layer.forward(
        (x * 13.5) @ rot.T + shift.unsqueeze(1),
        s,
        frame_axes=frame_role_axes(frame_t, 8),
    )
    assert s_t is not None
    assert (
        float((y_t - ((y * 13.5) @ rot.T + shift.unsqueeze(1))).abs().max().item())
        < 1e-10
    )
    assert float((s_t - s_out).abs().max().item()) < 1e-10


def test_aro_lm_end_to_end_sim_invariance_arbitrary_n() -> None:
    seed_all(21)
    for spatial_dim, use_roles, use_frame, s_dim in (
        (6, True, True, 16),
        (10, True, False, 16),
        (14, False, True, 0),
    ):
        cfg = AROLMConfig(
            vocab_size=24,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=spatial_dim,
            n_layers=2,
            n_heads=4,
            scalar_dim=s_dim,
            dropout=0.0,
            use_bipolar_roles=use_roles,
            use_spatial_frame=use_frame,
        )
        lm = AROLanguageModel(cfg).double()
        ids = torch.randint(0, 24, (2, 8))
        ws_base = lm.forward_with_workspace(ids)

        rot = random_orthogonal(spatial_dim, dtype=torch.float64)
        shift = torch.randn(1, 1, spatial_dim, dtype=torch.float64) * 100.0
        lam = 25.0
        emb_t = (lm.token_emb * lam) @ rot.T + shift
        ws_t = lm.forward_with_workspace(ids, emb_override=emb_t)
        assert float((ws_base.logits - ws_t.logits).abs().max().item()) < 1e-10
        expected_pts = (ws_base.predicted_points * lam) @ rot.T + shift.unsqueeze(1)
        assert float((ws_t.predicted_points - expected_pts).abs().max().item()) < 1e-10


def test_bipolar_kg_exact_reversal() -> None:
    seed_all(5)
    kg = AROBipolarKG(num_entities=12, num_relations=4, spatial_dim=10)
    a = torch.tensor([0, 2, 4])
    b = torch.tensor([1, 3, 5])
    rel = torch.tensor([0, 1, 2])
    rel2 = torch.tensor([1, 2, 3])
    fwd = kg.query_logits(a, rel, reverse=False)
    rev = kg.query_logits(b, rel, reverse=True)
    for idx in range(3):
        assert math.isclose(
            float(fwd[(idx, int(b[idx].item()))].item()),
            float(rev[(idx, int(a[idx].item()))].item()),
            rel_tol=1e-5,
            abs_tol=1e-5,
        )
    # Two-hop queries reverse exactly as well: dist(a + v1 + v2, b) == dist(b - v1 - v2, a).
    fwd2 = kg.query_logits(a, rel, reverse=False, hop2_rel_ids=rel2)
    rev2 = kg.query_logits(b, rel, reverse=True, hop2_rel_ids=rel2)
    idx = torch.arange(3)
    torch.testing.assert_close(fwd2[(idx, b)], rev2[(idx, a)], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(fwd2[(idx, b)], fwd[(idx, b)])


def test_non_coincidence_energy_penalizes_only_coincident_entities() -> None:
    seed_all(8)
    kg = AROBipolarKG(num_entities=4, num_relations=2, spatial_dim=4)
    with torch.no_grad():
        _ = kg.entities.copy_(torch.eye(4) * 10.0)
    assert float(kg.non_coincidence_loss().item()) <= 0.0
    with torch.no_grad():
        _ = kg.entities[1].copy_(kg.entities[0])
    assert float(kg.non_coincidence_loss().item()) > 0.0


def test_bilinear_kg_baseline_reverse_query_swaps_projections() -> None:
    seed_all(5)
    bilin = BilinearKGBaseline(num_entities=12, num_relations=4, spatial_dim=10)
    a = torch.tensor([0, 2, 4])
    b = torch.tensor([1, 3, 5])
    rel = torch.tensor([0, 1, 2])
    idx = torch.arange(3)
    fwd = bilin.query_logits(a, rel, reverse=False)
    rev = bilin.query_logits(b, rel, reverse=True)
    torch.testing.assert_close(fwd[(idx, b)], rev[(idx, a)])
    assert not torch.allclose(
        fwd[(idx, b)], bilin.query_logits(b, rel, reverse=False)[(idx, a)]
    )


def test_soup_forests_scores_are_signed_projections_from_the_neutral_midpoint() -> None:
    seed_all(6)
    model = AROSoupForestsModel(spatial_dim=8, num_factors=3)
    with torch.no_grad():
        _ = model.neutral_midpoint.copy_(torch.randn(8))
    offsets = torch.randn(4, 8)
    mid = model.neutral_midpoint.detach().unsqueeze(0)
    assert float(model.forward(mid).abs().max().item()) < 1e-6
    torch.testing.assert_close(
        model.forward(mid + offsets), -model.forward(mid - offsets)
    )
    torch.testing.assert_close(
        model.forward(mid + 2.5 * offsets),
        2.5 * model.forward(mid + offsets),
        rtol=1e-5,
        atol=1e-5,
    )


def test_aro_entity_binder_is_invariant_to_rigid_motions_of_its_embedding_space() -> (
    None
):
    seed_all(6)
    for s_dim in (0, 16):
        binder = AROEntityBinder(
            EntityBinderConfig(
                num_tokens=20,
                num_classes=5,
                num_channels=8,
                spatial_dim=6,
                n_layers=2,
                n_heads=2,
                scalar_dim=s_dim,
                relax_steps=1,
            )
        ).double()
        ids = torch.randint(0, 20, (2, 6))
        logits, energy = binder.forward(ids)
        assert logits.shape == (2, 5)
        assert float(energy.item()) >= 0.0

        rot = random_orthogonal(6, include_reflection=True, dtype=torch.float64)
        shift = torch.randn(6, dtype=torch.float64) * 20.0
        with torch.no_grad():
            for param in (binder.token_emb, binder.class_anchors):
                _ = param.copy_(param @ rot.T + shift)
        logits_t, energy_t = binder.forward(ids)
        torch.testing.assert_close(logits_t, logits, rtol=1e-8, atol=1e-8)
        torch.testing.assert_close(energy_t, energy, rtol=1e-8, atol=1e-8)


def test_transformer_geometric_baseline_is_permutation_invariant_over_points() -> None:
    seed_all(6)
    tf_geo = TransformerGeometricBaseline(
        spatial_dim=6, d_model=16, n_layers=2, n_heads=2
    )
    pts = torch.randn(2, 4, 6)
    out = tf_geo.forward(pts)
    assert out.shape == (2, 6)
    torch.testing.assert_close(
        tf_geo.forward(pts[:, [2, 0, 3, 1]]), out, rtol=1e-5, atol=1e-5
    )


def test_standard_baselines_score_every_class() -> None:
    seed_all(6)
    assert StandardSoupForestsBaseline(spatial_dim=8, num_factors=3).forward(
        torch.randn(4, 8)
    ).shape == (4, 3)
    std_binder = StandardEntityBinder(
        num_tokens=20, num_classes=5, d_model=16, n_layers=2, n_heads=2
    )
    assert std_binder.forward(torch.randint(0, 20, (2, 6))).shape == (2, 5)


def test_geometry_safe_ops_and_errors() -> None:
    zeros = torch.zeros(3, requires_grad=True)
    sq = safe_sqrt(zeros)
    assert float(sq.sum().item()) <= 1e-15
    backward_loss(sq.sum())
    assert zeros.grad is not None
    assert float(zeros.grad.abs().sum().item()) <= 1e-15

    res_div = safe_div(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 4.0]))
    assert math.isclose(float(res_div[0].item()), 0.0)
    assert math.isclose(float(res_div[1].item()), 0.5)

    with pytest.raises(ValueError, match="Cannot construct"):
        _ = gram_schmidt_orthogonalize(torch.randn(5, 3))

    sc = pairwise_rms_scale(
        torch.zeros(2, 3, 3), causal=False, ref_scale=torch.tensor(2.0), ref_weight=1.0
    )
    torch.testing.assert_close(sc, torch.full_like(sc, 2.0))
    assert math.isclose(
        effective_angle_deg(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])),
        90.0,
        abs_tol=1e-5,
    )
    assert math.isclose(
        effective_angle_deg(torch.tensor([2.0, 0.0]), torch.tensor([-1.0, 0.0])),
        180.0,
        abs_tol=1e-5,
    )


def test_time_ruler_is_a_function_of_token_separation() -> None:
    pos = torch.arange(5, dtype=torch.float64)
    sep = (pos[:, None] - pos[None, :]).abs()
    assert torch.equal(time_ruler_matrix(5, mode="linear", dtype=torch.float64), sep)
    assert torch.equal(
        time_ruler_matrix(5, mode="log", dtype=torch.float64), torch.log1p(sep)
    )


@pytest.mark.parametrize("role_ids", [None, torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])])
def test_equivariant_point_channels_commute_with_similarities(
    role_ids: torch.Tensor | None,
) -> None:
    seed_all(12)
    pts = torch.randn(2, 4, 5, dtype=torch.float64)
    chans = build_equivariant_point_channels(pts, num_channels=6, role_ids=role_ids)
    assert chans.shape == (2, 4, 6, 5)
    rot = random_orthogonal(5, include_reflection=True, dtype=torch.float64)
    shift = torch.randn(1, 1, 5, dtype=torch.float64)
    moved = build_equivariant_point_channels(
        (pts * 3.0) @ rot.T + shift, num_channels=6, role_ids=role_ids
    )
    torch.testing.assert_close(moved, (chans * 3.0) @ rot.T + shift.unsqueeze(2))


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
