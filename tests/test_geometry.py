"""Tests for the canonical vocabulary-scale and pairwise-distance helpers in `aro.geometry`."""

from __future__ import annotations

import math

import pytest
import torch

from aro import geometry
from aro.geometry import (
    build_emergent_spatial_frame,
    cached_causal_mask,
    cached_eye_bool,
    measure_embedding_geometry,
    prewarm_static_geometry_cache,
    time_ruler_matrix,
    zero_sum_contrast_matrix,
)
from aro.kernels import document_distances

# zero_sum_contrast_matrix(3, 5) at the default float32 dtype, pinned bit-for-bit.
_PINNED_CONTRASTS = (
    (
        -0.21703630685806274,
        -0.3070457875728607,
        0.7634221911430359,
        0.23187150061130524,
        -0.47121161222457886,
    ),
    (
        -0.21420356631278992,
        0.4015694856643677,
        -0.445407897233963,
        -0.40068545937538147,
        0.6587273478507996,
    ),
    (
        0.0801205113530159,
        0.7174364924430847,
        -0.6770999431610107,
        -0.14130331575870514,
        0.0208461731672287,
    ),
)


def _self_dist_sq(points: torch.Tensor) -> torch.Tensor:
    """Return the squared distances within each `(B, L, C, N)` row, treated as one document."""
    starts = torch.zeros(points.shape[:2], dtype=torch.long)
    return document_distances(points.unsqueeze(1), None, starts).squeeze(1)


def _brute_dist_sq(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    q = query.double().flatten(-2)
    k = keys.double().flatten(-2)
    return ((q.unsqueeze(-2) - k.unsqueeze(-3)) ** 2).sum(dim=-1)


def test_vocab_scale_is_rms_pairwise_distance_everywhere() -> None:
    emb = torch.randn(
        12, 3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(1)
    )
    brute = math.sqrt(float(_brute_dist_sq(emb, emb).mean()))
    frame = build_emergent_spatial_frame(emb, zero_sum_contrast_matrix(4, 12).double())
    assert frame.vocab_scale.dtype == torch.float64
    assert float(frame.vocab_scale) == pytest.approx(brute, rel=1e-12)
    geom = measure_embedding_geometry(emb)
    assert geom["vocab_scale"] == pytest.approx(brute, rel=1e-12)


def test_covariance_effective_rank_counts_occupied_axes() -> None:
    axes = torch.eye(4, dtype=torch.float64)
    for rank in (1, 2, 4):
        emb = torch.cat([axes[:rank], -axes[:rank]]).unsqueeze(1)
        geom = measure_embedding_geometry(emb + 3.0)
        assert geom["cov_eff_rank"] == pytest.approx(rank, rel=1e-12)


def test_embedding_step_separates_translation_radial_and_tangential_motion() -> None:
    gen = torch.Generator().manual_seed(1)
    emb = torch.randn(12, 3, 4, dtype=torch.float64, generator=gen)
    rel = emb - emb.mean(0)
    rms_radius = math.sqrt(float(rel.square().sum(-1).mean()))
    mean_radius = float(rel.square().sum(-1).sqrt().mean())
    still = {
        "rel_step_rho": 0.0,
        "centroid_shift_frac": 0.0,
        "radial_update_frac": 0.0,
        "signed_radial_delta_frac": 0.0,
        "tangential_update_frac": 0.0,
    }

    def step(new: torch.Tensor, prev: torch.Tensor) -> dict[str, float]:
        geom = measure_embedding_geometry(new, prev_emb=prev)
        return {key: geom[key] for key in still}

    assert step(emb, emb) == still
    # Shifting all four coordinates by 0.5 moves the centroid by exactly one unit.
    assert step(emb + 0.5, emb) == pytest.approx(
        {**still, "centroid_shift_frac": 1.0 / rms_radius}, abs=1e-12
    )
    for growth in (0.1, -0.1):
        assert step(emb + growth * rel, emb) == pytest.approx(
            {
                **still,
                "rel_step_rho": 0.1,
                "radial_update_frac": 1.0,
                "signed_radial_delta_frac": growth * mean_radius / rms_radius,
            },
            abs=1e-12,
        )
    ring = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]).double()
    turned = ring + 0.1 * torch.stack([-ring[:, 1], ring[:, 0]], dim=1)
    assert step(turned.unsqueeze(1), ring.unsqueeze(1)) == pytest.approx(
        {**still, "rel_step_rho": 0.1, "tangential_update_frac": 1.0}, abs=1e-12
    )


def test_coincident_vocabulary_has_zero_scale_and_zero_ratios() -> None:
    emb = torch.full((6, 2, 3), 7.5, dtype=torch.float64)
    contrasts = zero_sum_contrast_matrix(3, 6)
    frame = build_emergent_spatial_frame(emb, contrasts.double())
    assert int(torch.count_nonzero(frame.vocab_scale)) == 0
    frame32 = build_emergent_spatial_frame(emb.float(), contrasts)
    assert int(torch.count_nonzero(frame32.vocab_scale)) == 0
    geom = measure_embedding_geometry(emb)
    assert geom == {"vocab_scale": 0.0, "centroid_norm_ratio": 0.0, "cov_eff_rank": 0.0}


def test_document_distances_match_brute_force_and_cancel_translation() -> None:
    gen = torch.Generator().manual_seed(3)
    base = torch.randn(2, 5, 3, 4, dtype=torch.float64, generator=gen)
    shift = 1e6
    self_d2 = _self_dist_sq(base + shift)
    torch.testing.assert_close(
        self_d2, _brute_dist_sq(base, base), rtol=1e-8, atol=1e-8
    )
    assert int(torch.count_nonzero(torch.diagonal(self_d2, dim1=-2, dim2=-1))) == 0


def test_coincident_points_give_exact_zero_distance() -> None:
    pts = torch.full((1, 4, 2, 3), 123.25)
    d2 = _self_dist_sq(pts)
    assert d2.dtype == torch.float32
    assert int(torch.count_nonzero(d2)) == 0


@pytest.mark.parametrize("n_points", [0, 1])
def test_document_distances_accept_empty_and_single_point_sets(n_points: int) -> None:
    d2 = _self_dist_sq(torch.randn(2, n_points, 2, 3))
    assert torch.equal(d2, torch.zeros(2, n_points, n_points))


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
def test_frame_contrasts_ignore_the_default_dtype(default_dtype: torch.dtype) -> None:
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        contrasts = zero_sum_contrast_matrix(3, 5)
    finally:
        torch.set_default_dtype(previous)
    assert contrasts.dtype == torch.float32
    assert torch.equal(contrasts, torch.tensor(_PINNED_CONTRASTS, dtype=torch.float32))


def test_static_geometry_cache_evicts_only_its_oldest_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = torch.device("cpu")
    monkeypatch.setattr(geometry, "_STATIC_GEOM_CACHE", {})
    monkeypatch.setattr(geometry, "_MAX_STATIC_CACHE_ENTRIES", 16)
    prewarm_static_geometry_cache(8, dev, torch.float32)
    entries = [cached_eye_bool(length, dev) for length in range(1, 31)]
    # Overflow evicts the oldest entries one at a time; recent buffers keep their identity.
    assert all(
        cached_eye_bool(length, dev) is entries[length - 1]
        for length in range(16, 31)
    )
    assert cached_eye_bool(1, dev) is not entries[0]


def test_prewarmed_buffers_serve_graph_capture_and_are_never_evicted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = torch.device("cpu")
    monkeypatch.setattr(geometry, "_STATIC_GEOM_CACHE", {})
    monkeypatch.setattr(geometry, "_GRAPH_PINNED_KEYS", set[tuple[object, ...]]())
    monkeypatch.setattr(geometry, "_MAX_STATIC_CACHE_ENTRIES", 4)

    def buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return cached_eye_bool(7, dev), cached_causal_mask(7, dev), time_ruler_matrix(7, device=dev, dtype=torch.float32)

    def capturing(_device: torch.device) -> bool:
        return True

    prewarm_static_geometry_cache(7, dev, torch.float32)
    with monkeypatch.context() as capture:
        capture.setattr(geometry, "_graph_capturing", capturing)
        captured = buffers()
        with pytest.raises(RuntimeError, match="cache miss"):
            _ = cached_eye_bool(8, dev)
    for length in range(9, 30):
        _ = cached_eye_bool(length, dev)
    assert all(now is then for now, then in zip(buffers(), captured, strict=True))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph capture requires CUDA"
)
def test_static_geometry_cache_keeps_buffers_captured_by_cuda_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = torch.device("cuda")
    monkeypatch.setattr(geometry, "_MAX_STATIC_CACHE_ENTRIES", 16)
    x = torch.ones(1, 1, 7, 7, device=dev)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _ = x * cached_causal_mask(7, dev)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        out = x * cached_causal_mask(7, dev)
    captured = cached_causal_mask(7, dev)
    for length in range(1, 31):
        _ = cached_eye_bool(length, dev)
    assert cached_causal_mask(7, dev) is captured
    _ = x.fill_(2.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, 2.0 * torch.tril(torch.ones(1, 1, 7, 7, device=dev)))
