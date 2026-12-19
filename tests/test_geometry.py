"""Tests for the canonical vocabulary-scale and pairwise-distance helpers in `aro.geometry`."""

from __future__ import annotations

import math

import pytest
import torch

from aro.geometry import (
    build_emergent_spatial_frame,
    cached_causal_mask,
    cached_shifted_index,
    channel_pairwise_dist,
    channel_pairwise_dist_sq,
    exact_pairwise_point_dist_sq,
    measure_embedding_geometry,
    measure_frame_conditioning_full,
    pairwise_point_dist_sq,
    vocab_rms_scale,
    zero_sum_contrast_matrix,
)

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


def _brute_dist_sq(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    q = query.double().flatten(-2)
    k = keys.double().flatten(-2)
    return ((q.unsqueeze(-2) - k.unsqueeze(-3)) ** 2).sum(dim=-1)


def test_vocab_scale_is_rms_pairwise_distance_everywhere() -> None:
    emb = torch.randn(
        12, 3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(1)
    )
    brute = math.sqrt(float(_brute_dist_sq(emb, emb).mean()))
    scale = vocab_rms_scale(emb)
    assert scale.dtype == torch.float64
    assert float(scale) == pytest.approx(brute, rel=1e-12)
    frame = build_emergent_spatial_frame(emb, zero_sum_contrast_matrix(4, 12).double())
    assert torch.equal(frame.vocab_scale, scale)
    stats = measure_frame_conditioning_full(
        emb, zero_sum_contrast_matrix(4, 12).double()
    )
    assert math.isclose(stats.vocab_scale, float(scale), rel_tol=0.0, abs_tol=0.0)
    assert measure_embedding_geometry(emb)["vocab_scale"] == pytest.approx(
        float(scale), rel=1e-12
    )


def test_coincident_vocabulary_has_zero_scale_and_zero_ratios() -> None:
    emb = torch.full((6, 2, 3), 7.5, dtype=torch.float64)
    assert int(torch.count_nonzero(vocab_rms_scale(emb))) == 0
    assert int(torch.count_nonzero(vocab_rms_scale(emb.float()))) == 0
    frame = build_emergent_spatial_frame(emb, zero_sum_contrast_matrix(3, 6).double())
    assert int(torch.count_nonzero(frame.vocab_scale)) == 0
    stats = measure_frame_conditioning_full(
        emb, zero_sum_contrast_matrix(3, 6).double()
    )
    assert (stats.vocab_scale, stats.scale_norm_sigma_min) == (0.0, 0.0)
    geom = measure_embedding_geometry(emb)
    assert (geom["vocab_scale"], geom["centroid_norm_ratio"]) == (0.0, 0.0)


def test_pairwise_helpers_agree_and_cancel_translation() -> None:
    gen = torch.Generator().manual_seed(3)
    base = torch.randn(2, 5, 3, 4, dtype=torch.float64, generator=gen)
    keys = torch.randn(2, 7, 3, 4, dtype=torch.float64, generator=gen)
    shift = 1e6
    expected = _brute_dist_sq(base, keys)
    for fn in (pairwise_point_dist_sq, exact_pairwise_point_dist_sq):
        got = fn(base + shift, keys + shift)
        assert got.shape == (2, 5, 7)
        torch.testing.assert_close(got, expected, rtol=1e-8, atol=1e-8)
    self_d2 = channel_pairwise_dist_sq(base + shift)
    torch.testing.assert_close(
        self_d2, _brute_dist_sq(base, base), rtol=1e-8, atol=1e-8
    )
    assert int(torch.count_nonzero(torch.diagonal(self_d2, dim1=-2, dim2=-1))) == 0
    torch.testing.assert_close(
        channel_pairwise_dist(base + shift), self_d2.sqrt(), rtol=1e-12, atol=0.0
    )


def test_coincident_points_give_exact_zero_distance() -> None:
    pts = torch.full((1, 4, 2, 3), 123.25)
    for d2 in (
        channel_pairwise_dist_sq(pts),
        pairwise_point_dist_sq(pts, pts),
        exact_pairwise_point_dist_sq(pts, pts),
    ):
        assert d2.dtype == torch.float32
        assert int(torch.count_nonzero(d2)) == 0


@pytest.mark.parametrize(("n_q", "n_k"), [(0, 3), (3, 0), (0, 0), (1, 1)])
def test_pairwise_helpers_accept_empty_and_single_point_sets(
    n_q: int, n_k: int
) -> None:
    query = torch.randn(2, n_q, 2, 3)
    keys = torch.randn(2, n_k, 2, 3)
    for fn in (pairwise_point_dist_sq, exact_pairwise_point_dist_sq):
        d2 = fn(query, keys)
        assert d2.shape == (2, n_q, n_k)
        torch.testing.assert_close(
            d2, _brute_dist_sq(query, keys).float(), rtol=1e-5, atol=1e-5
        )
    assert channel_pairwise_dist_sq(query).shape == (2, n_q, n_q)


def test_exact_distance_gradients_with_broadcast_keys() -> None:
    gen = torch.Generator().manual_seed(9)
    # 20 query points span two backward chunks; keys broadcast over the head dim.
    query = torch.randn(
        2, 3, 20, 2, 2, dtype=torch.float64, generator=gen, requires_grad=True
    )
    keys = torch.randn(
        2, 1, 5, 2, 2, dtype=torch.float64, generator=gen, requires_grad=True
    )
    assert torch.autograd.gradcheck(exact_pairwise_point_dist_sq, (query, keys))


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


def test_static_geometry_cache_evicts_only_its_oldest_buffers() -> None:
    dev = torch.device("cpu")
    entries = [cached_shifted_index(3, offset, dev) for offset in range(1500)]
    # Overflow evicts the oldest entries one at a time; recent buffers keep their identity.
    assert all(
        cached_shifted_index(3, offset, dev) is entries[offset]
        for offset in range(1000, 1500)
    )
    assert cached_shifted_index(3, 0, dev) is not entries[0]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph capture requires CUDA"
)
def test_static_geometry_cache_keeps_buffers_captured_by_cuda_graphs() -> None:
    dev = torch.device("cuda")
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
    for offset in range(3000):
        _ = cached_shifted_index(3, offset, dev)
    assert cached_causal_mask(7, dev) is captured
    _ = x.fill_(2.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, 2.0 * torch.tril(torch.ones(1, 1, 7, 7, device=dev)))
