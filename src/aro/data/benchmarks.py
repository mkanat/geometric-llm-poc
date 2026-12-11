"""Deterministic N-dimensional synthetic benchmarks targeting axioms 1-23."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from aro.geometry import gram_schmidt_orthogonalize, random_orthogonal

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class ReversalBatch:
    """Disjoint `(src, rel, dst)` entity pairs for the sec. 7/20.2 Reversal Curse task."""

    src: Tensor
    rel: Tensor
    dst: Tensor
    num_entities: int
    num_relations: int


@dataclass(frozen=True, slots=True)
class GeometricBatch:
    """N-dimensional `(pts, target)` batch for parallelogram completion `D = A + C - B`."""

    pts: Tensor
    target: Tensor


@dataclass(frozen=True, slots=True)
class SoupForestsBatch:
    """Multi-factor independent concept vectors `(x, labels)` in R^N (sec. 20.1)."""

    x: Tensor
    labels: Tensor
    true_axes: Tensor


@dataclass(frozen=True, slots=True)
class EntityBindingBatch:
    """Sequence `(token_ids, targets)` for long-context entity-attribute binding (sec. 17)."""

    token_ids: Tensor
    targets: Tensor
    num_tokens: int
    num_classes: int


def make_reversal_dataset(
    num_relations: int = 4,
    pairs_per_relation: int = 16,
    seed: int = 7,
) -> ReversalBatch:
    """Create disjoint `(a, r, b)` pairs so forward training never sees reverse edges."""
    gen = torch.Generator().manual_seed(seed)
    num_entities = 2 * num_relations * pairs_per_relation
    perm = torch.randperm(num_entities, generator=gen)
    srcs: list[int] = []
    rels: list[int] = []
    dsts: list[int] = []
    idx = 0
    for rel_id in range(num_relations):
        for _ in range(pairs_per_relation):
            srcs.append(int(perm[idx].item()))
            dsts.append(int(perm[idx + 1].item()))
            rels.append(rel_id)
            idx += 2
    return ReversalBatch(
        src=torch.tensor(srcs, dtype=torch.long),
        rel=torch.tensor(rels, dtype=torch.long),
        dst=torch.tensor(dsts, dtype=torch.long),
        num_entities=num_entities,
        num_relations=num_relations,
    )


def make_geometric_batch(
    batch_size: int,
    spatial_dim: int = 10,
    *,
    scale: float = 1.0,
    shift: float = 0.0,
    rotate: bool = False,
    seed: int = 42,
) -> GeometricBatch:
    """Generate `(A, B, C)` in R^N with exact target `D = A + C - B`."""
    gen = torch.Generator().manual_seed(seed)
    pts = torch.randn((batch_size, 3, spatial_dim), generator=gen) * scale + shift
    target = pts[:, 0, :] + pts[:, 2, :] - pts[:, 1, :]
    if rotate:
        rot = random_orthogonal(spatial_dim, include_reflection=True, generator=gen)
        pts = pts @ rot.T
        target = target @ rot.T
    return GeometricBatch(pts=pts, target=target)


def make_soup_forests_dataset(
    num_samples: int,
    spatial_dim: int = 16,
    num_factors: int = 4,
    *,
    distractor_scale: float = 1.0,
    true_axes: Tensor | None = None,
    seed: int = 11,
) -> SoupForestsBatch:
    """Generate independent bipolar concept vectors in R^N with controlled distractor scale."""
    gen = torch.Generator().manual_seed(seed)
    if true_axes is None:
        raw = torch.randn((num_factors, spatial_dim), generator=gen)
        axes = gram_schmidt_orthogonalize(raw)
    else:
        axes = true_axes

    coeffs = torch.empty((num_samples, num_factors)).uniform_(-1.0, 1.0, generator=gen)
    # Apply distractor_scale to factors 1..K-1 while keeping factor 0 in [-1, 1]
    scaled_coeffs = coeffs.clone()
    scaled_coeffs[:, 1:] = scaled_coeffs[:, 1:] * distractor_scale
    x = torch.matmul(scaled_coeffs, axes)
    labels = (coeffs > 0.0).to(torch.float32)
    return SoupForestsBatch(x=x, labels=labels, true_axes=axes)


def make_soup_stew_dataset(
    num_samples: int,
    spatial_dim: int = 16,
    *,
    tilt_deg: float = 35.0,
    seed: int = 15,
) -> SoupForestsBatch:
    """Generate two genuinely tilted concepts (soup & stew at `tilt_deg`, sec. 20.1 Fig. 29)."""
    gen = torch.Generator().manual_seed(seed)
    basis = gram_schmidt_orthogonalize(torch.randn((2, spatial_dim), generator=gen))
    rad = math.radians(tilt_deg)
    axis_soup = basis[0]
    axis_stew = math.cos(rad) * basis[0] + math.sin(rad) * basis[1]
    axes = torch.stack([axis_soup, axis_stew], dim=0)
    x = torch.randn((num_samples, spatial_dim), generator=gen)
    # Preference along each concept is determined by its inner product with that concept's true axis
    scores = torch.matmul(x, axes.transpose(-1, -2))
    labels = (scores > 0.0).to(torch.float32)
    return SoupForestsBatch(x=x, labels=labels, true_axes=axes)


def make_entity_binding_dataset(
    num_samples: int,
    *,
    num_entities: int = 24,
    num_attrs: int = 8,
    num_pairs: int = 6,
    seed: int = 19,
) -> EntityBindingBatch:
    """Generate `(e_1, a_1, ..., e_k, a_k, e_query) -> a_query` binding sequences."""
    gen = torch.Generator().manual_seed(seed)
    seq_len = 2 * num_pairs + 1
    token_ids = torch.zeros((num_samples, seq_len), dtype=torch.long)
    targets = torch.zeros((num_samples,), dtype=torch.long)
    for row in range(num_samples):
        ents = torch.randperm(num_entities, generator=gen)[:num_pairs]
        attrs = torch.randint(0, num_attrs, (num_pairs,), generator=gen)
        for p in range(num_pairs):
            token_ids[(row, 2 * p)] = ents[p]
            token_ids[(row, 2 * p + 1)] = num_entities + attrs[p]
        q_idx = int(torch.randint(0, num_pairs, (1,), generator=gen).item())
        token_ids[(row, seq_len - 1)] = ents[q_idx]
        targets[row] = attrs[q_idx]
    return EntityBindingBatch(
        token_ids=token_ids,
        targets=targets,
        num_tokens=num_entities + num_attrs,
        num_classes=num_attrs,
    )
