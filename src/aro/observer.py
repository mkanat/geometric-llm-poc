"""Observer ordering machinery: bipolar order energy, Non-Coincidence energy and relaxation.

Implements secs. 8, 17 and 18 of `space_from_any_triangle.md` in arbitrary spatial dimension N >= 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as fn

from aro.geometry import (
    channel_pairwise_dist_sq,
    pairwise_rms_scale,
    safe_div,
    safe_sqrt,
)
from aro.nn_utils import backward_loss, step_optimizer

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class RelaxOrderConfig:
    """Configuration for explicit Observer ordering relaxation."""

    spatial_dim: int = 8
    margin: float = 1.0
    steps: int = 250
    lr: float = 0.08
    non_coincidence_weight: float = 0.2
    seed: int = 0


def non_coincidence_energy(x: Tensor, margin: float = 0.25) -> Tensor:
    """Compute sec. 17 Non-Coincidence energy on `(B, n, C, N)` or `(B, n, N)`."""
    pts = x.unsqueeze(2) if x.ndim == 3 else x
    d2 = channel_pairwise_dist_sq(pts)
    scale = pairwise_rms_scale(d2, causal=False)
    d_hat = safe_div(safe_sqrt(d2), scale)
    num_pts = pts.shape[1]
    off_diag = ~torch.eye(num_pts, device=pts.device, dtype=torch.bool).unsqueeze(0)
    violation = fn.relu(margin - d_hat).masked_fill(~off_diag, 0.0)
    denom = max(1, num_pts * (num_pts - 1))
    return (violation * violation).sum(dim=(-2, -1)) / float(denom)


def bipolar_order_energy(
    points: Tensor,
    edges: Tensor,
    axis: Tensor,
    margin: float = 1.0,
) -> Tensor:
    """Compute sec. 8/18 bipolar order energy; strictly > 0 for any directed cycle."""
    unit_axis = safe_div(axis, safe_sqrt((axis * axis).sum()))
    src = points[..., edges[:, 0], :]
    dst = points[..., edges[:, 1], :]
    proj = ((dst - src) * unit_axis).sum(dim=-1)
    viol = fn.relu(margin - proj)
    return (viol * viol).mean(dim=-1)


def relax_bipolar_ordering(
    num_entities: int,
    edges: Tensor,
    cfg: RelaxOrderConfig | None = None,
) -> tuple[Tensor, Tensor, float]:
    """Relax anonymous points in R^N to satisfy directed inequalities or detect cycles."""
    conf = cfg if cfg is not None else RelaxOrderConfig()
    gen = torch.Generator().manual_seed(conf.seed)
    pts = (torch.randn((num_entities, conf.spatial_dim), generator=gen) * 0.1).requires_grad_()
    axis = torch.zeros(conf.spatial_dim)
    axis[0] = 1.0
    opt: torch.optim.Optimizer = torch.optim.Adam([pts], lr=conf.lr)

    for _ in range(conf.steps):
        opt.zero_grad()
        e_ord = bipolar_order_energy(pts, edges, axis, margin=conf.margin)
        e_nc = non_coincidence_energy(pts.unsqueeze(0), margin=0.15).squeeze(0)
        backward_loss(e_ord + conf.non_coincidence_weight * e_nc)
        step_optimizer(opt)

    with torch.no_grad():
        final_energy = float(bipolar_order_energy(pts, edges, axis, margin=conf.margin).item())
    return pts.detach(), axis, final_energy
