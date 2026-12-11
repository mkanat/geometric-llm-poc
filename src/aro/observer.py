"""Observer constructive machinery: Orthogonal Bipolar Frames, Witnesses & Axiom Energy.

Implements sections 1, 7-8, 10, 13.5, and 16-23 of `space_from_any_triangle.md`
in arbitrary spatial dimension N >= 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro.geometry import (
    channel_pairwise_dist_sq,
    effective_angle_deg,
    gram_schmidt_orthogonalize,
    pairwise_rms_scale,
    safe_div,
    safe_sqrt,
    work_float_dtype,
)
from aro.layers import AROLayer, AROLayerConfig
from aro.nn_utils import backward_loss, step_optimizer

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class ObserverConfig:
    """Configuration for sequential witness creation and Non-Coincidence relaxation."""

    num_channels: int
    num_witnesses: int = 2
    n_heads: int = 4
    head_channels: int | None = None
    hidden_channels: int | None = None
    scalar_dim: int = 0
    relax_steps: int = 0
    relax_lr: float = 0.05
    non_coincidence_margin: float = 0.2


@dataclass(frozen=True, slots=True)
class WorkspaceResult:
    """Output of `ObserverWorkspace.forward`."""

    x_all: Tensor
    s_all: Tensor | None
    witnesses: Tensor
    non_coincidence_energy: Tensor


@dataclass(frozen=True, slots=True)
class RelaxOrderConfig:
    """Configuration for explicit Observer ordering relaxation."""

    spatial_dim: int = 8
    margin: float = 1.0
    steps: int = 250
    lr: float = 0.08
    non_coincidence_weight: float = 0.2
    seed: int = 0


@final
class OrthogonalFrameBank(nn.Module):
    """Bank of K <= N mutually perpendicular bipolar concept axes in R^N (secs. 20-21)."""

    num_axes: int
    spatial_dim: int
    raw_axes: nn.Parameter
    log_lengths: nn.Parameter | None

    def __init__(
        self,
        num_axes: int,
        spatial_dim: int,
        *,
        learn_lengths: bool = True,
    ) -> None:
        """Initialize `num_axes` orthogonal bipolar axes in R^{spatial_dim}."""
        super().__init__()
        if num_axes > spatial_dim:
            msg = (
                f"Cannot spawn {num_axes} perpendicular axes in R^{spatial_dim}; "
                + "set spatial_dim >= num_axes."
            )
            raise ValueError(msg)
        self.num_axes = num_axes
        self.spatial_dim = spatial_dim
        init = torch.randn(num_axes, spatial_dim) * 0.05
        init[:, :num_axes] += torch.eye(num_axes)
        self.raw_axes = nn.Parameter(init)
        self.log_lengths = nn.Parameter(torch.zeros(num_axes)) if learn_lengths else None

    def unit_axes(self) -> Tensor:
        """Return exact orthonormal axes `(K, N)` via Modified Gram-Schmidt."""
        return gram_schmidt_orthogonalize(self.raw_axes)

    def axes(self) -> Tensor:
        """Return orthogonal bipolar axis vectors `(K, N)`."""
        q = self.unit_axes()
        if self.log_lengths is not None:
            lengths = torch.exp(self.log_lengths.clamp(-3.0, 3.0)).unsqueeze(-1)
            return q * lengths
        return q

    def poles(self, anchor: Tensor, axis_idx: Tensor | int) -> tuple[Tensor, Tensor]:
        """Return opposite poles `(anchor - v_r, anchor + v_r)` around midpoint `anchor`."""
        v = self.axes()[axis_idx]
        return anchor - v, anchor + v

    def target_point(
        self,
        anchor: Tensor,
        axis_idx: Tensor | int,
        *,
        reverse: bool = False,
    ) -> Tensor:
        """Return forward target `anchor + v_r` or exact reverse target `anchor - v_r`."""
        v = self.axes()[axis_idx]
        return anchor - v if reverse else anchor + v

    def bipolar_distance(
        self,
        a: Tensor,
        b: Tensor,
        axis_idx: Tensor | int,
        *,
        reverse: bool = False,
    ) -> Tensor:
        """Return symmetric Euclidean distance `d(b, a + v_r)` or `d(b, a - v_r)`."""
        diff = b - self.target_point(a, axis_idx, reverse=reverse)
        return safe_sqrt((diff * diff).sum(dim=-1))

    def sidedness_score(self, a: Tensor, b: Tensor, axis_idx: Tensor | int) -> Tensor:
        """Return signed sidedness `d(b, a - v)^2 - d(b, a + v)^2 = 4 <b - a, v>`."""
        v = self.axes()[axis_idx]
        return 4.0 * ((b - a) * v).sum(dim=-1)

    def orthogonality_defect(self) -> float:
        """Return max off-diagonal `|<q_a, q_b>|` across all distinct axes."""
        q = self.unit_axes()
        gram = q @ q.transpose(-1, -2)
        eye = torch.eye(self.num_axes, device=q.device, dtype=q.dtype)
        return float((gram - eye).abs().max().item())


@final
class BipolarAxisBank(nn.Module):
    """Unconstrained bipolar concept/relation axes in R^N (no forced orthogonality).

    Faithful to sec. 20.1 of `space_from_any_triangle.md`: genuinely independent
    concepts (soup vs. forests) discover ~90 deg angles from data, while correlated
    concepts (soup vs. stew) freely learn their true acute tilt. Exact bipolar
    reversibility (`bipolar_reversal_exact`), transitivity, and cycle impossibility
    hold for EVERY angle.
    """

    num_axes: int
    spatial_dim: int
    axis_vectors: nn.Parameter

    def __init__(self, num_axes: int, spatial_dim: int) -> None:
        """Initialize `num_axes` free bipolar axis vectors in R^{spatial_dim}."""
        super().__init__()
        self.num_axes = num_axes
        self.spatial_dim = spatial_dim
        self.axis_vectors = nn.Parameter(torch.randn(num_axes, spatial_dim) * 0.5)

    def axes(self) -> Tensor:
        """Return learned bipolar axis vectors `(K, N)`."""
        return self.axis_vectors

    def angle_between_deg(self, idx_a: int, idx_b: int) -> float:
        """Return angle in degrees between learned concept axes `idx_a` and `idx_b`."""
        return effective_angle_deg(self.axis_vectors[idx_a], self.axis_vectors[idx_b])

    def mean_off_diagonal_angle_deg(self) -> float:
        """Return mean acute/right angle (in [0, 90]) across all distinct axis pairs."""
        angles: list[float] = []
        for i in range(self.num_axes):
            for j in range(i + 1, self.num_axes):
                ang = self.angle_between_deg(i, j)
                angles.append(min(ang, 180.0 - ang))
        return sum(angles) / float(max(1, len(angles)))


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


def betweenness_energy(a: Tensor, b: Tensor, c: Tensor, scale: Tensor | float = 1.0) -> Tensor:
    """Compute sec. 16 Betweenness energy `((d(a,b) + d(b,c) - d(a,c)) / scale)^2`."""
    dab = safe_sqrt(((a - b) ** 2).flatten(-1).sum(dim=-1))
    dbc = safe_sqrt(((b - c) ** 2).flatten(-1).sum(dim=-1))
    dac = safe_sqrt(((a - c) ** 2).flatten(-1).sum(dim=-1))
    defect = safe_div(dab + dbc - dac, torch.as_tensor(scale, device=a.device, dtype=a.dtype))
    return defect * defect


def perpendicular_energy(a: Tensor, c: Tensor, d_pt: Tensor, scale: Tensor | float = 1.0) -> Tensor:
    """Compute sec. 20.1 Perpendicularity energy `((d(a, d) - d(c, d)) / scale)^2`."""
    dad = safe_sqrt(((a - d_pt) ** 2).flatten(-1).sum(dim=-1))
    dcd = safe_sqrt(((c - d_pt) ** 2).flatten(-1).sum(dim=-1))
    defect = safe_div(dad - dcd, torch.as_tensor(scale, device=a.device, dtype=a.dtype))
    return defect * defect


def flatness_energy(
    c: Tensor,
    d_pt: Tensor,
    c2: Tensor,
    d2_pt: Tensor,
    scale: Tensor | float = 1.0,
) -> Tensor:
    """Compute sec. 22 Flatness midpoint-scaling energy `((d(c2,d2) - 2*d(c,d)) / scale)^2`."""
    dcd = safe_sqrt(((c - d_pt) ** 2).flatten(-1).sum(dim=-1))
    dc2d2 = safe_sqrt(((c2 - d2_pt) ** 2).flatten(-1).sum(dim=-1))
    defect = safe_div(dc2d2 - 2.0 * dcd, torch.as_tensor(scale, device=c.device, dtype=c.dtype))
    return defect * defect


def roundness_energy(a: Tensor, b: Tensor, m: Tensor, scale: Tensor | float = 1.0) -> Tensor:
    """Compute sec. 23 Roundness bisector energy `((d(m, a) - d(m, b)) / scale)^2`."""
    dma = safe_sqrt(((m - a) ** 2).flatten(-1).sum(dim=-1))
    dmb = safe_sqrt(((m - b) ** 2).flatten(-1).sum(dim=-1))
    defect = safe_div(dma - dmb, torch.as_tensor(scale, device=a.device, dtype=a.dtype))
    return defect * defect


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


def _spawn_witness(x: Tensor, beta: Tensor) -> Tensor:
    """Create one Sim(N)-equivariant witness point `(B, 1, C, N)` from existing points."""
    work_dtype = work_float_dtype(x.dtype)
    mu = x.mean(dim=1, keepdim=True)
    diff = (x - mu).to(work_dtype)
    dist_from_mu = safe_sqrt((diff * diff).sum(dim=(-2, -1)))
    scale = safe_sqrt((dist_from_mu * dist_from_mu).mean(dim=-1, keepdim=True))
    d_hat = safe_div(dist_from_mu, scale)
    weights = fn.softmax(beta.to(work_dtype) * d_hat, dim=-1).to(x.dtype)
    return torch.einsum("bn,bncd->bcd", weights, x).unsqueeze(1)


@final
class ObserverWorkspace(nn.Module):
    """Sequential witness creation (secs. 10, 13.5) and Non-Coincidence relaxation (sec. 17)."""

    cfg: ObserverConfig
    witness_betas: nn.Parameter
    _typed_layers: list[AROLayer]
    witness_layers: nn.ModuleList
    witness_scalar_inits: nn.Parameter | None

    def __init__(self, cfg: ObserverConfig) -> None:
        """Initialize the constructive witness workspace from `cfg`."""
        super().__init__()
        self.cfg = cfg
        init_betas = torch.arange(cfg.num_witnesses, dtype=torch.float32) - 0.5
        self.witness_betas = nn.Parameter(init_betas)
        layer_cfg = AROLayerConfig(
            num_channels=cfg.num_channels,
            n_heads=cfg.n_heads,
            head_channels=cfg.head_channels,
            hidden_channels=cfg.hidden_channels,
            scalar_dim=cfg.scalar_dim,
            use_time_ruler=False,
            causal=False,
            residual_scale=0.2,
        )
        self._typed_layers = [AROLayer(layer_cfg) for _ in range(cfg.num_witnesses)]
        self.witness_layers = nn.ModuleList(self._typed_layers)
        if cfg.scalar_dim > 0:
            self.witness_scalar_inits = nn.Parameter(
                torch.randn(cfg.num_witnesses, cfg.scalar_dim) * 0.02
            )
        else:
            self.witness_scalar_inits = None

    def _relax_non_coincidence(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Run `relax_steps` of Sim(N)-equivariant Non-Coincidence repulsion."""
        num_pts = x.shape[1]
        off_diag = ~torch.eye(num_pts, device=x.device, dtype=torch.bool).unsqueeze(0)
        for _ in range(self.cfg.relax_steps):
            d2 = channel_pairwise_dist_sq(x)
            scale = pairwise_rms_scale(d2, causal=False)
            dist = safe_sqrt(d2)
            d_hat = safe_div(dist, scale)
            push = fn.relu(self.cfg.non_coincidence_margin - d_hat).masked_fill(~off_diag, 0.0)
            coeff = safe_div(push * scale, dist)
            x_flat = x.flatten(-2)
            sum_c = coeff.sum(dim=-1, keepdim=True)
            repulse = (sum_c * x_flat - torch.matmul(coeff.to(x.dtype), x_flat)).view_as(x)
            x = torch.add(x, (self.cfg.relax_lr / max(1.0, float(num_pts))) * repulse)
        return x, non_coincidence_energy(x, margin=self.cfg.non_coincidence_margin)

    @override
    def forward(self, x: Tensor, s: Tensor | None = None) -> WorkspaceResult:
        """Spawn witnesses sequentially, settle with ARO layers, and relax Non-Coincidence."""
        batch, n_orig = x.shape[0], x.shape[1]
        for step, layer in enumerate(self._typed_layers):
            w_pt = _spawn_witness(x, self.witness_betas[step])
            x = torch.cat([x, w_pt], dim=1)
            if self.witness_scalar_inits is not None and s is not None:
                w_s = (
                    self.witness_scalar_inits[step]
                    .view(1, 1, -1)
                    .expand(batch, 1, -1)
                    .to(s.dtype)
                )
                s = torch.cat([s, w_s], dim=1)
            x, s = layer.forward(x, s)

        x, nc_energy = self._relax_non_coincidence(x)
        return WorkspaceResult(
            x_all=x,
            s_all=s,
            witnesses=x[:, n_orig:, :, :],
            non_coincidence_energy=nc_energy,
        )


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
