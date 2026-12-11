"""ARO-R: Relational and geometric reasoning models in arbitrary N dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, final, override

import torch
from torch import nn

from aro.geometry import (
    build_equivariant_point_channels,
    safe_div,
    safe_sqrt,
    vocab_rms_scale,
)
from aro.layers import AROLayer, AROLayerConfig
from aro.nn_utils import TypedLinear
from aro.observer import (
    BipolarAxisBank,
    ObserverConfig,
    ObserverWorkspace,
    non_coincidence_energy,
)

if TYPE_CHECKING:
    from torch import Tensor

    from aro.observer import WorkspaceResult


@dataclass(frozen=True, slots=True)
class GeometricConstructorConfig:
    """Configuration for `AROGeometricConstructor`."""

    num_channels: int = 12
    n_layers: int = 2
    n_heads: int = 4
    num_witnesses: int = 2
    relax_steps: int = 0


@dataclass(frozen=True, slots=True)
class EntityBinderConfig:
    """Configuration for `AROEntityBinder`."""

    num_tokens: int
    num_classes: int
    num_channels: int = 12
    spatial_dim: int = 8
    n_layers: int = 3
    n_heads: int = 4
    scalar_dim: int = 32
    relax_steps: int = 1


def geometric_scalar_features(x: Tensor) -> Tensor:
    """Derive 2*C strictly Sim(N)-invariant features purely from point cloud `x: (B, L, C, N)`."""
    mu = x.mean(dim=-2, keepdim=True)
    rel = x - mu
    norms = safe_sqrt((rel * rel).sum(dim=-1))
    rms = safe_sqrt((norms * norms).mean(dim=-1, keepdim=True))
    rel_norms = safe_div(norms, rms)
    rel_shift = torch.roll(rel, shifts=1, dims=-2)
    n_shift = torch.roll(norms, shifts=1, dims=-1)
    adj_cos = safe_div((rel * rel_shift).sum(dim=-1), norms * n_shift).clamp(-1.0, 1.0)
    return torch.cat([rel_norms, adj_cos], dim=-1)


@final
class AROGeometricConstructor(nn.Module):
    """Exact Sim(N)-equivariant geometric constructor in arbitrary dimension N."""

    cfg: GeometricConstructorConfig
    _typed_layers: list[AROLayer]
    layers: nn.ModuleList
    observer: ObserverWorkspace
    readout_logits: nn.Parameter

    def __init__(self, cfg: GeometricConstructorConfig | None = None) -> None:
        """Initialize geometric constructor layers and witness workspace."""
        super().__init__()
        self.cfg = cfg if cfg is not None else GeometricConstructorConfig()
        layer_cfg = AROLayerConfig(
            num_channels=self.cfg.num_channels,
            n_heads=self.cfg.n_heads,
            head_channels=max(2, self.cfg.num_channels // self.cfg.n_heads),
            hidden_channels=2 * self.cfg.num_channels,
            scalar_dim=0,
            use_time_ruler=False,
            causal=False,
            residual_scale=0.2,
        )
        self._typed_layers = [AROLayer(layer_cfg) for _ in range(self.cfg.n_layers)]
        self.layers = nn.ModuleList(self._typed_layers)
        self.observer = ObserverWorkspace(
            ObserverConfig(
                num_channels=self.cfg.num_channels,
                num_witnesses=self.cfg.num_witnesses,
                n_heads=self.cfg.n_heads,
                head_channels=max(2, self.cfg.num_channels // self.cfg.n_heads),
                hidden_channels=2 * self.cfg.num_channels,
                scalar_dim=0,
                relax_steps=self.cfg.relax_steps,
            )
        )
        self.readout_logits = nn.Parameter(
            torch.full((self.cfg.num_channels,), 1.0 / float(self.cfg.num_channels))
        )

    @override
    def forward(self, pts: Tensor) -> tuple[Tensor, WorkspaceResult]:
        """Construct target point `(B, N)` from input points `pts: (B, n, N)`."""
        x = build_equivariant_point_channels(pts, self.cfg.num_channels)
        for layer in self._typed_layers:
            x, _ = layer.forward(x)
        result = self.observer.forward(x)
        final_w = result.x_all[:, -1, :, :]
        # Exact affine projection onto sum(rw) = 1: Sim(N)-equivariant without convex-hull trap!
        rw = (
            self.readout_logits
            + (1.0 - self.readout_logits.sum()) / float(self.cfg.num_channels)
        ).to(final_w.dtype)
        pred = torch.einsum("c,bcn->bn", rw, final_w)
        return pred, result


@final
class AROBipolarKG(nn.Module):
    """Anonymous entities and free bipolar relation axes in R^N (secs. 7, 17, 20-21).

    Relation axes are unconstrained (zero pre-determined orthogonality): exact
    bipolar reversibility (`bipolar_reversal_exact`) holds for arbitrary angles.
    """

    num_entities: int
    num_relations: int
    spatial_dim: int
    entities: nn.Parameter
    axes_bank: BipolarAxisBank
    log_gamma: nn.Parameter

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        spatial_dim: int = 16,
    ) -> None:
        """Initialize anonymous entities and unconstrained bipolar relation axes."""
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.spatial_dim = spatial_dim
        self.entities = nn.Parameter(torch.randn(num_entities, spatial_dim) * 0.5)
        self.axes_bank = BipolarAxisBank(num_axes=num_relations, spatial_dim=spatial_dim)
        self.log_gamma = nn.Parameter(torch.tensor(2.0))

    def query_logits(
        self,
        src_ids: Tensor,
        rel_ids: Tensor,
        *,
        reverse: bool = False,
        hop2_rel_ids: Tensor | None = None,
    ) -> Tensor:
        """Compute scale-normalized negative Euclidean distance logits over all entities."""
        a = self.entities[src_ids]
        axes = self.axes_bank.axes()
        v = axes[rel_ids]
        target = a - v if reverse else a + v
        if hop2_rel_ids is not None:
            v2 = axes[hop2_rel_ids]
            target = target - v2 if reverse else target + v2

        diff = target.unsqueeze(1) - self.entities.unsqueeze(0)
        dist = safe_sqrt((diff * diff).sum(dim=-1))
        scale = vocab_rms_scale(self.entities.unsqueeze(1))
        gamma = torch.exp(self.log_gamma.clamp(-2.0, 4.0))
        return -gamma * safe_div(dist, scale)

    def non_coincidence_loss(self, margin: float = 0.25) -> Tensor:
        """Compute Non-Coincidence repulsion energy over all entity points."""
        return non_coincidence_energy(self.entities.unsqueeze(0), margin=margin).squeeze(0)


@final
class AROSoupForestsModel(nn.Module):
    """Multi-factor bipolar concept reasoner with FREE learned angles (sec. 20.1).

    Does NOT force orthogonality: independent concepts (soup vs. forests) learn ~90 deg
    from the data while correlated concepts (soup vs. stew) freely learn their true tilt.
    """

    spatial_dim: int
    num_factors: int
    neutral_midpoint: nn.Parameter
    axes_bank: BipolarAxisBank

    def __init__(self, spatial_dim: int, num_factors: int) -> None:
        """Initialize neutral midpoint and `num_factors` unconstrained bipolar axes in R^N."""
        super().__init__()
        self.spatial_dim = spatial_dim
        self.num_factors = num_factors
        self.neutral_midpoint = nn.Parameter(torch.zeros(spatial_dim))
        self.axes_bank = BipolarAxisBank(num_axes=num_factors, spatial_dim=spatial_dim)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return signed pole scores `(B, K)` along each learned bipolar axis."""
        axes = self.axes_bank.axes()
        shifted = x - self.neutral_midpoint.unsqueeze(0)
        return 4.0 * torch.matmul(shifted, axes.transpose(-1, -2))


@final
class AROEntityBinder(nn.Module):
    """Long-context entity-attribute binding model with sec. 17 Non-Coincidence separation."""

    cfg: EntityBinderConfig
    token_emb: nn.Parameter
    class_anchors: nn.Parameter
    init_s: TypedLinear | None
    _typed_layers: list[AROLayer]
    layers: nn.ModuleList
    observer: ObserverWorkspace
    log_gamma: nn.Parameter

    def __init__(self, cfg: EntityBinderConfig) -> None:
        """Initialize anonymous entity-token embeddings, ARO layers, and Observer workspace."""
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Parameter(
            torch.randn(cfg.num_tokens, cfg.num_channels, cfg.spatial_dim) * 0.5
        )
        self.class_anchors = nn.Parameter(
            torch.randn(cfg.num_classes, cfg.num_channels, cfg.spatial_dim) * 0.5
        )
        self.init_s = (
            TypedLinear(2 * cfg.num_channels, cfg.scalar_dim, bias=False)
            if cfg.scalar_dim > 0
            else None
        )
        layer_cfg = AROLayerConfig(
            num_channels=cfg.num_channels,
            n_heads=cfg.n_heads,
            head_channels=max(2, cfg.num_channels // cfg.n_heads),
            hidden_channels=2 * cfg.num_channels,
            scalar_dim=cfg.scalar_dim,
            use_time_ruler=True,
            time_ruler_mode="log",
            causal=False,
            residual_scale=0.2,
        )
        self._typed_layers = [AROLayer(layer_cfg) for _ in range(cfg.n_layers)]
        self.layers = nn.ModuleList(self._typed_layers)
        self.observer = ObserverWorkspace(
            ObserverConfig(
                num_channels=cfg.num_channels,
                num_witnesses=1,
                n_heads=cfg.n_heads,
                head_channels=max(2, cfg.num_channels // cfg.n_heads),
                hidden_channels=2 * cfg.num_channels,
                scalar_dim=cfg.scalar_dim,
                relax_steps=cfg.relax_steps,
                relax_lr=0.05,
                non_coincidence_margin=0.25,
            )
        )
        self.log_gamma = nn.Parameter(torch.tensor(2.0))

    @override
    def forward(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(class_logits, non_coincidence_energy)` for the query at the final token."""
        x = self.token_emb[token_ids]
        ref_scale = vocab_rms_scale(self.token_emb)
        s = self.init_s.forward(geometric_scalar_features(x)) if self.init_s is not None else None

        for layer in self._typed_layers:
            x, s = layer.forward(x, s, ref_scale=ref_scale)
        result = self.observer.forward(x, s)
        q_pt = 0.5 * (result.x_all[:, -2, :, :] + result.x_all[:, -1, :, :])
        diff = q_pt.unsqueeze(1) - self.class_anchors.unsqueeze(0)
        dist = safe_sqrt((diff * diff).sum(dim=(-2, -1)))
        scale = vocab_rms_scale(self.class_anchors)
        gamma = torch.exp(self.log_gamma.clamp(-2.0, 4.0))
        logits = -gamma * safe_div(dist, scale)
        return logits, result.non_coincidence_energy.mean()
