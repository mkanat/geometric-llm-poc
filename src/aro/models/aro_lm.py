"""ARO-LM: Causal Axiomatic Relational Language Model in arbitrary N dimensions.

Every vocabulary token is represented exclusively as an anonymous multi-channel
point cloud in R^N (`token_emb: (V, C, N)`). All internal layers are strictly
causal (sec. 10 No Imaginary Points) and Sim(N)-equivariant (secs. 22-23), and
the weight-tied readout computes scale-normalized negative Euclidean distances
to every vocabulary point so the entire end-to-end probability distribution is
strictly Sim(N)-invariant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, final, override

import torch
from torch import nn

from aro.geometry import (
    causal_or_global_centroid,
    safe_div,
    safe_sqrt,
    vocab_rms_scale,
    work_float_dtype,
)
from aro.layers import AROLayer, AROLayerConfig
from aro.models.aro_relational import geometric_scalar_features
from aro.nn_utils import TypedLinear, TypedRMSNorm, sample_next_token
from aro.observer import non_coincidence_energy

if TYPE_CHECKING:
    from torch import Tensor

    from aro.layers import AttentionDiagnostics


@dataclass(frozen=True, slots=True)
class AROLMConfig:
    """Hyperparameters for `AROLanguageModel`."""

    vocab_size: int
    max_seq_len: int = 256
    num_channels: int = 24
    spatial_dim: int = 8
    n_layers: int = 6
    n_heads: int = 6
    scalar_dim: int = 192
    scalar_mult: int = 4
    dropout: float = 0.0
    time_ruler_mode: Literal["linear", "log"] = "log"


@dataclass(frozen=True, slots=True)
class LMWorkspaceOutput:
    """Full geometric workspace output for CLI inspection and diagnostics."""

    logits: Tensor
    predicted_points: Tensor
    vocab_scale: Tensor
    non_coincidence: Tensor
    layer_diagnostics: list[AttentionDiagnostics]


@final
class AROLanguageModel(nn.Module):
    """Causal Sim(N)-invariant language model built from ARO layers."""

    cfg: AROLMConfig
    token_emb: nn.Parameter
    init_s: TypedLinear | None
    _typed_layers: list[AROLayer]
    layers: nn.ModuleList
    w_readout: nn.Parameter
    s_readout_norm: TypedRMSNorm | None
    s_readout_gate: TypedLinear | None
    log_gamma: nn.Parameter

    def __init__(self, cfg: AROLMConfig) -> None:
        """Initialize anonymous vocabulary points, causal ARO stack, and metric readout."""
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Parameter(
            torch.randn(cfg.vocab_size, cfg.num_channels, cfg.spatial_dim) * 0.5
        )
        self.init_s = (
            TypedLinear(2 * cfg.num_channels, cfg.scalar_dim, bias=False)
            if cfg.scalar_dim > 0
            else None
        )
        res_scale = 0.5 / math.sqrt(max(1, cfg.n_layers))
        layer_cfg = AROLayerConfig(
            num_channels=cfg.num_channels,
            n_heads=cfg.n_heads,
            head_channels=max(2, cfg.num_channels // cfg.n_heads),
            hidden_channels=2 * cfg.num_channels,
            scalar_dim=cfg.scalar_dim,
            scalar_mult=cfg.scalar_mult,
            use_time_ruler=True,
            time_ruler_mode=cfg.time_ruler_mode,
            causal=True,
            residual_scale=res_scale,
            dropout=cfg.dropout,
        )
        self._typed_layers = [AROLayer(layer_cfg) for _ in range(cfg.n_layers)]
        self.layers = nn.ModuleList(self._typed_layers)
        # Centroid-anchored Sim(N)-equivariant next-point projection:
        # mu + W_readout ((1 + tanh(gate(s))) * (x - mu))
        self.w_readout = nn.Parameter(
            torch.randn(cfg.num_channels, cfg.num_channels) * (0.8 / math.sqrt(cfg.num_channels))
        )
        if cfg.scalar_dim > 0:
            self.s_readout_norm = TypedRMSNorm(cfg.scalar_dim)
            self.s_readout_gate = TypedLinear(cfg.scalar_dim, cfg.num_channels, bias=False)
            _ = nn.init.normal_(
                self.s_readout_gate.weight, std=0.1 / math.sqrt(cfg.scalar_dim)
            )
        else:
            self.s_readout_norm = None
            self.s_readout_gate = None
        self.log_gamma = nn.Parameter(torch.tensor(2.8))

    def _project_next_points(self, x: Tensor, s: Tensor | None) -> Tensor:
        """Apply Sim(N)-equivariant causal projection from prefix centroid to next-token point."""
        batch, seq_len, num_ch, dim = x.shape
        mu = causal_or_global_centroid(x, causal=True)
        rel = x - mu
        if self.s_readout_norm is not None and self.s_readout_gate is not None and s is not None:
            gate = 1.0 + torch.tanh(self.s_readout_gate.forward(self.s_readout_norm.forward(s)))
            rel = torch.mul(rel, gate.to(rel.dtype).unsqueeze(-1))
        proj = torch.matmul(
            self.w_readout.to(x.dtype), rel.reshape(batch * seq_len, num_ch, dim)
        ).reshape(batch, seq_len, num_ch, dim)
        return mu + proj

    def _metric_readout(self, pred_pts: Tensor, emb: Tensor, v_scale: Tensor) -> Tensor:
        """Compute scale-normalized negative squared Euclidean distance logits `(B, L, V)`."""
        work_dtype = work_float_dtype(pred_pts.dtype)
        p_raw = pred_pts.flatten(-2)
        e_raw = emb.to(p_raw.dtype).flatten(-2)
        dot = torch.matmul(p_raw, e_raw.transpose(0, 1)).to(work_dtype)
        p_w = p_raw.to(work_dtype)
        e_w = emb.to(work_dtype).flatten(-2)
        p_sq = (p_w * p_w).sum(dim=-1, keepdim=True)
        e_sq = (e_w * e_w).sum(dim=-1).view(1, 1, -1)
        dist_sq = (p_sq + e_sq - 2.0 * dot).clamp_min(0.0)
        gamma = torch.exp(self.log_gamma.clamp(-2.0, 4.5)).to(work_dtype)
        return -gamma * safe_div(dist_sq, (v_scale * v_scale).to(work_dtype))

    def forward_with_workspace(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
    ) -> LMWorkspaceOutput:
        """Run full causal ARO-LM forward pass returning logits and workspace diagnostics."""
        emb = self.token_emb if emb_override is None else emb_override
        v_scale = vocab_rms_scale(emb)
        x = emb[token_ids]
        s = self.init_s.forward(geometric_scalar_features(x)) if self.init_s is not None else None

        diagnostics: list[AttentionDiagnostics] = []
        for layer in self._typed_layers:
            x, s, diag = layer.forward_with_diagnostics(x, s, ref_scale=v_scale)
            diagnostics.append(diag)

        pred_pts = self._project_next_points(x, s)
        logits = self._metric_readout(pred_pts, emb, v_scale)
        nc_energy = non_coincidence_energy(pred_pts.detach(), margin=0.2)
        return LMWorkspaceOutput(
            logits=logits,
            predicted_points=pred_pts,
            vocab_scale=v_scale,
            non_coincidence=nc_energy,
            layer_diagnostics=diagnostics,
        )

    @override
    def forward(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
    ) -> Tensor:
        """Compute next-token Euclidean metric logits `(B, L, V)` for `token_ids: (B, L)`."""
        emb = self.token_emb if emb_override is None else emb_override
        v_scale = vocab_rms_scale(emb)
        x = emb[token_ids]
        s = self.init_s.forward(geometric_scalar_features(x)) if self.init_s is not None else None
        for layer in self._typed_layers:
            x, s = layer.forward(x, s, ref_scale=v_scale)
        pred_pts = self._project_next_points(x, s)
        return self._metric_readout(pred_pts, emb, v_scale)

    @torch.no_grad()
    def nearest_tokens(self, point: Tensor, top_k: int = 5) -> list[tuple[int, float]]:
        """Return `(token_id, normalized_distance)` for the `top_k` closest vocabulary points."""
        emb = self.token_emb
        v_scale = vocab_rms_scale(emb)
        diff = emb - point.unsqueeze(0)
        dists = safe_div(safe_sqrt((diff * diff).sum(dim=(-2, -1))), v_scale)
        k = min(top_k, self.cfg.vocab_size)
        vals, idxs = torch.topk(dists, k=k, largest=False)
        return [(int(idxs[i].item()), float(vals[i].item())) for i in range(k)]

    @torch.no_grad()
    def token_distance(self, tok_a: int, tok_b: int) -> float:
        """Return normalized Euclidean distance between two vocabulary points."""
        v_scale = vocab_rms_scale(self.token_emb)
        diff = self.token_emb[tok_a] - self.token_emb[tok_b]
        dist = safe_div(safe_sqrt((diff * diff).sum()), v_scale)
        return float(dist.item())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Autoregressively generate new tokens obeying sec. 10 (No Imaginary Points)."""
        out = prompt_ids.clone()
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            next_tok = sample_next_token(
                self.forward(ctx)[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
            out = torch.cat([out, next_tok], dim=1)
        return out
