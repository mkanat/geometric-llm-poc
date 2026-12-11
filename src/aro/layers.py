"""Core Sim(N)-equivariant neural layers for the Axiomatic Relational Observer (ARO).

Every layer operates in arbitrary spatial dimension N >= 1 and strictly preserves
the exact theorems verified in `lean/AxiomaticAI.lean`:
  - Translation equivariance:  F(X + t)   = F(X) + t
  - O(N) Roundness (sec. 23):  F(X R^T)   = F(X) R^T   for all R in O(N)
  - Scale Flatness (sec. 22):  F(lam * X) = lam * F(X) for all lam > 0
  - Metric Symmetry / Paired Bipolar Reversibility & Triangle Inequality (secs. 7, 14, 20).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro.geometry import (
    bipolar_pair_dist_sq,
    bounded_norm_ratio,
    causal_or_global_centroid,
    channel_pairwise_dist_sq,
    cosine_sim_dimless,
    pairwise_rms_scale,
    safe_div,
    safe_sqrt,
    time_ruler_matrix,
    work_float_dtype,
)
from aro.nn_utils import TypedLinear, TypedRMSNorm

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class AROLayerConfig:
    """Configuration for one ARO layer (Metric-Gap Attention + Geometric Block)."""

    num_channels: int
    n_heads: int = 4
    head_channels: int | None = None
    hidden_channels: int | None = None
    scalar_dim: int = 0
    scalar_mult: int = 4
    use_time_ruler: bool = False
    time_ruler_mode: Literal["linear", "log"] = "log"
    use_bipolar_roles: bool = False
    causal: bool = False
    residual_scale: float = 0.25
    dropout: float = 0.0

    @property
    def resolved_head_channels(self) -> int:
        """Channels per metric attention head."""
        if self.head_channels is not None:
            return self.head_channels
        return max(1, self.num_channels // self.n_heads)

    @property
    def resolved_hidden_channels(self) -> int:
        """Hidden vector channels in the geometric equivariant block."""
        if self.hidden_channels is not None:
            return self.hidden_channels
        return 2 * self.num_channels


@dataclass(frozen=True, slots=True)
class AttentionDiagnostics:
    """Detached metric diagnostics emitted by `MetricGapAttention.forward_with_diagnostics`."""

    d_sem: Tensor
    d_hat: Tensor
    alpha: Tensor
    scale: Tensor


def _apply_channel_matrix(weight: Tensor, x: Tensor) -> Tensor:
    """Multiply channel matrix `(C_out, C_in)` over `x: (B, L, C_in, N)`."""
    batch, seq_len, c_in, dim = x.shape
    out = torch.matmul(weight.to(x.dtype), x.reshape(batch * seq_len, c_in, dim))
    return out.reshape(batch, seq_len, weight.shape[0], dim)


@final
class RadialGapKernel(nn.Module):
    """Fast per-head quadratic radial kernel `-beta1 * d_hat - beta2 * d_hat^2` (sec. 13).

    Supports nearest-neighbor (`beta1 > 0`), opposite-pole (`beta1 < 0`), and
    equidistant-shell peaking (`beta1 < 0, beta2 > 0`) with zero `exp()` overhead.
    """

    beta1: nn.Parameter
    beta2: nn.Parameter

    def __init__(self, n_heads: int) -> None:
        """Initialize per-head linear and quadratic radial gap coefficients."""
        super().__init__()
        self.beta1 = nn.Parameter(torch.linspace(0.8, 3.0, n_heads))
        self.beta2 = nn.Parameter(torch.zeros(n_heads))

    @override
    def forward(self, d_hat: Tensor, d2_hat: Tensor) -> Tensor:
        """Map `(d_hat, d2_hat)` of shape `(B, H, L, L)` to gap attention logits."""
        b1 = self.beta1.view(1, -1, 1, 1)
        b2 = self.beta2.view(1, -1, 1, 1)
        return -b1 * d_hat - b2 * d2_hat


@final
class _ScalarAttentionBranch(nn.Module):
    """Sim(N)-invariant scalar stream coupling inside `MetricGapAttention` (Part 11)."""

    n_heads: int
    n_metric_heads: int
    s_head_dim: int
    s_norm: TypedRMSNorm
    w_s_metric: TypedLinear
    r_s_pairs: nn.Parameter | None
    log_lambda_s: nn.Parameter
    w_s_v: TypedLinear
    w_s_out: TypedLinear
    res_alpha_s: nn.Parameter

    def __init__(
        self,
        scalar_dim: int,
        n_heads: int,
        residual_scale: float,
        *,
        use_bipolar_roles: bool,
    ) -> None:
        """Initialize symmetric or paired-bipolar scalar metric projection and value aggregation."""
        super().__init__()
        self.n_heads = n_heads
        self.n_metric_heads = n_heads // 2 if use_bipolar_roles else n_heads
        self.s_head_dim = max(4, scalar_dim // n_heads)
        self.s_norm = TypedRMSNorm(scalar_dim)
        self.w_s_metric = TypedLinear(
            scalar_dim, self.n_metric_heads * self.s_head_dim, bias=False
        )
        self.r_s_pairs = (
            nn.Parameter(
                torch.randn(1, self.n_metric_heads, 1, 1, self.s_head_dim)
                * (0.15 / math.sqrt(self.s_head_dim))
            )
            if use_bipolar_roles
            else None
        )
        self.log_lambda_s = nn.Parameter(torch.full((self.n_metric_heads,), -0.5))
        self.w_s_v = TypedLinear(scalar_dim, n_heads * self.s_head_dim, bias=False)
        self.w_s_out = TypedLinear(
            n_heads * self.s_head_dim + 2 * n_heads,
            scalar_dim,
            bias=False,
        )
        _ = nn.init.normal_(self.w_s_out.weight, std=residual_scale / math.sqrt(scalar_dim))
        self.res_alpha_s = nn.Parameter(torch.ones(()))

    def fuse_metric_sq(
        self,
        d2_hat: Tensor,
        s: Tensor,
        work_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Fuse symmetric or paired-bipolar squared scalar metric into `d2_hat` without sqrt."""
        s_normed = self.s_norm.forward(s)
        batch, seq_len, _ = s_normed.shape
        sm = (
            self.w_s_metric.forward(s_normed)
            .view(batch, seq_len, self.n_metric_heads, self.s_head_dim)
            .permute(0, 2, 1, 3)
            .unsqueeze(-2)
        )
        d2_s_base = channel_pairwise_dist_sq(sm)
        lam_m = torch.exp(self.log_lambda_s.clamp(-4.0, 2.0)).to(work_dtype).view(
            1, self.n_metric_heads, 1, 1
        )
        if self.r_s_pairs is not None:
            d2_s = bipolar_pair_dist_sq(d2_s_base, sm, self.r_s_pairs)
            lam_s = lam_m.repeat_interleave(2, dim=1)
        else:
            d2_s = d2_s_base
            lam_s = lam_m
        return d2_hat + (lam_s * lam_s) * d2_s / float(self.s_head_dim), s_normed

    def update(
        self,
        s: Tensor,
        s_normed: Tensor,
        alpha: Tensor,
        d_pair: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Aggregate scalar values and dimensionless gap stats `(d_hat, d2_hat)`."""
        d_hat, d2_hat = d_pair
        batch, seq_len, _ = s.shape
        sv = (
            self.w_s_v.forward(s_normed)
            .view(batch, seq_len, self.n_heads, self.s_head_dim)
            .permute(0, 2, 1, 3)
        )
        s_agg = (
            torch.matmul(alpha.to(sv.dtype), sv)
            .permute(0, 2, 1, 3)
            .reshape(batch, seq_len, self.n_heads * self.s_head_dim)
        )
        mean_d = (alpha * d_hat).sum(dim=-1).permute(0, 2, 1).to(s.dtype)
        mean_d2 = (alpha * d2_hat).sum(dim=-1).permute(0, 2, 1).to(s.dtype)
        s_cat = torch.cat([s_agg, mean_d, mean_d2], dim=-1)
        return s + self.res_alpha_s.to(s.dtype) * self.w_s_out.forward(s_cat)


@final
class MetricGapAttention(nn.Module):
    """Symmetric and paired-bipolar scale-invariant metric-gap attention (secs. 4-9, 13-14, 18-23)."""

    cfg: AROLayerConfig
    num_ch: int
    n_heads: int
    n_metric_heads: int
    head_ch: int
    w_proj: nn.Parameter
    w_v: nn.Parameter
    w_out: nn.Parameter
    w_role_pairs: nn.Parameter | None
    radial_kernel: RadialGapKernel
    log_gamma_time: nn.Parameter | None
    scalar_branch: _ScalarAttentionBranch | None
    res_alpha_vec: nn.Parameter

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize metric-gap attention from `cfg`."""
        super().__init__()
        self.cfg = cfg
        self.num_ch = cfg.num_channels
        self.n_heads = cfg.n_heads
        self.head_ch = cfg.resolved_head_channels

        scale_in = 1.0 / math.sqrt(self.num_ch)
        if cfg.use_bipolar_roles:
            if self.n_heads % 2 != 0:
                raise ValueError("use_bipolar_roles requires an even n_heads for (+r, -r) pairs.")
            self.n_metric_heads = self.n_heads // 2
            self.w_role_pairs = nn.Parameter(
                torch.randn(self.n_metric_heads, self.head_ch, self.num_ch) * (0.15 * scale_in)
            )
        else:
            self.n_metric_heads = self.n_heads
            self.w_role_pairs = None

        total_h = self.n_heads * self.head_ch
        self.w_proj = nn.Parameter(
            torch.randn(self.n_metric_heads * self.head_ch, self.num_ch) * scale_in
        )
        self.w_v = nn.Parameter(torch.randn(total_h, self.num_ch) * scale_in)
        self.w_out = nn.Parameter(
            torch.randn(self.num_ch, total_h) * (cfg.residual_scale / math.sqrt(total_h))
        )
        self.radial_kernel = RadialGapKernel(self.n_heads)
        self.res_alpha_vec = nn.Parameter(torch.ones(()))

        if cfg.use_time_ruler:
            init_gt = torch.logspace(-0.8, 0.3, self.n_heads)
            self.log_gamma_time = nn.Parameter(torch.log(init_gt))
        else:
            self.log_gamma_time = None

        self.scalar_branch = (
            _ScalarAttentionBranch(
                cfg.scalar_dim,
                self.n_heads,
                cfg.residual_scale,
                use_bipolar_roles=cfg.use_bipolar_roles,
            )
            if cfg.scalar_dim > 0
            else None
        )

    def _head_reference_scale(
        self,
        ref_scale: Tensor | None,
        work_dtype: torch.dtype,
    ) -> Tensor | None:
        """Project global reference scale onto per-metric-subspace gain."""
        if ref_scale is None:
            return None
        w_h = self.w_proj.view(self.n_metric_heads, self.head_ch, self.num_ch).to(work_dtype)
        head_gain = safe_sqrt((w_h * w_h).sum(dim=(-2, -1)) / float(self.num_ch))
        return ref_scale.to(work_dtype) * head_gain.view(1, self.n_metric_heads, 1, 1)

    def _bipolar_pair_distances(
        self,
        d2_unshifted: Tensor,
        u: Tensor,
        w_role_pairs: Tensor,
        frame_axes: Tensor,
    ) -> Tensor:
        """Compute exact twin bipolar squared distances `[d2(+r_k), d2(-r_k)]` from one Gram."""
        dim = u.shape[-1]
        r_pos = torch.matmul(w_role_pairs.to(u.dtype), frame_axes.to(u.dtype)).view(
            1, self.n_metric_heads, 1, self.head_ch, dim
        )
        # Exact Lean Part 11 single-GEMM expansion (`bipolarHeadDistSq_expansion`)
        return bipolar_pair_dist_sq(d2_unshifted, u, r_pos)

    def _apply_time_ruler(
        self,
        d2_sem: Tensor,
        d_scale: Tensor,
        work_dtype: torch.dtype,
    ) -> Tensor:
        """Add scale-matched 1D time ruler squared distance when enabled."""
        if self.log_gamma_time is None:
            return d2_sem
        seq_len = d2_sem.shape[-1]
        phi = time_ruler_matrix(
            seq_len, mode=self.cfg.time_ruler_mode, device=d2_sem.device, dtype=work_dtype
        )
        gamma_t = torch.exp(self.log_gamma_time.clamp(-4.0, 3.0)).to(work_dtype).view(
            1, self.n_heads, 1, 1
        )
        d_time = gamma_t * d_scale * phi.view(1, 1, seq_len, seq_len)
        return d2_sem + d_time * d_time

    def _compute_normalized_distances_sq(
        self,
        x: Tensor,
        ref_scale: Tensor | None,
        frame_axes: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(d2_sem, d2_hat, d_scale)` in float32/float64 without premature sqrt."""
        batch, seq_len, _, dim = x.shape
        work_dtype = work_float_dtype(x.dtype)
        # Subtract strictly causal position-0 anchor before linear channel projection
        # so global translations cancel prior to fp32/bf16 rounding.
        x_rel = x - x[:, :1, :, :]
        u = (
            _apply_channel_matrix(self.w_proj, x_rel)
            .view(batch, seq_len, self.n_metric_heads, self.head_ch, dim)
            .permute(0, 2, 1, 3, 4)
        )
        d2_unshifted = channel_pairwise_dist_sq(u)
        head_ref = self._head_reference_scale(ref_scale, work_dtype)
        d_scale_m = pairwise_rms_scale(
            d2_unshifted, causal=self.cfg.causal, ref_scale=head_ref, ref_weight=1e-3
        )
        if self.w_role_pairs is not None:
            if frame_axes is None:
                raise ValueError("frame_axes must be provided when use_bipolar_roles=True.")
            d2_sem = self._bipolar_pair_distances(d2_unshifted, u, self.w_role_pairs, frame_axes)
            d_scale = d_scale_m.repeat_interleave(2, dim=1)
        else:
            d2_sem = d2_unshifted
            d_scale = d_scale_m

        d2_total = self._apply_time_ruler(d2_sem, d_scale, work_dtype)
        return d2_sem, safe_div(d2_total, d_scale * d_scale), d_scale

    def _compute_weights(
        self,
        d_hat: Tensor,
        d2_hat: Tensor,
        attn_mask: Tensor | None,
    ) -> Tensor:
        """Compute gap-native attention weights `alpha: (B, H, L, L)`."""
        seq_len = d_hat.shape[-1]
        scores = self.radial_kernel.forward(d_hat, d2_hat)
        if self.cfg.causal:
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=d_hat.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), float("-inf"))
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        alpha = fn.softmax(scores, dim=-1)
        if self.training and self.cfg.dropout > 0.0:
            return fn.dropout(alpha, p=self.cfg.dropout, training=True)
        return alpha

    def _aggregate_vectors(self, x: Tensor, alpha: Tensor) -> Tensor:
        """Aggregate displacement vectors `sum_j alpha_ij (V_j - V_i)` equivariantly."""
        batch, seq_len, _, dim = x.shape
        x_rel = x - x[:, :1, :, :]
        v = (
            _apply_channel_matrix(self.w_v, x_rel)
            .view(batch, seq_len, self.n_heads, self.head_ch, dim)
            .permute(0, 2, 1, 3, 4)
        )
        v_flat = v.flatten(-2)
        agg_flat = torch.matmul(alpha.to(v_flat.dtype), v_flat) - v_flat
        agg = (
            agg_flat.view(batch, self.n_heads, seq_len, self.head_ch, dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch, seq_len, self.n_heads * self.head_ch, dim)
        )
        dx = _apply_channel_matrix(self.w_out, agg)
        return x + self.res_alpha_vec.to(x.dtype) * dx

    def _attention_core(
        self,
        x: Tensor,
        s: Tensor | None,
        *,
        ref_scale: Tensor | None,
        frame_axes: Tensor | None,
        attn_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Run unified single-sqrt metric attention returning `(x_out, s_out, raw_stats)`."""
        work_dtype = work_float_dtype(x.dtype)
        d2_sem, d2_hat, d_scale = self._compute_normalized_distances_sq(x, ref_scale, frame_axes)

        s_normed: Tensor | None = None
        if self.scalar_branch is not None and s is not None:
            d2_hat, s_normed = self.scalar_branch.fuse_metric_sq(d2_hat, s, work_dtype)

        d_hat = safe_sqrt(d2_hat)
        alpha = self._compute_weights(d_hat, d2_hat, attn_mask)
        x_out = self._aggregate_vectors(x, alpha)
        s_out = (
            self.scalar_branch.update(s, s_normed, alpha, (d_hat, d2_hat))
            if (self.scalar_branch is not None and s is not None and s_normed is not None)
            else s
        )
        return x_out, s_out, (d2_sem, d_hat, alpha, d_scale)

    def forward_with_diagnostics(
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, AttentionDiagnostics]:
        """Run metric-gap attention and return `(x_out, s_out, diagnostics)`."""
        x_out, s_out, (d2_sem, d_hat, alpha, d_scale) = self._attention_core(
            x, s, ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask
        )
        diag = AttentionDiagnostics(
            d_sem=safe_sqrt(d2_sem).detach(),
            d_hat=d_hat.detach(),
            alpha=alpha.detach(),
            scale=d_scale.detach(),
        )
        return x_out, s_out, diag

    @override
    def forward(
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run symmetric or paired-bipolar metric-gap attention without diagnostic sqrt overhead."""
        x_out, s_out, _ = self._attention_core(
            x, s, ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask
        )
        return x_out, s_out


@final
class _ScalarFFNBranch(nn.Module):
    """Sim(N)-invariant scalar gate modulation and SwiGLU FFN branch."""

    dropout_p: float
    s_norm: TypedRMSNorm
    s_to_gates: TypedLinear
    inv_proj: TypedLinear
    s_w12: TypedLinear
    s_w3: TypedLinear
    res_alpha_s: nn.Parameter

    def __init__(self, cfg: AROLayerConfig, hid_ch: int) -> None:
        """Initialize invariant scalar branch from `cfg` and hidden channel count `hid_ch`."""
        super().__init__()
        self.dropout_p = cfg.dropout
        s_hid = cfg.scalar_dim * cfg.scalar_mult
        self.s_norm = TypedRMSNorm(cfg.scalar_dim)
        self.s_to_gates = TypedLinear(cfg.scalar_dim, 2 * hid_ch, bias=False)
        _ = nn.init.normal_(self.s_to_gates.weight, std=0.05 / math.sqrt(cfg.scalar_dim))
        self.inv_proj = TypedLinear(2 * hid_ch, cfg.scalar_dim, bias=False)
        _ = nn.init.normal_(self.inv_proj.weight, std=0.1 / math.sqrt(2 * hid_ch))
        self.s_w12 = TypedLinear(cfg.scalar_dim, 2 * s_hid, bias=False)
        self.s_w3 = TypedLinear(s_hid, cfg.scalar_dim, bias=False)
        _ = nn.init.normal_(self.s_w3.weight, std=cfg.residual_scale / math.sqrt(s_hid))
        self.res_alpha_s = nn.Parameter(torch.ones(()))

    def gate_offsets(
        self,
        s: Tensor,
        work_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(s_normed, dg1, dg2)` scalar gate modulations."""
        s_normed = self.s_norm.forward(s)
        dg1, dg2 = self.s_to_gates.forward(s_normed).to(work_dtype).chunk(2, dim=-1)
        return s_normed, dg1.unsqueeze(-1), dg2.unsqueeze(-1)

    def update(self, s: Tensor, s_normed: Tensor, cos_theta: Tensor, nu: Tensor) -> Tensor:
        """Update Sim(N)-invariant scalar stream from cosine angles and log relative norms."""
        mean_nu = nu.mean(dim=-2, keepdim=True)
        log_rel_nu = torch.log(safe_div(nu, mean_nu).clamp_min(1e-6))
        geom_inv = torch.cat([cos_theta.squeeze(-1), log_rel_nu.squeeze(-1)], dim=-1).to(s.dtype)
        s_in = s_normed + self.inv_proj.forward(geom_inv)
        a, b = self.s_w12.forward(s_in).chunk(2, dim=-1)
        s_ff = self.s_w3.forward(fn.silu(a) * b)
        if self.training and self.dropout_p > 0.0:
            s_ff = fn.dropout(s_ff, p=self.dropout_p, training=True)
        return s + self.res_alpha_s.to(s.dtype) * s_ff


@final
class GeometricEquivariantBlock(nn.Module):
    """Flat (sec. 22) and Round (sec. 23) Vector-Neuron geometric FFN block."""

    cfg: AROLayerConfig
    num_ch: int
    hid_ch: int
    w1: nn.Parameter
    w2: nn.Parameter
    w3: nn.Parameter
    g1_w: nn.Parameter
    g1_b: nn.Parameter
    g2_w: nn.Parameter
    res_alpha_vec: nn.Parameter
    scalar_branch: _ScalarFFNBranch | None

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize the flat, round geometric equivariant block from `cfg`."""
        super().__init__()
        self.cfg = cfg
        self.num_ch = cfg.num_channels
        self.hid_ch = cfg.resolved_hidden_channels

        scale_in = 1.0 / math.sqrt(self.num_ch)
        self.w1 = nn.Parameter(torch.randn(self.hid_ch, self.num_ch) * scale_in)
        self.w2 = nn.Parameter(torch.randn(self.hid_ch, self.num_ch) * scale_in)
        self.w3 = nn.Parameter(
            torch.randn(self.num_ch, self.hid_ch) * (cfg.residual_scale / math.sqrt(self.hid_ch))
        )
        self.g1_w = nn.Parameter(torch.ones(self.hid_ch))
        self.g1_b = nn.Parameter(torch.zeros(self.hid_ch))
        self.g2_w = nn.Parameter(torch.full((self.hid_ch,), 0.25))
        self.res_alpha_vec = nn.Parameter(torch.ones(()))
        self.scalar_branch = _ScalarFFNBranch(cfg, self.hid_ch) if cfg.scalar_dim > 0 else None

    def _compute_gates(
        self,
        cos_theta: Tensor,
        s: Tensor | None,
        work_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Compute `(g1, g2, s_normed)` scalar gate values from cosine alignment and `s`."""
        g1_logit = cos_theta * self.g1_w.to(work_dtype).view(1, 1, -1, 1) + self.g1_b.to(
            work_dtype
        ).view(1, 1, -1, 1)
        g2_arg = cos_theta * self.g2_w.to(work_dtype).view(1, 1, -1, 1)
        s_normed: Tensor | None = None
        if self.scalar_branch is not None and s is not None:
            s_normed, dg1, dg2 = self.scalar_branch.gate_offsets(s, work_dtype)
            g1_logit = torch.add(g1_logit, dg1)
            g2_arg = torch.add(g2_arg, dg2)
        return torch.sigmoid(g1_logit), torch.tanh(g2_arg), s_normed

    @override
    def forward(self, x: Tensor, s: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Update `(B, L, C, N)` equivariantly and optional `(B, L, C_s)` invariantly."""
        work_dtype = work_float_dtype(x.dtype)
        vc = x - causal_or_global_centroid(x, causal=self.cfg.causal)
        u = _apply_channel_matrix(self.w1, vc)
        k = _apply_channel_matrix(self.w2, vc)

        cos_theta, nu, nk = cosine_sim_dimless(u.to(work_dtype), k.to(work_dtype))
        g1, g2, s_normed = self._compute_gates(cos_theta, s, work_dtype)
        ratio = bounded_norm_ratio(nu, nk, max_ratio=4.0)
        z = g1.to(x.dtype) * u + (g2 * ratio).to(x.dtype) * k
        x_out = x + self.res_alpha_vec.to(x.dtype) * _apply_channel_matrix(self.w3, z)
        s_out = (
            self.scalar_branch.update(s, s_normed, cos_theta, nu)
            if (self.scalar_branch is not None and s is not None and s_normed is not None)
            else s
        )
        return x_out, s_out


@final
class AROLayer(nn.Module):
    """One complete ARO layer: Metric-Gap Attention followed by Geometric Block."""

    attn: MetricGapAttention
    geom_ffn: GeometricEquivariantBlock

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize attention and geometric FFN sublayers from `cfg`."""
        super().__init__()
        self.attn = MetricGapAttention(cfg)
        self.geom_ffn = GeometricEquivariantBlock(cfg)

    def forward_with_diagnostics(
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, AttentionDiagnostics]:
        """Run one full ARO layer and return `(x_out, s_out, attention_diagnostics)`."""
        x, s, diag = self.attn.forward_with_diagnostics(
            x, s, ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask
        )
        x, s = self.geom_ffn.forward(x, s)
        return x, s, diag

    @override
    def forward(
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run one full ARO layer returning `(x_out, s_out)`."""
        x, s = self.attn.forward(
            x, s, ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask
        )
        return self.geom_ffn.forward(x, s)
