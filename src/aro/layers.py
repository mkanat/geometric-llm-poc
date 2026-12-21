"""Core Sim(N)-equivariant neural layers for the Axiomatic Relational Observer (ARO).

Every layer operates in arbitrary spatial dimension N >= 1 and strictly preserves
exact Sim(N) equivariance (translation, O(N) rotation/reflection, positive scaling)
with zero `exp`, zero `softmax`, and zero `RoPE`:
  - Paired bipolar metric-gap attention with rational-subquadratic time ruler,
    asymmetric separate-Q/K scalar metric, and algebraic gap weights.
  - Flat, round Vector-Neuron geometric FFN coupled to a rational-SiLU SwiGLU scalar FFN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, final, override

import torch
from torch import nn
from torch.utils import checkpoint as _ckpt_mod

from aro.geometry import (
    alg_gap_weights,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    anchor_to_starts,
    bipolar_pair_dist_sq,
    bounded_norm_ratio,
    cached_causal_mask,
    cosine_sim_dimless,
    inv_alg_positive,
    rational_subquad_tau,
    safe_div,
    safe_sqrt,
    time_ruler_dist_sq,
    time_ruler_matrix,
    work_float_dtype,
)
from aro.kernels import (
    can_use_flash_alg_attn_shapes,
    can_use_geom_block_fusion,
    document_center,
    document_distances,
    fast_hopper_enabled,
    fused_causal_prefix_rms_scale,
    mixed_attention_product,
    rational_swiglu_packed,
    scalar_projection,
    try_bf16_rational_ffn,
    try_fused_anchor_project_uv,
    try_fused_channel_proj,
    try_fused_combine_spatial_out,
    try_fused_flash_alg_attention,
    try_fused_geom_equiv_block,
)
from aro.nn_utils import TypedLinear, TypedRMSNorm

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

REF_SCALE_WEIGHT = 1e-3


def _resolve_starts(x: Tensor, starts: Tensor | None) -> Tensor:
    return (
        torch.zeros((x.shape[0], x.shape[1]), device=x.device, dtype=torch.long)
        if starts is None
        else starts
    )


@dataclass(frozen=True, slots=True)
class AROLayerConfig:
    """Configuration for one causal bipolar ARO layer (Metric-Gap Attention + Geometric Block)."""

    num_channels: int = 6
    n_heads: int = 4
    head_channels: int | None = None
    hidden_channels: int | None = None
    scalar_dim: int = 768
    scalar_mult: int = 4
    scalar_ffn_hidden_dim: int | None = None
    scalar_metric_head_dim: int | None = None
    residual_scale: float = 0.25
    attn_log2_power: int = 4

    def __post_init__(self) -> None:
        """Reject invalid layer dimensions before any weights are allocated."""
        if self.num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {self.num_channels}")
        if self.n_heads <= 0 or self.n_heads % 2 != 0:
            raise ValueError(f"n_heads must be positive and even for bipolar (+r, -r) pairs, got {self.n_heads}")
        if self.scalar_dim <= 0:
            raise ValueError(f"scalar_dim must be positive, got {self.scalar_dim}")
        if self.scalar_metric_head_dim is not None and self.scalar_metric_head_dim <= 0:
            raise ValueError(
                f"scalar_metric_head_dim must be positive, got {self.scalar_metric_head_dim}"
            )
        if self.scalar_ffn_hidden_dim is not None and self.scalar_ffn_hidden_dim <= 0:
            raise ValueError(
                f"scalar_ffn_hidden_dim must be positive, got {self.scalar_ffn_hidden_dim}"
            )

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

    @property
    def resolved_scalar_ffn_hidden_dim(self) -> int:
        """Hidden width of the invariant scalar rational-SiLU SwiGLU FFN branch."""
        if self.scalar_ffn_hidden_dim is not None:
            return self.scalar_ffn_hidden_dim
        return self.scalar_dim * self.scalar_mult


@final
class AlgebraicGapKernel(nn.Module):
    """Pure algebraic nearest-distance gap inverse-power kernel (zero `exp`, zero `softmax`)."""

    n_heads: int
    log2_power: int
    beta_raw: nn.Parameter

    def __init__(self, n_heads: int, *, log2_power: int) -> None:
        """Initialize per-head algebraic sharpness parameters via closed-form `inv_alg_positive`."""
        super().__init__()
        self.n_heads = n_heads
        self.log2_power = log2_power
        beta_init = torch.tensor(
            [inv_alg_positive(float(v)) for v in torch.linspace(1.0, 4.0, n_heads)]
        )
        self.beta_raw = nn.Parameter(beta_init)

    def weights(
        self, d2_hat: Tensor, valid_mask: Tensor, *, beta: Tensor | None = None
    ) -> Tensor:
        """Compute normalized algebraic gap attention weights `(B, H, L, L)`."""
        b = (
            alg_positive(self.beta_raw.to(d2_hat.dtype))
            if beta is None
            else beta.to(d2_hat.dtype)
        ).view(1, self.n_heads, 1, 1)
        return alg_gap_weights(
            d2_hat,
            b,
            log2_power=self.log2_power,
            mask=valid_mask,
            assume_nonempty_rows=True,
        )


def apply_channel_matrix(weight: Tensor, x: Tensor) -> Tensor:
    """Multiply channel matrix `(C_out, C_in)` over `x: (B, L, C_in, N)`."""
    fused = try_fused_channel_proj(weight, x)
    if fused is not None:  # pragma: no cover
        return fused
    batch, seq_len, c_in, dim = x.shape
    if fast_hopper_enabled() and x.dtype == torch.float32:
        return scalar_projection(x.transpose(-1, -2), weight).transpose(-1, -2)
    out = torch.matmul(weight.to(x.dtype), x.reshape(batch * seq_len, c_in, dim))
    return out.reshape(batch, seq_len, weight.shape[0], dim)


def _scalar_residual(s: Tensor, alpha: Tensor, update: Tensor) -> Tensor:
    """Round the stored scalar residual stream to BF16 under fast Hopper; spatial stream stays FP32."""
    if fast_hopper_enabled() and s.dtype in {torch.float32, torch.bfloat16}:
        return (s.float() + alpha * update.float()).bfloat16()
    return s + alpha.to(s.dtype) * update


@final
class _ScalarAttentionBranch(nn.Module):
    """Full-capacity Sim(N)-invariant separate-Q/K scalar stream inside `MetricGapAttention`."""

    n_heads: int
    s_head_dim: int
    s_metric_head_dim: int
    s_norm: TypedRMSNorm
    w_s_q: TypedLinear
    w_s_k: TypedLinear
    log_lambda_s: nn.Parameter
    w_s_v: TypedLinear
    w_s_out: TypedLinear
    res_alpha_s: nn.Parameter

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize `n_heads` separate-Q/K scalar metric projections and value projections."""
        super().__init__()
        self.n_heads = cfg.n_heads
        self.s_head_dim = max(4, cfg.scalar_dim // cfg.n_heads)
        self.s_metric_head_dim = (
            self.s_head_dim if cfg.scalar_metric_head_dim is None else cfg.scalar_metric_head_dim
        )
        self.s_norm = TypedRMSNorm(cfg.scalar_dim)
        self.w_s_q = TypedLinear(cfg.scalar_dim, cfg.n_heads * self.s_metric_head_dim, bias=False)
        self.w_s_k = TypedLinear(cfg.scalar_dim, cfg.n_heads * self.s_metric_head_dim, bias=False)
        init_lam = inv_alg_positive(math.exp(-0.5))
        self.log_lambda_s = nn.Parameter(torch.full((cfg.n_heads,), init_lam))
        self.w_s_v = TypedLinear(cfg.scalar_dim, cfg.n_heads * self.s_head_dim, bias=False)
        self.w_s_out = TypedLinear(
            cfg.n_heads * self.s_head_dim + 2 * cfg.n_heads,
            cfg.scalar_dim,
            bias=False,
        )
        _ = nn.init.normal_(
            self.w_s_out.weight, std=cfg.residual_scale / math.sqrt(cfg.scalar_dim)
        )
        self.res_alpha_s = nn.Parameter(torch.ones(()))

    def projection_weights(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return separate optimizer leaves `(W_q, W_k, W_v)` in packed GEMM row order."""
        return self.w_s_q.weight, self.w_s_k.weight, self.w_s_v.weight

    def _project_qkv_raw(
        self, s_normed: Tensor, packed_scalar: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch, seq_len, _ = s_normed.shape
        m_total = self.n_heads * self.s_metric_head_dim
        if packed_scalar is None:
            packed_scalar = torch.cat(self.projection_weights(), dim=0).to(s_normed.dtype)
        proj = scalar_projection(s_normed, packed_scalar)
        q, k, v = torch.split(proj, [m_total, m_total, self.n_heads * self.s_head_dim], dim=-1)
        sq = q.view(batch, seq_len, self.n_heads, self.s_metric_head_dim).permute(0, 2, 1, 3)
        sk = k.view(batch, seq_len, self.n_heads, self.s_metric_head_dim).permute(0, 2, 1, 3)
        sv = v.view(batch, seq_len, self.n_heads, self.s_head_dim).permute(0, 2, 1, 3)
        return sq, sk, sv

    def lam_s_scaled(self, work_dtype: torch.dtype) -> Tensor:
        """Return positive per-head scalar metric weight `lam_s^2 / m` of shape `(n_heads,)`."""
        lam_s = alg_positive(self.log_lambda_s.to(work_dtype))
        return (lam_s * lam_s) / float(self.s_metric_head_dim)

    def fuse_metric_sq(
        self,
        d2_hat: Tensor,
        s: Tensor,
        starts: Tensor,
        packed_scalar: Tensor | None = None,
        *,
        fast_hopper: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Fuse full `n_heads` squared scalar metric `||W_Q s_i - W_K s_j||^2` into `d2_hat`."""
        s_normed = self.s_norm.forward(s)
        sq, sk, sv = self._project_qkv_raw(s_normed, packed_scalar)
        d2_s = document_distances(
            sq.unsqueeze(-2), sk.unsqueeze(-2), starts, fast_hopper=fast_hopper
        )
        lam_scale = self.lam_s_scaled(d2_hat.dtype).view(1, self.n_heads, 1, 1)
        return d2_hat + lam_scale * d2_s, sv

    def project_qkv_for_flash(
        self, s: Tensor, work_dtype: torch.dtype, packed_scalar: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project `(sq, sk, sv)` in `work_dtype` for staged Hopper Flash-Algebraic attention."""
        s_normed = self.s_norm.forward(s)
        sq, sk, sv = self._project_qkv_raw(s_normed, packed_scalar)
        return sq.to(work_dtype), sk.to(work_dtype), sv.to(work_dtype)

    def update_from_precomputed(
        self,
        s: Tensor,
        s_agg_heads: Tensor,
        stats: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Apply output projection and residual update from pre-aggregated `(s_agg, mean_d, mean_d2)`."""
        mean_d_raw, mean_d2_raw = stats
        batch, seq_len, _ = s.shape
        mixed = fast_hopper_enabled() and s.dtype in {torch.float32, torch.bfloat16}
        dtype = torch.float32 if mixed else s.dtype
        s_agg = (
            s_agg_heads.permute(0, 2, 1, 3)
            .reshape(batch, seq_len, self.n_heads * self.s_head_dim)
            .to(dtype)
        )
        mean_d = mean_d_raw.permute(0, 2, 1).to(dtype)
        mean_d2 = mean_d2_raw.permute(0, 2, 1).to(dtype)
        s_cat = torch.cat([s_agg, mean_d, mean_d2], dim=-1)
        out = (
            scalar_projection(s_cat, self.w_s_out.weight, bf16_output=True)
            if mixed
            else self.w_s_out.forward(s_cat)
        )
        return _scalar_residual(s, self.res_alpha_s, out)


@final
class MetricGapAttention(nn.Module):
    """Causal paired-bipolar metric-gap attention with rational-subquadratic time ruler."""

    cfg: AROLayerConfig
    num_ch: int
    n_heads: int
    n_metric_heads: int
    head_ch: int
    metric_head_ch: int
    w_proj: nn.Parameter
    w_v: nn.Parameter
    w_out: nn.Parameter
    w_role_pairs: nn.Parameter
    radial_kernel: AlgebraicGapKernel
    log_gamma_time: nn.Parameter
    time_ruler_tau_raw: nn.Parameter
    scalar_branch: _ScalarAttentionBranch
    res_alpha_vec: nn.Parameter

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize causal paired-bipolar metric-gap attention from `cfg`."""
        super().__init__()
        self.cfg = cfg
        self.num_ch = cfg.num_channels
        self.n_heads = cfg.n_heads
        self.head_ch = cfg.resolved_head_channels
        self.n_metric_heads = self.n_heads // 2
        self.metric_head_ch = 2 * self.head_ch

        scale_in = 1.0 / math.sqrt(self.num_ch)
        self.w_role_pairs = nn.Parameter(
            torch.randn(self.n_metric_heads, self.metric_head_ch, self.num_ch) * (0.15 * scale_in)
        )
        total_h = self.n_heads * self.head_ch
        self.w_proj = nn.Parameter(
            torch.randn(self.n_metric_heads * self.metric_head_ch, self.num_ch) * scale_in
        )
        self.w_v = nn.Parameter(torch.randn(total_h, self.num_ch) * scale_in)
        self.w_out = nn.Parameter(
            torch.randn(self.num_ch, total_h) * (cfg.residual_scale / math.sqrt(total_h))
        )
        self.res_alpha_vec = nn.Parameter(torch.ones(()))
        self.radial_kernel = AlgebraicGapKernel(self.n_heads, log2_power=cfg.attn_log2_power)
        self.log_gamma_time = nn.Parameter(torch.linspace(-2.0, 5.0, self.n_heads))
        self.time_ruler_tau_raw = nn.Parameter(torch.zeros(self.n_heads))
        self.scalar_branch = _ScalarAttentionBranch(cfg)

    def head_reference_scale(self, ref_scale: Tensor, work_dtype: torch.dtype) -> Tensor:
        """Return per-metric-head reference scale `(1, H_m, 1, 1)` from `ref_scale`."""
        w_h = self.w_proj.view(self.n_metric_heads, self.metric_head_ch, self.num_ch).to(work_dtype)
        head_gain = safe_sqrt((w_h * w_h).sum(dim=(-2, -1)) / float(self.num_ch))
        return ref_scale.to(work_dtype) * head_gain.view(1, self.n_metric_heads, 1, 1)

    def head_params(self, work_dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return `(beta, gamma_t, tau, lam_s_scaled)` per head in `work_dtype`."""
        beta = alg_positive(self.radial_kernel.beta_raw.to(work_dtype))
        gamma_t = 0.05 * alg_positive(self.log_gamma_time.to(work_dtype))
        tau = rational_subquad_tau(self.time_ruler_tau_raw.to(work_dtype))
        lam_s_scaled = self.scalar_branch.lam_s_scaled(work_dtype)
        return beta, gamma_t, tau, lam_s_scaled

    def compute_role_shifts(self, frame_axes: Tensor, dtype: torch.dtype) -> Tensor:
        """Return bipolar role shift vectors `(1, H_m, 1, metric_head_ch, N)` in `dtype`."""
        dim = frame_axes.shape[-1]
        return torch.matmul(self.w_role_pairs.to(dtype), frame_axes.to(dtype)).view(
            1, self.n_metric_heads, 1, self.metric_head_ch, dim
        )

    def combine_outputs(
        self,
        x: Tensor,
        s: Tensor,
        v_agg_flat: Tensor,
        s_agg_heads: Tensor,
        stats: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Apply vector and scalar output projections + residuals from pre-aggregated head outputs."""
        batch, seq_len, _, dim = x.shape
        v_typed = v_agg_flat.to(x.dtype)
        alpha_typed = self.res_alpha_vec.to(x.dtype)
        x_fused = try_fused_combine_spatial_out(x, v_typed, self.w_out, alpha_typed)
        if x_fused is not None:  # pragma: no cover
            x_out = x_fused
        else:
            agg = (
                v_typed
                .view(batch, self.n_heads, seq_len, self.head_ch, dim)
                .permute(0, 2, 1, 3, 4)
                .reshape(batch, seq_len, self.n_heads * self.head_ch, dim)
            )
            x_out = x + alpha_typed * apply_channel_matrix(self.w_out, agg)
        s_out = self.scalar_branch.update_from_precomputed(s, s_agg_heads, stats)
        return x_out, s_out

    def project_uv(self, x_rel: Tensor, *, w_uv: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Project anchored points `x_rel` to `(u: (B, H_m, L, C_m, N), v: (B, L, H, C_h, N))`."""
        batch, seq_len, _, dim = x_rel.shape
        m_total = self.n_metric_heads * self.metric_head_ch
        w = torch.cat([self.w_proj, self.w_v], dim=0) if w_uv is None else w_uv
        uv = apply_channel_matrix(w, x_rel)
        u_raw, v_ch = torch.split(uv, [m_total, self.n_heads * self.head_ch], dim=2)
        u = u_raw.view(batch, seq_len, self.n_metric_heads, self.metric_head_ch, dim).permute(
            0, 2, 1, 3, 4
        )
        return u, v_ch.view(batch, seq_len, self.n_heads, self.head_ch, dim)

    _TILED_REF_SEQ_THRESHOLD: int = 2048
    _TILED_REF_Q_CHUNK: int = 256

    def _tiled_reference_attention(  # noqa: PLR0913, PLR0914, PLR0915, PLR0917
        self,
        u: Tensor,
        v_flat: Tensor,
        s: Tensor,
        d_scale_m: Tensor,
        frame_axes: Tensor,
        eff_starts: Tensor,
        starts: Tensor | None,
        packed_scalar: Tensor | None,
        work_dtype: torch.dtype,
        head_params: tuple[Tensor, Tensor, Tensor, Tensor],
        *,
        q_chunk: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Exact bounded-memory query-tiled FP32/FP64 causal attention reference (`P0-9`).

        Produces mathematically identical forward outputs and exact autograd VJP gradients to the
        materialized quadratic formula while never materializing `(B, H, L, L)` tensors across
        layers (`< 2 GiB` saved storage at `L=8,192` vs `~676 GiB` materialized).
        """
        eff_q_chunk = self._TILED_REF_Q_CHUNK if q_chunk is None else q_chunk
        beta_1d, gamma_t_1d, tau_1d, lam_s_1d = head_params
        batch, _hm, seq_len, _, _ = u.shape
        r_pos = self.compute_role_shifts(frame_axes, work_dtype)
        u_w = u.to(work_dtype)
        u_anchor = anchor_to_starts(u_w, eff_starts, time_dim=2).detach()
        u_rel = (u_w - u_anchor).flatten(-2)
        u_sq = u_rel.square().sum(dim=-1)
        r_sq = (r_pos * r_pos).sum(dim=(-2, -1)).unsqueeze(-1)
        proj = (u_w * r_pos).sum(dim=(-2, -1))
        d_scale = d_scale_m.repeat_interleave(2, dim=1)

        sq_w, sk_w, sv = self.scalar_branch.project_qkv_for_flash(s, work_dtype, packed_scalar)
        sk_anchor = anchor_to_starts(sk_w, eff_starts, time_dim=2).detach()
        sq_rel = sq_w - sk_anchor
        sk_rel = sk_w - sk_anchor
        sq_sq = sq_rel.square().sum(dim=-1)
        sk_sq = sk_rel.square().sum(dim=-1)

        pos_all = torch.arange(seq_len, device=u.device)
        gamma_t = gamma_t_1d.view(1, self.n_heads, 1, 1)
        tau_t = tau_1d.view(1, self.n_heads, 1, 1)
        lam_scale = lam_s_1d.view(1, self.n_heads, 1, 1)
        use_ckpt = torch.is_grad_enabled() and not torch.compiler.is_compiling()

        v_chunks: list[Tensor] = []
        s_chunks: list[Tensor] = []
        md_chunks: list[Tensor] = []
        md2_chunks: list[Tensor] = []

        for q0 in range(0, seq_len, eff_q_chunk):
            q1 = min(seq_len, q0 + eff_q_chunk)
            pos_q = pos_all[q0:q1]
            pos_k = pos_all[:q1]
            starts_q = None if starts is None else starts[:, q0:q1]
            starts_k = None if starts is None else starts[:, :q1]

            def _tile_step(  # noqa: PLR0913, PLR0914, PLR0917
                u_q: Tensor,
                u_k: Tensor,
                u_q_sq: Tensor,
                u_k_sq: Tensor,
                proj_q: Tensor,
                proj_k: Tensor,
                r_sq_t: Tensor,
                d_scale_q: Tensor,
                sq_q: Tensor,
                sk_k: Tensor,
                sq_q_sq: Tensor,
                sk_k_sq: Tensor,
                v_k: Tensor,
                sv_k: Tensor,
                beta_t: Tensor,
                gamma_t_v: Tensor,
                tau_t_v: Tensor,
                lam_t: Tensor,
                *,
                _pos_q: Tensor = pos_q,
                _pos_k: Tensor = pos_k,
                _starts_q: Tensor | None = starts_q,
                _starts_k: Tensor | None = starts_k,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                q_len = u_q.shape[2]
                k_len = u_k.shape[2]
                dot_u = torch.matmul(u_q, u_k.transpose(-1, -2))
                d2_u = (u_q_sq.unsqueeze(-1) + u_k_sq.unsqueeze(-2) - 2.0 * dot_u).clamp_min(0.0)
                diag = _pos_q.unsqueeze(1) == _pos_k.unsqueeze(0)
                d2_u = d2_u.masked_fill(diag.view(1, 1, q_len, k_len), 0.0)
                shift = 2.0 * (proj_q.unsqueeze(-1) - proj_k.unsqueeze(-2))
                base = d2_u + r_sq_t
                d2_pos = (base + shift).clamp_min(0.0)
                d2_neg = (base - shift).clamp_min(0.0)
                d2_sem = torch.stack([d2_pos, d2_neg], dim=2).reshape(batch, self.n_heads, q_len, k_len)

                phi = (_pos_q.unsqueeze(1) - _pos_k.unsqueeze(0)).abs().to(work_dtype).view(1, 1, q_len, k_len)
                d2_total = d2_sem + time_ruler_dist_sq(gamma_t_v, d_scale_q, phi, tau_t_v)
                d2_hat = safe_div(d2_total, d_scale_q * d_scale_q)

                dot_s = torch.matmul(sq_q, sk_k.transpose(-1, -2))
                d2_s = (sq_q_sq.unsqueeze(-1) + sk_k_sq.unsqueeze(-2) - 2.0 * dot_s).clamp_min(0.0)
                d2_hat += lam_t * d2_s

                valid = (_pos_k.unsqueeze(0) <= _pos_q.unsqueeze(1)).view(1, 1, q_len, k_len)
                if _starts_q is not None and _starts_k is not None:
                    same = _starts_q[:, None, :, None] == _starts_k[:, None, None, :]
                    valid = same & valid
                alpha = self.radial_kernel.weights(d2_hat, valid, beta=beta_t)
                v_agg_q = torch.matmul(alpha.to(v_k.dtype), v_k)
                s_agg_q = torch.matmul(alpha.to(sv_k.dtype), sv_k)
                md_q = (alpha * safe_sqrt(d2_hat)).sum(dim=-1)
                md2_q = (alpha * d2_hat).sum(dim=-1)
                return v_agg_q, s_agg_q, md_q, md2_q

            tile_args = (
                u_rel[:, :, q0:q1],
                u_rel[:, :, :q1],
                u_sq[:, :, q0:q1],
                u_sq[:, :, :q1],
                proj[:, :, q0:q1],
                proj[:, :, :q1],
                r_sq,
                d_scale[:, :, q0:q1],
                sq_rel[:, :, q0:q1],
                sk_rel[:, :, :q1],
                sq_sq[:, :, q0:q1],
                sk_sq[:, :, :q1],
                v_flat[:, :, :q1],
                sv[:, :, :q1],
                beta_1d,
                gamma_t,
                tau_t,
                lam_scale,
            )
            if use_ckpt:
                ckpt_fn = cast("Callable[..., tuple[Tensor, Tensor, Tensor, Tensor]]", _ckpt_mod.checkpoint)
                out_t = ckpt_fn(_tile_step, *tile_args, use_reentrant=False)
            else:
                out_t = _tile_step(*tile_args)
            v_chunks.append(out_t[0])
            s_chunks.append(out_t[1])
            md_chunks.append(out_t[2])
            md2_chunks.append(out_t[3])

        v_agg_flat = torch.cat(v_chunks, dim=2) - v_flat
        s_agg_heads = torch.cat(s_chunks, dim=2)
        mean_d = torch.cat(md_chunks, dim=2)
        mean_d2 = torch.cat(md2_chunks, dim=2)
        return v_agg_flat, s_agg_heads, mean_d, mean_d2

    @override
    def forward(  # noqa: PLR0914
        self,
        x: Tensor,
        s: Tensor,
        *,
        ref_scale: Tensor,
        frame_axes: Tensor,
        packed_scalar: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run causal paired-bipolar metric-gap attention returning `(x_out, s_out)`."""
        fast_hopper = fast_hopper_enabled()
        work_dtype = work_float_dtype(x.dtype)
        batch, seq_len, _, dim = x.shape
        eff_starts = _resolve_starts(x, starts)
        w_uv = torch.cat([self.w_proj, self.w_v], dim=0)
        uv_fused = try_fused_anchor_project_uv(
            x,
            eff_starts,
            w_uv,
            n_metric_heads=self.n_metric_heads,
            metric_head_ch=self.metric_head_ch,
            n_heads=self.n_heads,
            head_ch=self.head_ch,
        )
        if uv_fused is not None:  # pragma: no cover
            u_flat, v_flat = uv_fused
            u = u_flat.view(batch, self.n_metric_heads, seq_len, self.metric_head_ch, dim)
        else:
            x_rel = x - anchor_to_starts(x, eff_starts, time_dim=1)
            u, v_raw = self.project_uv(x_rel, w_uv=w_uv)
            v_flat = v_raw.permute(0, 2, 1, 3, 4).flatten(-2)
        head_ref = self.head_reference_scale(ref_scale, work_dtype)
        d_scale_m = fused_causal_prefix_rms_scale(
            u,
            ref_scale=head_ref,
            ref_weight=REF_SCALE_WEIGHT,
            starts=eff_starts,
            already_anchored=True,
        )
        beta_1d, gamma_t_1d, tau_1d, lam_s_1d = self.head_params(work_dtype)

        if can_use_flash_alg_attn_shapes(
            x,
            n_heads=self.n_heads,
            d_u=self.metric_head_ch * dim,
            d_v=self.head_ch * dim,
            d_s=self.scalar_branch.s_metric_head_dim,
            d_sv=self.scalar_branch.s_head_dim,
        ):  # pragma: no cover
            r_pos_flat = self.compute_role_shifts(frame_axes, work_dtype).reshape(
                self.n_metric_heads, self.metric_head_ch * dim
            )
            sq, sk, sv_f = self.scalar_branch.project_qkv_for_flash(s, work_dtype, packed_scalar)
            flash_res = try_fused_flash_alg_attention(
                (u.flatten(-2).to(work_dtype), r_pos_flat, d_scale_m.squeeze(-1), v_flat.to(work_dtype)),
                (sq, sk, sv_f),
                (beta_1d, gamma_t_1d, tau_1d, lam_s_1d),
                log2_power=self.radial_kernel.log2_power,
                starts=starts,
            )
            if flash_res is not None:
                s_agg_heads, v_agg_flat, mean_d, mean_d2 = flash_res
                return self.combine_outputs(x, s, v_agg_flat, s_agg_heads, (mean_d, mean_d2))

        if not fast_hopper and seq_len >= self._TILED_REF_SEQ_THRESHOLD:
            v_agg_flat, s_agg_heads, mean_d, mean_d2 = self._tiled_reference_attention(
                u,
                v_flat,
                s,
                d_scale_m,
                frame_axes,
                eff_starts,
                starts,
                packed_scalar,
                work_dtype,
                (beta_1d, gamma_t_1d, tau_1d, lam_s_1d),
            )
            return self.combine_outputs(x, s, v_agg_flat, s_agg_heads, (mean_d, mean_d2))

        d2_unshifted = document_distances(u, None, eff_starts, fast_hopper=fast_hopper)
        r_pos = self.compute_role_shifts(frame_axes, u.dtype)
        d2_sem = bipolar_pair_dist_sq(d2_unshifted, u, r_pos)
        d_scale = d_scale_m.repeat_interleave(2, dim=1)

        phi = time_ruler_matrix(seq_len, device=d2_sem.device, dtype=work_dtype).view(
            1, 1, seq_len, seq_len
        )
        gamma_t = gamma_t_1d.view(1, self.n_heads, 1, 1)
        tau_t = tau_1d.view(1, self.n_heads, 1, 1)
        d2_total = d2_sem + time_ruler_dist_sq(gamma_t, d_scale, phi, tau_t)
        d2_hat = safe_div(d2_total, d_scale * d_scale)
        d2_hat, sv = self.scalar_branch.fuse_metric_sq(
            d2_hat, s, eff_starts, packed_scalar, fast_hopper=fast_hopper
        )

        valid = cached_causal_mask(seq_len, x.device)
        if starts is not None:
            same = starts[:, None, :, None] == starts[:, None, None, :]
            valid = same & valid
        alpha = self.radial_kernel.weights(d2_hat, valid, beta=beta_1d)

        v_agg_flat = (
            mixed_attention_product(alpha, v_flat) - v_flat
            if fast_hopper and v_flat.dtype == torch.float32
            else torch.matmul(alpha.to(v_flat.dtype), v_flat) - v_flat
        )
        s_agg_heads = (
            mixed_attention_product(alpha, sv)
            if fast_hopper and sv.dtype == torch.float32
            else torch.matmul(alpha.to(sv.dtype), sv)
        )
        mean_d = (alpha * safe_sqrt(d2_hat)).sum(dim=-1)
        mean_d2 = (alpha * d2_hat).sum(dim=-1)
        return self.combine_outputs(x, s, v_agg_flat, s_agg_heads, (mean_d, mean_d2))


@final
class _ScalarFFNBranch(nn.Module):
    """Sim(N)-invariant algebraic gate modulation and rational-SiLU SwiGLU FFN branch."""

    s_norm: TypedRMSNorm
    s_to_gates: TypedLinear
    inv_proj: TypedLinear
    s_w12: TypedLinear
    s_w3: TypedLinear
    res_alpha_s: nn.Parameter

    def __init__(self, cfg: AROLayerConfig, hid_ch: int) -> None:
        """Initialize invariant scalar branch from `cfg` and hidden channel count `hid_ch`."""
        super().__init__()
        s_hid = cfg.resolved_scalar_ffn_hidden_dim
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
        self, s: Tensor, work_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(s_normed, dg1, dg2)` scalar gate modulations."""
        s_normed = self.s_norm.forward(s)
        dg1, dg2 = scalar_projection(s_normed, self.s_to_gates.weight).to(work_dtype).chunk(
            2, dim=-1
        )
        return s_normed, dg1.unsqueeze(-1), dg2.unsqueeze(-1)

    def update(self, s: Tensor, s_normed: Tensor, cos_theta: Tensor, nu: Tensor) -> Tensor:
        """Update Sim(N)-invariant scalar stream from cosine angles and relative norms."""
        mean_nu = nu.mean(dim=-2, keepdim=True)
        rel_nu = alg_tanh(safe_div(nu, mean_nu) - 1.0)
        geom_inv = torch.cat([cos_theta.squeeze(-1), rel_nu.squeeze(-1)], dim=-1).to(s_normed.dtype)
        s_in = s_normed + scalar_projection(geom_inv, self.inv_proj.weight)
        if fast_hopper_enabled() and s_normed.dtype == torch.float32:
            s_ff = try_bf16_rational_ffn(s_in, self.s_w12.weight, self.s_w3.weight)
            if s_ff is None:
                # Match `_BF16RationalFFN`'s BF16 gate input rounding on fallback.
                ab_16 = scalar_projection(s_in, self.s_w12.weight, bf16_output=True)
                gated = rational_swiglu_packed(ab_16.float())
                s_ff = scalar_projection(gated, self.s_w3.weight, bf16_output=True)
        else:
            gated = rational_swiglu_packed(self.s_w12.forward(s_in))
            s_ff = self.s_w3.forward(gated)
        return _scalar_residual(s, self.res_alpha_s, s_ff)


@final
class GeometricEquivariantBlock(nn.Module):
    """Flat, round Vector-Neuron geometric FFN block coupled to `_ScalarFFNBranch`."""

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
    scalar_branch: _ScalarFFNBranch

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
        self.scalar_branch = _ScalarFFNBranch(cfg, self.hid_ch)

    def forward_centered(  # noqa: PLR0914
        self, x: Tensor, vc: Tensor, s: Tensor, *, w_12: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply the geometric + scalar FFN given pre-centered channels `vc = x - mu`."""
        work_dtype = work_float_dtype(x.dtype)
        s_normed, dg1, dg2 = self.scalar_branch.gate_offsets(s, work_dtype)
        if w_12 is None and can_use_geom_block_fusion(
            x, num_ch=self.num_ch, hid_ch=self.hid_ch, dim_n=int(x.shape[-1])
        ):  # pragma: no cover
            fused = try_fused_geom_equiv_block(
                x,
                vc,
                (self.w1, self.w2, self.w3),
                (self.g1_w, self.g1_b, self.g2_w, self.res_alpha_vec),
                (dg1.squeeze(-1), dg2.squeeze(-1)),
            )
            if fused is not None:
                x_out, cos_theta, nu = fused
                return x_out, self.scalar_branch.update(s, s_normed, cos_theta, nu)

        packed_w12 = torch.cat([self.w1, self.w2], dim=0) if w_12 is None else w_12
        u, k = apply_channel_matrix(packed_w12, vc).chunk(2, dim=2)
        cos_theta, nu, nk = cosine_sim_dimless(u.to(work_dtype), k.to(work_dtype))
        g1_logit = (
            cos_theta * self.g1_w.to(work_dtype).view(1, 1, -1, 1)
            + self.g1_b.to(work_dtype).view(1, 1, -1, 1)
            + dg1
        )
        g2_arg = cos_theta * self.g2_w.to(work_dtype).view(1, 1, -1, 1) + dg2
        g1, g2 = alg_sigmoid(g1_logit), alg_tanh(g2_arg)
        ratio = bounded_norm_ratio(nu, nk, max_ratio=4.0)
        z = g1.to(x.dtype) * u + (g2 * ratio).to(x.dtype) * k
        x_out = x + self.res_alpha_vec.to(x.dtype) * apply_channel_matrix(self.w3, z)
        return x_out, self.scalar_branch.update(s, s_normed, cos_theta, nu)

    @override
    def forward(
        self, x: Tensor, s: Tensor, *, starts: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Update `(B, L, C, N)` equivariantly and `(B, L, d_s)` invariantly."""
        return self.forward_centered(x, document_center(x, _resolve_starts(x, starts)), s)


@final
class AROLayer(nn.Module):
    """One complete ARO layer: Metric-Gap Attention followed by Geometric Equivariant Block."""

    attn: MetricGapAttention
    geom_ffn: GeometricEquivariantBlock

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize attention and geometric FFN sublayers from `cfg`."""
        super().__init__()
        self.attn = MetricGapAttention(cfg)
        self.geom_ffn = GeometricEquivariantBlock(cfg)

    @override
    def forward(
        self,
        x: Tensor,
        s: Tensor,
        *,
        ref_scale: Tensor,
        frame_axes: Tensor,
        packed_scalar: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run one full ARO layer returning `(x_out, s_out)`."""
        x, s = self.attn.forward(
            x,
            s,
            ref_scale=ref_scale,
            frame_axes=frame_axes,
            packed_scalar=packed_scalar,
            starts=starts,
        )
        return self.geom_ffn.forward(x, s, starts=starts)
