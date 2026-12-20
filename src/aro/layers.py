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
from typing import TYPE_CHECKING, final, override

import torch
from torch import nn

from aro.geometry import (
    alg_gap_weights,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    bipolar_pair_dist_sq,
    bounded_norm_ratio,
    cached_causal_mask,
    cached_eye_bool,
    causal_centered,
    channel_pairwise_dist_sq,
    cosine_sim_dimless,
    inv_alg_positive,
    pairwise_point_dist_sq,
    pairwise_rms_scale,
    rational_subquad_tau,
    safe_div,
    safe_sqrt,
    time_ruler_dist_sq,
    time_ruler_matrix,
    work_float_dtype,
)
from aro.kernels import (
    can_use_flash_alg_attn,
    can_use_geom_block_fusion,
    document_center,
    document_distances,
    fast_hopper_enabled,
    fused_causal_prefix_rms_scale,
    get_aro_runtime_mode,
    get_prefix_scan,
    mixed_attention_product,
    rational_swiglu_packed,
    scalar_projection,
    try_bf16_rational_ffn,
    try_fused_flash_alg_attention,
    try_fused_geom_equiv_block,
)
from aro.nn_utils import TypedLinear, TypedRMSNorm

if TYPE_CHECKING:
    from torch import Tensor


def _relative(x: Tensor, starts: Tensor | None) -> Tensor:
    origin = x[:, :1] if starts is None else x.gather(1, starts[(..., None, None)].expand_as(x))
    return x - origin


def _mixed_metric(q: Tensor, k: Tensor | None = None) -> Tensor:
    """Dense mixed-precision fallback for masked attention, using the same origin as staged Flash."""
    origin = q[..., :1, :, :].detach()
    left = (q - origin).flatten(-2).bfloat16()
    right = left if k is None else (k - origin).flatten(-2).bfloat16()
    q2 = left.float().square().sum(-1)
    k2 = q2 if k is None else right.float().square().sum(-1)
    dot = mixed_attention_product(left, right.transpose(-1, -2))
    dist = (q2.unsqueeze(-1) + k2.unsqueeze(-2) - 2.0 * dot).clamp_min(0.0)
    if k is None:
        return dist.masked_fill(cached_eye_bool(q2.shape[-1], q.device), 0.0)
    return dist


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

    def weights(self, d2_hat: Tensor, valid_mask: Tensor) -> Tensor:
        """Compute normalized algebraic gap attention weights `(B, H, L, L)`."""
        beta = alg_positive(self.beta_raw.to(d2_hat.dtype)).view(1, self.n_heads, 1, 1)
        return alg_gap_weights(
            d2_hat,
            beta,
            log2_power=self.log2_power,
            mask=valid_mask,
            assume_nonempty_rows=True,
        )


def apply_channel_matrix(weight: Tensor, x: Tensor) -> Tensor:
    """Multiply channel matrix `(C_out, C_in)` over `x: (B, L, C_in, N)`."""
    batch, seq_len, c_in, dim = x.shape
    if fast_hopper_enabled() and x.dtype == torch.float32:
        return scalar_projection(x.transpose(-1, -2), weight).transpose(-1, -2)
    out = torch.matmul(weight.to(x.dtype), x.reshape(batch * seq_len, c_in, dim))
    return out.reshape(batch, seq_len, weight.shape[0], dim)


def _scalar_residual(s: Tensor, alpha: Tensor, update: Tensor) -> Tensor:
    """Round only the stored scalar stream under fast Hopper; spatial points keep FP32."""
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

    def fuse_metric_sq(
        self,
        d2_hat: Tensor,
        s: Tensor,
        work_dtype: torch.dtype,
        packed_scalar: Tensor | None = None,
        *,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Fuse full `n_heads` squared scalar metric `||W_Q s_i - W_K s_j||^2` into `d2_hat`."""
        s_normed = self.s_norm.forward(s)
        sq, sk, sv = self._project_qkv_raw(s_normed, packed_scalar)
        q_in, k_in = sq.unsqueeze(-2), sk.unsqueeze(-2)
        if starts is not None:
            d2_s = document_distances(q_in, k_in, starts)
        elif fast_hopper_enabled() and q_in.dtype == torch.float32:
            d2_s = _mixed_metric(q_in, k_in)
        else:
            d2_s = pairwise_point_dist_sq(q_in, k_in)
        lam_s = alg_positive(self.log_lambda_s.to(work_dtype)).view(1, self.n_heads, 1, 1)
        return d2_hat + (lam_s * lam_s) * d2_s / float(self.s_metric_head_dim), sv

    def project_qkv_for_flash(
        self, s: Tensor, work_dtype: torch.dtype, packed_scalar: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project `(sq, sk, sv, lam_s_scaled)` for staged Hopper Flash-Algebraic attention."""
        s_normed = self.s_norm.forward(s)
        sq, sk, sv = self._project_qkv_raw(s_normed, packed_scalar)
        lam_s = alg_positive(self.log_lambda_s.to(work_dtype))
        lam_s_scaled = (lam_s * lam_s) / float(self.s_metric_head_dim)
        return sq.to(work_dtype), sk.to(work_dtype), sv.to(work_dtype), lam_s_scaled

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

    def update(self, s: Tensor, sv: Tensor, alpha: Tensor, d2_hat: Tensor) -> Tensor:
        """Aggregate scalar values and dimensionless gap stats `(mean_d, mean_d2)`."""
        d_hat = safe_sqrt(d2_hat)
        s_agg = (
            mixed_attention_product(alpha, sv)
            if fast_hopper_enabled() and sv.dtype == torch.float32
            else torch.matmul(alpha.to(sv.dtype), sv)
        )
        return self.update_from_precomputed(
            s, s_agg, ((alpha * d_hat).sum(dim=-1), (alpha * d2_hat).sum(dim=-1))
        )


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

    def _head_reference_scale(self, ref_scale: Tensor, work_dtype: torch.dtype) -> Tensor:
        w_h = self.w_proj.view(self.n_metric_heads, self.metric_head_ch, self.num_ch).to(work_dtype)
        head_gain = safe_sqrt((w_h * w_h).sum(dim=(-2, -1)) / float(self.num_ch))
        return ref_scale.to(work_dtype) * head_gain.view(1, self.n_metric_heads, 1, 1)

    def _compute_role_shifts(self, u: Tensor, frame_axes: Tensor) -> Tensor:
        dim = u.shape[-1]
        return torch.matmul(self.w_role_pairs.to(u.dtype), frame_axes.to(u.dtype)).view(
            1, self.n_metric_heads, 1, self.metric_head_ch, dim
        )

    def _project_uv(self, x_rel: Tensor) -> tuple[Tensor, Tensor]:
        batch, seq_len, _, dim = x_rel.shape
        m_total = self.n_metric_heads * self.metric_head_ch
        uv = apply_channel_matrix(torch.cat([self.w_proj, self.w_v], dim=0), x_rel)
        if fast_hopper_enabled():
            u_raw, v_ch = torch.split(uv, [m_total, self.n_heads * self.head_ch], dim=2)
        else:
            u_raw, v_ch = uv[:, :, :m_total], uv[:, :, m_total:]
        u = u_raw.view(batch, seq_len, self.n_metric_heads, self.metric_head_ch, dim).permute(
            0, 2, 1, 3, 4
        )
        return u, v_ch.view(batch, seq_len, self.n_heads, self.head_ch, dim)

    def _try_flash_alg_forward(  # noqa: PLR0913, PLR0914 # pragma: no cover
        self,
        x: Tensor,
        s: Tensor,
        *,
        ref_scale: Tensor,
        frame_axes: Tensor,
        packed_scalar: Tensor | None,
        starts: Tensor | None,
    ) -> tuple[Tensor, Tensor] | None:
        if not can_use_flash_alg_attn(x):
            return None
        work_dtype = work_float_dtype(x.dtype)
        batch, seq_len, _, dim = x.shape
        x_rel = _relative(x, starts)
        u, v_raw = self._project_uv(x_rel)
        head_ref = self._head_reference_scale(ref_scale, work_dtype)
        d_scale_m = fused_causal_prefix_rms_scale(
            u, ref_scale=head_ref, ref_weight=1e-3, starts=starts
        ).squeeze(-1)
        u_c = (u if starts is not None else u - u[:, :, :1, :, :]).flatten(-2).to(work_dtype)
        r_pos = self._compute_role_shifts(u, frame_axes).to(work_dtype).reshape(
            self.n_metric_heads, self.metric_head_ch * dim
        )
        v_vec = v_raw.permute(0, 2, 1, 3, 4).flatten(-2).to(work_dtype)
        sq, sk, sv, lam_s_scaled = self.scalar_branch.project_qkv_for_flash(
            s, work_dtype, packed_scalar
        )
        beta = alg_positive(self.radial_kernel.beta_raw.to(work_dtype))
        gamma_t = 0.05 * alg_positive(self.log_gamma_time.to(work_dtype))
        tau = rational_subquad_tau(self.time_ruler_tau_raw.to(work_dtype))
        res = try_fused_flash_alg_attention(
            (u_c, r_pos, d_scale_m, v_vec),
            (sq, sk, sv),
            (beta, gamma_t, tau, lam_s_scaled),
            log2_power=self.radial_kernel.log2_power,
            starts=starts,
        )
        if res is None:
            return None
        s_agg_heads, v_agg_flat, mean_d, mean_d2 = res
        agg = (
            v_agg_flat.to(x.dtype)
            .view(batch, self.n_heads, seq_len, self.head_ch, dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch, seq_len, self.n_heads * self.head_ch, dim)
        )
        x_out = x + self.res_alpha_vec.to(x.dtype) * apply_channel_matrix(self.w_out, agg)
        s_out = self.scalar_branch.update_from_precomputed(s, s_agg_heads, (mean_d, mean_d2))
        return x_out, s_out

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
        flash_res = self._try_flash_alg_forward(
            x,
            s,
            ref_scale=ref_scale,
            frame_axes=frame_axes,
            packed_scalar=packed_scalar,
            starts=starts,
        )
        if flash_res is not None:
            return flash_res

        work_dtype = work_float_dtype(x.dtype)
        batch, seq_len, _, dim = x.shape
        x_rel = _relative(x, starts)
        u, v_raw = self._project_uv(x_rel)
        d2_unshifted = (
            _mixed_metric(u)
            if fast_hopper_enabled() and u.dtype == torch.float32
            else channel_pairwise_dist_sq(u)
        )
        head_ref = self._head_reference_scale(ref_scale, work_dtype)
        d_scale_m = (
            fused_causal_prefix_rms_scale(u, ref_scale=head_ref, ref_weight=1e-3, starts=starts)
            if starts is not None or (get_aro_runtime_mode() == "stage2b" and get_prefix_scan())
            else pairwise_rms_scale(d2_unshifted, ref_scale=head_ref, ref_weight=1e-3)
        )
        r_pos = self._compute_role_shifts(u, frame_axes)
        d2_sem = bipolar_pair_dist_sq(d2_unshifted, u, r_pos)
        d_scale = d_scale_m.repeat_interleave(2, dim=1)

        phi = time_ruler_matrix(seq_len, device=d2_sem.device, dtype=work_dtype).view(
            1, 1, seq_len, seq_len
        )
        gamma_t = (0.05 * alg_positive(self.log_gamma_time.to(work_dtype))).view(
            1, self.n_heads, 1, 1
        )
        tau_t = rational_subquad_tau(self.time_ruler_tau_raw.to(work_dtype)).view(
            1, self.n_heads, 1, 1
        )
        d2_total = d2_sem + time_ruler_dist_sq(gamma_t, d_scale, phi, tau_t)
        d2_hat = safe_div(d2_total, d_scale * d_scale)
        d2_hat, sv = self.scalar_branch.fuse_metric_sq(
            d2_hat, s, work_dtype, packed_scalar, starts=starts
        )

        valid = cached_causal_mask(seq_len, x.device)
        same: Tensor | None = None
        if starts is not None:
            same = starts[:, None, :, None] == starts[:, None, None, :]
            valid = same & valid
        alpha = self.radial_kernel.weights(d2_hat, valid)
        if same is not None:
            d2_hat = d2_hat.masked_fill(~same, 0.0)

        v_flat = v_raw.permute(0, 2, 1, 3, 4).flatten(-2)
        agg_flat = (
            mixed_attention_product(alpha, v_flat) - v_flat
            if fast_hopper_enabled() and v_flat.dtype == torch.float32
            else torch.matmul(alpha.to(v_flat.dtype), v_flat) - v_flat
        )
        agg = (
            agg_flat.view(batch, self.n_heads, seq_len, self.head_ch, dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch, seq_len, self.n_heads * self.head_ch, dim)
        )
        x_out = x + self.res_alpha_vec.to(x.dtype) * apply_channel_matrix(self.w_out, agg)
        s_out = self.scalar_branch.update(s, sv, alpha, d2_hat)
        return x_out, s_out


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
                gated = rational_swiglu_packed(scalar_projection(s_in, self.s_w12.weight))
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

    @override
    def forward(  # noqa: PLR0914
        self, x: Tensor, s: Tensor, *, starts: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Update `(B, L, C, N)` equivariantly and `(B, L, d_s)` invariantly."""
        work_dtype = work_float_dtype(x.dtype)
        vc = causal_centered(x) if starts is None else document_center(x, starts)
        s_normed, dg1, dg2 = self.scalar_branch.gate_offsets(s, work_dtype)
        if can_use_geom_block_fusion(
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

        u, k = apply_channel_matrix(torch.cat([self.w1, self.w2], dim=0), vc).chunk(2, dim=2)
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
