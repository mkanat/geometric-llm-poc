"""Core Sim(N)-equivariant neural layers for the Axiomatic Relational Observer (ARO).

Every layer operates in arbitrary spatial dimension N >= 1 and strictly preserves
the exact theorems verified in `src/aro/lean/AxiomaticAI.lean` (Parts 1-12):
  - Translation equivariance:  F(X + t)   = F(X) + t
  - O(N) Roundness (sec. 23):  F(X R^T)   = F(X) R^T   for all R in O(N)
  - Scale Flatness (sec. 22):  F(lam * X) = lam * F(X) for all lam > 0
  - Raw-distance Metric Symmetry / Paired Bipolar Reversibility & Triangle Inequality
    (note: causal masking, causal prefix scaling, per-head kernel parameters, and
    row normalization break (i, j) <-> (j, i) equality on final attention weights
    while preserving exact Sim(N) equivariance and strict sec. 10 causality).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, cast, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro.geometry import (
    alg_gap_weights,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    bipolar_pair_dist_sq,
    bounded_norm_ratio,
    cached_causal_mask,
    cached_eye_bool,
    cached_shifted_index,
    centered_from_causal_or_global,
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
    alg_swiglu_packed,
    can_use_flash_alg_attn,
    can_use_geom_block_fusion,
    document_center,
    document_distances,
    exact_pairwise_dist_sq,
    fast_hopper_enabled,
    fused_alg_gap_weights_and_stats,
    fused_causal_prefix_rms_scale,
    get_aro_runtime_mode,
    get_bf16_attn_sv,
    get_prefix_scan,
    mixed_attention_product,
    rational_swiglu_packed,
    scalar_projection,
    stage2b_pairwise_dist_sq,
    try_bf16_rational_ffn,
    try_fused_flash_alg_attention,
    try_fused_geom_equiv_block,
)
from aro.nn_utils import TypedLinear, TypedRMSNorm

if TYPE_CHECKING:
    from torch import Tensor

    from aro.geometry import TimeRulerMode

type LocalCtxCompatMode = Literal["none", "multiplicative", "additive"]
type ScalarMetricMode = Literal["dist_sq", "neg_two_dot"]
type ScalarFFNActivation = Literal["auto", "algebraic", "rational_silu", "silu"]
type ProjectionPrecision = Literal["fp32", "bf16_a", "bf16_b"]


def _relative(x: Tensor, starts: Tensor | None) -> Tensor:
    origin = x[:, :1] if starts is None else x.gather(1, starts[(..., None, None)].expand_as(x))
    return x - origin


def _mixed_metric(q: Tensor, k: Tensor | None = None) -> Tensor:
    """Dense fallback for masked attention, using the same origin as Flash."""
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


def _rms_norm_last(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameter-free per-head RMS normalization along the last dimension (`eps = 1e-6`)."""
    work = x.to(work_float_dtype(x.dtype))
    inv_rms = torch.rsqrt((work * work).mean(dim=-1, keepdim=True) + eps)
    return (work * inv_rms).to(x.dtype)


_COMPAT_RAMP_CACHE: dict[tuple[int, float, str, torch.dtype], Tensor] = {}


def cached_distant_compat_ramp(
    seq_len: int,
    ramp_scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Return cached algebraic distant ramp `r(i-j) = delta^2 / (delta^2 + ramp_scale^2)` `(1,1,L,L)`."""
    key = (seq_len, float(ramp_scale), str(device), dtype)
    cached = _COMPAT_RAMP_CACHE.get(key)
    if cached is not None:
        return cached
    pos = torch.arange(seq_len, device=device, dtype=dtype)
    delta = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0.0)
    d2 = delta * delta
    r_mat = (d2 / (d2 + float(ramp_scale) * float(ramp_scale))).view(1, 1, seq_len, seq_len)
    if not torch.compiler.is_compiling():
        _COMPAT_RAMP_CACHE[key] = r_mat
    return r_mat


@dataclass(frozen=True, slots=True)
class AROLayerConfig:
    """Configuration for one ARO layer (Metric-Gap Attention + Geometric Block)."""

    num_channels: int
    n_heads: int = 4
    head_channels: int | None = None
    hidden_channels: int | None = None
    scalar_dim: int = 0
    scalar_mult: int = 4
    scalar_ffn_hidden_dim: int | None = None
    use_gram_ffn: bool = False
    gram_hidden_dim: int = 128
    use_time_ruler: bool = False
    time_ruler_mode: TimeRulerMode = "log"
    use_bipolar_roles: bool = False
    causal: bool = False
    residual_scale: float = 0.25
    dropout: float = 0.0
    attn_kernel: Literal["exp_rbf", "algebraic"] = "exp_rbf"
    attn_weight_norm: Literal["algebraic", "softmax"] = "algebraic"
    attn_log2_power: int = 4
    scalar_separate_qk: bool = False
    scalar_metric_head_dim: int | None = None
    scalar_qk_rmsnorm: bool = False
    scalar_metric_mode: ScalarMetricMode = "dist_sq"
    gate_mode: Literal["sigmoid_tanh", "algebraic"] = "sigmoid_tanh"
    scalar_ffn_activation: ScalarFFNActivation = "auto"
    midpoint_refinement: bool = False
    midpoint_eta: float = 0.5
    local_ctx_compat_mode: LocalCtxCompatMode = "none"
    local_ctx_compat_dim: int = 16
    local_ctx_compat_ramp_scale: float = 32.0
    projection_precision: ProjectionPrecision = "fp32"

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
        """Hidden width of the invariant scalar SwiGLU FFN branch."""
        if self.scalar_ffn_hidden_dim is not None:
            return self.scalar_ffn_hidden_dim
        return self.scalar_dim * self.scalar_mult


@dataclass(frozen=True, slots=True)
class AttentionDiagnostics:
    """Detached metric diagnostics emitted by `MetricGapAttention.forward_with_diagnostics`."""

    d_sem: Tensor
    d_hat: Tensor
    alpha: Tensor
    scale: Tensor
    midpoint_shift: Tensor | None = None
    step1_max_weight: Tensor | None = None
    step2_max_weight: Tensor | None = None


@dataclass(frozen=True, slots=True)
class AttentionTrace:
    """Cached single-pass attention tensors for zero-autograd geometric learning."""

    x_rel: Tensor
    alpha: Tensor
    u_proj: Tensor
    v_proj: Tensor
    agg: Tensor


@dataclass(frozen=True, slots=True)
class _AttnCoreStats:
    """Internal raw outputs from `_attention_core` shared by diagnostics and tracing."""

    d2_sem: Tensor
    d_hat: Tensor
    alpha: Tensor
    d_scale: Tensor
    u_heads: Tensor
    x_rel: Tensor
    v_proj: Tensor
    agg: Tensor
    mid_tel: _MidpointTelemetry | None


@dataclass(frozen=True, slots=True)
class _MidpointTelemetry:
    """Optional detached step-1 to step-2 telemetry from constructive midpoint refinement."""

    midpoint_shift: Tensor
    step1_max_weight: Tensor
    step2_max_weight: Tensor


@dataclass(frozen=True, slots=True)
class _DistContext:
    """Bundled projected workspace geometry passed into constructive midpoint refinement."""

    u: Tensor
    r_pos: Tensor | None
    d_scale: Tensor


@dataclass(frozen=True, slots=True)
class _AttnCallContext:
    """Optional contextual arguments for `_attention_core`."""

    ref_scale: Tensor | None
    frame_axes: Tensor | None
    attn_mask: Tensor | None
    need_d_hat: bool
    packed_scalar: Tensor | None = None
    starts: Tensor | None = None


@final
class AlgebraicGapKernel(nn.Module):
    """Pure algebraic sec. 13 nearest-distance gap inverse-power kernel (zero `exp`, zero `softmax`)."""

    # Design choice (Euclidean-respecting, not uniquely forced by sec. 13):
    # Uses `(1 + beta * g / p)^(-p)` with `p = 2^log2_power` (default 16 = 4 squarings)
    # and learned per-head sharpness `beta` to focus sharply across long contexts using
    # only rational arithmetic; the specific functional form and exponent `p` are neural
    # architecture choices rather than uniquely derived from the axioms.
    n_heads: int
    log2_power: int
    attn_weight_norm: Literal["algebraic", "softmax"]
    beta_raw: nn.Parameter
    beta_refine_raw: nn.Parameter | None

    def __init__(
        self,
        n_heads: int,
        *,
        log2_power: int,
        midpoint_refinement: bool,
        attn_weight_norm: Literal["algebraic", "softmax"] = "algebraic",
    ) -> None:
        """Initialize per-head algebraic sharpness parameters via closed-form `inv_alg_positive`."""
        super().__init__()
        self.n_heads = n_heads
        self.log2_power = log2_power
        self.attn_weight_norm = attn_weight_norm
        beta_init = torch.tensor(
            [inv_alg_positive(float(v)) for v in torch.linspace(1.0, 4.0, n_heads)]
        )
        self.beta_raw = nn.Parameter(beta_init)
        self.beta_refine_raw = nn.Parameter(beta_init.clone()) if midpoint_refinement else None

    def weights(
        self,
        d2_hat: Tensor,
        beta_raw: nn.Parameter,
        valid_mask: Tensor | None,
        *,
        assume_nonempty_rows: bool = False,
    ) -> Tensor:
        """Compute normalized sec. 13-gap algebraic or softmax diagnostic weights `(B, H, L, L)`."""
        beta = alg_positive(beta_raw.to(d2_hat.dtype)).view(1, self.n_heads, 1, 1)
        if self.attn_weight_norm == "softmax":
            logits = -beta * d2_hat
            if valid_mask is None:
                return torch.softmax(logits, dim=-1)
            logits = logits.masked_fill(~valid_mask, float("-inf"))
            if not assume_nonempty_rows:
                empty = ~valid_mask.any(dim=-1, keepdim=True)
                logits = logits.masked_fill(empty, 0.0)
            return torch.softmax(logits, dim=-1).masked_fill(~valid_mask, 0.0)
        return alg_gap_weights(
            d2_hat,
            beta,
            log2_power=self.log2_power,
            mask=valid_mask,
            assume_nonempty_rows=assume_nonempty_rows,
        )


def apply_channel_matrix(weight: Tensor, x: Tensor) -> Tensor:
    """Multiply channel matrix `(C_out, C_in)` over `x: (B, L, C_in, N)`."""
    # Design choice (Euclidean-respecting, not uniquely forced by secs. 1-24):
    # Sec. 23 Roundness forbids arbitrary N x N matrices along spatial coordinates, so we
    # represent each token as a constellation of C points in R^N and mix linearly across
    # channels (`W @ X`, commuting with every R in O(N)) to get learnable neural capacity.
    # Because `weight` has unconstrained real entries (not restricted to convex midpoints),
    # outputs can step outside the convex hull of existing points.
    batch, seq_len, c_in, dim = x.shape
    if fast_hopper_enabled() and x.dtype == torch.float32:
        # Collapse all tokens and spatial axes into one GEMM.
        return scalar_projection(x.transpose(-1, -2), weight, bf16=True).transpose(-1, -2)
    out = torch.matmul(weight.to(x.dtype), x.reshape(batch * seq_len, c_in, dim))
    return out.reshape(batch, seq_len, weight.shape[0], dim)


_apply_channel_matrix = apply_channel_matrix


@final
class RadialGapKernel(nn.Module):
    """Per-head learned multi-shell radial kernel psi_h(d_hat) over dimensionless gaps (sec. 13)."""

    n_heads: int
    beta: nn.Parameter
    bump_w: nn.Parameter
    bump_centers: nn.Parameter
    bump_log_width: nn.Parameter

    def __init__(self, n_heads: int, n_bumps: int = 3) -> None:
        """Initialize per-head sharpness and radial Gaussian gap bumps."""
        super().__init__()
        self.n_heads = n_heads
        self.beta = nn.Parameter(torch.linspace(0.8, 3.0, n_heads))
        self.bump_w = nn.Parameter(torch.zeros(n_heads, n_bumps))
        centers = torch.linspace(0.5, 2.0, n_bumps).unsqueeze(0).repeat(n_heads, 1)
        self.bump_centers = nn.Parameter(centers)
        self.bump_log_width = nn.Parameter(torch.zeros(n_heads, n_bumps))

    @override
    def forward(self, d_hat: Tensor) -> Tensor:
        """Map dimensionless distance `(B, H, L, L)` to gap attention logits `(B, H, L, L)`."""
        score = -self.beta.view(1, -1, 1, 1) * d_hat
        diff = d_hat.unsqueeze(-1) - self.bump_centers.view(1, self.n_heads, 1, 1, -1)
        inv_w2 = torch.exp(-2.0 * self.bump_log_width.clamp(-3.0, 3.0)).view(
            1, self.n_heads, 1, 1, -1
        )
        bumps = torch.exp(-0.5 * (diff * diff) * inv_w2)
        return score + (bumps * self.bump_w.view(1, self.n_heads, 1, 1, -1)).sum(dim=-1)


@final
class _ScalarAttentionBranch(nn.Module):
    """Full-capacity Sim(N)-invariant scalar stream coupling inside `MetricGapAttention`."""

    n_heads: int
    s_head_dim: int
    s_metric_head_dim: int
    use_algebraic: bool
    separate_qk: bool
    bf16: bool
    qk_rmsnorm: bool
    metric_mode: ScalarMetricMode
    s_norm: TypedRMSNorm
    w_s_metric: TypedLinear | None
    w_s_q: TypedLinear | None
    w_s_k: TypedLinear | None
    log_lambda_s: nn.Parameter
    w_s_v: TypedLinear
    w_s_out: TypedLinear
    res_alpha_s: nn.Parameter

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize `n_heads` symmetric or independent-Q/K scalar metric projection and values."""
        super().__init__()
        self.n_heads = cfg.n_heads
        self.s_head_dim = max(4, cfg.scalar_dim // cfg.n_heads)
        s_metric_dim = (
            self.s_head_dim if cfg.scalar_metric_head_dim is None else cfg.scalar_metric_head_dim
        )
        if s_metric_dim <= 0:
            raise ValueError(f"scalar_metric_head_dim must be positive, got {s_metric_dim}")
        self.s_metric_head_dim = s_metric_dim
        self.use_algebraic = cfg.attn_kernel == "algebraic"
        self.separate_qk = cfg.scalar_separate_qk
        self.bf16 = cfg.projection_precision == "bf16_b"
        self.qk_rmsnorm = cfg.scalar_qk_rmsnorm
        self.metric_mode = cfg.scalar_metric_mode
        self.s_norm = TypedRMSNorm(cfg.scalar_dim)
        if cfg.scalar_separate_qk:
            # Pure-geometric asymmetric scalar metric `||W_Q s_i - W_K s_j||^2` over emergent-frame
            # invariants (preserves exact Sim(N) equivariance and zero-transcendental inference;
            # relaxes shared-metric/bipolar symmetry in the scalar term).
            self.w_s_metric = None
            self.w_s_q = TypedLinear(cfg.scalar_dim, cfg.n_heads * self.s_metric_head_dim, bias=False)
            self.w_s_k = TypedLinear(cfg.scalar_dim, cfg.n_heads * self.s_metric_head_dim, bias=False)
        else:
            self.w_s_metric = TypedLinear(
                cfg.scalar_dim, cfg.n_heads * self.s_metric_head_dim, bias=False
            )
            self.w_s_q = None
            self.w_s_k = None
        init_lam = inv_alg_positive(math.exp(-0.5)) if self.use_algebraic else -0.5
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

    def _scalar_pair_metric(  # noqa: PLR0911
        self, q_in: Tensor, k_in: Tensor | None = None, *, causal: bool = False, starts: Tensor | None = None
    ) -> Tensor:
        q_t = _rms_norm_last(q_in, eps=1e-6) if self.qk_rmsnorm else q_in
        if k_in is None:
            if self.metric_mode == "neg_two_dot":
                m_w = q_t.squeeze(-2).to(work_float_dtype(q_t.dtype))
                return -2.0 * torch.matmul(m_w, m_w.transpose(-1, -2))
            if starts is not None:
                return document_distances(q_t, q_t, starts).masked_fill(cached_eye_bool(q_t.shape[2], q_t.device), 0)
            mixed = fast_hopper_enabled() and q_t.dtype == torch.float32
            return _mixed_metric(q_t) if mixed else channel_pairwise_dist_sq(q_t)
        k_t = _rms_norm_last(k_in, eps=1e-6) if self.qk_rmsnorm else k_in
        if self.metric_mode == "neg_two_dot":
            wd = work_float_dtype(q_t.dtype)
            return -2.0 * torch.matmul(q_t.squeeze(-2).to(wd), k_t.squeeze(-2).to(wd).transpose(-1, -2))
        if starts is not None:
            return document_distances(q_t, k_t, starts)
        if fast_hopper_enabled() and q_t.dtype == torch.float32:
            return _mixed_metric(q_t, k_t)
        if causal:
            return exact_pairwise_dist_sq(q_t, k_t, causal=True)
        return stage2b_pairwise_dist_sq(q_t, k_t)

    def projection_weights(self) -> tuple[Tensor, ...]:
        """Return separate optimizer leaves in packed GEMM row order."""
        if self.w_s_q is not None and self.w_s_k is not None:
            return self.w_s_q.weight, self.w_s_k.weight, self.w_s_v.weight
        return cast("TypedLinear", self.w_s_metric).weight, self.w_s_v.weight

    def _project_metric_and_values(
        self, s_normed: Tensor, packed_scalar: Tensor | None = None, *, causal: bool = False, starts: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Project scalar stream into `(d2_s, sv)` via one packed GEMM."""
        batch, seq_len, _ = s_normed.shape
        m_total = self.n_heads * self.s_metric_head_dim
        if packed_scalar is None:
            packed_scalar = torch.cat(self.projection_weights(), dim=0).to(s_normed.dtype)
        proj = scalar_projection(s_normed, packed_scalar, bf16=self.bf16 and self.separate_qk)
        if self.separate_qk:
            sq = (
                proj[:, :, :m_total]
                .view(batch, seq_len, self.n_heads, self.s_metric_head_dim)
                .permute(0, 2, 1, 3)
                .unsqueeze(-2)
            )
            sk = (
                proj[:, :, m_total : 2 * m_total]
                .view(batch, seq_len, self.n_heads, self.s_metric_head_dim)
                .permute(0, 2, 1, 3)
                .unsqueeze(-2)
            )
            sv = (
                proj[:, :, 2 * m_total :]
                .view(batch, seq_len, self.n_heads, self.s_head_dim)
                .permute(0, 2, 1, 3)
            )
            return self._scalar_pair_metric(sq, sk, causal=causal, starts=starts), sv
        sm = (
            proj[:, :, :m_total]
            .view(batch, seq_len, self.n_heads, self.s_metric_head_dim)
            .permute(0, 2, 1, 3)
            .unsqueeze(-2)
        )
        sv = (
            proj[:, :, m_total:]
            .view(batch, seq_len, self.n_heads, self.s_head_dim)
            .permute(0, 2, 1, 3)
        )
        return self._scalar_pair_metric(sm, starts=starts), sv

    def fuse_metric_sq_from_normed(  # noqa: PLR0913
        self,
        d2_hat: Tensor,
        s_normed: Tensor,
        work_dtype: torch.dtype,
        packed_scalar: Tensor | None = None,
        *,
        causal: bool = False,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Fuse full `n_heads` squared scalar metric using pre-normalized `s_normed`."""
        d2_s, sv = self._project_metric_and_values(s_normed, packed_scalar, causal=causal, starts=starts)
        lam_s = (
            alg_positive(self.log_lambda_s.to(work_dtype))
            if self.use_algebraic
            else torch.exp(self.log_lambda_s.clamp(-4.0, 2.0)).to(work_dtype)
        ).view(1, self.n_heads, 1, 1)
        return d2_hat + (lam_s * lam_s) * d2_s / float(self.s_metric_head_dim), sv

    def fuse_metric_sq(
        self,
        d2_hat: Tensor,
        s: Tensor,
        work_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Fuse full `n_heads` squared scalar metric into `d2_hat` and return projected scalar values."""
        return self.fuse_metric_sq_from_normed(d2_hat, self.s_norm.forward(s), work_dtype)

    def project_qkv_for_flash(
        self, s: Tensor, work_dtype: torch.dtype, packed_scalar: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project `(sq, sk, sv, lam_s_scaled)` for 2-pass Flash-Algebraic attention."""
        s_normed = self.s_norm.forward(s)
        batch, seq_len, _ = s_normed.shape
        m_total = self.n_heads * self.s_metric_head_dim
        if packed_scalar is None:
            packed_scalar = torch.cat(self.projection_weights(), dim=0).to(s_normed.dtype)
        proj = scalar_projection(s_normed, packed_scalar, bf16=self.bf16 and self.separate_qk)
        # One split backward concatenates the three head gradients directly.
        # Independent slices would each expand to a zero-filled QKV gradient.
        if fast_hopper_enabled():
            q, k, v = torch.split(proj, [m_total, m_total, self.n_heads * self.s_head_dim], dim=-1)
        else:
            q, k, v = proj[:, :, :m_total], proj[:, :, m_total : 2 * m_total], proj[:, :, 2 * m_total :]
        sq = q.view(batch, seq_len, self.n_heads, self.s_metric_head_dim).permute(0, 2, 1, 3)
        sk = k.view(batch, seq_len, self.n_heads, self.s_metric_head_dim).permute(0, 2, 1, 3)
        sv = v.view(batch, seq_len, self.n_heads, self.s_head_dim).permute(0, 2, 1, 3)
        if self.qk_rmsnorm:
            sq = _rms_norm_last(sq, eps=1e-6)
            sk = _rms_norm_last(sk, eps=1e-6)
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
        s_agg = (
            s_agg_heads.permute(0, 2, 1, 3)
            .reshape(batch, seq_len, self.n_heads * self.s_head_dim)
            .to(s.dtype)
        )
        mean_d = mean_d_raw.permute(0, 2, 1).to(s.dtype)
        mean_d2 = mean_d2_raw.permute(0, 2, 1).to(s.dtype)
        s_cat = torch.cat([s_agg, mean_d, mean_d2], dim=-1)
        out = (
            scalar_projection(s_cat, self.w_s_out.weight, bf16=True)
            if self.bf16 or (fast_hopper_enabled() and s.dtype == torch.float32)
            else self.w_s_out.forward(s_cat)
        )
        return s + self.res_alpha_s.to(s.dtype) * out

    def update_from_stats(
        self,
        s: Tensor,
        sv: Tensor,
        alpha: Tensor,
        stats: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Aggregate pre-projected scalar values and precomputed `(mean_d, mean_d2)` gap stats."""
        if fast_hopper_enabled() and sv.dtype == torch.float32:
            return self.update_from_precomputed(s, mixed_attention_product(alpha, sv), stats)
        return self.update_from_precomputed(s, torch.matmul(alpha.to(sv.dtype), sv), stats)

    def update(
        self,
        s: Tensor,
        sv: Tensor,
        alpha: Tensor,
        d_pair: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Aggregate pre-projected scalar values and dimensionless gap stats `(d_hat, d2_hat)`."""
        d_hat, d2_hat = d_pair
        return self.update_from_stats(
            s, sv, alpha, ((alpha * d_hat).sum(dim=-1), (alpha * d2_hat).sum(dim=-1))
        )


@final
class _LocalContextCompatBranch(nn.Module):
    """Factorized successor-aligned local-context compatibility modulation over `Sim(N)` invariants.

    For each head `h`, compresses `z_{t,h} = P_h RMSNorm(s_t)` (`P_h in R^{d_c x D_s}`), forms
    strictly causal 3-lag successor-aligned descriptors `q_i = Q_h [z_i, z_{i-1}, z_{i-2}]` and
    `k_j = K_h [z_{j-1}, z_{j-2}, z_{j-3}]`, computes scale-normalized discrepancy
    `d2_ctx(i, j) = ||q_i - k_j||^2 / d_c`, and scales by algebraic ramp `r(i-j) * alg_positive(u_h)`.
    """

    mode: LocalCtxCompatMode
    n_heads: int
    ctx_dim: int
    ramp_scale: float
    w_compress: TypedLinear
    w_q_mix: nn.Parameter
    w_k_mix: nn.Parameter
    compat_lambda_raw: nn.Parameter
    discrepancy_override: Tensor | None

    def __init__(self, cfg: AROLayerConfig) -> None:
        super().__init__()
        if cfg.scalar_dim <= 0:
            raise ValueError("local_ctx_compat requires scalar_dim > 0")
        if cfg.local_ctx_compat_dim <= 0:
            raise ValueError(
                f"local_ctx_compat_dim must be positive, got {cfg.local_ctx_compat_dim}"
            )
        if cfg.local_ctx_compat_ramp_scale <= 0.0:
            raise ValueError(
                f"local_ctx_compat_ramp_scale must be positive, got {cfg.local_ctx_compat_ramp_scale}"
            )
        self.mode = cfg.local_ctx_compat_mode
        self.n_heads = cfg.n_heads
        self.ctx_dim = cfg.local_ctx_compat_dim
        self.ramp_scale = float(cfg.local_ctx_compat_ramp_scale)
        self.w_compress = TypedLinear(cfg.scalar_dim, cfg.n_heads * self.ctx_dim, bias=False)
        _ = nn.init.normal_(self.w_compress.weight, std=1.0 / math.sqrt(cfg.scalar_dim))
        mix_std = math.sqrt(0.001 / float(6 * self.ctx_dim))
        self.w_q_mix = nn.Parameter(
            torch.empty(cfg.n_heads, self.ctx_dim, 3 * self.ctx_dim)
        )
        self.w_k_mix = nn.Parameter(
            torch.empty(cfg.n_heads, self.ctx_dim, 3 * self.ctx_dim)
        )
        _ = nn.init.normal_(self.w_q_mix, std=mix_std)
        _ = nn.init.normal_(self.w_k_mix, std=mix_std)
        self.compat_lambda_raw = nn.Parameter(torch.full((cfg.n_heads,), -1.5))
        self.discrepancy_override = None

    def compute_discrepancy_sq(self, s_normed: Tensor, work_dtype: torch.dtype, starts: Tensor | None = None) -> Tensor:
        """Return scale-normalized successor-aligned discrepancy `d2_ctx: (B, H, L, L)`."""
        batch, seq_len, _ = s_normed.shape
        z = (
            self.w_compress.forward(s_normed)
            .view(batch, seq_len, self.n_heads, self.ctx_dim)
            .permute(0, 2, 1, 3)
        )
        z_pad = fn.pad(z, (0, 0, 3, 0))
        lags: list[Tensor] = []
        for offset in range(4):
            lag = z_pad[:, :, 3 - offset : seq_len + 3 - offset]
            if starts is not None:
                valid = torch.arange(seq_len, device=z.device) - offset >= starts
                lag = lag.masked_fill(~valid[:, None, :, None], 0)
            lags.append(lag)
        z_q_cat = torch.cat(lags[:3], dim=-1)
        z_k_cat = torch.cat(lags[1:], dim=-1)
        q_ctx = torch.matmul(z_q_cat, self.w_q_mix.to(z.dtype).transpose(-1, -2))
        k_ctx = torch.matmul(z_k_cat, self.w_k_mix.to(z.dtype).transpose(-1, -2))
        d2_raw = (
            exact_pairwise_dist_sq(q_ctx.unsqueeze(-2), k_ctx.unsqueeze(-2))
            if starts is None else document_distances(q_ctx.unsqueeze(-2), k_ctx.unsqueeze(-2), starts)
        )
        return d2_raw.to(work_dtype) / float(self.ctx_dim)

    def compute_penalty(self, s_normed: Tensor, work_dtype: torch.dtype, starts: Tensor | None = None) -> Tensor:
        """Return nonnegative distant compatibility penalty `lam_h * r(i-j) * d2_ctx: (B, H, L, L)`."""
        seq_len = int(s_normed.shape[1])
        d2_ctx = (
            self.discrepancy_override.to(device=s_normed.device, dtype=work_dtype)
            if self.discrepancy_override is not None
            else self.compute_discrepancy_sq(s_normed, work_dtype, starts)
        )
        r_mat = cached_distant_compat_ramp(seq_len, self.ramp_scale, s_normed.device, work_dtype)
        lam_h = alg_positive(self.compat_lambda_raw.to(work_dtype)).view(1, self.n_heads, 1, 1)
        return lam_h * r_mat * d2_ctx


def _valid_attention_mask(
    seq_len: int,
    *,
    causal: bool,
    attn_mask: Tensor | None,
    device: torch.device,
) -> Tensor | None:
    """Combine optional causal lower-triangular mask and explicit `attn_mask` (`True` = valid)."""
    valid = attn_mask
    if causal:
        lower = cached_causal_mask(seq_len, device)
        valid = lower if valid is None else (valid & lower)
    return valid


@final
class MetricGapAttention(nn.Module):
    """Symmetric, paired-bipolar, and constructive-midpoint metric-gap attention (Parts 1, 7, 11-12)."""

    cfg: AROLayerConfig
    num_ch: int
    n_heads: int
    n_metric_heads: int
    head_ch: int
    metric_head_ch: int
    w_proj: nn.Parameter
    w_v: nn.Parameter
    w_out: nn.Parameter
    w_role_pairs: nn.Parameter | None
    radial_kernel: RadialGapKernel | AlgebraicGapKernel
    log_gamma_time: nn.Parameter | None
    time_ruler_tau_raw: nn.Parameter | None
    scalar_branch: _ScalarAttentionBranch | None
    local_ctx_compat: _LocalContextCompatBranch | None
    res_alpha_vec: nn.Parameter

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize metric-gap attention from `cfg`."""
        super().__init__()
        if cfg.midpoint_refinement and cfg.attn_kernel != "algebraic":
            raise ValueError("midpoint_refinement requires attn_kernel='algebraic'.")
        if cfg.attn_weight_norm != "algebraic" and cfg.attn_kernel != "algebraic":
            raise ValueError("attn_weight_norm='softmax' requires attn_kernel='algebraic'.")
        self.cfg = cfg
        self.num_ch = cfg.num_channels
        self.n_heads = cfg.n_heads
        self.head_ch = cfg.resolved_head_channels

        scale_in = 1.0 / math.sqrt(self.num_ch)
        if cfg.use_bipolar_roles:
            if self.n_heads % 2 != 0:
                raise ValueError("use_bipolar_roles requires an even n_heads for (+r, -r) pairs.")
            self.n_metric_heads = self.n_heads // 2
            self.metric_head_ch = 2 * self.head_ch
            self.w_role_pairs = nn.Parameter(
                torch.randn(self.n_metric_heads, self.metric_head_ch, self.num_ch)
                * (0.15 * scale_in)
            )
        else:
            self.n_metric_heads = self.n_heads
            self.metric_head_ch = self.head_ch
            self.w_role_pairs = None

        total_h = self.n_heads * self.head_ch
        self.w_proj = nn.Parameter(
            torch.randn(self.n_metric_heads * self.metric_head_ch, self.num_ch) * scale_in
        )
        self.w_v = nn.Parameter(torch.randn(total_h, self.num_ch) * scale_in)
        self.w_out = nn.Parameter(
            torch.randn(self.num_ch, total_h) * (cfg.residual_scale / math.sqrt(total_h))
        )
        self.res_alpha_vec = nn.Parameter(torch.ones(()))

        if cfg.attn_kernel == "algebraic":
            self.radial_kernel = AlgebraicGapKernel(
                self.n_heads,
                log2_power=cfg.attn_log2_power,
                midpoint_refinement=cfg.midpoint_refinement,
                attn_weight_norm=cfg.attn_weight_norm,
            )
        else:
            self.radial_kernel = RadialGapKernel(self.n_heads)

        if cfg.use_time_ruler:
            if cfg.attn_kernel == "algebraic":
                # 0.05 * alg_positive(raw) spans temporal ranges ~4..170 tokens with smooth grads.
                self.log_gamma_time = nn.Parameter(torch.linspace(-2.0, 5.0, self.n_heads))
            else:
                init_gt = torch.logspace(-0.8, 0.3, self.n_heads)
                self.log_gamma_time = nn.Parameter(torch.log(init_gt))
            self.time_ruler_tau_raw = (
                nn.Parameter(torch.zeros(self.n_heads))
                if cfg.time_ruler_mode == "rational_subquad"
                else None
            )
        else:
            self.log_gamma_time = None
            self.time_ruler_tau_raw = None

        self.scalar_branch = _ScalarAttentionBranch(cfg) if cfg.scalar_dim > 0 else None
        self.local_ctx_compat = self._init_local_ctx_compat(cfg)

    @staticmethod
    def _init_local_ctx_compat(cfg: AROLayerConfig) -> _LocalContextCompatBranch | None:
        if cfg.local_ctx_compat_mode == "none":
            return None
        if cfg.attn_kernel != "algebraic":
            raise ValueError("local_ctx_compat_mode requires attn_kernel='algebraic'.")
        return _LocalContextCompatBranch(cfg)

    def _head_reference_scale(
        self,
        ref_scale: Tensor | None,
        work_dtype: torch.dtype,
    ) -> Tensor | None:
        """Project global reference scale onto per-metric-subspace gain."""
        if ref_scale is None:
            return None
        w_h = self.w_proj.view(self.n_metric_heads, self.metric_head_ch, self.num_ch).to(work_dtype)
        head_gain = safe_sqrt((w_h * w_h).sum(dim=(-2, -1)) / float(self.num_ch))
        return ref_scale.to(work_dtype) * head_gain.view(1, self.n_metric_heads, 1, 1)

    def _compute_role_shifts(self, u: Tensor, frame_axes: Tensor | None) -> Tensor | None:
        """Compute scale-equivariant bipolar shifts `r_pos: (1, n_metric_heads, 1, C_m, N)`."""
        if self.w_role_pairs is None:
            return None
        if frame_axes is None:
            raise ValueError("frame_axes must be provided when use_bipolar_roles=True.")
        dim = u.shape[-1]
        return torch.matmul(self.w_role_pairs.to(u.dtype), frame_axes.to(u.dtype)).view(
            1, self.n_metric_heads, 1, self.metric_head_ch, dim
        )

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
        if self.cfg.attn_kernel == "algebraic":
            gamma_t = (0.05 * alg_positive(self.log_gamma_time.to(work_dtype))).view(
                1, self.n_heads, 1, 1
            )
        else:
            gamma_t = torch.exp(self.log_gamma_time.clamp(-4.0, 3.0)).to(work_dtype).view(
                1, self.n_heads, 1, 1
            )
        phi_4d = phi.view(1, 1, seq_len, seq_len)
        tau_t = (
            rational_subquad_tau(self.time_ruler_tau_raw.to(work_dtype)).view(1, self.n_heads, 1, 1)
            if self.time_ruler_tau_raw is not None
            else None
        )
        return d2_sem + time_ruler_dist_sq(gamma_t, d_scale, phi_4d, tau_t)

    def _project_uv(self, x_rel: Tensor) -> tuple[Tensor, Tensor]:
        batch, seq_len, _, dim = x_rel.shape
        m_total = self.n_metric_heads * self.metric_head_ch
        uv = _apply_channel_matrix(torch.cat([self.w_proj, self.w_v], dim=0), x_rel)
        if fast_hopper_enabled():
            u_raw, v_ch = torch.split(uv, [m_total, self.n_heads * self.head_ch], dim=2)
        else:
            u_raw, v_ch = uv[:, :, :m_total], uv[:, :, m_total:]
        u = u_raw.view(batch, seq_len, self.n_metric_heads, self.metric_head_ch, dim).permute(
            0, 2, 1, 3, 4
        )
        return u, v_ch.view(batch, seq_len, self.n_heads, self.head_ch, dim)

    def _compute_normalized_distances_sq(
        self,
        x_rel: Tensor,
        ref_scale: Tensor | None,
        frame_axes: Tensor | None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor]:
        """Compute `(d2_sem, d2_hat, d_scale, u, r_pos, v_raw)` with one packed `w_proj`/`w_v` GEMM."""
        work_dtype = work_float_dtype(x_rel.dtype)
        u, v_raw = self._project_uv(x_rel)
        d2_unshifted = (
            _mixed_metric(u) if fast_hopper_enabled() and u.dtype == torch.float32
            else channel_pairwise_dist_sq(u)
        )
        head_ref = self._head_reference_scale(ref_scale, work_dtype)
        d_scale_m = (
            fused_causal_prefix_rms_scale(
                u, causal=self.cfg.causal, ref_scale=head_ref, ref_weight=1e-3, starts=starts
            )
            if starts is not None or (get_aro_runtime_mode() == "stage2b" and get_prefix_scan())
            else pairwise_rms_scale(
                d2_unshifted, causal=self.cfg.causal, ref_scale=head_ref, ref_weight=1e-3
            )
        )
        r_pos = self._compute_role_shifts(u, frame_axes)
        if r_pos is not None:
            d2_sem = bipolar_pair_dist_sq(d2_unshifted, u, r_pos)
            d_scale = d_scale_m.repeat_interleave(2, dim=1)
        else:
            d2_sem = d2_unshifted
            d_scale = d_scale_m

        d2_total = self._apply_time_ruler(d2_sem, d_scale, work_dtype)
        return d2_sem, safe_div(d2_total, d_scale * d_scale), d_scale, u, r_pos, v_raw

    def _compute_exp_weights(
        self,
        radial_kernel: RadialGapKernel,
        d_hat: Tensor,
        attn_mask: Tensor | None,
    ) -> Tensor:
        """Compute legacy Gaussian RBF + softmax attention weights `(B, H, L, L)`."""
        scores = radial_kernel.forward(d_hat)
        valid = _valid_attention_mask(
            d_hat.shape[-1], causal=self.cfg.causal, attn_mask=attn_mask, device=d_hat.device
        )
        if valid is not None:
            scores = scores.masked_fill(~valid, float("-inf"))
        alpha = fn.softmax(scores, dim=-1)
        if self.training and self.cfg.dropout > 0.0:
            return fn.dropout(alpha, p=self.cfg.dropout, training=True)
        return alpha

    def _compute_alg_weights(
        self,
        kernel: AlgebraicGapKernel,
        d2_hat: Tensor,
        beta_raw: nn.Parameter,
        attn_mask: Tensor | None,
    ) -> Tensor:
        """Compute pure algebraic sec. 13-gap attention weights (zero `exp`, zero `softmax`)."""
        valid = _valid_attention_mask(
            d2_hat.shape[-1], causal=self.cfg.causal, attn_mask=attn_mask, device=d2_hat.device
        )
        alpha = kernel.weights(
            d2_hat,
            beta_raw,
            valid,
            assume_nonempty_rows=attn_mask is None,
        )
        if self.training and self.cfg.dropout > 0.0:
            return fn.dropout(alpha, p=self.cfg.dropout, training=True)
        return alpha

    def _compute_alg_weights_and_stats(
        self,
        kernel: AlgebraicGapKernel,
        d2_hat: Tensor,
        beta_raw: nn.Parameter,
        attn_mask: Tensor | None,
        *,
        compute_stats: bool,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        """Compute algebraic weights and optional `(mean_d, mean_d2)` using the fused SRAM kernel."""
        use_fused = (
            get_aro_runtime_mode() == "stage2b"
            and kernel.attn_weight_norm == "algebraic"
            and attn_mask is None
            and (not self.training or self.cfg.dropout <= 0.0)
        )
        if use_fused:
            beta = alg_positive(beta_raw.to(d2_hat.dtype)).view(1, self.n_heads, 1, 1)
            alpha, _, mean_d, mean_d2 = fused_alg_gap_weights_and_stats(
                d2_hat,
                beta,
                log2_power=kernel.log2_power,
                mask_mode="causal" if self.cfg.causal else "none",
                compute_stats=compute_stats,
            )
            stats = (mean_d, mean_d2) if (mean_d is not None and mean_d2 is not None) else None
            return alpha, stats
        return self._compute_alg_weights(kernel, d2_hat, beta_raw, attn_mask), None

    def _midpoint_refine(
        self,
        kernel: AlgebraicGapKernel,
        ctx: _DistContext,
        alpha_step1: Tensor,
        call: _AttnCallContext,
        *,
        compute_stats: bool = False,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None, _MidpointTelemetry | None]:
        """Construct intermediate point M_1 (sec. 19) and re-measure Euclidean gaps to U_j."""
        beta_refine_raw = cast("nn.Parameter", kernel.beta_refine_raw)
        if ctx.r_pos is not None:
            u_heads = ctx.u.repeat_interleave(2, dim=1)
            r_signed = torch.stack([ctx.r_pos, -ctx.r_pos], dim=2).reshape(
                1, self.n_heads, 1, self.metric_head_ch, ctx.u.shape[-1]
            )
            q_poles = u_heads + r_signed
        else:
            u_heads = ctx.u
            q_poles = ctx.u

        u_flat = u_heads.flatten(-2)
        u_bary = torch.matmul(alpha_step1.to(u_flat.dtype), u_flat).view_as(u_heads)
        eta = self.cfg.midpoint_eta
        m1 = (1.0 - eta) * q_poles + eta * u_bary

        d2_total_2 = self._apply_time_ruler(
            pairwise_point_dist_sq(m1, u_heads), ctx.d_scale, ctx.d_scale.dtype
        )
        d2_hat_2 = safe_div(d2_total_2, ctx.d_scale * ctx.d_scale)
        alpha_step2, stats = self._compute_alg_weights_and_stats(
            kernel, d2_hat_2, beta_refine_raw, call.attn_mask, compute_stats=compute_stats
        )

        telemetry: _MidpointTelemetry | None = None
        if call.need_d_hat:
            shift_sq = ((m1 - q_poles).to(ctx.d_scale.dtype) ** 2).sum(dim=(-2, -1))
            telemetry = _MidpointTelemetry(
                midpoint_shift=safe_div(safe_sqrt(shift_sq), ctx.d_scale.squeeze(-1)).detach(),
                step1_max_weight=alpha_step1.detach().amax(dim=-1),
                step2_max_weight=alpha_step2.detach().amax(dim=-1),
            )
        return d2_hat_2, alpha_step2, stats, telemetry

    def _aggregate_vectors(
        self, x: Tensor, v_raw: Tensor, alpha: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Aggregate displacement vectors `sum_j alpha_ij (V_j - V_i)` equivariantly."""
        batch, seq_len, _, dim = x.shape
        v_flat = v_raw.permute(0, 2, 1, 3, 4).flatten(-2)
        if fast_hopper_enabled() and v_flat.dtype == torch.float32:
            agg_flat = mixed_attention_product(alpha, v_flat) - v_flat
        else:
            agg_flat = torch.matmul(alpha.to(v_flat.dtype), v_flat) - v_flat
        agg = (
            agg_flat.view(batch, self.n_heads, seq_len, self.head_ch, dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch, seq_len, self.n_heads * self.head_ch, dim)
        )
        dx = _apply_channel_matrix(self.w_out, agg)
        return x + self.res_alpha_vec.to(x.dtype) * dx, agg

    def _resolve_weights_and_stats(
        self,
        d2_hat: Tensor,
        dist_ctx: _DistContext,
        call: _AttnCallContext,
        *,
        has_scalar: bool,
        compat_penalty: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor] | None, _MidpointTelemetry | None]:
        if not isinstance(self.radial_kernel, AlgebraicGapKernel):
            d_hat = safe_sqrt(d2_hat)
            return d2_hat, d_hat, self._compute_exp_weights(self.radial_kernel, d_hat, call.attn_mask), None, None
        is_mult_compat = (
            compat_penalty is not None
            and self.local_ctx_compat is not None
            and self.local_ctx_compat.mode == "multiplicative"
        )
        want_stats = has_scalar and not call.need_d_hat and not is_mult_compat
        if self.radial_kernel.beta_refine_raw is not None:
            alpha1, _ = self._compute_alg_weights_and_stats(
                self.radial_kernel, d2_hat, self.radial_kernel.beta_raw, call.attn_mask, compute_stats=False
            )
            d2_hat, alpha, stats, mid_tel = self._midpoint_refine(
                self.radial_kernel,
                dist_ctx,
                alpha1,
                call,
                compute_stats=want_stats,
            )
        else:
            alpha, stats = self._compute_alg_weights_and_stats(
                self.radial_kernel, d2_hat, self.radial_kernel.beta_raw, call.attn_mask, compute_stats=want_stats
            )
            mid_tel = None
        if is_mult_compat and compat_penalty is not None:
            w_mod = alpha * torch.reciprocal(1.0 + compat_penalty)
            alpha = safe_div(w_mod, w_mod.sum(dim=-1, keepdim=True))
            stats = None
        d_hat = safe_sqrt(d2_hat) if (call.need_d_hat or (has_scalar and stats is None)) else d2_hat
        return d2_hat, d_hat, alpha, stats, mid_tel

    def _fuse_scalar_and_compat(
        self,
        d2_hat: Tensor,
        s: Tensor | None,
        work_dtype: torch.dtype,
        call: _AttnCallContext,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if self.scalar_branch is None or s is None:
            return d2_hat, None, None
        s_normed = self.scalar_branch.s_norm.forward(s)
        # The causal gap kernel masks future distances before reducing. Keep
        # full matrices for diagnostics, which expose even masked distances.
        causal = (
            self.cfg.causal
            and not call.need_d_hat
            and call.attn_mask is None
            and isinstance(self.radial_kernel, AlgebraicGapKernel)
            and self.radial_kernel.attn_weight_norm == "algebraic"
            and get_aro_runtime_mode() == "stage2b"
        )
        d2_hat, sv = self.scalar_branch.fuse_metric_sq_from_normed(
            d2_hat, s_normed, work_dtype, call.packed_scalar, causal=causal, starts=call.starts
        )
        compat_penalty: Tensor | None = None
        if self.local_ctx_compat is not None:
            compat_penalty = self.local_ctx_compat.compute_penalty(s_normed, work_dtype, call.starts)
            if self.local_ctx_compat.mode == "additive":
                d2_hat = torch.add(d2_hat, compat_penalty)
        return d2_hat, sv, compat_penalty

    def _attention_core(  # noqa: PLR0914
        self,
        x: Tensor,
        s: Tensor | None,
        call: _AttnCallContext,
    ) -> tuple[Tensor, Tensor | None, _AttnCoreStats]:
        """Run unified metric attention returning `(x_out, s_out, raw_stats)`."""
        x_rel = _relative(x, call.starts)
        same = None
        if call.starts is not None:
            same = call.starts[:, None, :, None] == call.starts[:, None, None, :]
            call = replace(call, attn_mask=same if call.attn_mask is None else same & call.attn_mask)
        d2_sem, d2_hat, d_scale, u, r_pos, v_proj = self._compute_normalized_distances_sq(
            x_rel, call.ref_scale, call.frame_axes, call.starts
        )
        d2_hat, sv, compat_penalty = self._fuse_scalar_and_compat(
            d2_hat, s, work_float_dtype(x.dtype), call
        )
        d2_hat, d_hat, alpha, stats, mid_tel = self._resolve_weights_and_stats(
            d2_hat,
            _DistContext(u=u, r_pos=r_pos, d_scale=d_scale),
            call,
            has_scalar=sv is not None,
            compat_penalty=compat_penalty,
        )
        if same is not None:
            d2_sem = d2_sem.masked_fill(~same, 0)
            d_hat = d_hat.masked_fill(~same, 0)
            d2_hat = d2_hat.masked_fill(~same, 0)
        x_out, agg = self._aggregate_vectors(x, v_proj, alpha)
        s_out = (
            (
                self.scalar_branch.update_from_stats(s, sv, alpha, stats)
                if stats is not None
                else self.scalar_branch.update(s, sv, alpha, (d_hat, d2_hat))
            )
            if (self.scalar_branch is not None and s is not None and sv is not None)
            else s
        )
        return (
            x_out,
            s_out,
            _AttnCoreStats(
                d2_sem=d2_sem,
                d_hat=d_hat,
                alpha=alpha,
                d_scale=d_scale,
                u_heads=u,
                x_rel=x_rel,
                v_proj=v_proj,
                agg=agg,
                mid_tel=mid_tel,
            ),
        )

    def forward_with_trace(
        self,
        x: Tensor,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, AttentionTrace]:
        """Run pure-geometry attention once and return `(x_out, trace)` without redundant GEMMs."""
        call = _AttnCallContext(
            ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask, need_d_hat=False
        )
        x_out, _, st = self._attention_core(x, None, call)
        return (
            x_out,
            AttentionTrace(
                x_rel=st.x_rel,
                alpha=st.alpha,
                u_proj=st.u_heads.permute(0, 2, 1, 3, 4),
                v_proj=st.v_proj,
                agg=st.agg,
            ),
        )

    def forward_with_diagnostics(  # noqa: PLR0913
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, AttentionDiagnostics]:
        """Run metric-gap attention and return `(x_out, s_out, diagnostics)`."""
        call = _AttnCallContext(
            ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask, need_d_hat=True, starts=starts
        )
        x_out, s_out, st = self._attention_core(x, s, call)
        diag = AttentionDiagnostics(
            d_sem=safe_sqrt(st.d2_sem).detach(),
            d_hat=st.d_hat.detach(),
            alpha=st.alpha.detach(),
            scale=st.d_scale.detach(),
            midpoint_shift=st.mid_tel.midpoint_shift if st.mid_tel is not None else None,
            step1_max_weight=st.mid_tel.step1_max_weight if st.mid_tel is not None else None,
            step2_max_weight=st.mid_tel.step2_max_weight if st.mid_tel is not None else None,
        )
        return x_out, s_out, diag

    def _flash_alg_eligible(self, x: Tensor, s: Tensor | None, call: _AttnCallContext) -> bool:
        if (
            not can_use_flash_alg_attn(x)
            or not self.cfg.causal
            or call.attn_mask is not None
            or call.need_d_hat
        ):
            return False
        if self.local_ctx_compat is not None or (self.training and self.cfg.dropout > 0.0):
            return False
        if (
            not isinstance(self.radial_kernel, AlgebraicGapKernel)
            or self.radial_kernel.attn_weight_norm != "algebraic"
            or self.radial_kernel.beta_refine_raw is not None
        ):
            return False
        if (
            self.scalar_branch is None
            or s is None
            or not self.scalar_branch.separate_qk
            or self.scalar_branch.metric_mode != "dist_sq"
        ):
            return False
        return self.log_gamma_time is None or self.cfg.time_ruler_mode != "log"

    def _try_flash_alg_forward(  # noqa: PLR0914
        self,
        x: Tensor,
        s: Tensor | None,
        call: _AttnCallContext,
    ) -> tuple[Tensor, Tensor | None] | None:
        """Run streaming or staged algebraic causal attention on Stage 2b CUDA when eligible."""
        if (
            not self._flash_alg_eligible(x, s, call)
            or self.scalar_branch is None
            or s is None
            or not isinstance(self.radial_kernel, AlgebraicGapKernel)
        ):
            return None
        work_dtype = work_float_dtype(x.dtype)
        batch, seq_len, _, dim = x.shape
        x_rel = _relative(x, call.starts)
        u, v_raw = self._project_uv(x_rel)
        head_ref = self._head_reference_scale(call.ref_scale, work_dtype)
        d_scale_m = fused_causal_prefix_rms_scale(
            u, causal=True, ref_scale=head_ref, ref_weight=1e-3, starts=call.starts
        ).squeeze(-1)
        u_c = (u if call.starts is not None else u - u[:, :, :1, :, :]).flatten(-2).to(work_dtype)
        r_pos_full = self._compute_role_shifts(u, call.frame_axes)
        r_pos = (
            r_pos_full.to(work_dtype).reshape(self.n_metric_heads, self.metric_head_ch * dim)
            if r_pos_full is not None
            else None
        )
        v_vec = v_raw.permute(0, 2, 1, 3, 4).flatten(-2).to(work_dtype)
        sq, sk, sv, lam_s_scaled = self.scalar_branch.project_qkv_for_flash(
            s, work_dtype, call.packed_scalar
        )
        beta = alg_positive(self.radial_kernel.beta_raw.to(work_dtype))
        if self.log_gamma_time is not None:
            gamma_t = 0.05 * alg_positive(self.log_gamma_time.to(work_dtype))
            tau = (
                rational_subquad_tau(self.time_ruler_tau_raw.to(work_dtype))
                if self.time_ruler_tau_raw is not None
                else None
            )
        else:
            gamma_t = beta.new_zeros(self.n_heads)
            tau = None
        res = try_fused_flash_alg_attention(
            (u_c, r_pos, d_scale_m, v_vec),
            (sq, sk, sv),
            (beta, gamma_t, tau, lam_s_scaled),
            log2_power=self.radial_kernel.log2_power,
            starts=call.starts,
            bf16_sv=get_bf16_attn_sv() and self.scalar_branch.bf16,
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
        x_out = x + self.res_alpha_vec.to(x.dtype) * _apply_channel_matrix(self.w_out, agg)
        s_out = self.scalar_branch.update_from_precomputed(s, s_agg_heads, (mean_d, mean_d2))
        return x_out, s_out

    @override
    def forward(
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
        packed_scalar: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run symmetric, paired-bipolar, or midpoint-refined attention without diagnostic overhead."""
        call = _AttnCallContext(
            ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask, need_d_hat=False,
            packed_scalar=packed_scalar, starts=starts,
        )
        flash_res = self._try_flash_alg_forward(x, s, call)
        if flash_res is not None:
            return flash_res
        x_out, s_out, _ = self._attention_core(x, s, call)
        return x_out, s_out


@final
class _ScalarFFNBranch(nn.Module):
    """Sim(N)-invariant scalar gate modulation and SwiGLU FFN branch."""

    dropout_p: float
    use_algebraic: bool
    ffn_activation: Literal["algebraic", "rational_silu", "silu"]
    use_silu_activation: bool
    s_norm: TypedRMSNorm
    s_to_gates: TypedLinear
    inv_proj: TypedLinear
    s_w12: TypedLinear
    s_w3: TypedLinear
    bf16: bool
    res_alpha_s: nn.Parameter

    def __init__(self, cfg: AROLayerConfig, hid_ch: int) -> None:
        """Initialize invariant scalar branch from `cfg` and hidden channel count `hid_ch`."""
        super().__init__()
        self.dropout_p = cfg.dropout
        self.bf16 = cfg.projection_precision in {"bf16_a", "bf16_b"}
        self.use_algebraic = cfg.gate_mode == "algebraic"
        if cfg.scalar_ffn_activation == "auto":
            self.ffn_activation = "algebraic" if self.use_algebraic else "silu"
        elif cfg.scalar_ffn_activation == "algebraic":
            self.ffn_activation = "algebraic"
        elif cfg.scalar_ffn_activation == "rational_silu":
            self.ffn_activation = "rational_silu"
        elif cfg.scalar_ffn_activation == "silu":
            self.ffn_activation = "silu"
        else:
            raise ValueError(f"Unsupported scalar_ffn_activation {cfg.scalar_ffn_activation!r}")
        self.use_silu_activation = self.ffn_activation == "silu"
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
        self,
        s: Tensor,
        work_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(s_normed, dg1, dg2)` scalar gate modulations."""
        s_normed = self.s_norm.forward(s)
        dg1, dg2 = scalar_projection(s_normed, self.s_to_gates.weight, bf16=False).to(work_dtype).chunk(2, dim=-1)
        return s_normed, dg1.unsqueeze(-1), dg2.unsqueeze(-1)

    @staticmethod
    def _gated_activation(a: Tensor, b: Tensor) -> Tensor:
        """Compute explicit two-tensor gated activation (`fn.silu(a) * b`)."""
        return fn.silu(a) * b

    def _gated_packed(self, ab: Tensor) -> Tensor:
        """Compute gated scalar FFN activation (`silu`, `rational_silu`, or `algebraic`)."""
        if self.ffn_activation == "silu":
            a, b = ab.chunk(2, dim=-1)
            return self._gated_activation(a, b)
        if self.ffn_activation == "rational_silu":
            return rational_swiglu_packed(ab)
        return alg_swiglu_packed(ab)

    def update(self, s: Tensor, s_normed: Tensor, cos_theta: Tensor, nu: Tensor) -> Tensor:
        """Update Sim(N)-invariant scalar stream from cosine angles and relative norms."""
        mean_nu = nu.mean(dim=-2, keepdim=True)
        rel_nu = (
            alg_tanh(safe_div(nu, mean_nu) - 1.0)
            if self.use_algebraic
            else torch.log(safe_div(nu, mean_nu).clamp_min(1e-6))
        )
        geom_inv = torch.cat([cos_theta.squeeze(-1), rel_nu.squeeze(-1)], dim=-1).to(s.dtype)
        s_in = s_normed + scalar_projection(geom_inv, self.inv_proj.weight, bf16=False)
        if self.bf16 or (fast_hopper_enabled() and s.dtype == torch.float32):
            s_ff = (
                try_bf16_rational_ffn(s_in, self.s_w12.weight, self.s_w3.weight)
                if self.ffn_activation == "rational_silu" else None
            )
            if s_ff is None:
                gated = self._gated_packed(scalar_projection(s_in, self.s_w12.weight, bf16=True))
                s_ff = scalar_projection(gated, self.s_w3.weight, bf16=True)
        else:
            gated = self._gated_packed(self.s_w12.forward(s_in))
            s_ff = self.s_w3.forward(gated)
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
        if self.cfg.gate_mode == "algebraic":
            return alg_sigmoid(g1_logit), alg_tanh(g2_arg), s_normed
        return torch.sigmoid(g1_logit), torch.tanh(g2_arg), s_normed

    @override
    def forward(self, x: Tensor, s: Tensor | None = None, *, starts: Tensor | None = None) -> tuple[Tensor, Tensor | None]:  # noqa: PLR0914
        """Update `(B, L, C, N)` equivariantly and optional `(B, L, C_s)` invariantly."""
        # Design choice (Euclidean-respecting Vector-Neuron FFN, not uniquely forced by secs. 1-24):
        # Every ingredient (`cos_theta`, `alg_sigmoid`/`alg_tanh`, `bounded_norm_ratio`) is pure
        # Sim(N)-equivariant Euclidean arithmetic, but the specific residual gating formula
        # `g1(cos) * u + g2(cos) * bounded_norm_ratio(||u||, ||k||, 4.0) * k` with unconstrained
        # channel matrices `w1, w2, w3` is a neural FFN choice for per-token nonlinearity.
        work_dtype = work_float_dtype(x.dtype)
        vc = centered_from_causal_or_global(x, causal=self.cfg.causal) if starts is None else document_center(x, starts)
        if (
            self.cfg.gate_mode == "algebraic"
            and can_use_geom_block_fusion(
                x, num_ch=self.num_ch, hid_ch=self.hid_ch, dim_n=int(x.shape[-1])
            )
        ):
            s_normed: Tensor | None = None
            dg_pair: tuple[Tensor, Tensor] | None = None
            if self.scalar_branch is not None and s is not None:
                s_normed, dg1, dg2 = self.scalar_branch.gate_offsets(s, work_dtype)
                dg_pair = (dg1.squeeze(-1), dg2.squeeze(-1))
            fused = try_fused_geom_equiv_block(
                x,
                vc,
                (self.w1, self.w2, self.w3),
                (self.g1_w, self.g1_b, self.g2_w, self.res_alpha_vec),
                dg_pair,
            )
            if fused is not None:
                x_out, cos_theta, nu = fused
                s_out = (
                    self.scalar_branch.update(s, s_normed, cos_theta, nu)
                    if (self.scalar_branch is not None and s is not None and s_normed is not None)
                    else s
                )
                return x_out, s_out
        u, k = _apply_channel_matrix(torch.cat([self.w1, self.w2], dim=0), vc).chunk(2, dim=2)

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
class CausalGramBlock(nn.Module):
    """Pure-Euclidean causal Gram-matrix + squared triangle-area FFN (fixes `C=1` degeneracy).

    Constructs three intrinsic causal displacements per token (`u = x - mu_{<=t}`,
    `v = x - x_{t-1}`, `w = x - x_pre_attn`), extracts 10 dimensionless `Sim(N)`-invariant
    quantities per channel (6 Gram entries, 3 squared triangle areas, 1 squared tetrahedron
    volume), passes them through a pure-algebraic MLP (`alg_tanh`, zero transcendentals), and
    outputs an equivariant linear combination of `(u, v, w)`.
    """

    cfg: AROLayerConfig
    num_ch: int
    g_w1: TypedLinear
    g_w2: TypedLinear
    g_w3: TypedLinear
    res_alpha_vec: nn.Parameter

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize the pure-Euclidean causal Gram FFN block."""
        super().__init__()
        self.cfg = cfg
        self.num_ch = cfg.num_channels
        in_dim = 10 * cfg.num_channels
        hid = cfg.gram_hidden_dim
        self.g_w1 = TypedLinear(in_dim, hid, bias=True)
        self.g_w2 = TypedLinear(hid, hid, bias=True)
        self.g_w3 = TypedLinear(hid, 3 * cfg.num_channels, bias=True)
        _ = nn.init.normal_(self.g_w3.weight, std=cfg.residual_scale / math.sqrt(float(hid)))
        _ = nn.init.zeros_(self.g_w3.bias)
        self.res_alpha_vec = nn.Parameter(torch.ones(()))

    @staticmethod
    def _normalized_gram(
        d0: Tensor, d1: Tensor, d2: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        wd = work_float_dtype(d0.dtype)
        u, v, w = d0.to(wd), d1.to(wd), d2.to(wd)
        p00 = (u * u).sum(dim=-1)
        p11 = (v * v).sum(dim=-1)
        p22 = (w * w).sum(dim=-1)
        s2 = (p00 + p11 + p22) / 3.0
        return (
            safe_div(p00, s2),
            safe_div(p11, s2),
            safe_div(p22, s2),
            safe_div((u * v).sum(dim=-1), s2),
            safe_div((u * w).sum(dim=-1), s2),
            safe_div((v * w).sum(dim=-1), s2),
        )

    @classmethod
    def _gram_invariants(cls, d0: Tensor, d1: Tensor, d2: Tensor) -> Tensor:
        g00, g11, g22, g01, g02, g12 = cls._normalized_gram(d0, d1, d2)
        a01 = (g00 * g11 - g01 * g01).clamp_min(0.0)
        a02 = (g00 * g22 - g02 * g02).clamp_min(0.0)
        a12 = (g11 * g22 - g12 * g12).clamp_min(0.0)
        det_g = (
            g00 * (g11 * g22 - g12 * g12)
            - g01 * (g01 * g22 - g12 * g02)
            + g02 * (g01 * g12 - g11 * g02)
        ).clamp_min(0.0)
        bsz, seq_len, _ = g00.shape
        return torch.stack([g00, g11, g22, g01, g02, g12, a01, a02, a12, det_g], dim=-1).reshape(
            bsz, seq_len, -1
        )

    @override
    def forward(
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        x_pre_attn: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Update `x: (B, L, C, N)` equivariantly via causal Gram-matrix invariants."""
        seq_len = x.shape[1]
        d0 = centered_from_causal_or_global(x, causal=self.cfg.causal) if starts is None else document_center(x, starts)

        def lag(offset: int) -> Tensor:
            idx = cached_shifted_index(seq_len, offset, x.device)
            if starts is None:
                return x[:, idx]
            return x.gather(1, torch.maximum(idx, starts)[(..., None, None)].expand_as(x))

        d1 = x - lag(1)
        d2 = (
            x - x_pre_attn
            if x_pre_attn is not None
            else x - lag(2)
        )
        feats = self._gram_invariants(d0, d1, d2).to(x.dtype)
        h1 = alg_tanh(self.g_w1.forward(feats))
        h2 = alg_tanh(self.g_w2.forward(h1))
        c0, c1, c2 = (
            self.g_w3.forward(h2)
            .view(x.shape[0], seq_len, 3, self.num_ch, 1)
            .unbind(dim=2)
        )
        update = c0 * d0 + c1 * d1 + c2 * d2
        return x + self.res_alpha_vec.to(x.dtype) * update, s


@final
class AROLayer(nn.Module):
    """One complete ARO layer: Metric-Gap Attention followed by Geometric or Causal-Gram Block."""

    attn: MetricGapAttention
    geom_ffn: GeometricEquivariantBlock | CausalGramBlock

    def __init__(self, cfg: AROLayerConfig) -> None:
        """Initialize attention and geometric FFN sublayers from `cfg`."""
        super().__init__()
        self.attn = MetricGapAttention(cfg)
        self.geom_ffn = CausalGramBlock(cfg) if cfg.use_gram_ffn else GeometricEquivariantBlock(cfg)

    def forward_with_diagnostics(  # noqa: PLR0913
        self,
        x: Tensor,
        s: Tensor | None = None,
        *,
        ref_scale: Tensor | None = None,
        frame_axes: Tensor | None = None,
        attn_mask: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, AttentionDiagnostics]:
        """Run one full ARO layer and return `(x_out, s_out, attention_diagnostics)`."""
        x_in = x
        x, s, diag = self.attn.forward_with_diagnostics(
            x, s, ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask, starts=starts
        )
        x, s = (
            self.geom_ffn.forward(x, s, x_pre_attn=x_in, starts=starts)
            if isinstance(self.geom_ffn, CausalGramBlock)
            else self.geom_ffn.forward(x, s, starts=starts)
        )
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
        packed_scalar: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run one full ARO layer returning `(x_out, s_out)`."""
        x_in = x
        x, s = self.attn.forward(
            x, s, ref_scale=ref_scale, frame_axes=frame_axes, attn_mask=attn_mask,
            packed_scalar=packed_scalar, starts=starts,
        )
        if isinstance(self.geom_ffn, CausalGramBlock):
            return self.geom_ffn.forward(x, s, x_pre_attn=x_in, starts=starts)
        return self.geom_ffn.forward(x, s, starts=starts)
