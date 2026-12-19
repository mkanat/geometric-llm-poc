"""Zero-loss static inference sessions, selected-row eval, and exact incremental geometric decoding.

Implements three strictly exact FP32/FP64 inference accelerations for flat `AROLanguageModel`
(`recursive_branch is None`) without altering training paths or mathematical semantics:
  1. `StaticInferenceSession`: immutable eval-mode cache of frozen vocabulary statistics, emergent
     spatial frame `Q`, role axes, pre-encoded vocabulary scalar table, pre-packed layer GEMM
     weights, and precomputed algebraic sharpness/time constants.
  2. Selected-row readout & witness (`forward_tail_probs` / `forward_tail_log_probs`): scores only
     the requested trailing positions (`n_tail`, e.g., `1` for generation or `32` for `L=1024`
     long-context evaluation), reducing vocabulary & witness query memory by up to `32x`.
  3. Vectorized parallel `prefill` + exact `O(t)` fixed-capacity static-shape incremental decode
     under growing-prefix semantics, preserving exact position-0 anchors, prefix RMS scale
     recurrence `S_t = S_{t-1} + 2 * sum_{j<t} D_{tj}`, independent FFN/readout running centroids,
     and immutable witness source banks with zero recompilations under `torch.compile`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast

import torch
from torch.nn import functional as fn

from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_weights,
    alg_gap_weights_and_min,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    bounded_norm_ratio,
    build_emergent_spatial_frame,
    cached_arange_1,
    cached_causal_mask,
    cached_eye_bool,
    cached_shifted_index,
    causal_or_global_centroid,
    cosine_sim_dimless,
    frame_role_axes,
    geometric_scalar_features,
    pairwise_point_dist_sq,
    rational_subquad_tau,
    safe_div,
    safe_sqrt,
    time_ruler_dist_sq,
    time_ruler_matrix,
    work_float_dtype,
)
from aro.kernels import exact_pairwise_dist_sq, get_aro_runtime_mode, scalar_projection
from aro.layers import (
    AlgebraicGapKernel,
    apply_channel_matrix,
    cached_distant_compat_ramp,
)
from aro.nn_utils import sample_from_probs, sample_next_token

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor, nn

    from aro.geometry import EmergentSpatialFrame, TimeRulerMode
    from aro.layers import (
        AROLayer,
        GeometricEquivariantBlock,
        LocalCtxCompatMode,
        MetricGapAttention,
        ScalarMetricMode,
    )
    from aro.nn_utils import TypedLinear, TypedRMSNorm
    from aro.witness import GeometricWitnessLayer


class _ReadoutScalarProto(Protocol):
    @property
    def s_norm(self) -> TypedRMSNorm: ...
    @property
    def s_gate(self) -> TypedLinear: ...
    @property
    def s_to_coords(self) -> TypedLinear | None: ...
    @property
    def use_algebraic(self) -> bool: ...


class _ReadoutProto(Protocol):
    @property
    def w_loc(self) -> nn.Parameter: ...
    @property
    def scalar_branch(self) -> _ReadoutScalarProto | None: ...


class _AROLMConfigProto(Protocol):
    @property
    def vocab_size(self) -> int: ...
    @property
    def max_seq_len(self) -> int: ...
    @property
    def num_channels(self) -> int: ...
    @property
    def spatial_dim(self) -> int: ...
    @property
    def scalar_dim(self) -> int: ...
    @property
    def use_bipolar_roles(self) -> bool: ...
    @property
    def use_spatial_frame(self) -> bool: ...
    @property
    def readout_mode(self) -> Literal["softmax", "alg_gap", "alg_exp"]: ...
    @property
    def readout_log2_power(self) -> int: ...
    @property
    def readout_norm_bias_lambda(self) -> float: ...
    @property
    def attn_weight_norm(self) -> Literal["algebraic", "softmax"]: ...
    @property
    def scalar_separate_qk(self) -> bool: ...
    @property
    def scalar_metric_head_dims(self) -> tuple[int, ...] | None: ...
    @property
    def witness_hops(self) -> int: ...
    @property
    def resolved_frame_dim(self) -> int: ...
    @property
    def emergent_frame_method(self) -> Literal["mgs", "qr"]: ...
    @property
    def use_gram_ffn(self) -> bool: ...
    @property
    def witness_memory_mode(self) -> Literal["unordered", "affine_overwrite", "delta_rule"]: ...


class _FlatAROModelProto(Protocol):
    @property
    def cfg(self) -> _AROLMConfigProto: ...
    @property
    def token_emb(self) -> nn.Parameter: ...
    @property
    def output_emb(self) -> nn.Parameter | None: ...
    @property
    def frame_contrasts(self) -> Tensor: ...
    @property
    def init_s(self) -> TypedLinear | None: ...
    @property
    def readout(self) -> _ReadoutProto: ...
    @property
    def witness_layer(self) -> GeometricWitnessLayer | None: ...
    @property
    def witness_blend_raw(self) -> nn.Parameter | None: ...
    @property
    def recursive_branch(self) -> object | None: ...
    @property
    def log_gamma(self) -> nn.Parameter: ...
    @property
    def aro_layers(self) -> tuple[AROLayer, ...]: ...


@dataclass(frozen=True, slots=True)
class _BipolarStatic:
    """Precomputed frozen bipolar role shift tensors for one layer."""

    r_pos: Tensor
    r_sq: Tensor
    r_signed: Tensor


@dataclass(frozen=True, slots=True)
class _AlgKernelStatic:
    """Precomputed frozen algebraic attention sharpness parameters."""

    beta_attn: Tensor
    beta_refine: Tensor | None
    log2_power: int
    attn_weight_norm: Literal["algebraic", "softmax"]


@dataclass(frozen=True, slots=True)
class _ScalarAttnStatic:
    """Precomputed frozen scalar-stream attention projections and scale."""

    s_norm: TypedRMSNorm
    w_s_mv: Tensor
    bf16: bool
    w_s_out: TypedLinear
    res_alpha_s: Tensor
    lam_s_scale: Tensor
    s_head_dim: int
    s_metric_head_dim: int
    separate_qk: bool
    qk_rmsnorm: bool
    metric_mode: ScalarMetricMode


@dataclass(frozen=True, slots=True)
class _FrameDispStatic:
    """Precomputed spatial-frame displacement projection for scalar readout."""

    s_to_coords: TypedLinear
    frame_disp_mat: Tensor


@dataclass(frozen=True, slots=True)
class _ReadoutScalarStatic:
    """Precomputed frozen scalar readout branch handles."""

    s_norm: TypedRMSNorm
    s_gate: TypedLinear
    use_algebraic: bool
    frame_disp: _FrameDispStatic | None


@dataclass(frozen=True, slots=True)
class _LocalCtxStatic:
    """Precomputed frozen local-context compatibility weights and scale for one layer."""

    mode: LocalCtxCompatMode
    w_compress: Tensor
    w_q_mix_t: Tensor
    w_k_mix_t: Tensor
    lam_h: Tensor
    ctx_dim: int
    ramp_scale: float
    ramp_scale_sq: float


@dataclass(frozen=True, slots=True)
class _LayerStaticCache:
    """Precomputed frozen constants and pre-packed weights for one causal `AROLayer`."""

    w_uv: Tensor
    w_12: Tensor
    head_ref_d2: Tensor
    gamma_t: Tensor
    tau_t: Tensor | None
    bipolar: _BipolarStatic | None
    alg: _AlgKernelStatic | None
    scalar: _ScalarAttnStatic | None
    local_ctx: _LocalCtxStatic | None


@dataclass(frozen=True, slots=True)
class _WitnessStaticCache:
    """Precomputed frozen simplex weights and match constants for `GeometricWitnessLayer`."""

    wit: GeometricWitnessLayer
    anc_w: Tensor
    rel_w: Tensor
    q_ent_w: Tensor
    q_rel_w: Tensor
    w_rel_both: Tensor
    offsets: Tensor
    norm_sq: Tensor
    beta_match: Tensor
    beta_gate: Tensor
    null_d2: Tensor
    blend: Tensor
    recency_coeff: float


@dataclass(slots=True)
class _BipolarDecodeState:
    """Mutable growing-prefix bipolar projection cache for one layer."""

    static: _BipolarStatic
    u_role_proj: Tensor


@dataclass(slots=True)
class _ScalarDecodeState:
    """Mutable growing-prefix scalar attention cache for one layer."""

    static: _ScalarAttnStatic
    sm_anchor: Tensor
    sm_cache: Tensor
    sm_sq_cache: Tensor
    sv_cache: Tensor


@dataclass(slots=True)
class _LocalCtxDecodeState:
    """Mutable growing-prefix 3-lag compressed state & projected key cache for compatibility."""

    static: _LocalCtxStatic
    z_hist: Tensor
    k_ctx_cache: Tensor


@dataclass(slots=True)
class _LayerDecodeState:
    """Mutable growing-prefix state for one `AROLayer` during incremental decoding."""

    x0_anchor: Tensor
    u_cache: Tensor
    u_sq_cache: Tensor
    v_cache: Tensor
    prefix_d2_sum: Tensor
    ffn_centroid_sum: Tensor
    bipolar: _BipolarDecodeState | None
    scalar: _ScalarDecodeState | None
    local_ctx: _LocalCtxDecodeState | None


@dataclass(slots=True)
class _WitnessDecodeState:
    """Mutable growing-prefix witness source bank avoiding recomputation of historical endpoints."""

    static: _WitnessStaticCache
    x0_hist: Tensor
    a_ent_anchor: Tensor
    a_ent_cache: Tensor
    a_ent_sq: Tensor
    b_ent_anchor: Tensor
    b_ent_cache: Tensor
    b_ent_sq: Tensor
    c_rel_anchor: Tensor
    c_rel_cache: Tensor
    c_rel_sq: Tensor
    r_wit_cache: Tensor


@dataclass(slots=True)
class IncrementalDecodeState:
    """Full growing-prefix decode state across all backbone layers, readout, and optional witness."""

    cur_len: int
    capacity: int
    pos_range: Tensor
    pos_range_w: Tensor
    cur_pos_buf: Tensor
    tok_buf: Tensor
    layers: list[_LayerDecodeState]
    readout_centroid_sum: Tensor
    witness: _WitnessDecodeState | None


@dataclass(frozen=True, slots=True)
class _StepMasks:
    """Shared fixed-capacity causal masks and scalar length for one decode step."""

    cur_pos_idx: Tensor
    cur_pos_scalar: Tensor
    n_len_w: Tensor
    valid: Tensor
    strict_past: Tensor
    is_self: Tensor
    pos_range_w: Tensor


def _build_bipolar_static(
    attn: MetricGapAttention,
    roles: Tensor | None,
    work_dtype: torch.dtype,
) -> _BipolarStatic | None:
    if attn.w_role_pairs is None or roles is None:
        return None
    dim = roles.shape[-1]
    r_pos = torch.matmul(attn.w_role_pairs.detach().to(work_dtype), roles.to(work_dtype)).view(
        1, attn.n_metric_heads, 1, attn.metric_head_ch, dim
    )
    r_sq = (r_pos * r_pos).sum(dim=(-2, -1)).unsqueeze(-1)
    r_signed = torch.stack([r_pos, -r_pos], dim=2).reshape(
        1, attn.n_heads, 1, attn.metric_head_ch, dim
    )
    return _BipolarStatic(r_pos=r_pos, r_sq=r_sq, r_signed=r_signed)


def _rms_norm_work(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)


def _build_scalar_attn_static(
    attn: MetricGapAttention,
    work_dtype: torch.dtype,
    model_dtype: torch.dtype,
) -> _ScalarAttnStatic | None:
    sb = attn.scalar_branch
    if sb is None:
        return None
    w_s_mv = torch.cat([w.detach() for w in sb.projection_weights()]).to(model_dtype)
    lam_s = (
        alg_positive(sb.log_lambda_s.detach().to(work_dtype))
        if sb.use_algebraic
        else torch.exp(sb.log_lambda_s.detach().clamp(-4.0, 2.0)).to(work_dtype)
    )
    lam_s_scale = ((lam_s * lam_s) / float(sb.s_metric_head_dim)).view(1, attn.n_heads, 1, 1)
    return _ScalarAttnStatic(
        s_norm=sb.s_norm,
        w_s_mv=w_s_mv,
        bf16=sb.bf16,
        w_s_out=sb.w_s_out,
        res_alpha_s=sb.res_alpha_s.detach().to(model_dtype),
        lam_s_scale=lam_s_scale,
        s_head_dim=sb.s_head_dim,
        s_metric_head_dim=sb.s_metric_head_dim,
        separate_qk=sb.separate_qk,
        qk_rmsnorm=sb.qk_rmsnorm,
        metric_mode=sb.metric_mode,
    )


def _build_alg_kernel_static(
    attn: MetricGapAttention,
    work_dtype: torch.dtype,
) -> _AlgKernelStatic | None:
    rk = attn.radial_kernel
    if not isinstance(rk, AlgebraicGapKernel):
        return None
    beta_attn = alg_positive(rk.beta_raw.detach().to(work_dtype)).view(1, attn.n_heads, 1, 1)
    beta_refine = (
        alg_positive(rk.beta_refine_raw.detach().to(work_dtype)).view(1, attn.n_heads, 1, 1)
        if rk.beta_refine_raw is not None
        else None
    )
    return _AlgKernelStatic(
        beta_attn=beta_attn,
        beta_refine=beta_refine,
        log2_power=rk.log2_power,
        attn_weight_norm=rk.attn_weight_norm,
    )


def _scalar_metric_heads(
    proj_slice: Tensor,
    shape_hd: tuple[int, int, int, int],
    work_dtype: torch.dtype,
) -> Tensor:
    bsz, seq_len, n_heads, metric_dim = shape_hd
    return proj_slice.view(bsz, seq_len, n_heads, metric_dim).permute(0, 2, 1, 3).to(work_dtype)


def _alg_or_softmax_weights(
    d2_hat: Tensor,
    beta: Tensor,
    alg: _AlgKernelStatic,
    valid_mask: Tensor,
) -> Tensor:
    if alg.attn_weight_norm == "softmax":
        logits = (-beta * d2_hat).masked_fill(~valid_mask, float("-inf"))
        empty = ~valid_mask.any(dim=-1, keepdim=True)
        logits = logits.masked_fill(empty, 0.0)
        return torch.softmax(logits, dim=-1).masked_fill(~valid_mask, 0.0)
    return alg_gap_weights(
        d2_hat,
        beta,
        log2_power=alg.log2_power,
        mask=valid_mask,
        assume_nonempty_rows=True,
    )


def _build_local_ctx_static(
    attn: MetricGapAttention,
    work_dtype: torch.dtype,
    model_dtype: torch.dtype,
) -> _LocalCtxStatic | None:
    lc = attn.local_ctx_compat
    if lc is None:
        return None
    return _LocalCtxStatic(
        mode=lc.mode,
        w_compress=lc.w_compress.weight.detach().to(model_dtype),
        w_q_mix_t=lc.w_q_mix.detach().to(model_dtype).transpose(-1, -2).contiguous(),
        w_k_mix_t=lc.w_k_mix.detach().to(model_dtype).transpose(-1, -2).contiguous(),
        lam_h=alg_positive(lc.compat_lambda_raw.detach().to(work_dtype)).view(
            1, lc.n_heads, 1, 1
        ),
        ctx_dim=lc.ctx_dim,
        ramp_scale=lc.ramp_scale,
        ramp_scale_sq=lc.ramp_scale * lc.ramp_scale,
    )


def _prepare_layer_static(
    layer: AROLayer,
    frame: EmergentSpatialFrame,
    roles: Tensor | None,
    work_dtype: torch.dtype,
    model_dtype: torch.dtype,
) -> _LayerStaticCache:
    attn = layer.attn
    raw_t = attn.log_gamma_time
    if raw_t is None:
        raise ValueError("StaticInferenceSession requires use_time_ruler=True on all ARO layers")
    gamma_t = (
        (0.05 * alg_positive(raw_t.detach().to(work_dtype)))
        if attn.cfg.attn_kernel == "algebraic"
        else torch.exp(raw_t.detach().clamp(-4.0, 3.0)).to(work_dtype)
    ).view(1, attn.n_heads, 1, 1)
    tau_t = (
        rational_subquad_tau(attn.time_ruler_tau_raw.detach().to(work_dtype)).view(
            1, attn.n_heads, 1, 1
        )
        if attn.time_ruler_tau_raw is not None
        else None
    )
    w_h = attn.w_proj.detach().view(attn.n_metric_heads, attn.metric_head_ch, attn.num_ch).to(
        work_dtype
    )
    head_gain = safe_sqrt((w_h * w_h).sum(dim=(-2, -1)) / float(attn.num_ch))
    head_ref = frame.vocab_scale.to(work_dtype) * head_gain.view(1, attn.n_metric_heads, 1, 1)
    ffn = cast("GeometricEquivariantBlock", layer.geom_ffn)
    return _LayerStaticCache(
        w_uv=torch.cat([attn.w_proj.detach(), attn.w_v.detach()], dim=0).to(model_dtype),
        w_12=torch.cat([ffn.w1.detach(), ffn.w2.detach()], dim=0).to(model_dtype),
        head_ref_d2=(head_ref * head_ref) * 1e-3,
        gamma_t=gamma_t,
        tau_t=tau_t,
        bipolar=_build_bipolar_static(attn, roles, work_dtype),
        alg=_build_alg_kernel_static(attn, work_dtype),
        scalar=_build_scalar_attn_static(attn, work_dtype, model_dtype),
        local_ctx=_build_local_ctx_static(attn, work_dtype, model_dtype),
    )


def _prepare_readout_scalar_static(
    model: _FlatAROModelProto,
    frame: EmergentSpatialFrame,
    model_dtype: torch.dtype,
) -> _ReadoutScalarStatic | None:
    sb = model.readout.scalar_branch
    if sb is None:
        return None
    frame_disp = (
        _FrameDispStatic(
            s_to_coords=sb.s_to_coords,
            frame_disp_mat=(frame.q_axes * frame.coord_scale.to(frame.q_axes.dtype)).to(
                model_dtype
            ),
        )
        if sb.s_to_coords is not None
        else None
    )
    return _ReadoutScalarStatic(
        s_norm=sb.s_norm,
        s_gate=sb.s_gate,
        use_algebraic=sb.use_algebraic,
        frame_disp=frame_disp,
    )


def _prepare_witness_static(
    wit: GeometricWitnessLayer,
    blend_raw: Tensor,
    frame: EmergentSpatialFrame,
    work_dtype: torch.dtype,
    model_dtype: torch.dtype,
) -> _WitnessStaticCache:
    b_pos = alg_positive(blend_raw.detach().to(work_dtype))
    anc_w, rel_w, q_ent_w, q_rel_w = wit.bank_weights()
    return _WitnessStaticCache(
        wit=wit,
        anc_w=anc_w.detach().to(model_dtype),
        rel_w=rel_w.detach().to(model_dtype),
        q_ent_w=q_ent_w.detach().to(model_dtype),
        q_rel_w=q_rel_w.detach().to(model_dtype),
        w_rel_both=torch.cat([wit.w_rel_fwd.detach(), wit.w_rel_inv.detach()], dim=1).to(
            model_dtype
        ),
        offsets=torch.arange(wit.cfg.local_window + 1, device=blend_raw.device, dtype=torch.long),
        norm_sq=(frame.vocab_scale.to(work_dtype) ** 2)
        * (float(wit.cfg.match_channels) / float(wit.cfg.num_channels)),
        beta_match=alg_positive(wit.beta_match_raw.detach().to(work_dtype)).view(
            1, wit.cfg.n_heads, 1, 1
        ),
        beta_gate=alg_positive(wit.beta_gate_raw.detach().to(work_dtype)),
        null_d2=alg_positive(wit.null_d2_raw.detach().to(work_dtype)),
        blend=b_pos / (b_pos + 1.0),
        recency_coeff=wit.cfg.recency_tiebreak / max(1.0, wit.cfg.recency_scale),
    )


def _precompute_scalar_table(
    model: _FlatAROModelProto,
    emb: Tensor,
    frame: EmergentSpatialFrame,
) -> Tensor | None:
    if model.init_s is None:
        return None
    if model.cfg.use_spatial_frame:
        rel_e = emb - frame.vocab_centroid.to(emb.dtype).unsqueeze(0)
        inv_coords = safe_div(
            torch.matmul(rel_e, frame.q_axes.to(emb.dtype).T),
            frame.coord_scale.to(emb.dtype),
        )
        return model.init_s.forward(inv_coords.flatten(-2)).detach()
    return model.init_s.forward(geometric_scalar_features(emb.unsqueeze(0))).squeeze(0).detach()


def _bary_seq(sub_bank: Tensor, weight: Tensor) -> Tensor:
    n_h, k_len = weight.shape
    b_sz, l_len, c_len, n_dim = sub_bank.shape[1:]
    out = torch.matmul(weight, sub_bank.reshape(k_len, b_sz * l_len * c_len * n_dim))
    return out.view(n_h, b_sz, l_len, c_len, n_dim).transpose(0, 1)


def _bary_single(sub_bank: Tensor, weight: Tensor) -> Tensor:
    n_h, k_len = weight.shape
    b_sz, c_len, n_dim = sub_bank.shape[1:]
    out = torch.matmul(weight, sub_bank.reshape(k_len, b_sz * c_len * n_dim))
    return out.view(n_h, b_sz, c_len, n_dim).transpose(0, 1)


def _project_wit_single(weight: Tensor, x_heads: Tensor) -> Tensor:
    return torch.matmul(weight.to(x_heads.dtype).unsqueeze(0), x_heads)


def _project_wit_seq(weight: Tensor, x_heads: Tensor) -> Tensor:
    batch, n_heads, seq_len, num_ch, dim = x_heads.shape
    m_ch = weight.shape[1]
    w_cast = weight.to(x_heads.dtype).unsqueeze(0).expand(batch, n_heads, m_ch, num_ch)
    x_flat = x_heads.permute(0, 1, 3, 2, 4).reshape(batch, n_heads, num_ch, seq_len * dim)
    return (
        torch.matmul(w_cast, x_flat)
        .view(batch, n_heads, m_ch, seq_len, dim)
        .permute(0, 1, 3, 2, 4)
    )


def _build_shifted_bank(x0: Tensor, max_offset: int) -> Tensor:
    seq_len = x0.shape[1]
    slices = [x0]
    for offset in range(1, max_offset + 1):
        slices.append(x0[:, cached_shifted_index(seq_len, offset, x0.device), :, :])
    return torch.stack(slices, dim=0)


def _time_ruler_step(
    cur_pos_scalar: Tensor,
    pos_range_w: Tensor,
    mode: TimeRulerMode,
) -> Tensor:
    diff = (cur_pos_scalar.to(pos_range_w.dtype) - pos_range_w).clamp_min(0.0).view(1, 1, 1, -1)
    return torch.log1p(diff) if mode == "log" else diff


def _squared_dist_query_to_cache(q_rel: Tensor, k_cache: Tensor, k_sq: Tensor) -> Tensor:
    q_sq = (q_rel * q_rel).sum(dim=-1, keepdim=True)
    return (
        q_sq + k_sq.unsqueeze(-2) - 2.0 * torch.matmul(q_rel, k_cache.transpose(-1, -2))
    ).clamp_min(0.0)


def _exact_query_to_cache_dist_sq(q_rel: Tensor, k_cache: Tensor) -> Tensor:
    """Compute cancellation-free `||q_rel - k_cache||^2` for singleton decode queries `(B, H, 1, D)`."""
    diff = q_rel - k_cache
    return (diff * diff).sum(dim=-1).unsqueeze(-2)


def scalar_qk_squared_distances(sq_rel: Tensor, sk_rel: Tensor, sk_sq: Tensor) -> Tensor:
    """Compute non-negative separate-Q/K scalar squared distances without zeroing the diagonal."""
    if get_aro_runtime_mode() == "stage2b":
        return exact_pairwise_dist_sq(sq_rel.unsqueeze(-2), sk_rel.unsqueeze(-2)).to(sq_rel.dtype)
    return _squared_dist_query_to_cache(sq_rel, sk_rel, sk_sq)


def _witness_gate_select(
    ws: _WitnessStaticCache,
    x_wit: Tensor,
    cands_fi: tuple[Tensor, Tensor],
    mins_fi: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    p_fwd, p_inv = cands_fi
    min_f, min_i = mins_fi
    bsz, n_q = x_wit.shape[:2]
    d2_null = ws.null_d2.view(1, 1, 1).expand(bsz, 1, n_q)
    gate_w = alg_gap_weights(
        torch.cat([min_f, min_i, d2_null], dim=1).transpose(1, 2),
        ws.beta_gate,
        log2_power=ws.wit.cfg.gate_log2_power,
    )
    cands = torch.cat([p_fwd, p_inv, x_wit.unsqueeze(1)], dim=1)
    x_next = (gate_w.transpose(1, 2).to(x_wit.dtype).unsqueeze(-1).unsqueeze(-1) * cands).sum(dim=1)
    return x_next, (1.0 - gate_w[:, :, -1]).clamp(0.0, 1.0)


def _witness_hop_weights(
    ws: _WitnessStaticCache,
    d2_pair: tuple[Tensor, Tensor],
    valid_past: Tensor,
    pos0_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    d2_fwd, d2_inv = d2_pair
    p_log2 = ws.wit.cfg.attn_log2_power
    a_fwd, mf_raw = alg_gap_weights_and_min(
        d2_fwd, ws.beta_match, log2_power=p_log2, mask=valid_past, assume_nonempty_rows=True
    )
    a_inv, mi_raw = alg_gap_weights_and_min(
        d2_inv, ws.beta_match, log2_power=p_log2, mask=valid_past, assume_nonempty_rows=True
    )
    return (
        a_fwd,
        a_inv,
        torch.where(pos0_mask, 1e4, mf_raw.squeeze(-1)),
        torch.where(pos0_mask, 1e4, mi_raw.squeeze(-1)),
    )


def _project_uv_flat(
    attn: MetricGapAttention,
    w_uv: Tensor,
    x_rel: Tensor,
) -> tuple[Tensor, Tensor]:
    bsz, seq_len, _, dim = x_rel.shape
    uv = apply_channel_matrix(w_uv, x_rel)
    m_tot = attn.n_metric_heads * attn.metric_head_ch
    u = (
        uv[:, :, :m_tot]
        .view(bsz, seq_len, attn.n_metric_heads, attn.metric_head_ch, dim)
        .permute(0, 2, 1, 3, 4)
    )
    v_flat = (
        uv[:, :, m_tot:]
        .view(bsz, seq_len, attn.n_heads, attn.head_ch, dim)
        .permute(0, 2, 1, 3, 4)
        .flatten(-2)
    )
    return u, v_flat


def _update_scalar_attn(
    sc_st: _ScalarDecodeState,
    s: Tensor,
    alpha_and_d: tuple[Tensor, Tensor, Tensor],
    n_heads: int,
) -> Tensor:
    alpha, d_hat, d2_hat = alpha_and_d
    bsz, seq_len = s.shape[0], s.shape[1]
    sc = sc_st.static
    sv_src = sc_st.sv_cache[:, :, :seq_len] if alpha.shape[-1] == seq_len else sc_st.sv_cache
    s_agg = (
        torch.matmul(alpha.to(sv_src.dtype), sv_src)
        .permute(0, 2, 1, 3)
        .reshape(bsz, seq_len, n_heads * sc.s_head_dim)
    )
    mean_d = (alpha * d_hat).sum(dim=-1).permute(0, 2, 1).to(s.dtype)
    mean_d2 = (alpha * d2_hat).sum(dim=-1).permute(0, 2, 1).to(s.dtype)
    s_cat = torch.cat([s_agg, mean_d, mean_d2], dim=-1)
    out = (
        scalar_projection(s_cat, sc.w_s_out.weight, bf16=True)
        if sc.bf16 else sc.w_s_out.forward(s_cat)
    )
    return torch.add(s, sc.res_alpha_s * out)


def _aggregate_attn_outputs(
    attn: MetricGapAttention,
    x_s: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    alpha_and_d: tuple[Tensor, Tensor, Tensor],
    sc_st: _ScalarDecodeState | None,
) -> tuple[Tensor, Tensor]:
    x, s = x_s
    v_self, v_src = v_pair
    alpha = alpha_and_d[0]
    bsz, seq_len, _, dim = x.shape
    agg = (
        (torch.matmul(alpha.to(v_src.dtype), v_src) - v_self)
        .view(bsz, attn.n_heads, seq_len, attn.head_ch, dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(bsz, seq_len, attn.n_heads * attn.head_ch, dim)
    )
    x_out = x + attn.res_alpha_vec.to(x.dtype) * apply_channel_matrix(attn.w_out, agg)
    s_out = s if sc_st is None else _update_scalar_attn(sc_st, s, alpha_and_d, attn.n_heads)
    return x_out, s_out


def _alloc_layer_state(
    layer: AROLayer,
    l_stat: _LayerStaticCache,
    shape_info: tuple[int, int, int],
    dtypes: tuple[torch.dtype, torch.dtype],
) -> _LayerDecodeState:
    batch_size, capacity, spatial_dim = shape_info
    model_dtype, work_dtype = dtypes
    attn = layer.attn
    dev = l_stat.w_uv.device
    bipolar_st = (
        _BipolarDecodeState(
            static=l_stat.bipolar,
            u_role_proj=torch.zeros(
                (batch_size, attn.n_metric_heads, capacity), device=dev, dtype=work_dtype
            ),
        )
        if l_stat.bipolar is not None
        else None
    )
    scalar_st = (
        _ScalarDecodeState(
            static=l_stat.scalar,
            sm_anchor=torch.zeros(
                (batch_size, attn.n_heads, 1, l_stat.scalar.s_metric_head_dim),
                device=dev,
                dtype=work_dtype,
            ),
            sm_cache=torch.zeros(
                (batch_size, attn.n_heads, capacity, l_stat.scalar.s_metric_head_dim),
                device=dev,
                dtype=work_dtype,
            ),
            sm_sq_cache=torch.zeros(
                (batch_size, attn.n_heads, capacity), device=dev, dtype=work_dtype
            ),
            sv_cache=torch.zeros(
                (batch_size, attn.n_heads, capacity, l_stat.scalar.s_head_dim),
                device=dev,
                dtype=model_dtype,
            ),
        )
        if l_stat.scalar is not None
        else None
    )
    local_ctx_st = (
        _LocalCtxDecodeState(
            static=l_stat.local_ctx,
            z_hist=torch.zeros(
                (batch_size, attn.n_heads, 3, l_stat.local_ctx.ctx_dim),
                device=dev,
                dtype=model_dtype,
            ),
            k_ctx_cache=torch.zeros(
                (batch_size, attn.n_heads, capacity, l_stat.local_ctx.ctx_dim),
                device=dev,
                dtype=work_dtype,
            ),
        )
        if l_stat.local_ctx is not None
        else None
    )
    return _LayerDecodeState(
        x0_anchor=torch.zeros(
            (batch_size, 1, attn.num_ch, spatial_dim), device=dev, dtype=model_dtype
        ),
        u_cache=torch.zeros(
            (batch_size, attn.n_metric_heads, capacity, attn.metric_head_ch * spatial_dim),
            device=dev,
            dtype=work_dtype,
        ),
        u_sq_cache=torch.zeros(
            (batch_size, attn.n_metric_heads, capacity), device=dev, dtype=work_dtype
        ),
        v_cache=torch.zeros(
            (batch_size, attn.n_heads, capacity, attn.head_ch * spatial_dim),
            device=dev,
            dtype=model_dtype,
        ),
        prefix_d2_sum=torch.zeros(
            (batch_size, attn.n_metric_heads), device=dev, dtype=work_dtype
        ),
        ffn_centroid_sum=torch.zeros((batch_size, 1, 1, spatial_dim), device=dev, dtype=model_dtype),
        bipolar=bipolar_st,
        scalar=scalar_st,
        local_ctx=local_ctx_st,
    )


def _alloc_witness_state(
    ws: _WitnessStaticCache,
    shape_info: tuple[int, int, int],
    dtypes: tuple[torch.dtype, torch.dtype],
) -> _WitnessDecodeState:
    batch_size, capacity, spatial_dim = shape_info
    model_dtype, work_dtype = dtypes
    wcfg = ws.wit.cfg
    dev = ws.anc_w.device
    mn = wcfg.match_channels * spatial_dim
    n_h = wcfg.n_heads
    return _WitnessDecodeState(
        static=ws,
        x0_hist=torch.zeros(
            (batch_size, capacity, wcfg.num_channels, spatial_dim), device=dev, dtype=model_dtype
        ),
        a_ent_anchor=torch.zeros((batch_size, n_h, 1, mn), device=dev, dtype=work_dtype),
        a_ent_cache=torch.zeros((batch_size, n_h, capacity, mn), device=dev, dtype=work_dtype),
        a_ent_sq=torch.zeros((batch_size, n_h, capacity), device=dev, dtype=work_dtype),
        b_ent_anchor=torch.zeros((batch_size, n_h, 1, mn), device=dev, dtype=work_dtype),
        b_ent_cache=torch.zeros((batch_size, n_h, capacity, mn), device=dev, dtype=work_dtype),
        b_ent_sq=torch.zeros((batch_size, n_h, capacity), device=dev, dtype=work_dtype),
        c_rel_anchor=torch.zeros((batch_size, n_h, 1, mn), device=dev, dtype=work_dtype),
        c_rel_cache=torch.zeros((batch_size, n_h, capacity, mn), device=dev, dtype=work_dtype),
        c_rel_sq=torch.zeros((batch_size, n_h, capacity), device=dev, dtype=work_dtype),
        r_wit_cache=torch.zeros(
            (batch_size, n_h, capacity, wcfg.num_channels * spatial_dim),
            device=dev,
            dtype=model_dtype,
        ),
    )


class StaticInferenceSession:
    """Immutable eval-mode inference session with selected-row readout and exact `O(t)` decoding."""

    model: _FlatAROModelProto
    work_dtype: torch.dtype
    model_dtype: torch.dtype
    emb: Tensor
    frame: EmergentSpatialFrame
    readout_centered_flat: Tensor
    readout_sq_norms: Tensor
    roles: Tensor | None
    init_scalar_table: Tensor | None
    layer_static: tuple[_LayerStaticCache, ...]
    readout_scalar: _ReadoutScalarStatic | None
    readout_gamma: Tensor
    witness_static: _WitnessStaticCache | None
    _use_exact_witness: bool
    _compiled_layers: tuple[Callable[..., tuple[Tensor, Tensor | None]], ...] | None
    _compiled_decode_fn: Callable[[Tensor, Tensor, IncrementalDecodeState], Tensor] | None

    @torch.inference_mode()
    def __init__(self, model: _FlatAROModelProto, *, disable_witness: bool = False) -> None:
        """Freeze static vocabulary, spatial-frame, readout, and per-layer constants for `model`."""
        if any(
            (
                model.recursive_branch is not None,
                model.cfg.use_gram_ffn,
                model.cfg.witness_memory_mode != "unordered",
            )
        ):
            raise ValueError(
                "StaticInferenceSession supports flat AROLanguageModel with standard FFN "
                + "and unordered witness"
            )
        self.model = model
        self._use_exact_witness = get_aro_runtime_mode() == "stage2b"
        self.emb = model.token_emb.detach()
        self.model_dtype = self.emb.dtype
        self.work_dtype = work_float_dtype(self.model_dtype)
        needs_axes = model.cfg.use_bipolar_roles or (
            model.cfg.scalar_dim > 0 and model.cfg.use_spatial_frame
        )
        self.frame = build_emergent_spatial_frame(
            self.emb,
            model.frame_contrasts,
            compute_axes=needs_axes,
            frame_method=model.cfg.emergent_frame_method,
        )
        if model.output_emb is None:
            self.readout_centered_flat = self.frame.vocab_centered_flat
            self.readout_sq_norms = self.frame.vocab_sq_norms
        else:
            e_out_w = (
                model.output_emb.detach().to(self.work_dtype)
                - self.frame.vocab_centroid.to(self.work_dtype)
            ).flatten(-2)
            self.readout_centered_flat = e_out_w
            self.readout_sq_norms = (e_out_w * e_out_w).sum(dim=-1)
        self.roles = (
            frame_role_axes(self.frame, model.cfg.num_channels)
            if model.cfg.use_bipolar_roles
            else None
        )
        self.init_scalar_table = _precompute_scalar_table(model, self.emb, self.frame)
        self.layer_static = tuple(
            _prepare_layer_static(layer, self.frame, self.roles, self.work_dtype, self.model_dtype)
            for layer in model.aro_layers
        )
        self.readout_scalar = _prepare_readout_scalar_static(model, self.frame, self.model_dtype)
        raw_g = model.log_gamma.detach().to(self.work_dtype)
        self.readout_gamma = (
            alg_positive(raw_g)
            if model.cfg.readout_mode in {"alg_gap", "alg_exp"}
            else torch.exp(raw_g.clamp(-2.0, 4.5))
        )
        self.witness_static = (
            _prepare_witness_static(
                model.witness_layer,
                model.witness_blend_raw,
                self.frame,
                self.work_dtype,
                self.model_dtype,
            )
            if (
                not disable_witness
                and model.witness_layer is not None
                and model.witness_blend_raw is not None
            )
            else None
        )
        self._compiled_layers = None
        self._compiled_decode_fn = None

    def compile_backbone_for_eval(self) -> None:
        """Compile each backbone layer independently for fast long-context evaluation."""
        self._compiled_layers = tuple(
            cast("Callable[..., tuple[Tensor, Tensor | None]]", torch.compile(layer.forward))
            for layer in self.model.aro_layers
        )

    def compile_decode_step(self) -> None:
        """Compile the fixed-capacity static-shape `O(t)` incremental decode step."""
        self._compiled_decode_fn = cast(
            "Callable[[Tensor, Tensor, IncrementalDecodeState], Tensor]",
            torch.compile(self._decode_step_core, fullgraph=True, dynamic=False),
        )

    def _run_backbone_full(self, token_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x0 = self.emb[token_ids]
        s_opt: Tensor | None = (
            self.init_scalar_table[token_ids] if self.init_scalar_table is not None else None
        )
        x = x0
        layer_fns = (
            self._compiled_layers
            if self._compiled_layers is not None
            else tuple(layer.forward for layer in self.model.aro_layers)
        )
        for layer_fn, cache in zip(layer_fns, self.layer_static, strict=True):
            x, s_opt = layer_fn(
                x, s_opt, ref_scale=self.frame.vocab_scale, frame_axes=self.roles,
                packed_scalar=None if cache.scalar is None else cache.scalar.w_s_mv,
            )
        return x0, x, (x0.new_empty((0,)) if s_opt is None else s_opt)

    def _readout_selected(self, x_sel: Tensor, mu_sel: Tensor, s_sel: Tensor) -> Tensor:
        batch, n_sel, num_ch, dim = x_sel.shape
        rel = x_sel - mu_sel
        frame_disp: Tensor | None = None
        rs = self.readout_scalar
        if rs is not None:
            s_n = rs.s_norm.forward(s_sel)
            raw_g = rs.s_gate.forward(s_n)
            act_g = alg_tanh(raw_g) if rs.use_algebraic else torch.tanh(raw_g)
            rel = torch.mul(rel, (1.0 + act_g).to(x_sel.dtype).unsqueeze(-1))
            if rs.frame_disp is not None:
                frame_dim = self.model.cfg.resolved_frame_dim
                coords = (
                    rs.frame_disp.s_to_coords.forward(s_n)
                    .to(x_sel.dtype)
                    .view(batch, n_sel, num_ch, frame_dim)
                )
                frame_disp = torch.matmul(coords, rs.frame_disp.frame_disp_mat)
        loc = torch.matmul(
            self.model.readout.w_loc.to(x_sel.dtype),
            rel.reshape(batch * n_sel, num_ch, dim),
        ).reshape(batch, n_sel, num_ch, dim)
        if frame_disp is not None:
            return self.frame.vocab_centroid.to(x_sel.dtype) + loc + frame_disp
        return mu_sel + loc

    @staticmethod
    def _witness_tail_hop_step(
        ws: _WitnessStaticCache,
        q_pts: Tensor,
        bank_mats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
        masks: tuple[Tensor, Tensor, Tensor],
        *,
        use_exact_witness: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        a_ent, b_ent, d2_rel_fwd, d2_rel_inv, r_wit = bank_mats
        q_ent = _project_wit_seq(ws.wit.w_ent, q_pts)
        dist_fn = exact_pairwise_dist_sq if use_exact_witness else pairwise_point_dist_sq
        a_fwd, a_inv, min_f, min_i = _witness_hop_weights(
            ws,
            (
                safe_div(dist_fn(q_ent, a_ent) + d2_rel_fwd, ws.norm_sq) + masks[2],
                safe_div(dist_fn(q_ent, b_ent) + d2_rel_inv, ws.norm_sq) + masks[2],
            ),
            masks[0],
            masks[1],
        )
        p_fwd = q_pts + torch.matmul(a_fwd.to(r_wit.dtype), r_wit).view_as(q_pts)
        p_inv = q_pts - torch.matmul(a_inv.to(r_wit.dtype), r_wit).view_as(q_pts)
        return p_fwd, p_inv, min_f, min_i

    def _witness_tail_hops(
        self,
        ws: _WitnessStaticCache,
        x0_tail: Tensor,
        q0_tail: Tensor,
        bank_mats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
        masks: tuple[Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        x_wit = x0_tail
        match_conf = torch.zeros(x0_tail.shape[:2], device=x0_tail.device, dtype=self.work_dtype)
        for hop_idx in range(self.model.cfg.witness_hops):
            q_pts = (
                q0_tail
                if hop_idx == 0
                else x_wit.unsqueeze(1).expand(-1, ws.wit.cfg.n_heads, -1, -1, -1)
            )
            p_fwd, p_inv, min_f, min_i = self._witness_tail_hop_step(
                ws, q_pts, bank_mats, masks, use_exact_witness=self._use_exact_witness
            )
            x_wit, hop_conf = _witness_gate_select(ws, x_wit, (p_fwd, p_inv), (min_f, min_i))
            match_conf = torch.maximum(match_conf, hop_conf)
        return x_wit, match_conf

    def _witness_tail_masks(
        self,
        ws: _WitnessStaticCache,
        tail_start: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor]:
        n_tail = seq_len - tail_start
        q_pos = torch.arange(tail_start, seq_len, device=device, dtype=torch.long)
        k_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        valid_past = ((k_pos < q_pos.unsqueeze(1)) | ((q_pos.unsqueeze(1) == 0) & (k_pos == 0))).view(
            1, 1, n_tail, seq_len
        )
        pos0_mask = (q_pos == 0).view(1, 1, n_tail)
        rec_tie = (
            ws.recency_coeff
            * (q_pos.to(self.work_dtype).unsqueeze(1) - k_pos.to(self.work_dtype)).clamp_min(0.0)
        ).view(1, 1, n_tail, seq_len)
        return valid_past, pos0_mask, rec_tie

    def _witness_selected_tail(self, pred_tail: Tensor, x0: Tensor, tail_start: int) -> Tensor:
        ws = self.witness_static
        if ws is None:
            return pred_tail
        k_w = ws.wit.cfg.local_window
        bank = _build_shifted_bank(x0, k_w)
        a_pts = _bary_seq(bank[1 : 1 + k_w], ws.anc_w)
        b_pts = x0.unsqueeze(1).expand_as(a_pts)
        bank_tail = bank[:, :, tail_start:]
        mu_e = self.frame.vocab_centroid.to(x0.dtype).view(1, 1, 1, x0.shape[2], x0.shape[3])
        c_rel = _project_wit_seq(ws.wit.w_rel_key, _bary_seq(bank[: k_w + 1], ws.rel_w) - mu_e)
        r_fwd, r_inv = _project_wit_seq(
            ws.w_rel_both, _bary_seq(bank_tail[: k_w + 1], ws.q_rel_w) - mu_e
        ).chunk(2, dim=3)
        dist_fn = exact_pairwise_dist_sq if self._use_exact_witness else pairwise_point_dist_sq
        x_wit, match_conf = self._witness_tail_hops(
            ws,
            x0[:, tail_start:],
            _bary_seq(bank_tail[: k_w + 1], ws.q_ent_w),
            (
                _project_wit_seq(ws.wit.w_ent, a_pts),
                _project_wit_seq(ws.wit.w_ent, b_pts),
                dist_fn(r_fwd, c_rel),
                dist_fn(r_inv, c_rel),
                (b_pts - a_pts).flatten(-2),
            ),
            self._witness_tail_masks(ws, tail_start, x0.shape[1], x0.device),
        )
        alpha_w = (ws.blend * match_conf).to(pred_tail.dtype).unsqueeze(-1).unsqueeze(-1)
        return (1.0 - alpha_w) * pred_tail + alpha_w * x_wit

    def _d2_hat_from_points(self, pred_pts: Tensor) -> Tensor:
        p_w = (
            pred_pts.to(self.work_dtype) - self.frame.vocab_centroid.to(self.work_dtype)
        ).flatten(-2)
        vocab_t = self.readout_centered_flat.transpose(0, 1)
        if p_w.shape[0] * p_w.shape[1] < 4:
            # Force matrix-shaped GEMM dispatch (M >= 4) so singleton/small-batch tails match eager BLAS.
            flat = p_w.reshape(-1, p_w.shape[-1])
            n_rows = int(flat.shape[0])
            pad = flat[:1].expand(4 - n_rows, -1)
            dot = torch.matmul(torch.cat([flat, pad], dim=0), vocab_t)[:n_rows].view(
                p_w.shape[0], p_w.shape[1], -1
            )
        else:
            dot = torch.matmul(p_w, vocab_t)
        p_sq = (p_w * p_w).sum(dim=-1, keepdim=True)
        e_sq = self.readout_sq_norms.view(1, 1, -1)
        dist_sq = (p_sq + e_sq - 2.0 * dot).clamp_min(0.0)
        d2_hat = safe_div(dist_sq, self.frame.vocab_scale_sq)
        lam = self.model.cfg.readout_norm_bias_lambda
        if abs(lam) > 0.0:
            d2_hat = torch.sub(d2_hat, lam * safe_div(e_sq, self.frame.vocab_scale_sq))
        return d2_hat

    def _probs_from_points(self, pred_pts: Tensor) -> Tensor:
        d2_hat = self._d2_hat_from_points(pred_pts)
        if self.model.cfg.readout_mode == "alg_gap":
            return alg_gap_weights(
                d2_hat, self.readout_gamma, log2_power=self.model.cfg.readout_log2_power
            )
        return fn.softmax(-self.readout_gamma * d2_hat, dim=-1)

    def _log_probs_from_points(self, pred_pts: Tensor) -> Tensor:
        d2_hat = self._d2_hat_from_points(pred_pts)
        if self.model.cfg.readout_mode == "alg_gap":
            return alg_gap_log_probs(
                d2_hat, self.readout_gamma, log2_power=self.model.cfg.readout_log2_power
            )
        return fn.log_softmax(-self.readout_gamma * d2_hat, dim=-1)

    def _unblended_tail(self, token_ids: Tensor, n_tail: int) -> tuple[Tensor, Tensor, int, int]:
        """Keep the small-batch GEMM padding through witness evaluation."""
        seq_len = int(token_ids.shape[1])
        eff_tail = min(seq_len, max(1, n_tail))
        compute_tail = (
            min(seq_len, max(4, eff_tail))
            if int(token_ids.shape[0]) * eff_tail < 4
            else eff_tail
        )
        tail_start = seq_len - compute_tail
        x0, x, s = self._run_backbone_full(token_ids)
        mu_tail = causal_or_global_centroid(x, causal=True)[:, tail_start:]
        s_tail = s[:, tail_start:] if self.readout_scalar is not None else s
        pred_tail = self._readout_selected(x[:, tail_start:], mu_tail, s_tail)
        return pred_tail, x0, tail_start, eff_tail

    @torch.inference_mode()
    def forward_tail_points(self, token_ids: Tensor, *, n_tail: int) -> Tensor:
        """Compute predicted points `(B, n_tail, C, N)` scoring only the last `n_tail` positions."""
        pred, x0, start, count = self._unblended_tail(token_ids, n_tail)
        return self._witness_selected_tail(pred, x0, start)[:, -count:]

    @torch.inference_mode()
    def forward_tail_log_probs_paired(
        self, token_ids: Tensor, *, n_tail: int = 1
    ) -> tuple[Tensor, Tensor]:
        """Return (witness ON, witness OFF) log probabilities from one backbone pass."""
        if self.witness_static is None:
            raise ValueError("Paired evaluation requires a witness-enabled session")
        pred, x0, start, count = self._unblended_tail(token_ids, n_tail)
        off = self._log_probs_from_points(pred[:, -count:])
        blended = self._witness_selected_tail(pred, x0, start)
        return self._log_probs_from_points(blended[:, -count:]), off

    @torch.inference_mode()
    def forward_tail_probs(self, token_ids: Tensor, *, n_tail: int = 1) -> Tensor:
        """Compute normalized next-token probabilities `(B, n_tail, V)` (zero `exp`/`log` in pure mode)."""
        return self._probs_from_points(self.forward_tail_points(token_ids, n_tail=n_tail))

    @torch.inference_mode()
    def forward_tail_log_probs(self, token_ids: Tensor, *, n_tail: int = 1) -> Tensor:
        """Compute normalized next-token log-probabilities `(B, n_tail, V)` for fast evaluation."""
        return self._log_probs_from_points(self.forward_tail_points(token_ids, n_tail=n_tail))

    # --- Stage III: Vectorized parallel prefill + fixed-capacity O(t) incremental decode ---

    def _alloc_decode_state(self, batch_size: int, capacity: int) -> IncrementalDecodeState:
        dev = self.emb.device
        shape_info = (batch_size, capacity, self.model.cfg.spatial_dim)
        dtypes = (self.model_dtype, self.work_dtype)
        layers_st = [
            _alloc_layer_state(layer, l_stat, shape_info, dtypes)
            for layer, l_stat in zip(self.model.aro_layers, self.layer_static, strict=True)
        ]
        wit_st = (
            _alloc_witness_state(self.witness_static, shape_info, dtypes)
            if self.witness_static is not None
            else None
        )
        pos_range = torch.arange(capacity, device=dev, dtype=torch.long)
        return IncrementalDecodeState(
            cur_len=0,
            capacity=capacity,
            pos_range=pos_range,
            pos_range_w=pos_range.to(self.work_dtype),
            cur_pos_buf=torch.zeros((1,), device=dev, dtype=torch.long),
            tok_buf=torch.zeros((batch_size, 1), device=dev, dtype=torch.long),
            layers=layers_st,
            readout_centroid_sum=torch.zeros(
                (batch_size, 1, 1, self.model.cfg.spatial_dim), device=dev, dtype=self.model_dtype
            ),
            witness=wit_st,
        )

    def allocate_decode_state(self, batch_size: int, capacity: int) -> IncrementalDecodeState:
        """Allocate a reusable fixed-capacity `IncrementalDecodeState` with fixed buffer addresses."""
        return self._alloc_decode_state(batch_size, capacity)

    @staticmethod
    def _prefill_midpoint(
        attn: MetricGapAttention,
        l_stat: _LayerStaticCache,
        u_and_scale: tuple[Tensor, Tensor, Tensor, Tensor],
        beta_refine: Tensor,
    ) -> tuple[Tensor, Tensor]:
        u, d_scale, phi, alpha_step1 = u_and_scale
        if l_stat.bipolar is not None:
            u_heads = u.repeat_interleave(2, dim=1)
            q_poles = u_heads + l_stat.bipolar.r_signed.to(u.dtype)
        else:
            u_heads = u
            q_poles = u
        u_flat = u_heads.flatten(-2)
        u_bary = torch.matmul(alpha_step1.to(u_flat.dtype), u_flat).view_as(u_heads)
        eta = attn.cfg.midpoint_eta
        m1 = (1.0 - eta) * q_poles + eta * u_bary
        d2_sem_2 = pairwise_point_dist_sq(m1, u_heads)
        d2_hat_2 = safe_div(
            d2_sem_2 + time_ruler_dist_sq(l_stat.gamma_t, d_scale, phi, l_stat.tau_t),
            d_scale * d_scale,
        )
        alg_s = cast("_AlgKernelStatic", l_stat.alg)
        alpha_2 = _alg_or_softmax_weights(
            d2_hat_2,
            beta_refine,
            alg_s,
            cached_causal_mask(u.shape[2], u.device),
        )
        return d2_hat_2, alpha_2

    def _prefill_attn_weights(
        self,
        attn: MetricGapAttention,
        l_stat: _LayerStaticCache,
        d2_hat: Tensor,
        u_scale_phi: tuple[Tensor, Tensor, Tensor],
        *,
        compat_penalty: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        causal_mask = cached_causal_mask(d2_hat.shape[-1], d2_hat.device)
        if l_stat.alg is not None:
            alpha = _alg_or_softmax_weights(
                d2_hat,
                l_stat.alg.beta_attn,
                l_stat.alg,
                causal_mask,
            )
            if l_stat.alg.beta_refine is not None:
                u, d_scale, phi = u_scale_phi
                d2_hat, alpha = self._prefill_midpoint(
                    attn, l_stat, (u, d_scale, phi, alpha), l_stat.alg.beta_refine
                )
            if (
                compat_penalty is not None
                and l_stat.local_ctx is not None
                and l_stat.local_ctx.mode == "multiplicative"
            ):
                w_mod = alpha * torch.reciprocal(1.0 + compat_penalty)
                alpha = safe_div(w_mod, w_mod.sum(dim=-1, keepdim=True))
            d_hat = safe_sqrt(d2_hat) if l_stat.scalar is not None else d2_hat
            return d2_hat, d_hat, alpha
        d_hat = safe_sqrt(d2_hat)
        scores = attn.radial_kernel.forward(d_hat).masked_fill(~causal_mask, float("-inf"))
        return d2_hat, d_hat, fn.softmax(scores, dim=-1)

    def _prefill_scalar_sep_qk(
        self,
        sc_st: _ScalarDecodeState,
        proj: Tensor,
        shape_hd: tuple[int, int, int, int],
        m_total: int,
    ) -> Tensor:
        bsz, seq_len, n_heads, _ = shape_hd
        sc = sc_st.static
        sq_raw = _scalar_metric_heads(proj[:, :, :m_total], shape_hd, self.work_dtype)
        sk_raw = _scalar_metric_heads(proj[:, :, m_total : 2 * m_total], shape_hd, self.work_dtype)
        if sc.qk_rmsnorm:
            sq_raw = _rms_norm_work(sq_raw)
            sk_raw = _rms_norm_work(sk_raw)
        sc_st.sv_cache[:, :, :seq_len] = proj[:, :, 2 * m_total :].view(
            bsz, seq_len, n_heads, sc.s_head_dim
        ).permute(0, 2, 1, 3)
        if sc.metric_mode == "neg_two_dot":
            sc_st.sm_cache[:, :, :seq_len] = sk_raw
            return -2.0 * torch.matmul(sq_raw, sk_raw.transpose(-1, -2))
        _ = sc_st.sm_anchor.copy_(sk_raw[:, :, :1])
        sq_rel = sq_raw - sc_st.sm_anchor
        sk_rel = sk_raw - sc_st.sm_anchor
        sk_sq = (sk_rel * sk_rel).sum(dim=-1)
        sc_st.sm_cache[:, :, :seq_len] = sk_rel
        sc_st.sm_sq_cache[:, :, :seq_len] = sk_sq
        return scalar_qk_squared_distances(sq_rel, sk_rel, sk_sq)

    def _prefill_scalar_fuse(
        self,
        sc_st: _ScalarDecodeState,
        s_normed: Tensor,
        d2_hat: Tensor,
        n_heads: int,
    ) -> Tensor:
        bsz, seq_len, _ = s_normed.shape
        sc = sc_st.static
        m_total = n_heads * sc.s_metric_head_dim
        shape_hd = (bsz, seq_len, n_heads, sc.s_metric_head_dim)
        proj = scalar_projection(s_normed, sc.w_s_mv, bf16=sc.bf16 and sc.separate_qk)
        if sc.separate_qk:
            return d2_hat + sc.lam_s_scale * self._prefill_scalar_sep_qk(
                sc_st, proj, shape_hd, m_total
            )
        sm_raw = _scalar_metric_heads(proj[:, :, :m_total], shape_hd, self.work_dtype)
        if sc.qk_rmsnorm:
            sm_raw = _rms_norm_work(sm_raw)
        sc_st.sv_cache[:, :, :seq_len] = proj[:, :, m_total:].view(
            bsz, seq_len, n_heads, sc.s_head_dim
        ).permute(0, 2, 1, 3)
        if sc.metric_mode == "neg_two_dot":
            sc_st.sm_cache[:, :, :seq_len] = sm_raw
            d2_s = -2.0 * torch.matmul(sm_raw, sm_raw.transpose(-1, -2))
            return d2_hat + sc.lam_s_scale * d2_s
        _ = sc_st.sm_anchor.copy_(sm_raw[:, :, :1])
        sm_rel = sm_raw - sc_st.sm_anchor
        sm_sq = (sm_rel * sm_rel).sum(dim=-1)
        sc_st.sm_cache[:, :, :seq_len] = sm_rel
        sc_st.sm_sq_cache[:, :, :seq_len] = sm_sq
        d2_s = (
            sm_sq.unsqueeze(-1)
            + sm_sq.unsqueeze(-2)
            - 2.0 * torch.matmul(sm_rel, sm_rel.transpose(-1, -2))
        ).clamp_min(0.0).masked_fill(cached_eye_bool(seq_len, s_normed.device), 0.0)
        return d2_hat + sc.lam_s_scale * d2_s

    def _prefill_local_ctx(
        self,
        lc_st: _LocalCtxDecodeState,
        s_normed: Tensor,
        n_heads: int,
    ) -> Tensor:
        bsz, seq_len, _ = s_normed.shape
        lc = lc_st.static
        z = (
            fn.linear(s_normed, lc.w_compress)
            .view(bsz, seq_len, n_heads, lc.ctx_dim)
            .permute(0, 2, 1, 3)
        )
        z_pad = fn.pad(z, (0, 0, 3, 0))
        _ = lc_st.z_hist.copy_(
            torch.stack(
                [z_pad[:, :, seq_len + 2], z_pad[:, :, seq_len + 1], z_pad[:, :, seq_len]], dim=2
            )
        )
        z_q_cat = torch.cat(
            [
                z_pad[:, :, 3 : seq_len + 3],
                z_pad[:, :, 2 : seq_len + 2],
                z_pad[:, :, 1 : seq_len + 1],
            ],
            dim=-1,
        )
        z_k_cat = torch.cat(
            [
                z_pad[:, :, 2 : seq_len + 2],
                z_pad[:, :, 1 : seq_len + 1],
                z_pad[:, :, 0:seq_len],
            ],
            dim=-1,
        )
        q_ctx = torch.matmul(z_q_cat, lc.w_q_mix_t)
        k_ctx = torch.matmul(z_k_cat, lc.w_k_mix_t)
        lc_st.k_ctx_cache[:, :, :seq_len] = k_ctx.to(self.work_dtype)
        d2_ctx = (
            exact_pairwise_dist_sq(q_ctx.unsqueeze(-2), k_ctx.unsqueeze(-2)).to(self.work_dtype)
            / float(lc.ctx_dim)
        )
        r_mat = cached_distant_compat_ramp(seq_len, lc.ramp_scale, s_normed.device, self.work_dtype)
        return lc.lam_h * r_mat * d2_ctx

    def _prefill_sem_dist(
        self,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        u: Tensor,
        n_heads: int,
    ) -> tuple[Tensor, Tensor]:
        bsz, _, seq_len = u.shape[:3]
        u_flat_w = u.flatten(-2).to(self.work_dtype)
        u_sq = (u_flat_w * u_flat_w).sum(dim=-1)
        l_st.u_cache[:, :, :seq_len] = u_flat_w
        l_st.u_sq_cache[:, :, :seq_len] = u_sq
        d2_un = (
            u_sq.unsqueeze(-1)
            + u_sq.unsqueeze(-2)
            - 2.0 * torch.matmul(u_flat_w, u_flat_w.transpose(-1, -2))
        ).clamp_min(0.0).masked_fill(cached_eye_bool(seq_len, u.device), 0.0)
        prefix_cum = d2_un.cumsum(dim=-2).cumsum(dim=-1).diagonal(dim1=-2, dim2=-1)
        _ = l_st.prefix_d2_sum.copy_(prefix_cum[:, :, -1])
        counts = cached_arange_1(seq_len, u.device, self.work_dtype)
        d_scale_m = safe_sqrt((prefix_cum / (counts * counts)).unsqueeze(-1) + l_stat.head_ref_d2)
        if l_st.bipolar is None:
            return d2_un, d_scale_m
        bp = l_st.bipolar.static
        proj = (u.to(self.work_dtype) * bp.r_pos).sum(dim=(-2, -1))
        l_st.bipolar.u_role_proj[:, :, :seq_len] = proj
        shift = 2.0 * (proj.unsqueeze(-1) - proj.unsqueeze(-2))
        base = d2_un + bp.r_sq
        d2_sem = torch.stack(
            [(base + shift).clamp_min(0.0), (base - shift).clamp_min(0.0)], dim=-3
        ).reshape(bsz, n_heads, seq_len, seq_len)
        return d2_sem, d_scale_m.repeat_interleave(2, dim=1)

    def _prefill_attention_layer(
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x: Tensor,
        s: Tensor,
    ) -> tuple[Tensor, Tensor]:
        attn = layer.attn
        seq_len = x.shape[1]
        _ = l_st.x0_anchor.copy_(x[:, :1])
        u, v_flat = _project_uv_flat(attn, l_stat.w_uv, x - l_st.x0_anchor)
        l_st.v_cache[:, :, :seq_len] = v_flat
        d2_sem, d_scale = self._prefill_sem_dist(l_stat, l_st, u, attn.n_heads)
        phi = time_ruler_matrix(
            seq_len, mode=attn.cfg.time_ruler_mode, device=x.device, dtype=self.work_dtype
        ).view(1, 1, seq_len, seq_len)
        d2_hat = safe_div(
            d2_sem + time_ruler_dist_sq(l_stat.gamma_t, d_scale, phi, l_stat.tau_t),
            d_scale * d_scale,
        )
        compat_penalty: Tensor | None = None
        if l_st.scalar is not None:
            s_normed = l_st.scalar.static.s_norm.forward(s)
            d2_hat = self._prefill_scalar_fuse(l_st.scalar, s_normed, d2_hat, attn.n_heads)
            if l_st.local_ctx is not None:
                compat_penalty = self._prefill_local_ctx(l_st.local_ctx, s_normed, attn.n_heads)
                if l_st.local_ctx.static.mode == "additive":
                    d2_hat = torch.add(d2_hat, compat_penalty)
        d2_hat, d_hat, alpha = self._prefill_attn_weights(
            attn, l_stat, d2_hat, (u, d_scale, phi), compat_penalty=compat_penalty
        )
        return _aggregate_attn_outputs(
            attn, (x, s), (v_flat, v_flat), (alpha, d_hat, d2_hat), l_st.scalar
        )

    def _run_ffn_centered(
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        x: Tensor,
        vc: Tensor,
        s: Tensor,
    ) -> tuple[Tensor, Tensor]:
        ffn = cast("GeometricEquivariantBlock", layer.geom_ffn)
        u, k = apply_channel_matrix(l_stat.w_12, vc).chunk(2, dim=2)
        cos_theta, nu, nk = cosine_sim_dimless(u.to(self.work_dtype), k.to(self.work_dtype))
        g1_in = cos_theta * ffn.g1_w.to(self.work_dtype).view(1, 1, -1, 1) + ffn.g1_b.to(
            self.work_dtype
        ).view(1, 1, -1, 1)
        g2_in = cos_theta * ffn.g2_w.to(self.work_dtype).view(1, 1, -1, 1)
        s_out = s
        if ffn.scalar_branch is not None:
            s_normed, dg1, dg2 = ffn.scalar_branch.gate_offsets(s, self.work_dtype)
            g1_in = torch.add(g1_in, dg1)
            g2_in = torch.add(g2_in, dg2)
            s_out = ffn.scalar_branch.update(s, s_normed, cos_theta, nu)
        g1, g2 = (
            (alg_sigmoid(g1_in), alg_tanh(g2_in))
            if ffn.cfg.gate_mode == "algebraic"
            else (torch.sigmoid(g1_in), torch.tanh(g2_in))
        )
        z = g1.to(x.dtype) * u + (g2 * bounded_norm_ratio(nu, nk, max_ratio=4.0)).to(x.dtype) * k
        return x + ffn.res_alpha_vec.to(x.dtype) * apply_channel_matrix(ffn.w3, z), s_out

    def _prefill_ffn_layer(
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x: Tensor,
        s: Tensor,
    ) -> tuple[Tensor, Tensor]:
        cumsum = x.mean(dim=2, keepdim=True).cumsum(dim=1)
        _ = l_st.ffn_centroid_sum.copy_(cumsum[:, -1:])
        counts = cached_arange_1(x.shape[1], x.device, x.dtype).view(1, -1, 1, 1)
        return self._run_ffn_centered(layer, l_stat, x, x - cumsum / counts, s)

    def _witness_single_rel_d2(
        self,
        r_t: Tensor,
        w_st: _WitnessDecodeState,
    ) -> tuple[Tensor, Tensor]:
        ws = w_st.static
        mu_e = self.frame.vocab_centroid.to(r_t.dtype).view(1, 1, r_t.shape[2], r_t.shape[3])
        r_fwd_raw, r_inv_raw = _project_wit_single(ws.w_rel_both, r_t - mu_e).chunk(2, dim=2)
        rf_w = r_fwd_raw.flatten(-2).to(self.work_dtype).unsqueeze(2)
        ri_w = r_inv_raw.flatten(-2).to(self.work_dtype).unsqueeze(2)
        if self._use_exact_witness:
            return (
                _exact_query_to_cache_dist_sq(rf_w, w_st.c_rel_cache),
                _exact_query_to_cache_dist_sq(ri_w, w_st.c_rel_cache),
            )
        return (
            _squared_dist_query_to_cache(rf_w - w_st.c_rel_anchor, w_st.c_rel_cache, w_st.c_rel_sq),
            _squared_dist_query_to_cache(ri_w - w_st.c_rel_anchor, w_st.c_rel_cache, w_st.c_rel_sq),
        )

    def _witness_single_hop(
        self,
        q_pts: Tensor,
        w_st: _WitnessDecodeState,
        rel_d2: tuple[Tensor, Tensor],
        masks: tuple[Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ws = w_st.static
        valid_past, is_pos0, rec_tie = masks
        q_raw = _project_wit_single(ws.wit.w_ent, q_pts).flatten(-2).to(self.work_dtype).unsqueeze(2)
        if self._use_exact_witness:
            d2_qa = _exact_query_to_cache_dist_sq(q_raw, w_st.a_ent_cache)
            d2_qb = _exact_query_to_cache_dist_sq(q_raw, w_st.b_ent_cache)
        else:
            d2_qa = _squared_dist_query_to_cache(
                q_raw - w_st.a_ent_anchor, w_st.a_ent_cache, w_st.a_ent_sq
            )
            d2_qb = _squared_dist_query_to_cache(
                q_raw - w_st.b_ent_anchor, w_st.b_ent_cache, w_st.b_ent_sq
            )
        a_fwd, a_inv, min_f, min_i = _witness_hop_weights(
            ws,
            (
                safe_div(d2_qa + rel_d2[0], ws.norm_sq) + rec_tie,
                safe_div(d2_qb + rel_d2[1], ws.norm_sq) + rec_tie,
            ),
            valid_past,
            is_pos0,
        )
        shape_out = (q_pts.shape[0], ws.wit.cfg.n_heads, 1, q_pts.shape[2], q_pts.shape[3])
        return (
            q_pts.unsqueeze(2)
            + torch.matmul(a_fwd.to(w_st.r_wit_cache.dtype), w_st.r_wit_cache).view(shape_out),
            q_pts.unsqueeze(2)
            - torch.matmul(a_inv.to(w_st.r_wit_cache.dtype), w_st.r_wit_cache).view(shape_out),
            min_f,
            min_i,
        )

    def _witness_score_one_query(
        self,
        pred_t: Tensor,
        x0_t: Tensor,
        q0_r: tuple[Tensor, Tensor],
        w_st: _WitnessDecodeState,
        pos_info: tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        ws = w_st.static
        cur_pos_scalar, pos_range, pos_range_w = pos_info
        rel_d2 = self._witness_single_rel_d2(q0_r[1], w_st)
        is_pos0 = cur_pos_scalar == 0
        masks = (
            ((pos_range < cur_pos_scalar) | (is_pos0 & (pos_range == 0))).view(1, 1, 1, -1),
            is_pos0,
            (
                ws.recency_coeff * (cur_pos_scalar.to(self.work_dtype) - pos_range_w).clamp_min(0.0)
            ).view(1, 1, 1, -1),
        )
        x_wit = x0_t
        match_conf = torch.zeros((x0_t.shape[0], 1), device=x0_t.device, dtype=self.work_dtype)
        for hop_idx in range(self.model.cfg.witness_hops):
            q_pts = (
                q0_r[0]
                if hop_idx == 0
                else x_wit.squeeze(1).unsqueeze(1).expand(-1, ws.wit.cfg.n_heads, -1, -1)
            )
            hop = self._witness_single_hop(q_pts, w_st, rel_d2, masks)
            x_wit, hop_conf = _witness_gate_select(ws, x_wit, (hop[0], hop[1]), (hop[2], hop[3]))
            match_conf = torch.maximum(match_conf, hop_conf)
        alpha_w = (ws.blend * match_conf).to(pred_t.dtype).unsqueeze(-1).unsqueeze(-1)
        return (1.0 - alpha_w) * pred_t + alpha_w * x_wit

    def _prefill_witness_bank(
        self,
        x0: Tensor,
        bank: Tensor,
        w_st: _WitnessDecodeState,
    ) -> None:
        ws = w_st.static
        seq_len, num_ch, dim = x0.shape[1], x0.shape[2], x0.shape[3]
        k_w = ws.wit.cfg.local_window
        a_pts = _bary_seq(bank[1 : 1 + k_w], ws.anc_w)
        b_pts = x0.unsqueeze(1).expand_as(a_pts)
        mu_e = self.frame.vocab_centroid.to(x0.dtype).view(1, 1, 1, num_ch, dim)
        a_raw = _project_wit_seq(ws.wit.w_ent, a_pts).flatten(-2).to(self.work_dtype)
        b_raw = _project_wit_seq(ws.wit.w_ent, b_pts).flatten(-2).to(self.work_dtype)
        c_raw = (
            _project_wit_seq(ws.wit.w_rel_key, _bary_seq(bank[: k_w + 1], ws.rel_w) - mu_e)
            .flatten(-2)
            .to(self.work_dtype)
        )
        _ = w_st.a_ent_anchor.copy_(a_raw[:, :, :1])
        _ = w_st.b_ent_anchor.copy_(b_raw[:, :, :1])
        _ = w_st.c_rel_anchor.copy_(c_raw[:, :, :1])
        for raw, anc, cache, sq_c in (
            (a_raw, w_st.a_ent_anchor, w_st.a_ent_cache, w_st.a_ent_sq),
            (b_raw, w_st.b_ent_anchor, w_st.b_ent_cache, w_st.b_ent_sq),
            (c_raw, w_st.c_rel_anchor, w_st.c_rel_cache, w_st.c_rel_sq),
        ):
            stored = raw if self._use_exact_witness else raw - anc
            cache[:, :, :seq_len] = stored
            sq_c[:, :, :seq_len] = (stored * stored).sum(dim=-1)
        w_st.r_wit_cache[:, :, :seq_len] = (b_pts - a_pts).flatten(-2)

    def _prefill_witness(
        self,
        pred_last: Tensor,
        x0: Tensor,
        w_st: _WitnessDecodeState,
        state: IncrementalDecodeState,
    ) -> Tensor:
        ws = w_st.static
        seq_len = x0.shape[1]
        k_w = ws.wit.cfg.local_window
        w_st.x0_hist[:, :seq_len] = x0
        bank = _build_shifted_bank(x0, k_w)
        self._prefill_witness_bank(x0, bank, w_st)
        bank_last = bank[:, :, -1]
        q0_last = _bary_single(bank_last[: k_w + 1], ws.q_ent_w)
        r_last = _bary_single(bank_last[: k_w + 1], ws.q_rel_w)
        _ = state.cur_pos_buf.fill_(seq_len - 1)
        return self._witness_score_one_query(
            pred_last,
            x0[:, -1:],
            (q0_last, r_last),
            w_st,
            (state.cur_pos_buf[0], state.pos_range, state.pos_range_w),
        )

    def _step_midpoint(
        self,
        attn: MetricGapAttention,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        tensors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
        step: _StepMasks,
    ) -> tuple[Tensor, Tensor]:
        u_t, d_scale, phi, alpha_step1, beta_ref = tensors
        if l_stat.bipolar is not None:
            u_hist_h = l_st.u_cache.repeat_interleave(2, dim=1)
            u_sq_h = l_st.u_sq_cache.repeat_interleave(2, dim=1)
            q_pole = (
                u_t.repeat_interleave(2, dim=1).to(self.work_dtype) + l_stat.bipolar.r_signed
            ).flatten(-2)
        else:
            u_hist_h = l_st.u_cache
            u_sq_h = l_st.u_sq_cache
            q_pole = u_t.to(self.work_dtype).flatten(-2)
        eta = attn.cfg.midpoint_eta
        m1 = (1.0 - eta) * q_pole + eta * torch.matmul(alpha_step1, u_hist_h)
        d2_sem_2 = _squared_dist_query_to_cache(m1, u_hist_h, u_sq_h)
        d2_hat_2 = safe_div(
            d2_sem_2 + time_ruler_dist_sq(l_stat.gamma_t, d_scale, phi, l_stat.tau_t),
            d_scale * d_scale,
        )
        alg_s = cast("_AlgKernelStatic", l_stat.alg)
        return d2_hat_2, _alg_or_softmax_weights(d2_hat_2, beta_ref, alg_s, step.valid)

    def _step_scalar_fuse(
        self,
        sc_st: _ScalarDecodeState,
        s_normed_t: Tensor,
        d2_hat: Tensor,
        n_heads: int,
        step: _StepMasks,
    ) -> Tensor:
        bsz = s_normed_t.shape[0]
        sc = sc_st.static
        m_total = n_heads * sc.s_metric_head_dim
        proj = scalar_projection(s_normed_t, sc.w_s_mv, bf16=sc.bf16 and sc.separate_qk)
        if sc.separate_qk:
            sq_raw = (
                proj[:, :, :m_total]
                .view(bsz, 1, n_heads, sc.s_metric_head_dim)
                .permute(0, 2, 1, 3)
                .to(self.work_dtype)
            )
            sk_raw = (
                proj[:, :, m_total : 2 * m_total]
                .view(bsz, 1, n_heads, sc.s_metric_head_dim)
                .permute(0, 2, 1, 3)
                .to(self.work_dtype)
            )
            if sc.qk_rmsnorm:
                sq_raw = _rms_norm_work(sq_raw)
                sk_raw = _rms_norm_work(sk_raw)
            sv_f = proj[:, :, 2 * m_total :]
            _ = sc_st.sv_cache.index_copy_(
                2, step.cur_pos_idx, sv_f.view(bsz, 1, n_heads, sc.s_head_dim).permute(0, 2, 1, 3)
            )
            if sc.metric_mode == "neg_two_dot":
                _ = sc_st.sm_cache.index_copy_(2, step.cur_pos_idx, sk_raw)
                d2_s = -2.0 * torch.matmul(sq_raw, sc_st.sm_cache.transpose(-1, -2))
                return d2_hat + sc.lam_s_scale * d2_s
            sq_rel = sq_raw - sc_st.sm_anchor
            sk_rel = sk_raw - sc_st.sm_anchor
            _ = sc_st.sm_cache.index_copy_(2, step.cur_pos_idx, sk_rel)
            _ = sc_st.sm_sq_cache.index_copy_(2, step.cur_pos_idx, (sk_rel * sk_rel).sum(dim=-1))
            d2_s = scalar_qk_squared_distances(sq_rel, sc_st.sm_cache, sc_st.sm_sq_cache)
            return d2_hat + sc.lam_s_scale * d2_s
        sm_raw = (
            proj[:, :, :m_total]
            .view(bsz, 1, n_heads, sc.s_metric_head_dim)
            .permute(0, 2, 1, 3)
            .to(self.work_dtype)
        )
        if sc.qk_rmsnorm:
            sm_raw = _rms_norm_work(sm_raw)
        sv_f = proj[:, :, m_total:]
        _ = sc_st.sv_cache.index_copy_(
            2, step.cur_pos_idx, sv_f.view(bsz, 1, n_heads, sc.s_head_dim).permute(0, 2, 1, 3)
        )
        if sc.metric_mode == "neg_two_dot":
            _ = sc_st.sm_cache.index_copy_(2, step.cur_pos_idx, sm_raw)
            d2_s = -2.0 * torch.matmul(sm_raw, sc_st.sm_cache.transpose(-1, -2))
            return d2_hat + sc.lam_s_scale * d2_s
        sm_rel = sm_raw - sc_st.sm_anchor
        _ = sc_st.sm_cache.index_copy_(2, step.cur_pos_idx, sm_rel)
        _ = sc_st.sm_sq_cache.index_copy_(2, step.cur_pos_idx, (sm_rel * sm_rel).sum(dim=-1))
        d2_s = _squared_dist_query_to_cache(sm_rel, sc_st.sm_cache, sc_st.sm_sq_cache).masked_fill(
            step.is_self, 0.0
        )
        return d2_hat + sc.lam_s_scale * d2_s

    def _step_local_ctx(
        self,
        lc_st: _LocalCtxDecodeState,
        s_normed_t: Tensor,
        n_heads: int,
        step: _StepMasks,
    ) -> Tensor:
        bsz = s_normed_t.shape[0]
        lc = lc_st.static
        k_cat_t = lc_st.z_hist.reshape(bsz, n_heads, 1, 3 * lc.ctx_dim)
        z_t = (
            fn.linear(s_normed_t, lc.w_compress)
            .view(bsz, 1, n_heads, lc.ctx_dim)
            .permute(0, 2, 1, 3)
        )
        q_cat_t = torch.cat(
            [z_t, lc_st.z_hist[:, :, 0:1], lc_st.z_hist[:, :, 1:2]],
            dim=-1,
        )
        q_ctx_t = torch.matmul(q_cat_t, lc.w_q_mix_t).to(self.work_dtype)
        k_ctx_t = torch.matmul(k_cat_t, lc.w_k_mix_t).to(self.work_dtype)
        z_prev0 = lc_st.z_hist[:, :, 0:1].clone()
        z_prev1 = lc_st.z_hist[:, :, 1:2].clone()
        _ = lc_st.z_hist[:, :, 0:1].copy_(z_t)
        _ = lc_st.z_hist[:, :, 1:2].copy_(z_prev0)
        _ = lc_st.z_hist[:, :, 2:3].copy_(z_prev1)
        _ = lc_st.k_ctx_cache.index_copy_(2, step.cur_pos_idx, k_ctx_t)
        diff = q_ctx_t - lc_st.k_ctx_cache
        d2_ctx_t = (diff * diff).sum(dim=-1).unsqueeze(-2) / float(lc.ctx_dim)
        delta = (step.cur_pos_scalar.to(self.work_dtype) - step.pos_range_w).clamp_min(0.0)
        delta_sq = delta * delta
        r_t = (delta_sq / (delta_sq + lc.ramp_scale_sq)).view(1, 1, 1, -1)
        return lc.lam_h * r_t * d2_ctx_t

    def _step_sem_dist(
        self,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        u_t: Tensor,
        n_heads: int,
        step: _StepMasks,
    ) -> tuple[Tensor, Tensor]:
        bsz = u_t.shape[0]
        u_flat_w = u_t.flatten(-2).to(self.work_dtype)
        _ = l_st.u_cache.index_copy_(2, step.cur_pos_idx, u_flat_w)
        _ = l_st.u_sq_cache.index_copy_(2, step.cur_pos_idx, (u_flat_w * u_flat_w).sum(dim=-1))
        d2_un = _squared_dist_query_to_cache(u_flat_w, l_st.u_cache, l_st.u_sq_cache).masked_fill(
            step.is_self, 0.0
        )
        _ = l_st.prefix_d2_sum.add_(
            2.0 * torch.where(step.strict_past, d2_un, 0.0).squeeze(-2).sum(dim=-1)
        )
        d_scale_m = safe_sqrt(
            (l_st.prefix_d2_sum / (step.n_len_w * step.n_len_w)).view(bsz, u_t.shape[1], 1, 1)
            + l_stat.head_ref_d2
        )
        if l_st.bipolar is None:
            return d2_un, d_scale_m
        bp = l_st.bipolar.static
        proj_t = (u_t.to(self.work_dtype) * bp.r_pos).sum(dim=(-2, -1))
        _ = l_st.bipolar.u_role_proj.index_copy_(2, step.cur_pos_idx, proj_t)
        shift_t = 2.0 * (proj_t.unsqueeze(-1) - l_st.bipolar.u_role_proj.unsqueeze(-2))
        base = d2_un + bp.r_sq
        d2_sem = torch.stack(
            [(base + shift_t).clamp_min(0.0), (base - shift_t).clamp_min(0.0)], dim=-3
        ).reshape(bsz, n_heads, 1, -1)
        return d2_sem, d_scale_m.repeat_interleave(2, dim=1)

    def _step_attn_weights(  # noqa: PLR0913
        self,
        attn: MetricGapAttention,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        d2_and_ctx: tuple[Tensor, Tensor, Tensor, Tensor],
        step: _StepMasks,
        *,
        compat_penalty: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        d2_hat, u_t, d_scale, phi = d2_and_ctx
        if l_stat.alg is not None:
            alpha = _alg_or_softmax_weights(
                d2_hat,
                l_stat.alg.beta_attn,
                l_stat.alg,
                step.valid,
            )
            if l_stat.alg.beta_refine is not None:
                d2_hat, alpha = self._step_midpoint(
                    attn, l_stat, l_st, (u_t, d_scale, phi, alpha, l_stat.alg.beta_refine), step
                )
            if (
                compat_penalty is not None
                and l_stat.local_ctx is not None
                and l_stat.local_ctx.mode == "multiplicative"
            ):
                w_mod = alpha * torch.reciprocal(1.0 + compat_penalty)
                alpha = safe_div(w_mod, w_mod.sum(dim=-1, keepdim=True))
            d_hat = safe_sqrt(d2_hat) if l_st.scalar is not None else d2_hat
            return d2_hat, d_hat, alpha
        d_hat = safe_sqrt(d2_hat)
        scores = attn.radial_kernel.forward(d_hat).masked_fill(~step.valid, float("-inf"))
        return d2_hat, d_hat, fn.softmax(scores, dim=-1)

    def _step_attention_layer(
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x_s: tuple[Tensor, Tensor],
        step: _StepMasks,
    ) -> tuple[Tensor, Tensor]:
        x_t, s_t = x_s
        attn = layer.attn
        u_t, v_t = _project_uv_flat(attn, l_stat.w_uv, x_t - l_st.x0_anchor)
        _ = l_st.v_cache.index_copy_(2, step.cur_pos_idx, v_t)
        d2_sem, d_scale = self._step_sem_dist(l_stat, l_st, u_t, attn.n_heads, step)
        phi = _time_ruler_step(step.cur_pos_scalar, step.pos_range_w, attn.cfg.time_ruler_mode)
        d2_hat = safe_div(
            d2_sem + time_ruler_dist_sq(l_stat.gamma_t, d_scale, phi, l_stat.tau_t),
            d_scale * d_scale,
        )
        compat_penalty: Tensor | None = None
        if l_st.scalar is not None:
            s_normed_t = l_st.scalar.static.s_norm.forward(s_t)
            d2_hat = self._step_scalar_fuse(l_st.scalar, s_normed_t, d2_hat, attn.n_heads, step)
            if l_st.local_ctx is not None:
                compat_penalty = self._step_local_ctx(l_st.local_ctx, s_normed_t, attn.n_heads, step)
                if l_st.local_ctx.static.mode == "additive":
                    d2_hat = torch.add(d2_hat, compat_penalty)
        d2_hat, d_hat, alpha = self._step_attn_weights(
            attn, l_stat, l_st, (d2_hat, u_t, d_scale, phi), step, compat_penalty=compat_penalty
        )
        return _aggregate_attn_outputs(
            attn, (x_t, s_t), (v_t, l_st.v_cache), (alpha, d_hat, d2_hat), l_st.scalar
        )

    def _step_witness(
        self,
        pred_t: Tensor,
        x0_t: Tensor,
        w_st: _WitnessDecodeState,
        state: IncrementalDecodeState,
        cur_pos_idx: Tensor,
    ) -> Tensor:
        ws = w_st.static
        k_w = ws.wit.cfg.local_window
        cur_pos_scalar = cur_pos_idx[0]
        _ = w_st.x0_hist.index_copy_(1, cur_pos_idx, x0_t)
        bank_t = w_st.x0_hist.index_select(1, (cur_pos_scalar - ws.offsets).clamp_min(0)).transpose(
            0, 1
        )
        a_t = _bary_single(bank_t[1 : 1 + k_w], ws.anc_w)
        b_t = x0_t.squeeze(1).unsqueeze(1).expand_as(a_t)
        mu_e = self.frame.vocab_centroid.to(x0_t.dtype).view(1, 1, x0_t.shape[2], x0_t.shape[3])
        c_raw = _project_wit_single(ws.wit.w_rel_key, _bary_single(bank_t[: k_w + 1], ws.rel_w) - mu_e)
        for proj, anc, cache, sq_c in (
            (_project_wit_single(ws.wit.w_ent, a_t), w_st.a_ent_anchor, w_st.a_ent_cache, w_st.a_ent_sq),
            (_project_wit_single(ws.wit.w_ent, b_t), w_st.b_ent_anchor, w_st.b_ent_cache, w_st.b_ent_sq),
            (c_raw, w_st.c_rel_anchor, w_st.c_rel_cache, w_st.c_rel_sq),
        ):
            raw_t = proj.flatten(-2).to(self.work_dtype).unsqueeze(2)
            stored = raw_t if self._use_exact_witness else raw_t - anc
            _ = cache.index_copy_(2, cur_pos_idx, stored)
            _ = sq_c.index_copy_(2, cur_pos_idx, (stored * stored).sum(dim=-1))
        _ = w_st.r_wit_cache.index_copy_(2, cur_pos_idx, (b_t - a_t).flatten(-2).unsqueeze(2))
        return self._witness_score_one_query(
            pred_t,
            x0_t,
            (_bary_single(bank_t[: k_w + 1], ws.q_ent_w), _bary_single(bank_t[: k_w + 1], ws.q_rel_w)),
            w_st,
            (cur_pos_scalar, state.pos_range, state.pos_range_w),
        )

    def _decode_step_core(
        self,
        next_token_id: Tensor,
        cur_pos_idx: Tensor,
        state: IncrementalDecodeState,
    ) -> Tensor:
        cur_pos_scalar = cur_pos_idx[0]
        step = _StepMasks(
            cur_pos_idx=cur_pos_idx,
            cur_pos_scalar=cur_pos_scalar,
            n_len_w=(cur_pos_scalar + 1).to(self.work_dtype),
            valid=(state.pos_range <= cur_pos_scalar).view(1, 1, 1, -1),
            strict_past=(state.pos_range < cur_pos_scalar).view(1, 1, 1, -1),
            is_self=(state.pos_range == cur_pos_scalar).view(1, 1, 1, -1),
            pos_range_w=state.pos_range_w,
        )
        n_len_m = step.n_len_w.to(self.model_dtype)
        x0_t = self.emb[next_token_id]
        s_t = (
            self.init_scalar_table[next_token_id]
            if self.init_scalar_table is not None
            else x0_t.new_empty((0,))
        )
        x_t = x0_t
        for layer, l_stat, l_st in zip(
            self.model.aro_layers, self.layer_static, state.layers, strict=True
        ):
            x_t, s_t = self._step_attention_layer(layer, l_stat, l_st, (x_t, s_t), step)
            _ = l_st.ffn_centroid_sum.add_(x_t.mean(dim=2, keepdim=True))
            x_t, s_t = self._run_ffn_centered(
                layer, l_stat, x_t, x_t - (l_st.ffn_centroid_sum / n_len_m), s_t
            )
        _ = state.readout_centroid_sum.add_(x_t.mean(dim=2, keepdim=True))
        pred_t = self._readout_selected(x_t, state.readout_centroid_sum / n_len_m, s_t)
        if state.witness is not None:
            pred_t = self._step_witness(pred_t, x0_t, state.witness, state, cur_pos_idx)
        return pred_t

    def probs_from_points(self, pred_pts: Tensor) -> Tensor:
        """Convert predicted points `(B, T, C, N)` to normalized probabilities `(B, T, V)`."""
        return self._probs_from_points(pred_pts)

    def run_decode_step_buffers(self, state: IncrementalDecodeState) -> Tensor:
        """Execute one decode step directly against `state.tok_buf` and `state.cur_pos_buf`."""
        step_fn = (
            self._compiled_decode_fn
            if self._compiled_decode_fn is not None
            else self._decode_step_core
        )
        return step_fn(state.tok_buf, state.cur_pos_buf, state)

    @torch.inference_mode()
    def decode_step_points(
        self,
        next_token_id: Tensor,
        state: IncrementalDecodeState,
    ) -> Tensor:
        """Advance growing-prefix `state` by one token `(B, 1)` returning predicted point `(B, 1, C, N)`."""
        if state.cur_len >= state.capacity:
            raise ValueError(
                f"IncrementalDecodeState capacity ({state.capacity}) exceeded at cur_len={state.cur_len}"
            )
        _ = state.cur_pos_buf.fill_(state.cur_len)
        _ = state.tok_buf.copy_(next_token_id)
        pred_t = self.run_decode_step_buffers(state)
        state.cur_len += 1
        return pred_t

    @torch.inference_mode()
    def decode_step_probs(
        self,
        next_token_id: Tensor,
        state: IncrementalDecodeState,
    ) -> Tensor:
        """Advance `state` by one token `(B, 1)` returning exact next-token probabilities `(B, V)`."""
        return self._probs_from_points(self.decode_step_points(next_token_id, state)).squeeze(1)

    @staticmethod
    def _zero_state_tail(state: IncrementalDecodeState, prompt_len: int) -> None:
        if prompt_len >= state.capacity:
            return
        for l_st in state.layers:
            _ = l_st.u_cache[:, :, prompt_len:].zero_()
            _ = l_st.u_sq_cache[:, :, prompt_len:].zero_()
            _ = l_st.v_cache[:, :, prompt_len:].zero_()
            if l_st.bipolar is not None:
                _ = l_st.bipolar.u_role_proj[:, :, prompt_len:].zero_()
            if l_st.scalar is not None:
                _ = l_st.scalar.sm_cache[:, :, prompt_len:].zero_()
                _ = l_st.scalar.sm_sq_cache[:, :, prompt_len:].zero_()
                _ = l_st.scalar.sv_cache[:, :, prompt_len:].zero_()
            if l_st.local_ctx is not None:
                _ = l_st.local_ctx.k_ctx_cache[:, :, prompt_len:].zero_()
        if state.witness is not None:
            w_st = state.witness
            _ = w_st.x0_hist[:, prompt_len:].zero_()
            _ = w_st.a_ent_cache[:, :, prompt_len:].zero_()
            _ = w_st.a_ent_sq[:, :, prompt_len:].zero_()
            _ = w_st.b_ent_cache[:, :, prompt_len:].zero_()
            _ = w_st.b_ent_sq[:, :, prompt_len:].zero_()
            _ = w_st.c_rel_cache[:, :, prompt_len:].zero_()
            _ = w_st.c_rel_sq[:, :, prompt_len:].zero_()
            _ = w_st.r_wit_cache[:, :, prompt_len:].zero_()

    @torch.inference_mode()
    def prefill_points_into(
        self,
        prompt_ids: Tensor,
        state: IncrementalDecodeState,
    ) -> Tensor:
        """Vectorized parallel prefill directly into existing fixed-address `state` buffers."""
        bsz, prompt_len = prompt_ids.shape
        if prompt_len <= 0:
            raise ValueError("prompt_ids must have non-zero sequence length")
        if bsz != state.tok_buf.shape[0] or prompt_len > state.capacity:
            raise ValueError(
                f"prompt shape {(bsz, prompt_len)} exceeds state {(state.tok_buf.shape[0], state.capacity)}"
            )
        self._zero_state_tail(state, prompt_len)
        x0 = self.emb[prompt_ids]
        s = (
            self.init_scalar_table[prompt_ids]
            if self.init_scalar_table is not None
            else x0.new_empty((0,))
        )
        x = x0
        for layer, l_stat, l_st in zip(
            self.model.aro_layers, self.layer_static, state.layers, strict=True
        ):
            x, s = self._prefill_attention_layer(layer, l_stat, l_st, x, s)
            x, s = self._prefill_ffn_layer(layer, l_stat, l_st, x, s)
        _ = state.readout_centroid_sum.copy_(x.mean(dim=2, keepdim=True).sum(dim=1, keepdim=True))
        s_last = s[:, -1:] if self.readout_scalar is not None else s
        pred_last = self._readout_selected(
            x[:, -1:], state.readout_centroid_sum / float(prompt_len), s_last
        )
        if state.witness is not None:
            pred_last = self._prefill_witness(pred_last, x0, state.witness, state)
        state.cur_len = prompt_len
        return pred_last

    @torch.inference_mode()
    def prefill_points(
        self,
        prompt_ids: Tensor,
        *,
        max_capacity: int,
    ) -> tuple[Tensor, IncrementalDecodeState]:
        """Vectorized parallel prefill over `prompt_ids` returning `(last_point, state)`."""
        bsz, prompt_len = prompt_ids.shape
        if prompt_len <= 0:
            raise ValueError("prompt_ids must have non-zero sequence length")
        state = self._alloc_decode_state(bsz, max(max_capacity, prompt_len))
        return self.prefill_points_into(prompt_ids, state), state

    @torch.inference_mode()
    def prefill(
        self,
        prompt_ids: Tensor,
        *,
        max_capacity: int,
    ) -> tuple[Tensor, IncrementalDecodeState]:
        """Prefill growing-prefix `IncrementalDecodeState` over `prompt_ids` returning last probs `(B, V)`."""
        last_pts, state = self.prefill_points(prompt_ids, max_capacity=max_capacity)
        return self._probs_from_points(last_pts).squeeze(1), state

    def _sample_from_points(
        self,
        pred_pts: Tensor,
        *,
        temperature: float,
        top_k: int,
        generator: torch.Generator | None,
    ) -> Tensor:
        if self.model.cfg.readout_mode == "alg_gap":
            return sample_from_probs(
                self._probs_from_points(pred_pts).squeeze(1),
                greedy=temperature <= 0.0,
                top_k=top_k,
                generator=generator,
            )
        return sample_next_token(
            self._log_probs_from_points(pred_pts).squeeze(1),
            temperature=temperature,
            top_k=top_k,
            generator=generator,
        )

    def generate(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Autoregressively generate tokens under exact growing-prefix `O(t)` incremental caching."""
        with torch.inference_mode():
            bsz, prompt_len = prompt_ids.shape
            out = torch.empty(
                (bsz, prompt_len + max_new_tokens), dtype=prompt_ids.dtype, device=prompt_ids.device
            )
            out[:, :prompt_len] = prompt_ids
            if max_new_tokens > 0:
                pts, state = self.prefill_points(
                    prompt_ids, max_capacity=prompt_len + max_new_tokens
                )
                for step in range(max_new_tokens):
                    next_tok = self._sample_from_points(
                        pts, temperature=temperature, top_k=top_k, generator=generator
                    )
                    out[:, prompt_len + step : prompt_len + step + 1] = next_tok
                    if step + 1 < max_new_tokens:
                        pts = self.decode_step_points(next_tok, state)
        return out.clone()

    def generate_rolling(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Autoregressively generate tokens under exact rolling `max_seq_len` selected-row readout."""
        with torch.inference_mode():
            bsz, prompt_len = prompt_ids.shape
            out = torch.empty(
                (bsz, prompt_len + max_new_tokens), dtype=prompt_ids.dtype, device=prompt_ids.device
            )
            out[:, :prompt_len] = prompt_ids
            max_win = self.model.cfg.max_seq_len
            for step in range(max_new_tokens):
                end = prompt_len + step
                ctx = out[:, max(0, end - max_win) : end]
                pts = self.forward_tail_points(ctx, n_tail=1)
                out[:, end : end + 1] = self._sample_from_points(
                    pts, temperature=temperature, top_k=top_k, generator=generator
                )
        return out.clone()


class CudaGraphDecodeRunner:
    """Explicit CUDA Graph replay runner for fixed-capacity `StaticInferenceSession` decoding.

    Captures one persistent-address graph executing `_decode_step_core -> probs -> greedy argmax`
    against long-lived `IncrementalDecodeState` buffers. Every call to `prefill()` resets and
    overwrites the live buffers in place via `prefill_points_into()` so capture/warmup mutations
    never leak into real generations.
    """

    session: StaticInferenceSession
    state: IncrementalDecodeState
    out_probs_buf: Tensor
    out_next_tok_buf: Tensor
    _graph: torch.cuda.CUDAGraph

    @torch.inference_mode()
    def __init__(
        self,
        session: StaticInferenceSession,
        *,
        batch_size: int = 1,
        capacity: int = 128,
    ) -> None:
        """Warm up on a side stream and capture one fixed-capacity decode CUDA Graph."""
        if batch_size <= 0 or capacity < 2:
            raise ValueError(f"Expected batch_size >= 1 and capacity >= 2, got {(batch_size, capacity)}")
        self.session = session
        dev = session.emb.device
        self.state = session.allocate_decode_state(batch_size, capacity)
        self.out_probs_buf = torch.zeros(
            (batch_size, session.model.cfg.vocab_size), device=dev, dtype=session.work_dtype
        )
        self.out_next_tok_buf = torch.zeros((batch_size, 1), device=dev, dtype=torch.long)

        # Initialize buffers with a dummy 1-token prompt so anchors are finite during warmup/capture.
        dummy_prompt = torch.zeros((batch_size, 1), device=dev, dtype=torch.long)
        _ = session.prefill_points_into(dummy_prompt, self.state)
        _ = self.state.cur_pos_buf.fill_(1)
        _ = self.state.tok_buf.zero_()

        def _graph_body() -> None:
            pred = session.run_decode_step_buffers(self.state)
            probs = session.probs_from_points(pred).squeeze(1)
            _ = self.out_probs_buf.copy_(probs)
            _ = self.out_next_tok_buf.copy_(probs.argmax(dim=-1, keepdim=True))

        side = torch.cuda.Stream(device=dev)
        cur = torch.cuda.current_stream(device=dev)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            for _ in range(3):
                _graph_body()
        cur.wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            _graph_body()
        self.state.cur_len = 0

    @torch.inference_mode()
    def prefill(self, prompt_ids: Tensor) -> Tensor:
        """Prefill `prompt_ids` in-place into captured state buffers, returning initial probs `(B, V)`."""
        last_pts = self.session.prefill_points_into(prompt_ids, self.state)
        probs = self.session.probs_from_points(last_pts).squeeze(1)
        _ = self.out_probs_buf.copy_(probs)
        _ = self.out_next_tok_buf.copy_(probs.argmax(dim=-1, keepdim=True))
        return self.out_probs_buf.clone()

    @torch.inference_mode()
    def decode_step_probs(self, next_token_id: Tensor) -> Tensor:
        """Replay captured decode graph for `next_token_id: (B, 1)` returning exact probs `(B, V)`."""
        if self.state.cur_len >= self.state.capacity:
            raise ValueError(
                f"CudaGraphDecodeRunner capacity ({self.state.capacity}) exceeded at cur_len={self.state.cur_len}"
            )
        _ = self.state.cur_pos_buf.fill_(self.state.cur_len)
        _ = self.state.tok_buf.copy_(next_token_id)
        self._graph.replay()
        self.state.cur_len += 1
        return self.out_probs_buf.clone()

    @torch.inference_mode()
    def generate_greedy(self, prompt_ids: Tensor, *, max_new_tokens: int = 32) -> Tensor:
        """Greedily generate `max_new_tokens` via zero-allocation CUDA Graph replay."""
        bsz, prompt_len = prompt_ids.shape
        out = torch.empty(
            (bsz, prompt_len + max_new_tokens), dtype=prompt_ids.dtype, device=prompt_ids.device
        )
        out[:, :prompt_len] = prompt_ids
        if max_new_tokens <= 0:
            return out
        _ = self.prefill(prompt_ids)
        out[:, prompt_len : prompt_len + 1] = self.out_next_tok_buf
        for step in range(1, max_new_tokens):
            if self.state.cur_len >= self.state.capacity:
                raise ValueError(
                    f"CudaGraphDecodeRunner capacity ({self.state.capacity}) exceeded at step={step}"
                )
            _ = self.state.tok_buf.copy_(self.out_next_tok_buf)
            _ = self.state.cur_pos_buf.fill_(self.state.cur_len)
            self._graph.replay()
            self.state.cur_len += 1
            out[:, prompt_len + step : prompt_len + step + 1] = self.out_next_tok_buf
        return out
