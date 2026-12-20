"""Frozen eval-mode inference session for Arm C ARO with selected-row readout and O(t) decoding.

Supports:
  1. Precomputed static vocabulary frame, role axes, and initial scalar table.
  2. Selected-row readout (`forward_tail_points` / `forward_tail_probs` / `forward_tail_log_probs`)
     scoring only the last `n_tail` positions during long-context evaluation.
  3. Vectorized parallel prefill and exact O(t) incremental decoding (`prefill`, `decode_step_*`,
     `generate`, `generate_rolling`) with per-row EOD document resets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast, final

import torch
from torch.nn import functional as fn

from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_weights,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    bounded_norm_ratio,
    build_emergent_spatial_frame,
    cached_arange_1,
    cached_causal_mask,
    cached_eye_bool,
    causal_centroid,
    cosine_sim_dimless,
    frame_role_axes,
    rational_subquad_tau,
    safe_div,
    safe_sqrt,
    time_ruler_dist_sq,
    time_ruler_matrix,
    work_float_dtype,
)
from aro.kernels import document_mean, scalar_projection
from aro.layers import apply_channel_matrix
from aro.nn_utils import sample_from_probs

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor, nn

    from aro.geometry import EmergentSpatialFrame
    from aro.layers import AROLayer, MetricGapAttention
    from aro.nn_utils import TypedLinear, TypedRMSNorm


class _ReadoutScalarProto(Protocol):
    @property
    def s_norm(self) -> TypedRMSNorm: ...
    @property
    def s_gate(self) -> TypedLinear: ...
    @property
    def s_to_coords(self) -> TypedLinear: ...


class _ReadoutProto(Protocol):
    @property
    def w_loc(self) -> nn.Parameter: ...
    @property
    def scalar_branch(self) -> _ReadoutScalarProto: ...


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
    def readout_log2_power(self) -> int: ...
    @property
    def resolved_frame_dim(self) -> int: ...
    @property
    def eod_token_id(self) -> int | None: ...


class _FlatAROModelProto(Protocol):
    @property
    def cfg(self) -> _AROLMConfigProto: ...
    @property
    def token_emb(self) -> nn.Parameter: ...
    @property
    def frame_contrasts(self) -> Tensor: ...
    @property
    def init_s(self) -> TypedLinear: ...
    @property
    def readout(self) -> _ReadoutProto: ...
    @property
    def log_gamma(self) -> nn.Parameter: ...
    @property
    def aro_layers(self) -> tuple[AROLayer, ...]: ...


@dataclass(frozen=True, slots=True)
class _BipolarStatic:
    r_pos: Tensor
    r_sq: Tensor


@dataclass(frozen=True, slots=True)
class _ScalarAttnStatic:
    s_norm: TypedRMSNorm
    w_s_mv: Tensor
    w_s_out: TypedLinear
    res_alpha_s: Tensor
    lam_s_scale: Tensor
    s_head_dim: int
    s_metric_head_dim: int


@dataclass(frozen=True, slots=True)
class _ReadoutScalarStatic:
    s_norm: TypedRMSNorm
    s_gate: TypedLinear
    s_to_coords: TypedLinear
    frame_disp_mat: Tensor


@dataclass(frozen=True, slots=True)
class _LayerStaticCache:
    w_uv: Tensor
    w_12: Tensor
    head_ref_d2: Tensor
    gamma_t: Tensor
    tau_t: Tensor
    beta_attn: Tensor
    log2_power: int
    bipolar: _BipolarStatic
    scalar: _ScalarAttnStatic


@dataclass(slots=True)
class _LayerDecodeState:
    x0_anchor: Tensor
    u_cache: Tensor
    u_sq_cache: Tensor
    v_cache: Tensor
    prefix_d2_sum: Tensor
    ffn_centroid_sum: Tensor
    u_role_proj: Tensor
    sm_anchor: Tensor
    sm_cache: Tensor
    sm_sq_cache: Tensor
    sv_cache: Tensor


@dataclass(slots=True)
class IncrementalDecodeState:
    """Full growing-prefix decode state across all backbone layers and readout."""

    cur_len: int
    capacity: int
    pos_range: Tensor
    pos_range_w: Tensor
    layers: list[_LayerDecodeState]
    readout_centroid_sum: Tensor
    doc_start: Tensor
    prev_eod: Tensor


@dataclass(frozen=True, slots=True)
class _StepMasks:
    cur_pos_idx: Tensor
    cur_pos_scalar: Tensor
    n_len_w: Tensor
    valid: Tensor
    strict_past: Tensor
    is_self: Tensor
    pos_range_w: Tensor
    reset: Tensor | None = None


def document_starts(token_ids: Tensor, eod_token_id: int) -> Tensor:
    """Return each position's document start `(B, L)`; every EOD and the token after it open a document."""
    eod = token_ids == eod_token_id
    reset = eod | fn.pad(eod[:, :-1], (1, 0))
    pos = torch.arange(token_ids.shape[1], device=token_ids.device)
    return torch.where(reset, pos, 0).cummax(1).values


def check_temperature(temperature: float) -> None:
    """Reject a non-positive sampling temperature (greedy decoding lives in `generate`)."""
    if not temperature > 0.0:
        raise ValueError(
            f"temperature must be > 0, got {temperature}; generate() treats temperature <= 0 as greedy"
        )


def vocab_d2_hat(p_sq: Tensor, e_sq: Tensor, dot: Tensor, scale_sq: Tensor) -> Tensor:
    """Scale-normalized squared readout distances from `||p||^2`, `||e||^2`, and `p . e`."""
    return safe_div((p_sq + e_sq - 2.0 * dot).clamp_min(0.0), scale_sq)


def _scalar_metric_heads(
    proj_slice: Tensor,
    shape_hd: tuple[int, int, int, int],
    work_dtype: torch.dtype,
) -> Tensor:
    bsz, seq_len, n_heads, metric_dim = shape_hd
    return proj_slice.view(bsz, seq_len, n_heads, metric_dim).permute(0, 2, 1, 3).to(work_dtype)


def _prepare_layer_static(
    layer: AROLayer,
    frame: EmergentSpatialFrame,
    roles: Tensor,
    work_dtype: torch.dtype,
    model_dtype: torch.dtype,
) -> _LayerStaticCache:
    attn = layer.attn
    sb = attn.scalar_branch
    ffn = layer.geom_ffn
    gamma_t = (0.05 * alg_positive(attn.log_gamma_time.detach().to(work_dtype))).view(
        1, attn.n_heads, 1, 1
    )
    tau_t = rational_subquad_tau(attn.time_ruler_tau_raw.detach().to(work_dtype)).view(
        1, attn.n_heads, 1, 1
    )
    beta_attn = alg_positive(attn.radial_kernel.beta_raw.detach().to(work_dtype)).view(
        1, attn.n_heads, 1, 1
    )
    w_h = attn.w_proj.detach().view(attn.n_metric_heads, attn.metric_head_ch, attn.num_ch).to(
        work_dtype
    )
    head_gain = safe_sqrt((w_h * w_h).sum(dim=(-2, -1)) / float(attn.num_ch))
    head_ref = frame.vocab_scale.to(work_dtype) * head_gain.view(1, attn.n_metric_heads, 1, 1)

    dim = roles.shape[-1]
    r_pos = torch.matmul(attn.w_role_pairs.detach().to(work_dtype), roles.to(work_dtype)).view(
        1, attn.n_metric_heads, 1, attn.metric_head_ch, dim
    )
    r_sq = (r_pos * r_pos).sum(dim=(-2, -1)).unsqueeze(-1)

    w_s_mv = torch.cat([w.detach() for w in sb.projection_weights()]).to(model_dtype)
    lam_s = alg_positive(sb.log_lambda_s.detach().to(work_dtype))
    lam_s_scale = ((lam_s * lam_s) / float(sb.s_metric_head_dim)).view(1, attn.n_heads, 1, 1)
    return _LayerStaticCache(
        w_uv=torch.cat([attn.w_proj.detach(), attn.w_v.detach()], dim=0).to(model_dtype),
        w_12=torch.cat([ffn.w1.detach(), ffn.w2.detach()], dim=0).to(model_dtype),
        head_ref_d2=(head_ref * head_ref) * 1e-3,
        gamma_t=gamma_t,
        tau_t=tau_t,
        beta_attn=beta_attn,
        log2_power=attn.radial_kernel.log2_power,
        bipolar=_BipolarStatic(r_pos=r_pos, r_sq=r_sq),
        scalar=_ScalarAttnStatic(
            s_norm=sb.s_norm,
            w_s_mv=w_s_mv,
            w_s_out=sb.w_s_out,
            res_alpha_s=sb.res_alpha_s.detach().to(model_dtype),
            lam_s_scale=lam_s_scale,
            s_head_dim=sb.s_head_dim,
            s_metric_head_dim=sb.s_metric_head_dim,
        ),
    )


def _precompute_scalar_table(
    model: _FlatAROModelProto, emb: Tensor, frame: EmergentSpatialFrame
) -> Tensor:
    rel_e = emb - frame.vocab_centroid.to(emb.dtype).unsqueeze(0)
    inv_coords = safe_div(
        torch.matmul(rel_e, frame.q_axes.to(emb.dtype).T),
        frame.coord_scale.to(emb.dtype),
    )
    return model.init_s.forward(inv_coords.flatten(-2)).detach()


def _squared_dist_query_to_cache(q_rel: Tensor, k_cache: Tensor, k_sq: Tensor) -> Tensor:
    q_sq = (q_rel * q_rel).sum(dim=-1, keepdim=True)
    dot = torch.matmul(q_rel, k_cache.transpose(-1, -2))
    return (q_sq + k_sq.unsqueeze(-2) - 2.0 * dot).clamp_min(0.0)


def _project_uv_flat(
    attn: MetricGapAttention, w_uv: Tensor, x_rel: Tensor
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


def _aggregate_attn_outputs(  # noqa: PLR0913, PLR0914, PLR0917
    attn: MetricGapAttention,
    l_stat: _LayerStaticCache,
    l_st: _LayerDecodeState,
    x_s: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    alpha_and_d: tuple[Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    x, s = x_s
    v_self, v_src = v_pair
    alpha, d_hat, d2_hat = alpha_and_d
    bsz, seq_len, _, dim = x.shape
    agg = (
        (torch.matmul(alpha.to(v_src.dtype), v_src) - v_self)
        .view(bsz, attn.n_heads, seq_len, attn.head_ch, dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(bsz, seq_len, attn.n_heads * attn.head_ch, dim)
    )
    x_out = x + attn.res_alpha_vec.to(x.dtype) * apply_channel_matrix(attn.w_out, agg)

    sc = l_stat.scalar
    sv_src = l_st.sv_cache[:, :, :seq_len] if alpha.shape[-1] == seq_len else l_st.sv_cache
    s_agg = (
        torch.matmul(alpha.to(sv_src.dtype), sv_src)
        .permute(0, 2, 1, 3)
        .reshape(bsz, seq_len, attn.n_heads * sc.s_head_dim)
    )
    mean_d = (alpha * d_hat).sum(dim=-1).permute(0, 2, 1).to(s.dtype)
    mean_d2 = (alpha * d2_hat).sum(dim=-1).permute(0, 2, 1).to(s.dtype)
    s_cat = torch.cat([s_agg, mean_d, mean_d2], dim=-1)
    s_out = torch.add(s, sc.res_alpha_s * sc.w_s_out.forward(s_cat))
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
    sc = l_stat.scalar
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
        u_role_proj=torch.zeros(
            (batch_size, attn.n_metric_heads, capacity), device=dev, dtype=work_dtype
        ),
        sm_anchor=torch.zeros(
            (batch_size, attn.n_heads, 1, sc.s_metric_head_dim), device=dev, dtype=work_dtype
        ),
        sm_cache=torch.zeros(
            (batch_size, attn.n_heads, capacity, sc.s_metric_head_dim), device=dev, dtype=work_dtype
        ),
        sm_sq_cache=torch.zeros((batch_size, attn.n_heads, capacity), device=dev, dtype=work_dtype),
        sv_cache=torch.zeros(
            (batch_size, attn.n_heads, capacity, sc.s_head_dim), device=dev, dtype=model_dtype
        ),
    )


@final
class StaticInferenceSession:
    """Immutable eval-mode inference session with selected-row readout and exact `O(t)` decoding."""

    model: _FlatAROModelProto
    work_dtype: torch.dtype
    model_dtype: torch.dtype
    emb: Tensor
    frame: EmergentSpatialFrame
    roles: Tensor
    init_scalar_table: Tensor
    layer_static: tuple[_LayerStaticCache, ...]
    readout_scalar: _ReadoutScalarStatic
    readout_gamma: Tensor
    eod_token_id: int | None
    _compiled_layers: tuple[Callable[..., tuple[Tensor, Tensor]], ...] | None

    @torch.inference_mode()
    def __init__(self, model: _FlatAROModelProto) -> None:
        """Freeze static vocabulary, spatial-frame, readout, and per-layer constants for `model`."""
        self.model = model
        self.eod_token_id = model.cfg.eod_token_id
        self.emb = model.token_emb.detach()
        self.model_dtype = self.emb.dtype
        self.work_dtype = work_float_dtype(self.model_dtype)
        self.frame = build_emergent_spatial_frame(self.emb, model.frame_contrasts)
        self.roles = frame_role_axes(self.frame, model.cfg.num_channels)
        self.init_scalar_table = _precompute_scalar_table(model, self.emb, self.frame)
        self.layer_static = tuple(
            _prepare_layer_static(layer, self.frame, self.roles, self.work_dtype, self.model_dtype)
            for layer in model.aro_layers
        )
        sb = model.readout.scalar_branch
        self.readout_scalar = _ReadoutScalarStatic(
            s_norm=sb.s_norm,
            s_gate=sb.s_gate,
            s_to_coords=sb.s_to_coords,
            frame_disp_mat=(
                self.frame.q_axes * self.frame.coord_scale.to(self.frame.q_axes.dtype)
            ).to(self.model_dtype),
        )
        self.readout_gamma = alg_positive(model.log_gamma.detach().to(self.work_dtype))
        self._compiled_layers = None

    def compile_backbone_for_eval(self) -> None:
        """Compile each backbone layer independently for fast long-context evaluation."""
        self._compiled_layers = tuple(
            cast("Callable[..., tuple[Tensor, Tensor]]", torch.compile(layer.forward))
            for layer in self.model.aro_layers
        )

    def _run_backbone_full(
        self, token_ids: Tensor, starts: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        x = self.emb[token_ids]
        s = self.init_scalar_table[token_ids]
        layer_fns = (
            self._compiled_layers
            if self._compiled_layers is not None
            else tuple(layer.forward for layer in self.model.aro_layers)
        )
        for layer_fn, cache in zip(layer_fns, self.layer_static, strict=True):
            x, s = layer_fn(
                x,
                s,
                ref_scale=self.frame.vocab_scale,
                frame_axes=self.roles,
                packed_scalar=cache.scalar.w_s_mv,
                starts=starts,
            )
        return x, s

    def _readout_selected(self, x_sel: Tensor, mu_sel: Tensor, s_sel: Tensor) -> Tensor:
        batch, n_sel, num_ch, dim = x_sel.shape
        rs = self.readout_scalar
        s_n = rs.s_norm.forward(s_sel)
        gate = (1.0 + alg_tanh(rs.s_gate.forward(s_n))).to(x_sel.dtype).unsqueeze(-1)
        rel = torch.mul(x_sel - mu_sel, gate)
        coords = (
            rs.s_to_coords.forward(s_n)
            .to(x_sel.dtype)
            .view(batch, n_sel, num_ch, self.model.cfg.resolved_frame_dim)
        )
        frame_disp = torch.matmul(coords, rs.frame_disp_mat)
        loc = torch.matmul(
            self.model.readout.w_loc.to(x_sel.dtype),
            rel.reshape(batch * n_sel, num_ch, dim),
        ).reshape(batch, n_sel, num_ch, dim)
        return self.frame.vocab_centroid.to(x_sel.dtype) + loc + frame_disp

    def _d2_hat_from_points(self, pred_pts: Tensor) -> Tensor:
        p_w = (
            pred_pts.to(self.work_dtype) - self.frame.vocab_centroid.to(self.work_dtype)
        ).flatten(-2)
        vocab_t = self.frame.vocab_centered_flat.transpose(0, 1)
        if p_w.shape[0] * p_w.shape[1] < 4:
            flat = p_w.reshape(-1, p_w.shape[-1])
            n_rows = int(flat.shape[0])
            pad = flat[:1].expand(4 - n_rows, -1)
            dot = torch.matmul(torch.cat([flat, pad], dim=0), vocab_t)[:n_rows].view(
                p_w.shape[0], p_w.shape[1], -1
            )
        else:
            dot = torch.matmul(p_w, vocab_t)
        return vocab_d2_hat(
            (p_w * p_w).sum(dim=-1, keepdim=True),
            self.frame.vocab_sq_norms.view(1, 1, -1),
            dot,
            self.frame.vocab_scale_sq,
        )

    def probs_from_points(self, pred_pts: Tensor, *, temperature: float = 1.0) -> Tensor:
        """Convert predicted points `(B, T, C, N)` to probabilities `(B, T, V)` at sharpness `gamma / T`."""
        check_temperature(temperature)
        d2_hat = self._d2_hat_from_points(pred_pts)
        return alg_gap_weights(
            d2_hat, self.readout_gamma / temperature, log2_power=self.model.cfg.readout_log2_power
        )

    def _log_probs_from_points(self, pred_pts: Tensor) -> Tensor:
        d2_hat = self._d2_hat_from_points(pred_pts)
        return alg_gap_log_probs(
            d2_hat, self.readout_gamma, log2_power=self.model.cfg.readout_log2_power
        )

    @torch.inference_mode()
    def forward_tail_points(self, token_ids: Tensor, *, n_tail: int) -> Tensor:
        """Compute predicted points `(B, n_tail, C, N)` scoring only the last `n_tail` positions."""
        seq_len = int(token_ids.shape[1])
        eff_tail = min(seq_len, max(1, n_tail))
        compute_tail = (
            min(seq_len, max(4, eff_tail))
            if int(token_ids.shape[0]) * eff_tail < 4
            else eff_tail
        )
        tail_start = seq_len - compute_tail
        starts = (
            None if self.eod_token_id is None else document_starts(token_ids, self.eod_token_id)
        )
        x, s = self._run_backbone_full(token_ids, starts)
        mu_tail = (
            causal_centroid(x)
            if starts is None
            else document_mean(x.mean(2), starts).unsqueeze(2)
        )[:, tail_start:]
        pred_tail = self._readout_selected(x[:, tail_start:], mu_tail, s[:, tail_start:])
        return pred_tail[:, -eff_tail:]

    @torch.inference_mode()
    def forward_tail_probs(self, token_ids: Tensor, *, n_tail: int = 1) -> Tensor:
        """Compute normalized next-token probabilities `(B, n_tail, V)` (zero `exp`/`log`)."""
        return self.probs_from_points(self.forward_tail_points(token_ids, n_tail=n_tail))

    @torch.inference_mode()
    def forward_tail_log_probs(self, token_ids: Tensor, *, n_tail: int = 1) -> Tensor:
        """Compute normalized next-token log-probabilities `(B, n_tail, V)` for fast evaluation."""
        return self._log_probs_from_points(self.forward_tail_points(token_ids, n_tail=n_tail))

    def _alloc_decode_state(self, batch_size: int, capacity: int) -> IncrementalDecodeState:
        dev = self.emb.device
        shape_info = (batch_size, capacity, self.model.cfg.spatial_dim)
        dtypes = (self.model_dtype, self.work_dtype)
        layers_st = [
            _alloc_layer_state(layer, l_stat, shape_info, dtypes)
            for layer, l_stat in zip(self.model.aro_layers, self.layer_static, strict=True)
        ]
        pos_range = torch.arange(capacity, device=dev, dtype=torch.long)
        return IncrementalDecodeState(
            cur_len=0,
            capacity=capacity,
            pos_range=pos_range,
            pos_range_w=pos_range.to(self.work_dtype),
            layers=layers_st,
            readout_centroid_sum=torch.zeros(
                (batch_size, 1, 1, self.model.cfg.spatial_dim), device=dev, dtype=self.model_dtype
            ),
            doc_start=torch.zeros((batch_size,), device=dev, dtype=torch.long),
            prev_eod=torch.zeros((batch_size,), device=dev, dtype=torch.bool),
        )

    def _prefill_sem_dist(
        self, l_stat: _LayerStaticCache, l_st: _LayerDecodeState, u: Tensor, n_heads: int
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
        bp = l_stat.bipolar
        proj = (u.to(self.work_dtype) * bp.r_pos).sum(dim=(-2, -1))
        l_st.u_role_proj[:, :, :seq_len] = proj
        shift = 2.0 * (proj.unsqueeze(-1) - proj.unsqueeze(-2))
        base = d2_un + bp.r_sq
        d2_sem = torch.stack(
            [(base + shift).clamp_min(0.0), (base - shift).clamp_min(0.0)], dim=-3
        ).reshape(bsz, n_heads, seq_len, seq_len)
        return d2_sem, d_scale_m.repeat_interleave(2, dim=1)

    def _prefill_attention_layer(  # noqa: PLR0914
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x: Tensor,
        s: Tensor,
    ) -> tuple[Tensor, Tensor]:
        attn = layer.attn
        bsz, seq_len = x.shape[0], x.shape[1]
        _ = l_st.x0_anchor.copy_(x[:, :1])
        u, v_flat = _project_uv_flat(attn, l_stat.w_uv, x - l_st.x0_anchor)
        l_st.v_cache[:, :, :seq_len] = v_flat
        d2_sem, d_scale = self._prefill_sem_dist(l_stat, l_st, u, attn.n_heads)
        phi = time_ruler_matrix(seq_len, device=x.device, dtype=self.work_dtype).view(
            1, 1, seq_len, seq_len
        )
        d2_hat = safe_div(
            d2_sem + time_ruler_dist_sq(l_stat.gamma_t, d_scale, phi, l_stat.tau_t),
            d_scale * d_scale,
        )
        sc = l_stat.scalar
        m_total = attn.n_heads * sc.s_metric_head_dim
        shape_hd = (bsz, seq_len, attn.n_heads, sc.s_metric_head_dim)
        proj = scalar_projection(sc.s_norm.forward(s), sc.w_s_mv)
        sq_raw = _scalar_metric_heads(proj[:, :, :m_total], shape_hd, self.work_dtype)
        sk_raw = _scalar_metric_heads(proj[:, :, m_total : 2 * m_total], shape_hd, self.work_dtype)
        l_st.sv_cache[:, :, :seq_len] = proj[:, :, 2 * m_total :].view(
            bsz, seq_len, attn.n_heads, sc.s_head_dim
        ).permute(0, 2, 1, 3)
        _ = l_st.sm_anchor.copy_(sk_raw[:, :, :1])
        sq_rel = sq_raw - l_st.sm_anchor
        sk_rel = sk_raw - l_st.sm_anchor
        sk_sq = (sk_rel * sk_rel).sum(dim=-1)
        l_st.sm_cache[:, :, :seq_len] = sk_rel
        l_st.sm_sq_cache[:, :, :seq_len] = sk_sq
        d2_hat += sc.lam_s_scale * _squared_dist_query_to_cache(sq_rel, sk_rel, sk_sq)
        alpha = alg_gap_weights(
            d2_hat,
            l_stat.beta_attn,
            log2_power=l_stat.log2_power,
            mask=cached_causal_mask(seq_len, d2_hat.device),
            assume_nonempty_rows=True,
        )
        return _aggregate_attn_outputs(
            attn, l_stat, l_st, (x, s), (v_flat, v_flat), (alpha, safe_sqrt(d2_hat), d2_hat)
        )

    def _run_ffn_centered(
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        x: Tensor,
        vc: Tensor,
        s: Tensor,
    ) -> tuple[Tensor, Tensor]:
        ffn = layer.geom_ffn
        u, k = apply_channel_matrix(l_stat.w_12, vc).chunk(2, dim=2)
        cos_theta, nu, nk = cosine_sim_dimless(u.to(self.work_dtype), k.to(self.work_dtype))
        s_normed, dg1, dg2 = ffn.scalar_branch.gate_offsets(s, self.work_dtype)
        g1_in = (
            cos_theta * ffn.g1_w.to(self.work_dtype).view(1, 1, -1, 1)
            + ffn.g1_b.to(self.work_dtype).view(1, 1, -1, 1)
            + dg1
        )
        g2_in = cos_theta * ffn.g2_w.to(self.work_dtype).view(1, 1, -1, 1) + dg2
        s_out = ffn.scalar_branch.update(s, s_normed, cos_theta, nu)
        g1, g2 = alg_sigmoid(g1_in), alg_tanh(g2_in)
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

    @staticmethod
    def _reset_anchor(anchor: Tensor, value: Tensor, step: _StepMasks) -> None:
        if step.reset is not None:
            _ = anchor.copy_(
                torch.where(step.reset.view(-1, *([1] * (anchor.dim() - 1))), value, anchor)
            )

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
        bp = l_stat.bipolar
        proj_t = (u_t.to(self.work_dtype) * bp.r_pos).sum(dim=(-2, -1))
        _ = l_st.u_role_proj.index_copy_(2, step.cur_pos_idx, proj_t)
        shift_t = 2.0 * (proj_t.unsqueeze(-1) - l_st.u_role_proj.unsqueeze(-2))
        base = d2_un + bp.r_sq
        d2_sem = torch.stack(
            [(base + shift_t).clamp_min(0.0), (base - shift_t).clamp_min(0.0)], dim=-3
        ).reshape(bsz, n_heads, 1, -1)
        return d2_sem, d_scale_m.repeat_interleave(2, dim=1)

    def _step_attention_layer(  # noqa: PLR0914
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x_s: tuple[Tensor, Tensor],
        step: _StepMasks,
    ) -> tuple[Tensor, Tensor]:
        x_t, s_t = x_s
        attn = layer.attn
        bsz = x_t.shape[0]
        self._reset_anchor(l_st.x0_anchor, x_t, step)
        u_t, v_t = _project_uv_flat(attn, l_stat.w_uv, x_t - l_st.x0_anchor)
        _ = l_st.v_cache.index_copy_(2, step.cur_pos_idx, v_t)
        d2_sem, d_scale = self._step_sem_dist(l_stat, l_st, u_t, attn.n_heads, step)
        phi = (step.cur_pos_scalar.to(step.pos_range_w.dtype) - step.pos_range_w).abs().view(
            1, 1, 1, -1
        )
        d2_hat = safe_div(
            d2_sem + time_ruler_dist_sq(l_stat.gamma_t, d_scale, phi, l_stat.tau_t),
            d_scale * d_scale,
        )
        sc = l_stat.scalar
        m_total = attn.n_heads * sc.s_metric_head_dim
        shape_hd = (bsz, 1, attn.n_heads, sc.s_metric_head_dim)
        proj = scalar_projection(sc.s_norm.forward(s_t), sc.w_s_mv)
        sq_raw = _scalar_metric_heads(proj[:, :, :m_total], shape_hd, self.work_dtype)
        sk_raw = _scalar_metric_heads(proj[:, :, m_total : 2 * m_total], shape_hd, self.work_dtype)
        _ = l_st.sv_cache.index_copy_(
            2,
            step.cur_pos_idx,
            proj[:, :, 2 * m_total :].view(bsz, 1, attn.n_heads, sc.s_head_dim).permute(0, 2, 1, 3),
        )
        self._reset_anchor(l_st.sm_anchor, sk_raw, step)
        sq_rel = sq_raw - l_st.sm_anchor
        sk_rel = sk_raw - l_st.sm_anchor
        _ = l_st.sm_cache.index_copy_(2, step.cur_pos_idx, sk_rel)
        _ = l_st.sm_sq_cache.index_copy_(2, step.cur_pos_idx, (sk_rel * sk_rel).sum(dim=-1))
        d2_hat += sc.lam_s_scale * _squared_dist_query_to_cache(
            sq_rel, l_st.sm_cache, l_st.sm_sq_cache
        )
        alpha = alg_gap_weights(
            d2_hat,
            l_stat.beta_attn,
            log2_power=l_stat.log2_power,
            mask=step.valid,
            assume_nonempty_rows=True,
        )
        return _aggregate_attn_outputs(
            attn, l_stat, l_st, (x_t, s_t), (v_t, l_st.v_cache), (alpha, safe_sqrt(d2_hat), d2_hat)
        )

    def _document_step(
        self, next_token_id: Tensor, cur_pos_idx: Tensor, state: IncrementalDecodeState
    ) -> _StepMasks:
        cur_pos_scalar = cur_pos_idx[0]
        is_eod = next_token_id[:, 0] == self.eod_token_id
        reset = is_eod | state.prev_eod | (cur_pos_scalar == 0)
        _ = state.doc_start.copy_(torch.where(reset, cur_pos_scalar, state.doc_start))
        _ = state.prev_eod.copy_(is_eod)
        for l_st in state.layers:
            _ = l_st.prefix_d2_sum.masked_fill_(reset.unsqueeze(-1), 0.0)
            _ = l_st.ffn_centroid_sum.masked_fill_(reset.view(-1, 1, 1, 1), 0.0)
        _ = state.readout_centroid_sum.masked_fill_(reset.view(-1, 1, 1, 1), 0.0)
        in_doc = state.pos_range.unsqueeze(0) >= state.doc_start.unsqueeze(-1)
        return _StepMasks(
            cur_pos_idx=cur_pos_idx,
            cur_pos_scalar=cur_pos_scalar,
            n_len_w=(cur_pos_scalar + 1 - state.doc_start).to(self.work_dtype).unsqueeze(-1),
            valid=(in_doc & (state.pos_range <= cur_pos_scalar)).view(-1, 1, 1, state.capacity),
            strict_past=(in_doc & (state.pos_range < cur_pos_scalar)).view(
                -1, 1, 1, state.capacity
            ),
            is_self=(state.pos_range == cur_pos_scalar).view(1, 1, 1, -1),
            pos_range_w=state.pos_range_w,
            reset=reset,
        )

    def _decode_step_core(
        self, next_token_id: Tensor, cur_pos_idx: Tensor, state: IncrementalDecodeState
    ) -> Tensor:
        cur_pos_scalar = cur_pos_idx[0]
        step = (
            _StepMasks(
                cur_pos_idx=cur_pos_idx,
                cur_pos_scalar=cur_pos_scalar,
                n_len_w=(cur_pos_scalar + 1).to(self.work_dtype),
                valid=(state.pos_range <= cur_pos_scalar).view(1, 1, 1, -1),
                strict_past=(state.pos_range < cur_pos_scalar).view(1, 1, 1, -1),
                is_self=(state.pos_range == cur_pos_scalar).view(1, 1, 1, -1),
                pos_range_w=state.pos_range_w,
            )
            if self.eod_token_id is None
            else self._document_step(next_token_id, cur_pos_idx, state)
        )
        n_len_m = step.n_len_w.to(self.model_dtype).view(-1, 1, 1, 1)
        x_t = self.emb[next_token_id]
        s_t = self.init_scalar_table[next_token_id]
        for layer, l_stat, l_st in zip(
            self.model.aro_layers, self.layer_static, state.layers, strict=True
        ):
            x_t, s_t = self._step_attention_layer(layer, l_stat, l_st, (x_t, s_t), step)
            _ = l_st.ffn_centroid_sum.add_(x_t.mean(dim=2, keepdim=True))
            x_t, s_t = self._run_ffn_centered(
                layer, l_stat, x_t, x_t - (l_st.ffn_centroid_sum / n_len_m), s_t
            )
        _ = state.readout_centroid_sum.add_(x_t.mean(dim=2, keepdim=True))
        return self._readout_selected(x_t, state.readout_centroid_sum / n_len_m, s_t)

    @torch.inference_mode()
    def decode_step_points(self, next_token_id: Tensor, state: IncrementalDecodeState) -> Tensor:
        """Advance growing-prefix `state` by one token `(B, 1)` returning predicted point `(B, 1, C, N)`."""
        if state.cur_len >= state.capacity:
            raise ValueError(
                f"IncrementalDecodeState capacity ({state.capacity}) exceeded at cur_len={state.cur_len}"
            )
        cur_pos_idx = state.pos_range[state.cur_len : state.cur_len + 1]
        pred_t = self._decode_step_core(next_token_id, cur_pos_idx, state)
        state.cur_len += 1
        return pred_t

    @torch.inference_mode()
    def decode_step_probs(self, next_token_id: Tensor, state: IncrementalDecodeState) -> Tensor:
        """Advance `state` by one token `(B, 1)` returning exact next-token probabilities `(B, V)`."""
        return self.probs_from_points(self.decode_step_points(next_token_id, state)).squeeze(1)

    @torch.inference_mode()
    def prefill_points(
        self, prompt_ids: Tensor, *, max_capacity: int
    ) -> tuple[Tensor, IncrementalDecodeState]:
        """Prefill a fresh decode state over `prompt_ids` returning `(last_point, state)`."""
        bsz, prompt_len = prompt_ids.shape
        if prompt_len <= 0:
            raise ValueError("prompt_ids must have non-zero sequence length")
        state = self._alloc_decode_state(bsz, max(max_capacity, prompt_len))
        if self.eod_token_id is not None:
            pred = self.decode_step_points(prompt_ids[:, :1], state)
            for pos in range(1, prompt_len):
                pred = self.decode_step_points(prompt_ids[:, pos : pos + 1], state)
            return pred, state
        x = self.emb[prompt_ids]
        s = self.init_scalar_table[prompt_ids]
        for layer, l_stat, l_st in zip(
            self.model.aro_layers, self.layer_static, state.layers, strict=True
        ):
            x, s = self._prefill_attention_layer(layer, l_stat, l_st, x, s)
            x, s = self._prefill_ffn_layer(layer, l_stat, l_st, x, s)
        _ = state.readout_centroid_sum.copy_(x.mean(dim=2, keepdim=True).sum(dim=1, keepdim=True))
        pred_last = self._readout_selected(
            x[:, -1:], state.readout_centroid_sum / float(prompt_len), s[:, -1:]
        )
        state.cur_len = prompt_len
        return pred_last, state

    @torch.inference_mode()
    def prefill(
        self, prompt_ids: Tensor, *, max_capacity: int
    ) -> tuple[Tensor, IncrementalDecodeState]:
        """Prefill growing-prefix `IncrementalDecodeState` over `prompt_ids` returning last probs `(B, V)`."""
        last_pts, state = self.prefill_points(prompt_ids, max_capacity=max_capacity)
        return self.probs_from_points(last_pts).squeeze(1), state

    def _sample_from_points(
        self,
        pred_pts: Tensor,
        *,
        temperature: float,
        top_k: int,
        generator: torch.Generator | None,
    ) -> Tensor:
        greedy = temperature <= 0.0
        return sample_from_probs(
            self.probs_from_points(pred_pts, temperature=1.0 if greedy else temperature).squeeze(1),
            greedy=greedy,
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
