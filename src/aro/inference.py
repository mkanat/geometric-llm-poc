"""Static inference session and exact `O(t)` incremental decoding for ARO (Arm C).

Delegates all model math (initial scalar encoding, head parameter transforms, attention output
combination, geometric/scalar FFN, and spatial-frame readout) directly to `AROLanguageModel`
and `AROLayer` so prefill, incremental decode, and selected-row tail scoring stay bit-close to
eager execution while owning only static precomputation and KV/anchor cache management.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast, final

import torch

from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_weights,
    alg_positive,
    anchor_to_starts,
    build_emergent_spatial_frame,
    cached_causal_mask,
    cached_eye_bool,
    check_temperature,
    document_starts,
    frame_role_axes,
    safe_div,
    safe_sqrt,
    time_ruler_dist_sq,
    time_ruler_matrix,
    work_float_dtype,
)
from aro.kernels import (
    document_center,
    document_mean,
    fast_hopper_enabled,
    scalar_projection,
)
from aro.layers import REF_SCALE_WEIGHT
from aro.nn_utils import sample_from_probs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from aro.geometry import EmergentSpatialFrame, ReadoutFrame
    from aro.layers import AROLayer, MetricGapAttention
    from aro.nn_utils import TypedRMSNorm


class _AROModelConfigProto(Protocol):
    @property
    def max_seq_len(self) -> int: ...
    @property
    def num_channels(self) -> int: ...
    @property
    def spatial_dim(self) -> int: ...
    @property
    def readout_log2_power(self) -> int: ...
    @property
    def eod_token_id(self) -> int | None: ...


class _AROModelProto(Protocol):
    @property
    def cfg(self) -> _AROModelConfigProto: ...
    @property
    def token_emb(self) -> Tensor: ...
    @property
    def frame_contrasts(self) -> Tensor: ...
    @property
    def log_gamma(self) -> Tensor: ...
    @property
    def aro_layers(self) -> tuple[AROLayer, ...]: ...

    def param_versions(self) -> tuple[tuple[int, int, torch.device, torch.dtype], ...]: ...

    def encode_initial_scalars(self, x: Tensor, frame: EmergentSpatialFrame) -> Tensor: ...

    def normalized_vocab_dist_sq(
        self, pred_pts: Tensor, frame: EmergentSpatialFrame
    ) -> Tensor: ...

    def readout_centered(
        self,
        x_centered: Tensor,
        s: Tensor,
        frame: ReadoutFrame | EmergentSpatialFrame,
        *,
        frame_disp_mat: Tensor | None = None,
    ) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class _BipolarStatic:
    r_pos: Tensor
    r_sq: Tensor


@dataclass(frozen=True, slots=True)
class _ScalarAttnStatic:
    s_norm: TypedRMSNorm
    w_s_mv: Tensor
    lam_s_scale: Tensor
    s_head_dim: int
    s_metric_head_dim: int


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
    u_sum: Tensor
    u_sq_sum: Tensor
    ffn_anchor: Tensor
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
    readout_anchor: Tensor
    readout_centroid_sum: Tensor
    doc_start: Tensor
    prev_eod: Tensor


@dataclass(frozen=True, slots=True)
class _StepMasks:
    cur_pos_idx: Tensor
    cur_pos_scalar: Tensor
    n_len_w: Tensor
    valid: Tensor
    is_self: Tensor
    pos_range_w: Tensor
    reset: Tensor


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
    beta_1d, gamma_1d, tau_1d, lam_s_1d = attn.head_params(work_dtype)
    head_ref = attn.head_reference_scale(frame.vocab_scale, work_dtype).detach()
    r_pos = attn.compute_role_shifts(roles, work_dtype).detach()
    r_sq = (r_pos * r_pos).sum(dim=(-2, -1)).unsqueeze(-1)
    w_s_mv = torch.cat([w.detach() for w in sb.projection_weights()]).to(model_dtype)
    return _LayerStaticCache(
        w_uv=torch.cat([attn.w_proj.detach(), attn.w_v.detach()], dim=0).to(model_dtype),
        w_12=torch.cat([ffn.w1.detach(), ffn.w2.detach()], dim=0).to(model_dtype),
        head_ref_d2=(head_ref * head_ref) * REF_SCALE_WEIGHT,
        gamma_t=gamma_1d.detach().view(1, attn.n_heads, 1, 1),
        tau_t=tau_1d.detach().view(1, attn.n_heads, 1, 1),
        beta_attn=beta_1d.detach().view(1, attn.n_heads, 1, 1),
        log2_power=attn.radial_kernel.log2_power,
        bipolar=_BipolarStatic(r_pos=r_pos, r_sq=r_sq),
        scalar=_ScalarAttnStatic(
            s_norm=sb.s_norm,
            w_s_mv=w_s_mv,
            lam_s_scale=lam_s_1d.detach().view(1, attn.n_heads, 1, 1),
            s_head_dim=sb.s_head_dim,
            s_metric_head_dim=sb.s_metric_head_dim,
        ),
    )


def _squared_dist_query_to_cache(q_rel: Tensor, k_cache: Tensor, k_sq: Tensor) -> Tensor:
    q_sq = (q_rel * q_rel).sum(dim=-1, keepdim=True)
    dot = torch.matmul(q_rel, k_cache.transpose(-1, -2))
    return (q_sq + k_sq.unsqueeze(-2) - 2.0 * dot).clamp_min(0.0)


def _aggregate_attn_outputs(  # noqa: PLR0913
    attn: MetricGapAttention,
    l_st: _LayerDecodeState,
    x_s: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    alpha_and_d2: tuple[Tensor, Tensor],
    *,
    is_prefill: bool,
) -> tuple[Tensor, Tensor]:
    x, s = x_s
    v_self, v_src = v_pair
    alpha, d2_hat = alpha_and_d2
    seq_len = x.shape[1]
    v_agg_flat = torch.matmul(alpha.to(v_src.dtype), v_src) - v_self
    sv_src = l_st.sv_cache[:, :, :seq_len] if is_prefill else l_st.sv_cache
    s_agg_heads = torch.matmul(alpha.to(sv_src.dtype), sv_src)
    mean_d = (alpha * safe_sqrt(d2_hat)).sum(dim=-1)
    mean_d2 = (alpha * d2_hat).sum(dim=-1)
    return attn.combine_outputs(x, s, v_agg_flat, s_agg_heads, (mean_d, mean_d2))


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
        u_sum=torch.zeros(
            (batch_size, attn.n_metric_heads, attn.metric_head_ch * spatial_dim),
            device=dev,
            dtype=work_dtype,
        ),
        u_sq_sum=torch.zeros(
            (batch_size, attn.n_metric_heads), device=dev, dtype=work_dtype
        ),
        ffn_anchor=torch.zeros((batch_size, 1, 1, spatial_dim), device=dev, dtype=model_dtype),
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

    model: _AROModelProto
    work_dtype: torch.dtype
    model_dtype: torch.dtype
    emb: Tensor
    frame: EmergentSpatialFrame
    roles: Tensor
    init_scalar_table: Tensor
    layer_static: tuple[_LayerStaticCache, ...]
    frame_disp_mat: Tensor
    readout_gamma: Tensor
    eod_token_id: int | None
    _param_versions: tuple[tuple[int, int, torch.device, torch.dtype], ...]
    _compiled_layers: tuple[Callable[..., tuple[Tensor, Tensor]], ...] | None

    @torch.inference_mode()
    def __init__(self, model: _AROModelProto) -> None:
        """Freeze static vocabulary, spatial-frame, readout, and per-layer constants for `model`."""
        if fast_hopper_enabled():
            raise RuntimeError(
                "StaticInferenceSession requires strict reference mode; exit fast_hopper_mode() first"
            )
        self.model = model
        self._param_versions = model.param_versions()
        self.eod_token_id = model.cfg.eod_token_id
        self.emb = model.token_emb.detach().clone()
        self.model_dtype = self.emb.dtype
        self.work_dtype = work_float_dtype(self.model_dtype)
        self.frame = build_emergent_spatial_frame(self.emb, model.frame_contrasts)
        self.roles = frame_role_axes(self.frame, model.cfg.num_channels)
        self.init_scalar_table = model.encode_initial_scalars(
            self.emb.unsqueeze(0), self.frame
        ).squeeze(0).detach()
        self.layer_static = tuple(
            _prepare_layer_static(layer, self.frame, self.roles, self.work_dtype, self.model_dtype)
            for layer in model.aro_layers
        )
        self.frame_disp_mat = (
            self.frame.q_axes * self.frame.coord_scale.to(self.frame.q_axes.dtype)
        ).to(self.model_dtype)
        self.readout_gamma = alg_positive(model.log_gamma.detach().to(self.work_dtype))
        self._compiled_layers = None

    def _verify_model_unmodified(self) -> None:
        """Reject use under `fast_hopper_mode` or after model parameters were mutated/moved."""
        if fast_hopper_enabled():
            raise RuntimeError(
                "StaticInferenceSession requires strict reference mode; exit fast_hopper_mode() first"
            )
        if self.model.param_versions() != self._param_versions:
            raise RuntimeError(
                "Model parameters changed after StaticInferenceSession was constructed; "
                + "build a new StaticInferenceSession for the updated weights"
            )

    def compile_backbone_for_eval(self) -> None:
        """Compile each backbone layer independently for fast long-context evaluation."""
        self._verify_model_unmodified()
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

    def _d2_hat_from_points(self, pred_pts: Tensor) -> Tensor:
        return self.model.normalized_vocab_dist_sq(pred_pts, self.frame)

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
        self._verify_model_unmodified()
        seq_len = int(token_ids.shape[1])
        eff_tail = min(seq_len, max(1, n_tail))
        tail_start = seq_len - eff_tail
        starts = document_starts(token_ids, self.eod_token_id)
        x, s = self._run_backbone_full(
            token_ids, None if self.eod_token_id is None else starts
        )
        x_centered = document_center(x, starts)
        return self.model.readout_centered(
            x_centered[:, tail_start:],
            s[:, tail_start:],
            self.frame,
            frame_disp_mat=self.frame_disp_mat,
        )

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
            readout_anchor=torch.zeros(
                (batch_size, 1, 1, self.model.cfg.spatial_dim), device=dev, dtype=self.model_dtype
            ),
            readout_centroid_sum=torch.zeros(
                (batch_size, 1, 1, self.model.cfg.spatial_dim), device=dev, dtype=self.model_dtype
            ),
            doc_start=torch.zeros((batch_size,), device=dev, dtype=torch.long),
            prev_eod=torch.zeros((batch_size,), device=dev, dtype=torch.bool),
        )

    def _prefill_sem_dist(  # noqa: PLR0913
        self,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        u: Tensor,
        n_heads: int,
        *,
        starts: Tensor,
        in_last_doc: Tensor,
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
        u_mean = document_mean(u_flat_w, starts)
        u_sq_mean = document_mean(u_sq.unsqueeze(-1), starts).squeeze(-1)
        _ = l_st.u_sum.copy_(
            torch.where(in_last_doc[:, None, :, None], u_flat_w, 0.0).sum(dim=2)
        )
        _ = l_st.u_sq_sum.copy_(
            torch.where(in_last_doc[:, None, :], u_sq, 0.0).sum(dim=2)
        )
        mean_d2 = (2.0 * (u_sq_mean - (u_mean * u_mean).sum(dim=-1))).clamp_min(0.0)
        d_scale_m = safe_sqrt(mean_d2.unsqueeze(-1) + l_stat.head_ref_d2)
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
        x_s: tuple[Tensor, Tensor],
        doc_ctx: tuple[Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        x, s = x_s
        starts, valid_mask, in_last_doc = doc_ctx
        attn = layer.attn
        bsz, seq_len = x.shape[0], x.shape[1]
        x_origin = anchor_to_starts(x, starts, time_dim=1)
        _ = l_st.x0_anchor.copy_(x_origin[:, -1:])
        u, v_raw = attn.project_uv(x - x_origin, w_uv=l_stat.w_uv)
        v_flat = v_raw.permute(0, 2, 1, 3, 4).flatten(-2)
        l_st.v_cache[:, :, :seq_len] = v_flat
        d2_sem, d_scale = self._prefill_sem_dist(
            l_stat, l_st, u, attn.n_heads, starts=starts, in_last_doc=in_last_doc
        )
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
        sk_origin = anchor_to_starts(sk_raw, starts, time_dim=2)
        _ = l_st.sm_anchor.copy_(sk_origin[:, :, -1:])
        sq_rel = sq_raw - sk_origin
        sk_rel = sk_raw - sk_origin
        sk_sq = (sk_rel * sk_rel).sum(dim=-1)
        l_st.sm_cache[:, :, :seq_len] = sk_rel
        l_st.sm_sq_cache[:, :, :seq_len] = sk_sq
        d2_hat += sc.lam_s_scale * _squared_dist_query_to_cache(sq_rel, sk_rel, sk_sq)
        alpha = alg_gap_weights(
            d2_hat,
            l_stat.beta_attn,
            log2_power=l_stat.log2_power,
            mask=valid_mask,
            assume_nonempty_rows=True,
        )
        return _aggregate_attn_outputs(
            attn, l_st, (x, s), (v_flat, v_flat), (alpha, d2_hat), is_prefill=True
        )

    @staticmethod
    def _prefill_ffn_layer(  # noqa: PLR0913
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x: Tensor,
        s: Tensor,
        *,
        starts: Tensor,
        in_last_doc: Tensor,
    ) -> tuple[Tensor, Tensor]:
        x_origin = anchor_to_starts(x[:, :, :1, :], starts, time_dim=1)
        _ = l_st.ffn_anchor.copy_(x_origin[:, -1:])
        x_a = x - x_origin
        tok_mean = x_a.mean(dim=2, keepdim=True)
        _ = l_st.ffn_centroid_sum.copy_(
            torch.where(in_last_doc[:, :, None, None], tok_mean, 0.0).sum(dim=1, keepdim=True)
        )
        vc = x_a - document_mean(tok_mean.squeeze(2), starts).unsqueeze(2)
        return layer.geom_ffn.forward_centered(x, vc, s, w_12=l_stat.w_12)

    @staticmethod
    def _reset_anchor(anchor: Tensor, value: Tensor, step: _StepMasks) -> None:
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
        u_sq_t = (u_flat_w * u_flat_w).sum(dim=-1)
        _ = l_st.u_cache.index_copy_(2, step.cur_pos_idx, u_flat_w)
        _ = l_st.u_sq_cache.index_copy_(2, step.cur_pos_idx, u_sq_t)
        d2_un = _squared_dist_query_to_cache(u_flat_w, l_st.u_cache, l_st.u_sq_cache).masked_fill(
            step.is_self, 0.0
        )
        _ = l_st.u_sum.add_(u_flat_w.squeeze(2))
        _ = l_st.u_sq_sum.add_(u_sq_t.squeeze(2))
        mu_t = l_st.u_sum / step.n_len_w.unsqueeze(-1)
        mean_d2 = (2.0 * (l_st.u_sq_sum / step.n_len_w - (mu_t * mu_t).sum(dim=-1))).clamp_min(0.0)
        d_scale_m = safe_sqrt(
            mean_d2.view(bsz, u_t.shape[1], 1, 1) + l_stat.head_ref_d2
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
        u_t, v_raw_t = attn.project_uv(x_t - l_st.x0_anchor, w_uv=l_stat.w_uv)
        v_t = v_raw_t.permute(0, 2, 1, 3, 4).flatten(-2)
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
            attn, l_st, (x_t, s_t), (v_t, l_st.v_cache), (alpha, d2_hat), is_prefill=False
        )

    def _document_step(
        self, next_token_id: Tensor, cur_pos_idx: Tensor, state: IncrementalDecodeState
    ) -> _StepMasks:
        cur_pos_scalar = cur_pos_idx[0]
        is_eod = (
            torch.zeros((next_token_id.shape[0],), device=next_token_id.device, dtype=torch.bool)
            if self.eod_token_id is None
            else next_token_id[:, 0] == self.eod_token_id
        )
        reset = is_eod | state.prev_eod | (cur_pos_scalar == 0)
        _ = state.doc_start.copy_(torch.where(reset, cur_pos_scalar, state.doc_start))
        _ = state.prev_eod.copy_(is_eod)
        for l_st in state.layers:
            _ = l_st.u_sum.masked_fill_(reset.view(-1, 1, 1), 0.0)
            _ = l_st.u_sq_sum.masked_fill_(reset.unsqueeze(-1), 0.0)
            _ = l_st.ffn_centroid_sum.masked_fill_(reset.view(-1, 1, 1, 1), 0.0)
        _ = state.readout_centroid_sum.masked_fill_(reset.view(-1, 1, 1, 1), 0.0)
        in_doc = state.pos_range.unsqueeze(0) >= state.doc_start.unsqueeze(-1)
        return _StepMasks(
            cur_pos_idx=cur_pos_idx,
            cur_pos_scalar=cur_pos_scalar,
            n_len_w=(cur_pos_scalar + 1 - state.doc_start).to(self.work_dtype).unsqueeze(-1),
            valid=(in_doc & (state.pos_range <= cur_pos_scalar)).view(-1, 1, 1, state.capacity),
            is_self=(state.pos_range == cur_pos_scalar).view(1, 1, 1, -1),
            pos_range_w=state.pos_range_w,
            reset=reset,
        )

    def _decode_step_core(
        self, next_token_id: Tensor, cur_pos_idx: Tensor, state: IncrementalDecodeState
    ) -> Tensor:
        step = self._document_step(next_token_id, cur_pos_idx, state)
        n_len_m = step.n_len_w.to(self.model_dtype).view(-1, 1, 1, 1)
        x_t = self.emb[next_token_id]
        s_t = self.init_scalar_table[next_token_id]
        for layer, l_stat, l_st in zip(
            self.model.aro_layers, self.layer_static, state.layers, strict=True
        ):
            x_t, s_t = self._step_attention_layer(layer, l_stat, l_st, (x_t, s_t), step)
            self._reset_anchor(l_st.ffn_anchor, x_t[:, :, :1, :], step)
            x_a = x_t - l_st.ffn_anchor
            _ = l_st.ffn_centroid_sum.add_(x_a.mean(dim=2, keepdim=True))
            x_t, s_t = layer.geom_ffn.forward_centered(
                x_t, x_a - (l_st.ffn_centroid_sum / n_len_m), s_t, w_12=l_stat.w_12
            )
        self._reset_anchor(state.readout_anchor, x_t[:, :, :1, :], step)
        x_ra = x_t - state.readout_anchor
        _ = state.readout_centroid_sum.add_(x_ra.mean(dim=2, keepdim=True))
        return self.model.readout_centered(
            x_ra - (state.readout_centroid_sum / n_len_m),
            s_t,
            self.frame,
            frame_disp_mat=self.frame_disp_mat,
        )

    @torch.inference_mode()
    def decode_step_points(self, next_token_id: Tensor, state: IncrementalDecodeState) -> Tensor:
        """Advance growing-prefix `state` by one token `(B, 1)` returning predicted point `(B, 1, C, N)`."""
        self._verify_model_unmodified()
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
    def prefill_points(  # noqa: PLR0914
        self, prompt_ids: Tensor, *, max_capacity: int
    ) -> tuple[Tensor, IncrementalDecodeState]:
        """Batched document-aware prefill over `prompt_ids` returning `(last_point, state)`."""
        self._verify_model_unmodified()
        bsz, prompt_len = prompt_ids.shape
        if prompt_len <= 0:
            raise ValueError("prompt_ids must have non-zero sequence length")
        state = self._alloc_decode_state(bsz, max(max_capacity, prompt_len))
        starts = document_starts(prompt_ids, self.eod_token_id)
        last_start = starts[:, -1]
        _ = state.doc_start.copy_(last_start)
        if self.eod_token_id is not None:
            _ = state.prev_eod.copy_(prompt_ids[:, -1] == self.eod_token_id)
        same_doc = starts[:, None, :, None] == starts[:, None, None, :]
        valid_mask = same_doc & cached_causal_mask(prompt_len, prompt_ids.device)
        in_last_doc = state.pos_range[:prompt_len].unsqueeze(0) >= last_start.unsqueeze(-1)
        doc_ctx = (starts, valid_mask, in_last_doc)
        x = self.emb[prompt_ids]
        s = self.init_scalar_table[prompt_ids]
        for layer, l_stat, l_st in zip(
            self.model.aro_layers, self.layer_static, state.layers, strict=True
        ):
            x, s = self._prefill_attention_layer(layer, l_stat, l_st, (x, s), doc_ctx)
            x, s = self._prefill_ffn_layer(
                layer, l_stat, l_st, x, s, starts=starts, in_last_doc=in_last_doc
            )
        r_origin = anchor_to_starts(x[:, :, :1, :], starts, time_dim=1)
        _ = state.readout_anchor.copy_(r_origin[:, -1:])
        x_ra = x - r_origin
        r_tok_mean = x_ra.mean(dim=2, keepdim=True)
        _ = state.readout_centroid_sum.copy_(
            torch.where(in_last_doc[:, :, None, None], r_tok_mean, 0.0).sum(dim=1, keepdim=True)
        )
        last_len = (prompt_len - last_start).to(self.model_dtype).view(-1, 1, 1, 1)
        pred_last = self.model.readout_centered(
            x_ra[:, -1:] - state.readout_centroid_sum / last_len,
            s[:, -1:],
            self.frame,
            frame_disp_mat=self.frame_disp_mat,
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
        forbidden_token_ids: Sequence[int] | None = None,
    ) -> Tensor:
        greedy = temperature <= 0.0
        probs = self.probs_from_points(
            pred_pts, temperature=1.0 if greedy else temperature
        ).squeeze(1)
        if forbidden_token_ids:
            # Zero forbidden control IDs *after* computing the full algebraic-gap distribution
            # so ARO's minimum-gap geometry over all V vocabulary rows stays exact.
            probs = probs.clone()
            idx = torch.tensor(list(forbidden_token_ids), device=probs.device, dtype=torch.long)
            _ = probs.index_fill_(-1, idx, 0.0)
            mass = probs.sum(dim=-1, keepdim=True)
            if not bool((mass > 0.0).all()):
                raise ValueError("Constrained decoding zeroed all probability mass")
            probs /= mass
        return sample_from_probs(
            probs,
            greedy=greedy,
            top_k=top_k,
            generator=generator,
        )

    def generate(  # noqa: PLR0913
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        generator: torch.Generator | None = None,
        forbidden_token_ids: Sequence[int] | None = None,
        stop_token_ids: Sequence[int] | None = None,
    ) -> Tensor:
        """Autoregressively generate tokens under exact growing-prefix `O(t)` incremental caching.

        When `stop_token_ids` is provided, tracks per-row stop state and stops early once every
        row has emitted a stop token (holding stopped rows on their stop token).
        """
        with torch.inference_mode():
            bsz, prompt_len = prompt_ids.shape
            out = torch.empty(
                (bsz, prompt_len + max_new_tokens), dtype=prompt_ids.dtype, device=prompt_ids.device
            )
            out[:, :prompt_len] = prompt_ids
            stop_set = (
                torch.tensor(list(stop_token_ids), device=prompt_ids.device, dtype=prompt_ids.dtype)
                if stop_token_ids
                else None
            )
            finished = torch.zeros((bsz, 1), dtype=torch.bool, device=prompt_ids.device)
            generated_steps = 0
            if max_new_tokens > 0:
                pts, state = self.prefill_points(
                    prompt_ids, max_capacity=prompt_len + max_new_tokens
                )
                for step in range(max_new_tokens):
                    next_tok = self._sample_from_points(
                        pts,
                        temperature=temperature,
                        top_k=top_k,
                        generator=generator,
                        forbidden_token_ids=forbidden_token_ids,
                    )
                    if stop_set is not None:
                        prev_stop = out[:, prompt_len + step - 1 : prompt_len + step] if step > 0 else next_tok
                        next_tok = torch.where(finished, prev_stop, next_tok)
                        hit_stop = (next_tok.unsqueeze(-1) == stop_set).any(dim=-1)
                        finished |= hit_stop
                    out[:, prompt_len + step : prompt_len + step + 1] = next_tok
                    generated_steps = step + 1
                    if stop_set is not None and bool(finished.all()):
                        break
                    if step + 1 < max_new_tokens:
                        pts = self.decode_step_points(next_tok, state)
        return out[:, : prompt_len + generated_steps].clone()

    def generate_rolling(  # noqa: PLR0913
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        generator: torch.Generator | None = None,
        forbidden_token_ids: Sequence[int] | None = None,
        stop_token_ids: Sequence[int] | None = None,
    ) -> Tensor:
        """Autoregressively generate tokens under exact rolling `max_seq_len` selected-row readout."""
        with torch.inference_mode():
            bsz, prompt_len = prompt_ids.shape
            out = torch.empty(
                (bsz, prompt_len + max_new_tokens), dtype=prompt_ids.dtype, device=prompt_ids.device
            )
            out[:, :prompt_len] = prompt_ids
            max_win = self.model.cfg.max_seq_len
            stop_set = (
                torch.tensor(list(stop_token_ids), device=prompt_ids.device, dtype=prompt_ids.dtype)
                if stop_token_ids
                else None
            )
            finished = torch.zeros((bsz, 1), dtype=torch.bool, device=prompt_ids.device)
            generated_steps = 0
            for step in range(max_new_tokens):
                end = prompt_len + step
                ctx = out[:, max(0, end - max_win) : end]
                pts = self.forward_tail_points(ctx, n_tail=1)
                next_tok = self._sample_from_points(
                    pts,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                    forbidden_token_ids=forbidden_token_ids,
                )
                if stop_set is not None:
                    prev_stop = out[:, end - 1 : end] if step > 0 else next_tok
                    next_tok = torch.where(finished, prev_stop, next_tok)
                    hit_stop = (next_tok.unsqueeze(-1) == stop_set).any(dim=-1)
                    finished |= hit_stop
                out[:, end : end + 1] = next_tok
                generated_steps = step + 1
                if stop_set is not None and bool(finished.all()):
                    break
        return out[:, : prompt_len + generated_steps].clone()
