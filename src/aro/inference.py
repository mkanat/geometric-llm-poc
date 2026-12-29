"""Static inference session and exact `O(t)` incremental decoding for ARO (Arm C).

Delegates all model math (initial scalar encoding, head parameter transforms, attention output
combination, geometric/scalar FFN, and spatial-frame readout) directly to `AROLanguageModel`
and `AROLayer` so prefill, incremental decode, and selected-row tail scoring stay bit-close to
eager execution while owning only static precomputation and KV/anchor cache management.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast, final

import torch

from aro.geometry import (
    alg_gap_components,
    alg_gap_log_probs,
    alg_gap_weights,
    alg_positive,
    anchor_to_starts,
    build_emergent_spatial_frame,
    check_temperature,
    document_starts,
    frame_role_axes,
    safe_div,
    safe_sqrt,
    time_ruler_dist_sq,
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


DECODE_GRAPH_WARMUP = 4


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
    def training(self) -> bool: ...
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

    def vocab_gap_scores(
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
    session_id: int = 0
    param_versions: tuple[tuple[int, int, torch.device, torch.dtype], ...] = ()
    graph_replays: int = 0


@dataclass(frozen=True, slots=True)
class ActionBatch:
    """Rollout action batch sliced strictly to per-trajectory first stop (`POST_TRAINING.md` §5)."""

    prompt_ids: tuple[tuple[int, ...], ...]
    action_ids: tuple[tuple[int, ...], ...]
    behavior_log_probs: tuple[tuple[float, ...], ...]
    stop_reasons: tuple[Literal["im_end", "eod_error", "max_tokens"], ...]
    group_indices: tuple[int, ...]


def fork_state(state: IncrementalDecodeState, repeats: int) -> IncrementalDecodeState:
    """Duplicate a live prefix `IncrementalDecodeState` into `B * repeats` independent rows."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    def _dup(t: Tensor) -> Tensor:
        return t.repeat_interleave(repeats, dim=0)

    return IncrementalDecodeState(
        cur_len=state.cur_len,
        capacity=state.capacity,
        pos_range=state.pos_range.clone(),
        pos_range_w=state.pos_range_w.clone(),
        layers=[
            _LayerDecodeState(
                x0_anchor=_dup(l_st.x0_anchor),
                u_cache=_dup(l_st.u_cache),
                u_sq_cache=_dup(l_st.u_sq_cache),
                v_cache=_dup(l_st.v_cache),
                u_sum=_dup(l_st.u_sum),
                u_sq_sum=_dup(l_st.u_sq_sum),
                ffn_anchor=_dup(l_st.ffn_anchor),
                ffn_centroid_sum=_dup(l_st.ffn_centroid_sum),
                u_role_proj=_dup(l_st.u_role_proj),
                sm_anchor=_dup(l_st.sm_anchor),
                sm_cache=_dup(l_st.sm_cache),
                sm_sq_cache=_dup(l_st.sm_sq_cache),
                sv_cache=_dup(l_st.sv_cache),
            )
            for l_st in state.layers
        ],
        readout_anchor=_dup(state.readout_anchor),
        readout_centroid_sum=_dup(state.readout_centroid_sum),
        doc_start=_dup(state.doc_start),
        prev_eod=_dup(state.prev_eod),
        session_id=state.session_id,
        param_versions=state.param_versions,
    )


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
    r_pos = attn.compute_role_shifts(roles, work_dtype).detach().flatten(-2)
    r_sq = (r_pos * r_pos).sum(dim=-1, keepdim=True)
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


def _squared_dist_query_to_cache(
    q_rel: Tensor, k_cache: Tensor, k_sq: Tensor, *, q_sq: Tensor | None = None
) -> Tensor:
    if q_sq is None:
        q_sq = (q_rel * q_rel).sum(dim=-1, keepdim=True)
    dot = torch.matmul(q_rel, k_cache.transpose(-1, -2))
    return (q_sq + k_sq.unsqueeze(-2) - 2.0 * dot).clamp_min(0.0)


def _aggregate_attn_outputs(
    attn: MetricGapAttention,
    l_st: _LayerDecodeState,
    x_s: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    alpha_and_d2: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    x, s = x_s
    v_self, v_src = v_pair
    alpha, d2_hat = alpha_and_d2
    v_agg_flat = torch.matmul(alpha.to(v_src.dtype), v_src) - v_self
    s_agg_heads = torch.matmul(alpha.to(l_st.sv_cache.dtype), l_st.sv_cache)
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


def _make_compiled_decode_layer(
    layer: AROLayer,
) -> Callable[
    [StaticInferenceSession, _LayerStaticCache, _LayerDecodeState, Tensor, Tensor, _StepMasks, Tensor],
    tuple[Tensor, Tensor],
]:
    def _step(  # noqa: PLR0913, PLR0917
        sess: StaticInferenceSession,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x_t: Tensor,
        s_t: Tensor,
        step: _StepMasks,
        n_len_m: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return sess.decode_layer_step(layer, l_stat, l_st, x_t, s_t, step, n_len_m)

    return cast(
        "Callable[[StaticInferenceSession, _LayerStaticCache, _LayerDecodeState, Tensor, Tensor, _StepMasks, Tensor], tuple[Tensor, Tensor]]",
        torch.compile(_step, dynamic=True),
    )


def compile_decode_layers(
    model: _AROModelProto,
) -> tuple[
    Callable[
        [StaticInferenceSession, _LayerStaticCache, _LayerDecodeState, Tensor, Tensor, _StepMasks, Tensor],
        tuple[Tensor, Tensor],
    ],
    ...,
]:
    """Compile each backbone layer's incremental decode step once (`dynamic=True`) for reuse across sessions."""
    return tuple(_make_compiled_decode_layer(layer) for layer in model.aro_layers)


@final
class StaticInferenceSession:
    """Immutable eval-mode inference session with selected-row readout and exact `O(t)` decoding."""

    model: _AROModelProto
    graph_decode: bool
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
    _compiled_decode_layers: (
        tuple[
            Callable[
                [
                    StaticInferenceSession,
                    _LayerStaticCache,
                    _LayerDecodeState,
                    Tensor,
                    Tensor,
                    _StepMasks,
                    Tensor,
                ],
                tuple[Tensor, Tensor],
            ],
            ...,
        ]
        | None
    )

    @torch.inference_mode()
    def __init__(
        self,
        model: _AROModelProto,
        *,
        graph_decode: bool = False,
        compiled_decode_layers: Sequence[
            Callable[
                [
                    StaticInferenceSession,
                    _LayerStaticCache,
                    _LayerDecodeState,
                    Tensor,
                    Tensor,
                    _StepMasks,
                    Tensor,
                ],
                tuple[Tensor, Tensor],
            ]
        ]
        | None = None,
    ) -> None:
        """Freeze static vocabulary, spatial-frame, readout, and per-layer constants for `model`."""
        if fast_hopper_enabled():
            raise RuntimeError(
                "StaticInferenceSession requires strict reference mode; exit fast_hopper_mode() first"
            )
        if graph_decode:
            strict = torch.are_deterministic_algorithms_enabled() and torch.get_float32_matmul_precision() == "highest"
            if (
                model.training or model.token_emb.device.type != "cuda" or model.token_emb.dtype != torch.float32
                or not compiled_decode_layers or not strict
            ):
                raise ValueError("Graph decoding requires deterministic compiled CUDA FP32 evaluation")
        self.graph_decode = graph_decode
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
        self._compiled_decode_layers = (
            None if compiled_decode_layers is None else tuple(compiled_decode_layers)
        )

    def verify_state_fresh(self, state: IncrementalDecodeState) -> None:
        """Reject decode states created under a different session or stale weight generation."""
        self._verify_model_unmodified()
        if state.session_id != id(self) or state.param_versions != self._param_versions:
            raise RuntimeError(
                "IncrementalDecodeState belongs to a different or stale StaticInferenceSession"
            )

    def _verify_model_unmodified(self) -> None:
        """Reject use under `fast_hopper_mode` or after model parameters were mutated/moved."""
        if fast_hopper_enabled():
            raise RuntimeError(
                "StaticInferenceSession requires strict reference mode; exit fast_hopper_mode() first"
            )
        if self.model.param_versions() != self._param_versions:
            raise RuntimeError(
                "Model parameters changed after StaticInferenceSession was constructed; "
                + "session is stale — build a new StaticInferenceSession for the updated weights"
            )

    def _run_backbone_full(
        self, token_ids: Tensor, starts: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        x = self.emb[token_ids]
        s = self.init_scalar_table[token_ids]
        for layer, cache in zip(self.model.aro_layers, self.layer_static, strict=True):
            x, s = layer.forward(
                x,
                s,
                ref_scale=self.frame.vocab_scale,
                frame_axes=self.roles,
                packed_scalar=cache.scalar.w_s_mv,
                starts=starts,
            )
        return x, s

    def _d2_hat_from_points(self, pred_pts: Tensor) -> Tensor:
        return self.model.vocab_gap_scores(pred_pts, self.frame)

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

    def _forward_tail_points_unchecked(self, token_ids: Tensor, *, n_tail: int) -> Tensor:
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
    def forward_tail_points(self, token_ids: Tensor, *, n_tail: int) -> Tensor:
        """Compute predicted points `(B, n_tail, C, N)` scoring only the last `n_tail` positions."""
        self._verify_model_unmodified()
        return self._forward_tail_points_unchecked(token_ids, n_tail=n_tail)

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
            session_id=id(self),
            param_versions=self._param_versions,
        )

    def _prefill_attention_layer(  # noqa: PLR0913, PLR0914, PLR0915
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x_s: tuple[Tensor, Tensor],
        doc_ctx: tuple[Tensor, Tensor],
        *,
        pos_ctx: tuple[Tensor, Tensor],
        tile_size: int,
    ) -> tuple[Tensor, Tensor]:
        """Memory-bounded query-tiled prefill avoiding dense `(B, H, L, L)` distance matrices."""
        x, s = x_s
        starts, in_last_doc = doc_ctx
        pos_idx, pos_w = pos_ctx
        attn = layer.attn
        bsz, seq_len = x.shape[0], x.shape[1]
        x_origin = anchor_to_starts(x, starts, time_dim=1)
        _ = l_st.x0_anchor.copy_(x_origin[:, -1:])
        u, v_raw = attn.project_uv(x - x_origin, w_uv=l_stat.w_uv)
        v_flat = v_raw.permute(0, 2, 1, 3, 4).flatten(-2)
        l_st.v_cache[:, :, :seq_len] = v_flat

        u_flat_w = u.flatten(-2).to(self.work_dtype)
        u_sq = (u_flat_w * u_flat_w).sum(dim=-1)
        l_st.u_cache[:, :, :seq_len] = u_flat_w
        l_st.u_sq_cache[:, :, :seq_len] = u_sq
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
        d_scale = d_scale_m.repeat_interleave(2, dim=1)
        bp = l_stat.bipolar
        proj_role = (u_flat_w * bp.r_pos).sum(dim=-1)
        l_st.u_role_proj[:, :, :seq_len] = proj_role

        sc = l_stat.scalar
        m_total = attn.n_heads * sc.s_metric_head_dim
        shape_hd = (bsz, seq_len, attn.n_heads, sc.s_metric_head_dim)
        proj = scalar_projection(sc.s_norm.forward(s), sc.w_s_mv)
        sq_raw = _scalar_metric_heads(proj[:, :, :m_total], shape_hd, self.work_dtype)
        sk_raw = _scalar_metric_heads(proj[:, :, m_total : 2 * m_total], shape_hd, self.work_dtype)
        sv_full = (
            proj[:, :, 2 * m_total :]
            .view(bsz, seq_len, attn.n_heads, sc.s_head_dim)
            .permute(0, 2, 1, 3)
        )
        l_st.sv_cache[:, :, :seq_len] = sv_full
        sk_origin = anchor_to_starts(sk_raw, starts, time_dim=2)
        _ = l_st.sm_anchor.copy_(sk_origin[:, :, -1:])
        sq_rel = sq_raw - sk_origin
        sk_rel = sk_raw - sk_origin
        sk_sq = (sk_rel * sk_rel).sum(dim=-1)
        l_st.sm_cache[:, :, :seq_len] = sk_rel
        l_st.sm_sq_cache[:, :, :seq_len] = sk_sq

        v_agg_parts: list[Tensor] = []
        s_agg_parts: list[Tensor] = []
        md_parts: list[Tensor] = []
        md2_parts: list[Tensor] = []

        for q0 in range(0, seq_len, tile_size):
            q1 = min(seq_len, q0 + tile_size)
            q_len = q1 - q0
            k_len = q1
            u_q = u_flat_w[:, :, q0:q1]
            u_k = u_flat_w[:, :, :k_len]
            u_sq_q = u_sq[:, :, q0:q1]
            u_sq_k = u_sq[:, :, :k_len]
            d2_un = (
                u_sq_q.unsqueeze(-1)
                + u_sq_k.unsqueeze(-2)
                - 2.0 * torch.matmul(u_q, u_k.transpose(-1, -2))
            ).clamp_min(0.0)
            is_self = pos_idx[q0:q1].unsqueeze(-1) == pos_idx[:k_len].unsqueeze(0)
            d2_un = d2_un.masked_fill(is_self, 0.0)
            shift = 2.0 * (
                proj_role[:, :, q0:q1].unsqueeze(-1) - proj_role[:, :, :k_len].unsqueeze(-2)
            )
            base = d2_un + bp.r_sq
            d2_sem = torch.stack(
                [(base + shift).clamp_min(0.0), (base - shift).clamp_min(0.0)], dim=-3
            ).reshape(bsz, attn.n_heads, q_len, k_len)

            d_scale_q = d_scale[:, :, q0:q1]
            phi = (pos_w[q0:q1].unsqueeze(-1) - pos_w[:k_len].unsqueeze(0)).abs().view(
                1, 1, q_len, k_len
            )
            d2_hat = safe_div(
                d2_sem + time_ruler_dist_sq(l_stat.gamma_t, d_scale_q, phi, l_stat.tau_t),
                d_scale_q * d_scale_q,
            )
            d2_hat += sc.lam_s_scale * _squared_dist_query_to_cache(
                sq_rel[:, :, q0:q1], sk_rel[:, :, :k_len], sk_sq[:, :, :k_len]
            )
            same_doc_t = starts[:, None, q0:q1, None] == starts[:, None, None, :k_len]
            causal_t = pos_idx[q0:q1].unsqueeze(-1) >= pos_idx[:k_len].unsqueeze(0)
            alpha = alg_gap_weights(
                d2_hat,
                l_stat.beta_attn,
                log2_power=l_stat.log2_power,
                mask=same_doc_t & causal_t,
            )
            v_agg_parts.append(
                torch.matmul(alpha.to(v_flat.dtype), v_flat[:, :, :k_len]) - v_flat[:, :, q0:q1]
            )
            s_agg_parts.append(torch.matmul(alpha.to(sv_full.dtype), sv_full[:, :, :k_len]))
            md_parts.append((alpha * safe_sqrt(d2_hat)).sum(dim=-1))
            md2_parts.append((alpha * d2_hat).sum(dim=-1))

        if len(v_agg_parts) == 1:
            return attn.combine_outputs(
                x, s, v_agg_parts[0], s_agg_parts[0], (md_parts[0], md2_parts[0])
            )
        return attn.combine_outputs(
            x,
            s,
            torch.cat(v_agg_parts, dim=2),
            torch.cat(s_agg_parts, dim=2),
            (torch.cat(md_parts, dim=2), torch.cat(md2_parts, dim=2)),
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
        d2_un = _squared_dist_query_to_cache(
            u_flat_w, l_st.u_cache, l_st.u_sq_cache, q_sq=u_sq_t.unsqueeze(-1)
        ).masked_fill(step.is_self, 0.0)
        _ = l_st.u_sum.add_(u_flat_w.squeeze(2))
        _ = l_st.u_sq_sum.add_(u_sq_t.squeeze(2))
        mu_t = l_st.u_sum / step.n_len_w.unsqueeze(-1)
        mean_d2 = (2.0 * (l_st.u_sq_sum / step.n_len_w - (mu_t * mu_t).sum(dim=-1))).clamp_min(0.0)
        d_scale_m = safe_sqrt(
            mean_d2.view(bsz, u_t.shape[1], 1, 1) + l_stat.head_ref_d2
        )
        bp = l_stat.bipolar
        proj_t = (u_flat_w * bp.r_pos).sum(dim=-1)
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
        )
        return _aggregate_attn_outputs(
            attn, l_st, (x_t, s_t), (v_t, l_st.v_cache), (alpha, d2_hat)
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

    def decode_layer_step(  # noqa: PLR0913, PLR0917
        self,
        layer: AROLayer,
        l_stat: _LayerStaticCache,
        l_st: _LayerDecodeState,
        x_t: Tensor,
        s_t: Tensor,
        step: _StepMasks,
        n_len_m: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run one incremental decode layer (attention + FFN) for eager or compiled execution."""
        x_t, s_t = self._step_attention_layer(layer, l_stat, l_st, (x_t, s_t), step)
        self._reset_anchor(l_st.ffn_anchor, x_t[:, :, :1, :], step)
        x_a = x_t - l_st.ffn_anchor
        _ = l_st.ffn_centroid_sum.add_(x_a.mean(dim=2, keepdim=True))
        return layer.geom_ffn.forward_centered(
            x_t, x_a - (l_st.ffn_centroid_sum / n_len_m), s_t, w_12=l_stat.w_12
        )

    def _decode_step_core(
        self, next_token_id: Tensor, cur_pos_idx: Tensor, state: IncrementalDecodeState
    ) -> Tensor:
        step = self._document_step(next_token_id, cur_pos_idx, state)
        n_len_m = step.n_len_w.to(self.model_dtype).view(-1, 1, 1, 1)
        x_t = self.emb[next_token_id]
        s_t = self.init_scalar_table[next_token_id]
        if self._compiled_decode_layers is not None:
            for fn, l_stat, l_st in zip(
                self._compiled_decode_layers, self.layer_static, state.layers, strict=True
            ):
                x_t, s_t = fn(self, l_stat, l_st, x_t, s_t, step, n_len_m)
        else:
            for layer, l_stat, l_st in zip(
                self.model.aro_layers, self.layer_static, state.layers, strict=True
            ):
                x_t, s_t = self.decode_layer_step(layer, l_stat, l_st, x_t, s_t, step, n_len_m)
        self._reset_anchor(state.readout_anchor, x_t[:, :, :1, :], step)
        x_ra = x_t - state.readout_anchor
        _ = state.readout_centroid_sum.add_(x_ra.mean(dim=2, keepdim=True))
        return self.model.readout_centered(
            x_ra - (state.readout_centroid_sum / n_len_m),
            s_t,
            self.frame,
            frame_disp_mat=self.frame_disp_mat,
        )

    def _decode_step_unchecked(
        self, next_token_id: Tensor, state: IncrementalDecodeState
    ) -> Tensor:
        cur_pos_idx = state.pos_range[state.cur_len : state.cur_len + 1]
        pred_t = self._decode_step_core(next_token_id, cur_pos_idx, state)
        state.cur_len += 1
        return pred_t

    def _capture_action_step(
        self, ids: Tensor, position: Tensor, state: IncrementalDecodeState
    ) -> Callable[[], Tensor]:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self._decode_step_core(ids, position, state)

        def replay() -> Tensor:
            graph.replay()
            # The graph owns one output slot. Later replays must not overwrite a caller's result.
            return output.clone()

        return replay

    @torch.inference_mode()
    def action_stepper(self, state: IncrementalDecodeState) -> Callable[[Tensor], Tensor]:
        """Bind one action batch to its cache. Sampling, positions and stopping stay outside capture."""
        self.verify_state_fresh(state)
        if not self.graph_decode:
            @torch.inference_mode()
            def direct(tokens: Tensor) -> Tensor:
                if state.cur_len >= state.capacity:
                    raise ValueError("Action batch exceeds decode state capacity")
                return self._decode_step_unchecked(tokens, state)

            return direct
        ids = torch.empty((state.doc_start.shape[0], 1), device=self.emb.device, dtype=torch.long)
        position = torch.empty(1, device=self.emb.device, dtype=torch.long)
        capture_at = state.cur_len + DECODE_GRAPH_WARMUP
        replay: Callable[[], Tensor] | None = None

        @torch.inference_mode()
        def advance(tokens: Tensor) -> Tensor:
            nonlocal replay
            if state.cur_len >= state.capacity:
                raise ValueError("Action batch exceeds decode state capacity")
            if tokens.shape != ids.shape or tokens.dtype != ids.dtype or tokens.device != ids.device:
                raise ValueError("Incompatible token input for captured action batch")
            _ = ids.copy_(tokens)
            _ = position.copy_(state.pos_range[state.cur_len : state.cur_len + 1])
            if state.cur_len < capture_at:
                points = self._decode_step_core(ids, position, state)
            else:
                if replay is None:
                    replay = self._capture_action_step(ids, position, state)
                # Capture records operations only. Replay the first captured step exactly once too.
                points = replay()
                state.graph_replays += 1
            state.cur_len += 1
            return points

        return advance

    @torch.inference_mode()
    def decode_step_points(self, next_token_id: Tensor, state: IncrementalDecodeState) -> Tensor:
        """Advance growing-prefix `state` by one token `(B, 1)` returning predicted point `(B, 1, C, N)`."""
        self.verify_state_fresh(state)
        if state.cur_len >= state.capacity:
            raise ValueError(
                f"IncrementalDecodeState capacity ({state.capacity}) exceeded at cur_len={state.cur_len}"
            )
        return self._decode_step_unchecked(next_token_id, state)

    @torch.inference_mode()
    def decode_step_probs(self, next_token_id: Tensor, state: IncrementalDecodeState) -> Tensor:
        """Advance `state` by one token `(B, 1)` returning exact next-token probabilities `(B, V)`."""
        return self.probs_from_points(self.decode_step_points(next_token_id, state)).squeeze(1)

    def _prefill_points_unchecked(
        self, prompt_ids: Tensor, *, max_capacity: int, tile_size: int = 256
    ) -> tuple[Tensor, IncrementalDecodeState]:
        bsz, prompt_len = prompt_ids.shape
        if prompt_len <= 0:
            raise ValueError("prompt_ids must have non-zero sequence length")
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}")
        state = self._alloc_decode_state(bsz, max(max_capacity, prompt_len))
        starts = document_starts(prompt_ids, self.eod_token_id)
        last_start = starts[:, -1]
        _ = state.doc_start.copy_(last_start)
        if self.eod_token_id is not None:
            _ = state.prev_eod.copy_(prompt_ids[:, -1] == self.eod_token_id)
        pos_ctx = (state.pos_range[:prompt_len], state.pos_range_w[:prompt_len])
        in_last_doc = pos_ctx[0].unsqueeze(0) >= last_start.unsqueeze(-1)
        x = self.emb[prompt_ids]
        s = self.init_scalar_table[prompt_ids]
        for layer, l_stat, l_st in zip(
            self.model.aro_layers, self.layer_static, state.layers, strict=True
        ):
            x, s = self._prefill_attention_layer(
                layer,
                l_stat,
                l_st,
                (x, s),
                (starts, in_last_doc),
                pos_ctx=pos_ctx,
                tile_size=tile_size,
            )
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
    def prefill_points(
        self, prompt_ids: Tensor, *, max_capacity: int, tile_size: int = 256
    ) -> tuple[Tensor, IncrementalDecodeState]:
        """Batched document-aware prefill over `prompt_ids` returning `(last_point, state)`."""
        self._verify_model_unmodified()
        return self._prefill_points_unchecked(
            prompt_ids, max_capacity=max_capacity, tile_size=tile_size
        )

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
        forbidden_idx: Tensor | None = None,
    ) -> Tensor:
        greedy = temperature <= 0.0
        probs = self.probs_from_points(
            pred_pts, temperature=1.0 if greedy else temperature
        ).squeeze(1)
        if forbidden_idx is not None:
            # Zero forbidden control IDs *after* computing the full algebraic-gap distribution
            # so ARO's minimum-gap geometry over all V vocabulary rows stays exact.
            _ = probs.index_fill_(-1, forbidden_idx, 0.0)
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

    def _generate(  # noqa: PLR0913
        self,
        prompt_ids: Tensor,
        next_points: Callable[[Tensor, int], Tensor],
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        generator: torch.Generator | None,
        forbidden_token_ids: Sequence[int] | None,
        stop_token_ids: Sequence[int] | None,
    ) -> Tensor:
        """Sample tokens after `prompt_ids`, where `next_points(out, end)` predicts from `out[:, :end]`."""
        self._verify_model_unmodified()
        with torch.inference_mode():
            bsz, prompt_len = prompt_ids.shape
            dev = prompt_ids.device
            out = torch.empty((bsz, prompt_len + max_new_tokens), dtype=prompt_ids.dtype, device=dev)
            out[:, :prompt_len] = prompt_ids
            forbidden_idx = (
                torch.tensor(list(forbidden_token_ids), device=dev, dtype=torch.long)
                if forbidden_token_ids
                else None
            )
            stop_set = (
                torch.tensor(list(stop_token_ids), device=dev, dtype=prompt_ids.dtype)
                if stop_token_ids
                else None
            )
            finished = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
            out_len = prompt_len
            while out_len < prompt_len + max_new_tokens:
                next_tok = self._sample_from_points(
                    next_points(out, out_len),
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                    forbidden_idx=forbidden_idx,
                )
                if stop_set is not None:
                    next_tok = torch.where(finished, out[:, out_len - 1 : out_len], next_tok)
                    finished |= (next_tok.unsqueeze(-1) == stop_set).any(dim=-1)
                out[:, out_len : out_len + 1] = next_tok
                out_len += 1
                if stop_set is not None and bool(finished.all()):
                    break
        return out[:, :out_len].clone()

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
        state: IncrementalDecodeState | None = None

        def next_points(out: Tensor, end: int) -> Tensor:
            nonlocal state
            if state is None:
                pts, state = self._prefill_points_unchecked(prompt_ids, max_capacity=out.shape[1])
                return pts
            return self._decode_step_unchecked(out[:, end - 1 : end], state)

        return self._generate(
            prompt_ids,
            next_points,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            forbidden_token_ids=forbidden_token_ids,
            stop_token_ids=stop_token_ids,
        )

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
        max_win = self.model.cfg.max_seq_len

        def next_points(out: Tensor, end: int) -> Tensor:
            return self._forward_tail_points_unchecked(out[:, max(0, end - max_win) : end], n_tail=1)

        return self._generate(
            prompt_ids,
            next_points,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            forbidden_token_ids=forbidden_token_ids,
            stop_token_ids=stop_token_ids,
        )

    def _left_fill_eod_prompts(self, prompts: Sequence[Sequence[int]]) -> Tensor:
        if not prompts:
            raise ValueError("sample_actions requires at least one prompt")
        if self.eod_token_id is None:
            lens = {len(p) for p in prompts}
            if len(lens) > 1:
                raise ValueError("Variable-length prompt batching requires an eod_token_id for left-fill")
            fill_id = 0
        else:
            fill_id = self.eod_token_id
        if any(len(p) == 0 for p in prompts):
            raise ValueError("Every prompt must be non-empty")
        max_len = max(len(p) for p in prompts)
        rows = [[fill_id] * (max_len - len(p)) + [int(t) for t in p] for p in prompts]
        return torch.tensor(rows, dtype=torch.long, device=self.emb.device)

    @torch.inference_mode()
    def sample_actions(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
        self,
        prompt_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        temperature: float = 1.0,
        top_k: int = 0,
        im_end_token_id: int = 2,
        seeds: Sequence[int] | None = None,
        tile_size: int = 256,
        check_every: int = 8,
        max_new_tokens_per_prompt: Sequence[int] | None = None,
    ) -> ActionBatch:
        """Prefill once per prompt with EOD left-fill, fork by `group_size`, and sample exact behavior actions.

        Records draw-time algebraic log-probabilities, checks batch completion every `check_every` steps,
        and slices each trajectory strictly to its first stop token (zero repeated stop padding).
        """
        self._verify_model_unmodified()
        if max_new_tokens <= 0 or group_size < 1:
            raise ValueError("max_new_tokens and group_size must be positive")
        n_prompts = len(prompt_ids)
        total_rows = n_prompts * group_size
        if seeds is not None and len(seeds) != total_rows:
            raise ValueError(f"Expected {total_rows} per-trajectory seeds, got {len(seeds)}")
        if max_new_tokens_per_prompt is not None:
            if len(max_new_tokens_per_prompt) != n_prompts:
                raise ValueError(
                    f"Expected {n_prompts} per-prompt token limits, got {len(max_new_tokens_per_prompt)}"
                )
            if any(m <= 0 for m in max_new_tokens_per_prompt):
                raise ValueError("Every per-prompt max_new_tokens limit must be positive")
            eff_max_new = max(max_new_tokens_per_prompt)
        else:
            eff_max_new = max_new_tokens

        padded = self._left_fill_eod_prompts(prompt_ids)
        prompt_cap = int(padded.shape[1])
        total_cap = prompt_cap + eff_max_new
        if total_cap > self.model.cfg.max_seq_len:
            raise ValueError(
                f"Prompt ({prompt_cap}) + max_new_tokens ({eff_max_new}) exceeds max_seq_len ({self.model.cfg.max_seq_len})"
            )
        pts_p, state_p = self._prefill_points_unchecked(
            padded, max_capacity=total_cap, tile_size=tile_size
        )
        if group_size > 1:
            pts = pts_p.repeat_interleave(group_size, dim=0)
            state = fork_state(state_p, group_size)
        else:
            pts, state = pts_p, state_p

        next_step = self.action_stepper(state)
        dev = self.emb.device
        row_limits = (
            torch.tensor(
                [int(m) for m in max_new_tokens_per_prompt for _ in range(group_size)],
                dtype=torch.long,
                device=dev,
            )
            if max_new_tokens_per_prompt is not None
            else None
        )
        gens = (
            [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
            if seeds is not None
            else [None] * total_rows
        )
        greedy = temperature <= 0.0
        eff_temp = 1.0 if greedy else temperature
        # Keep sampled token IDs, selected log-probs, stop codes, and lengths on-device until completion barrier!
        ids_buf = torch.full((total_rows, eff_max_new), im_end_token_id, dtype=torch.long, device=dev)
        lps_buf = torch.zeros((total_rows, eff_max_new), dtype=torch.float64, device=dev)
        finished_t = torch.zeros((total_rows,), dtype=torch.bool, device=dev)
        stop_code_t = torch.zeros((total_rows,), dtype=torch.uint8, device=dev)  # 0=max_tokens, 1=im_end, 2=eod_error
        lengths_t = torch.zeros((total_rows,), dtype=torch.long, device=dev)
        im_end_fill = torch.full((total_rows,), im_end_token_id, dtype=torch.long, device=dev)

        steps_executed = 0
        for step in range(eff_max_new):
            steps_executed = step + 1
            d2_hat = self._d2_hat_from_points(pts).squeeze(1)
            if greedy:
                raw_toks = d2_hat.argmin(dim=-1)
                step_toks_1d = torch.where(finished_t, im_end_fill, raw_toks)
                step_lps = torch.zeros((total_rows,), dtype=torch.float64, device=dev)
            else:
                scaled_gap, weights, z, power = alg_gap_components(
                    d2_hat,
                    self.readout_gamma / eff_temp,
                    log2_power=self.model.cfg.readout_log2_power,
                )
                if top_k <= 0:
                    probs = weights / z
                    if seeds is None:
                        raw_toks = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    else:
                        raw_toks = torch.cat(
                            [
                                torch.multinomial(
                                    probs[r : r + 1], num_samples=1, generator=gens[r]
                                ).reshape(1)
                                for r in range(total_rows)
                            ],
                            dim=0,
                        )
                    step_toks_1d = torch.where(finished_t, im_end_fill, raw_toks)
                    target_gap = scaled_gap.gather(-1, step_toks_1d.unsqueeze(-1)).squeeze(-1)
                    log_z = torch.log(z.clamp_min(1.0)).squeeze(-1)
                    step_lps = (-power * torch.log1p(target_gap) - log_z).to(torch.float64)
                else:
                    k_eff = min(top_k, int(weights.shape[-1]))
                    top_v, top_i = torch.topk(weights, k_eff, dim=-1)
                    norm_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    if seeds is None:
                        sel_pos = torch.multinomial(norm_v, num_samples=1)
                    else:
                        sel_pos = torch.cat(
                            [
                                torch.multinomial(
                                    norm_v[r : r + 1], num_samples=1, generator=gens[r]
                                )
                                for r in range(total_rows)
                            ],
                            dim=0,
                        )
                    raw_toks = top_i.gather(-1, sel_pos).squeeze(-1)
                    step_toks_1d = torch.where(finished_t, im_end_fill, raw_toks)
                    p_sel = norm_v.gather(-1, sel_pos).squeeze(-1)
                    step_lps = torch.log(p_sel.clamp_min(1e-30)).to(torch.float64)

            active = ~finished_t
            ids_buf[:, step] = step_toks_1d
            lps_buf[:, step] = torch.where(active, step_lps, 0.0)
            lengths_t = torch.where(active, lengths_t + 1, lengths_t)

            newly_im_end = active & (step_toks_1d == im_end_token_id)
            if self.eod_token_id is not None:
                newly_eod = active & (step_toks_1d == self.eod_token_id)
            else:
                newly_eod = torch.zeros_like(active)
            stop_code_t = torch.where(
                newly_im_end,
                torch.ones_like(stop_code_t),
                torch.where(newly_eod, torch.full_like(stop_code_t, 2), stop_code_t),
            )
            finished_t = finished_t | newly_im_end | newly_eod
            if row_limits is not None:
                finished_t |= active & (lengths_t >= row_limits)

            if (step + 1) % max(1, check_every) == 0 and bool(finished_t.all().item()):
                break
            if step + 1 < eff_max_new:
                pts = next_step(step_toks_1d.unsqueeze(1))

        # Single bulk host transfer after decoding barrier.
        ids_cpu = ids_buf[:, :steps_executed].cpu()
        lps_cpu = lps_buf[:, :steps_executed].cpu()
        lens_cpu = lengths_t.cpu()
        stops_cpu = stop_code_t.cpu()
        stop_map: tuple[Literal["max_tokens", "im_end", "eod_error"], ...] = (
            "max_tokens",
            "im_end",
            "eod_error",
        )
        raw_ids: list[tuple[int, ...]] = []
        raw_lps: list[tuple[float, ...]] = []
        stop_reasons: list[Literal["im_end", "eod_error", "max_tokens"]] = []
        for row in range(total_rows):
            n_row = int(lens_cpu[row].item())
            raw_ids.append(tuple(int(ids_cpu[(row, j)].item()) for j in range(n_row)))
            raw_lps.append(tuple(float(lps_cpu[(row, j)].item()) for j in range(n_row)))
            stop_reasons.append(stop_map[int(stops_cpu[row].item())])

        expanded_prompts = tuple(tuple(int(t) for t in p) for p in prompt_ids for _ in range(group_size))
        group_indices = tuple(i for i in range(n_prompts) for _ in range(group_size))
        return ActionBatch(
            prompt_ids=expanded_prompts,
            action_ids=tuple(raw_ids),
            behavior_log_probs=tuple(raw_lps),
            stop_reasons=tuple(stop_reasons),
            group_indices=group_indices,
        )
