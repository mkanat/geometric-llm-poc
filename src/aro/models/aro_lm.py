"""ARO-LM: Causal Axiomatic Relational Language Model (pure-geometric Arm C architecture).

Pure-geometry, zero-Transformer, zero-transcendental forward architecture:
  - Weight-tied vocabulary constellations `token_emb: (V, C, N)`.
  - Emergent orthonormal QR spatial frame `Q(E)` built purely from existing vocabulary points.
  - Strictly causal prefix scaling and centroid with packed EOD document isolation.
  - Paired bipolar syntactic role attention with rational-subquadratic time ruler, separate-Q/K
    scalar metric, and rational-SiLU SwiGLU scalar FFN coupled to the Vector-Neuron geometric FFN.
  - Scale-normalized squared Euclidean nearest-point readout with pure algebraic gap weights
    (`alg_gap`, zero `exp`/`softmax`).
"""

from __future__ import annotations

import contextvars
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast, final, override

import torch
from torch import nn
from torch.utils import checkpoint as _ckpt_mod

from aro.geometry import (
    ReadoutFrame,
    alg_gap_log_probs,
    alg_gap_nll,
    alg_gap_target_log_probs,
    alg_gap_weights,
    alg_positive,
    alg_tanh,
    build_emergent_spatial_frame,
    check_temperature,
    document_starts,
    frame_role_axes,
    inv_alg_positive,
    safe_div,
    vocab_d2_hat,
    work_float_dtype,
    zero_sum_contrast_matrix,
)
from aro.kernels import (
    document_center,
    fast_hopper_enabled,
    get_aro_runtime_mode,
    is_non_compiler_dispatch_active,
    packed_projection,
    panel_vocab_nll,
    scalar_projection,
)
from aro.layers import AROLayer, AROLayerConfig, apply_channel_matrix, resolve_starts
from aro.models.config_dict import config_from_dict
from aro.nn_utils import TypedLinear, TypedRMSNorm, sample_from_probs

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

    from torch import Tensor

    from aro.geometry import EmergentSpatialFrame
    from aro.inference import StaticInferenceSession


def _checkpoint_preserving_ctx[T](fn: Callable[..., T], *args: object, preserve_rng_state: bool = True) -> T:
    """Run non-reentrant checkpoint preserving Python ContextVars (e.g., Hopper/FP8 mode) across autograd worker threads."""
    ctx = contextvars.copy_context()
    ckpt_fn = cast("Callable[..., T]", _ckpt_mod.checkpoint)

    def _wrapped(*call_args: object) -> T:
        return ctx.run(fn, *call_args)

    return ckpt_fn(_wrapped, *args, use_reentrant=False, preserve_rng_state=preserve_rng_state)


@dataclass(frozen=True, slots=True)
class AROLMConfig:
    """Hyperparameters for `AROLanguageModel`.

    Field defaults match Arm C's spatial geometry (`6x128, K=128, 14L, H=4, d=768`).
    """

    vocab_size: int
    max_seq_len: int = 2048
    num_channels: int = 6
    spatial_dim: int = 128
    emergent_frame_dim: int | None = None
    n_layers: int = 14
    n_heads: int = 4
    scalar_dim: int = 768
    scalar_mult: int = 4
    scalar_ffn_hidden_dims: tuple[int, ...] | None = None
    scalar_metric_head_dims: tuple[int, ...] | None = None
    attn_log2_power: int = 4
    readout_log2_power: int = 7
    eod_token_id: int | None = 0
    # Old checkpoints add the common predicted-point norm before subtracting the minimum.
    readout_gap_version: int = 1

    def __post_init__(self) -> None:
        """Reject configs that `AROLanguageModel` cannot build, before any weights exist."""
        if type(self.readout_gap_version) is not int or self.readout_gap_version not in {1, 2}:
            raise ValueError("Unsupported readout gap version")
        if self.eod_token_id is not None and not 0 <= self.eod_token_id < self.vocab_size:
            raise ValueError("eod_token_id outside vocabulary")
        for name, dims in (
            ("scalar_ffn_hidden_dims", self.scalar_ffn_hidden_dims),
            ("scalar_metric_head_dims", self.scalar_metric_head_dims),
        ):
            if dims is not None and len(dims) != self.n_layers:
                raise ValueError(
                    f"{name} length ({len(dims)}) must equal n_layers ({self.n_layers})"
                )
        frame_dim = self.resolved_frame_dim
        if self.vocab_size <= frame_dim:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must exceed the emergent frame dimension ({frame_dim})"
            )
        _ = self.layer_configs()

    def layer_configs(self) -> tuple[AROLayerConfig, ...]:
        """Build the validated per-layer configs of the `n_layers` backbone layers."""
        base = AROLayerConfig(
            num_channels=self.num_channels,
            n_heads=self.n_heads,
            scalar_dim=self.scalar_dim,
            scalar_mult=self.scalar_mult,
            residual_scale=0.5 / math.sqrt(max(1, self.n_layers)),
            attn_log2_power=self.attn_log2_power,
        )
        return tuple(
            replace(
                base,
                scalar_ffn_hidden_dim=(
                    None if self.scalar_ffn_hidden_dims is None else self.scalar_ffn_hidden_dims[idx]
                ),
                scalar_metric_head_dim=(
                    None
                    if self.scalar_metric_head_dims is None
                    else self.scalar_metric_head_dims[idx]
                ),
            )
            for idx in range(self.n_layers)
        )

    @property
    def resolved_frame_dim(self) -> int:
        """Number of emergent spatial frame axes `K` (defaults to `spatial_dim`, `1 <= K <= N`)."""
        k = self.spatial_dim if self.emergent_frame_dim is None else self.emergent_frame_dim
        if k <= 0 or k > self.spatial_dim:
            raise ValueError(
                f"emergent_frame_dim ({k}) must satisfy 1 <= K <= spatial_dim ({self.spatial_dim})"
            )
        return k

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> AROLMConfig:
        """Construct a validated `AROLMConfig` from a serialized dictionary."""
        return config_from_dict(cls, raw)


@final
class _ScalarFrameReadoutBranch(nn.Module):
    """Sim(N)-invariant algebraic channel gate and spatial-frame coordinate readout."""

    num_ch: int
    frame_dim: int
    s_norm: TypedRMSNorm
    s_gate: TypedLinear
    s_to_coords: TypedLinear

    def __init__(self, num_channels: int, frame_dim: int, scalar_dim: int) -> None:
        super().__init__()
        self.num_ch = num_channels
        self.frame_dim = frame_dim
        self.s_norm = TypedRMSNorm(scalar_dim)
        self.s_gate = TypedLinear(scalar_dim, num_channels, bias=False)
        _ = nn.init.normal_(self.s_gate.weight, std=0.1 / math.sqrt(scalar_dim))
        self.s_to_coords = TypedLinear(scalar_dim, num_channels * frame_dim, bias=False)
        _ = nn.init.normal_(self.s_to_coords.weight, std=0.3 / math.sqrt(scalar_dim))

    def compute_gate_and_displacement(
        self,
        s: Tensor,
        frame: ReadoutFrame | EmergentSpatialFrame,
        target_dtype: torch.dtype,
        *,
        frame_disp_mat: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return `(channel_gate, frame_displacement)` in `target_dtype`."""
        s_n = self.s_norm.forward(s)
        gate = (1.0 + alg_tanh(scalar_projection(s_n, self.s_gate.weight))).to(target_dtype).unsqueeze(-1)
        batch, seq_len, _ = s.shape
        coords = scalar_projection(s_n, self.s_to_coords.weight).to(target_dtype).view(
            batch, seq_len, self.num_ch, self.frame_dim
        )
        f_mat = (
            (frame.q_axes * frame.coord_scale.to(frame.q_axes.dtype)).to(target_dtype)
            if frame_disp_mat is None
            else frame_disp_mat
        )
        return gate, torch.matmul(coords, f_mat)


@final
class _SpatialFrameReadout(nn.Module):
    """Spatial-frame readout combining local channel transport and emergent frame addressing."""

    w_loc: nn.Parameter
    scalar_branch: _ScalarFrameReadoutBranch

    def __init__(self, num_channels: int, frame_dim: int, scalar_dim: int) -> None:
        super().__init__()
        self.w_loc = nn.Parameter(
            torch.randn(num_channels, num_channels) * (0.8 / math.sqrt(num_channels))
        )
        self.scalar_branch = _ScalarFrameReadoutBranch(num_channels, frame_dim, scalar_dim)

    def forward_centered(
        self,
        x_centered: Tensor,
        s: Tensor,
        frame: ReadoutFrame | EmergentSpatialFrame,
        *,
        frame_disp_mat: Tensor | None = None,
    ) -> Tensor:
        """Project pre-centered `(x - mu, s, frame)` to predicted next-token points `(B, L, C, N)`."""
        gate, frame_disp = self.scalar_branch.compute_gate_and_displacement(
            s, frame, x_centered.dtype, frame_disp_mat=frame_disp_mat
        )
        loc = apply_channel_matrix(self.w_loc, torch.mul(x_centered, gate))
        return frame.vocab_centroid.to(x_centered.dtype) + loc + frame_disp

    @override
    def forward(
        self,
        x: Tensor,
        s: Tensor,
        frame: ReadoutFrame | EmergentSpatialFrame,
        starts: Tensor | None = None,
    ) -> Tensor:
        """Project `(x, s, frame)` to predicted next-token points `(B, L, C, N)` equivariantly."""
        return self.forward_centered(document_center(x, resolve_starts(x, starts)), s, frame)


@final
class AROLanguageModel(nn.Module):
    """Causal Sim(N)-invariant pure-geometric language model (Arm C architecture)."""

    cfg: AROLMConfig
    token_emb: nn.Parameter
    frame_contrasts: Tensor
    init_s: TypedLinear
    _typed_layers: list[AROLayer]
    _capture_weights: list[Tensor] | None = None
    _compiled_layer_fns: list[Callable[..., tuple[Tensor, Tensor]]] | None
    _compiled_readout_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None], Tensor] | None
    _compiled_loss_fn: Callable[[Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor], bool], Tensor] | None
    _cached_session: (
        tuple[tuple[tuple[int, int, torch.device, torch.dtype], ...], StaticInferenceSession] | None
    )
    layers: nn.ModuleList
    readout: _SpatialFrameReadout
    log_gamma: nn.Parameter

    def __init__(self, cfg: AROLMConfig) -> None:
        """Initialize anonymous vocabulary points, emergent QR frame, and causal ARO stack."""
        super().__init__()
        self.cfg = cfg
        frame_dim = cfg.resolved_frame_dim
        self.token_emb = nn.Parameter(
            torch.randn(cfg.vocab_size, cfg.num_channels, cfg.spatial_dim) * 0.5
        )
        contrasts = zero_sum_contrast_matrix(frame_dim, cfg.vocab_size)
        self.register_buffer("frame_contrasts", contrasts, persistent=False)
        self.frame_contrasts = contrasts

        self.init_s = TypedLinear(cfg.num_channels * frame_dim, cfg.scalar_dim, bias=False)
        self._typed_layers = [AROLayer(layer_cfg) for layer_cfg in cfg.layer_configs()]
        self._compiled_layer_fns = None
        self._compiled_readout_fn = None
        self._compiled_loss_fn = None
        self._cached_session = None
        self._force_eager: bool = False
        self.layers = nn.ModuleList(self._typed_layers)
        self.readout = _SpatialFrameReadout(cfg.num_channels, frame_dim, cfg.scalar_dim)
        self.log_gamma = nn.Parameter(torch.tensor(inv_alg_positive(16.0)))

    def param_versions(self) -> tuple[tuple[int, int, torch.device, torch.dtype], ...]:
        """Return `(id, _version, device, dtype)` across all parameters to detect mutations or moves."""
        return tuple((id(p), int(p._version), p.device, p.dtype) for p in self.parameters())  # noqa: SLF001

    @property
    def aro_layers(self) -> tuple[AROLayer, ...]:
        """Typed tuple of causal `AROLayer` blocks in stack order."""
        return tuple(self._typed_layers)

    def encode_initial_scalars(self, x: Tensor, frame: EmergentSpatialFrame) -> Tensor:
        """Project initial token points `(B, L, C, N)` into the `Sim(N)`-invariant scalar stream."""
        rel_e = x - frame.vocab_centroid.to(x.dtype)
        inv_coords = safe_div(
            torch.matmul(rel_e, frame.q_axes.to(x.dtype).T),
            frame.coord_scale.to(x.dtype),
        )
        return scalar_projection(inv_coords.flatten(-2), self.init_s.weight)

    def readout_centered(
        self,
        x_centered: Tensor,
        s: Tensor,
        frame: ReadoutFrame | EmergentSpatialFrame,
        *,
        frame_disp_mat: Tensor | None = None,
    ) -> Tensor:
        """Project pre-centered points `(x - mu, s, frame)` to next-token points `(B, L, C, N)`."""
        return self.readout.forward_centered(
            x_centered, s, frame, frame_disp_mat=frame_disp_mat
        )

    @staticmethod
    def vocab_dist_sq_from_stats(
        pred_pts: Tensor,
        vocab_stats: tuple[Tensor, Tensor, Tensor, Tensor],
        *,
        use_fast_hopper: bool,
        omit_common_norm: bool = False,
    ) -> Tensor:
        """Return squared distances, optionally shifted by a query-specific common offset.

        The gap between two squared distances is independent of ||p||². For distant
        predicted points the common norm can exceed the gaps by orders of magnitude.
        Dropping it before rounding also cancels its gradient analytically.
        """
        vocab_centroid, vocab_centered_flat, vocab_sq_norms, vocab_scale_sq = vocab_stats
        work_dtype = work_float_dtype(pred_pts.dtype)
        p_w = (pred_pts.to(work_dtype) - vocab_centroid.to(work_dtype)).flatten(-2)
        dot = (
            scalar_projection(p_w, vocab_centered_flat)
            if use_fast_hopper and work_dtype == torch.float32
            else torch.matmul(p_w, vocab_centered_flat.transpose(0, 1))
        )
        if omit_common_norm:
            # These signed scores go only to gap or rank operations. Clamping them
            # here would collapse all negative scores to a tie.
            return safe_div(vocab_sq_norms.view(1, 1, -1) - 2.0 * dot, vocab_scale_sq)
        return vocab_d2_hat(
            (p_w * p_w).sum(dim=-1, keepdim=True),
            vocab_sq_norms.view(1, 1, -1),
            dot,
            vocab_scale_sq,
        )

    @staticmethod
    def normalized_vocab_dist_sq(
        pred_pts: Tensor,
        frame: EmergentSpatialFrame,
        *,
        omit_common_norm: bool = False,
    ) -> Tensor:
        """Compute absolute squared distances by default, with an optional shared shift."""
        return AROLanguageModel.vocab_dist_sq_from_stats(
            pred_pts,
            (
                frame.vocab_centroid,
                frame.vocab_centered_flat,
                frame.vocab_sq_norms,
                frame.vocab_scale_sq,
            ),
            use_fast_hopper=fast_hopper_enabled(),
            omit_common_norm=omit_common_norm,
        )

    def vocab_gap_scores(self, pred_pts: Tensor, frame: EmergentSpatialFrame) -> Tensor:
        """Use the checkpoint's readout arithmetic for gap weights and ranking."""
        return self.normalized_vocab_dist_sq(pred_pts, frame, omit_common_norm=self.cfg.readout_gap_version == 2)

    def _readout_gamma(self, dtype: torch.dtype) -> Tensor:
        return alg_positive(self.log_gamma.to(dtype))

    def _use_compiled_regions(self) -> bool:
        return (
            self.training
            and not self._force_eager
            and not is_non_compiler_dispatch_active()
        )

    @contextmanager
    def eager_mode(self) -> Generator[None]:
        """Force canonical uncompiled eager execution inside this block without clearing caches."""
        prev = self._force_eager
        self._force_eager = True
        try:
            yield
        finally:
            self._force_eager = prev

    def _readout_tensors(  # noqa: PLR0913, PLR0917
        self,
        x: Tensor,
        s: Tensor,
        q_axes: Tensor,
        coord_scale: Tensor,
        vocab_centroid: Tensor,
        starts: Tensor | None = None,
    ) -> Tensor:
        frame = ReadoutFrame(
            q_axes=q_axes,
            coord_scale=coord_scale,
            vocab_centroid=vocab_centroid,
        )
        return self.readout.forward(x, s, frame, starts)

    def _vocab_loss_from_tensors(
        self,
        pred_pts: Tensor,
        targets: Tensor,
        vocab_stats: tuple[Tensor, Tensor, Tensor, Tensor],
        use_panel: bool,  # noqa: FBT001
    ) -> Tensor:
        vocab_centroid, vocab_centered_flat, vocab_sq_norms, vocab_scale_sq = vocab_stats
        work_dtype = work_float_dtype(pred_pts.dtype)
        if use_panel:
            p_w = (pred_pts.to(work_dtype) - vocab_centroid.to(work_dtype)).flatten(-2)
            return panel_vocab_nll(
                p_w,
                vocab_centered_flat,
                vocab_sq_norms,
                vocab_scale_sq,
                targets=targets,
                gamma=self._readout_gamma(work_dtype),
                log2_power=self.cfg.readout_log2_power,
            )
        d2_hat = self.vocab_dist_sq_from_stats(
            pred_pts, vocab_stats, use_fast_hopper=fast_hopper_enabled(),
            omit_common_norm=self.cfg.readout_gap_version == 2,
        )
        return alg_gap_nll(
            d2_hat,
            targets,
            self._readout_gamma(work_dtype),
            log2_power=self.cfg.readout_log2_power,
        )

    @contextmanager
    def packed_qkv_for_capture(self) -> Generator[None]:
        """Pack Q/K/V weights into contiguous storage before CUDA Graph capture.

        Capture invariant: each layer's `w_s_q`, `w_s_k`, and `w_s_v` parameters remain aliased
        to their contiguous packed storage after exiting this context so captured graphs keep
        reading the live weights. Do not re-bind parameter storage (e.g. `.to()` or
        `load_state_dict(..., assign=True)`) while a captured graph for this model is alive.
        """
        if self._capture_weights is not None:
            raise RuntimeError("Nested QKV capture")
        packs: list[Tensor] = []
        with torch.no_grad():
            for layer in self._typed_layers:
                weights = layer.attn.scalar_branch.projection_weights()
                packed = torch.cat(weights)
                views = torch.split(packed, [w.shape[0] for w in weights])
                for weight, view in zip(weights, views, strict=True):
                    _ = weight.set_(
                        view.untyped_storage(), view.storage_offset(), view.size(), view.stride()
                    )
                packs.append(packed)
        self._capture_weights = packs
        try:
            yield
        finally:
            self._capture_weights = None

    def compile_backbone_layers(self) -> None:
        """Compile backbone layers, readout, and vocab-loss regions independently."""
        self._compiled_layer_fns = [
            cast("Callable[..., tuple[Tensor, Tensor]]", torch.compile(layer.forward))
            for layer in self._typed_layers
        ]
        self._compiled_readout_fn = cast(
            "Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None], Tensor]",
            torch.compile(self._readout_tensors),
        )
        self._compiled_loss_fn = cast(
            "Callable[[Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor], bool], Tensor]",
            torch.compile(self._vocab_loss_from_tensors),
        )

    def _document_starts(self, token_ids: Tensor) -> Tensor | None:
        if self.cfg.eod_token_id is None:
            return None
        return document_starts(token_ids, self.cfg.eod_token_id)

    def _forward_points(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        checkpoint_layers: bool = False,
        checkpoint_compiled_layers: bool = False,
    ) -> tuple[Tensor, EmergentSpatialFrame]:
        emb = self.token_emb if emb_override is None else emb_override
        starts = self._document_starts(token_ids)
        frame = build_emergent_spatial_frame(emb, self.frame_contrasts)
        x = emb[token_ids]
        s = self.encode_initial_scalars(x, frame)
        roles = frame_role_axes(frame, self.cfg.num_channels)
        use_compiled = self._use_compiled_regions()
        use_ckpt_layers = (checkpoint_layers or checkpoint_compiled_layers) and torch.is_grad_enabled()
        compile_layers = use_compiled and (not use_ckpt_layers or checkpoint_compiled_layers)
        layer_fns = (
            self._compiled_layer_fns
            if compile_layers and self._compiled_layer_fns is not None
            else [layer.forward for layer in self._typed_layers]
        )
        for idx, layer_fn in enumerate(layer_fns):
            packed = None if self._capture_weights is None else self._capture_weights[idx]
            if packed is not None:
                packed = packed_projection(
                    packed, self._typed_layers[idx].attn.scalar_branch.projection_weights()
                )
            if use_ckpt_layers:
                def _run_layer(  # noqa: PLR0913, PLR0917
                    x_in: Tensor,
                    s_in: Tensor,
                    r_sc: Tensor,
                    f_ax: Tensor,
                    p_sc: Tensor | None,
                    st: Tensor | None,
                    _fn: Callable[..., tuple[Tensor, Tensor]] = layer_fn,
                ) -> tuple[Tensor, Tensor]:
                    return _fn(
                        x_in,
                        s_in,
                        ref_scale=r_sc,
                        frame_axes=f_ax,
                        packed_scalar=p_sc,
                        starts=st,
                    )

                x, s = _checkpoint_preserving_ctx(
                    _run_layer,
                    x,
                    s,
                    frame.vocab_scale,
                    roles,
                    packed,
                    starts,
                    # Compiled CD2 layers have no dropout or other random
                    # operations. Reading CUDA RNG state would break capture.
                    preserve_rng_state=not checkpoint_compiled_layers,
                )
            else:
                x, s = layer_fn(
                    x,
                    s,
                    ref_scale=frame.vocab_scale,
                    frame_axes=roles,
                    packed_scalar=packed,
                    starts=starts,
                )
        pred_pts = (
            self._compiled_readout_fn(
                x, s, frame.q_axes, frame.coord_scale, frame.vocab_centroid, starts
            )
            if (use_compiled and self._compiled_readout_fn is not None)
            else self.readout.forward(x, s, frame, starts)
        )
        return pred_pts, frame

    def forward_pure_probs(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        temperature: float = 1.0,
    ) -> Tensor:
        """Canonical pure-geometry forward returning normalized probabilities (zero `log`/`exp`)."""
        check_temperature(temperature)
        pred_pts, frame = self._forward_points(token_ids, emb_override=emb_override)
        d2_hat = self.vocab_gap_scores(pred_pts, frame)
        gamma = self._readout_gamma(d2_hat.dtype) / temperature
        return alg_gap_weights(d2_hat, gamma, log2_power=self.cfg.readout_log2_power)

    def forward_loss(self, token_ids: Tensor, targets: Tensor) -> Tensor:
        """Compute exact training NLL loss without materializing full `(B, L, V)` log-probs."""
        use_panel = self.cfg.vocab_size > 4096 and (
            get_aro_runtime_mode() == "stage2b" or targets.numel() * self.cfg.vocab_size > 1 << 26
        )
        if use_panel and self.cfg.readout_gap_version == 2:
            # The original panel kernel retains the common term.
            return -self.forward_action_log_probs(token_ids, targets).mean()
        pred_pts, frame = self._forward_points(token_ids)
        loss_fn = (
            self._compiled_loss_fn
            if (self._compiled_loss_fn is not None and self._use_compiled_regions())
            else self._vocab_loss_from_tensors
        )
        vocab_stats = (
            frame.vocab_centroid,
            frame.vocab_centered_flat,
            frame.vocab_sq_norms,
            frame.vocab_scale_sq,
        )
        return loss_fn(pred_pts, targets, vocab_stats, use_panel)

    def _selected_chunk_lp(  # noqa: PLR0913, PLR0917
        self,
        pts_chunk: Tensor,
        vocab_centroid: Tensor,
        vocab_centered_flat: Tensor,
        vocab_sq_norms: Tensor,
        vocab_scale_sq: Tensor,
        targets_chunk: Tensor | None = None,
    ) -> Tensor:
        d2_hat = self.vocab_dist_sq_from_stats(
            pts_chunk.unsqueeze(0),
            (vocab_centroid, vocab_centered_flat, vocab_sq_norms, vocab_scale_sq),
            use_fast_hopper=fast_hopper_enabled(),
            omit_common_norm=self.cfg.readout_gap_version == 2,
        ).squeeze(0)
        gamma = self._readout_gamma(d2_hat.dtype)
        if targets_chunk is None:
            return alg_gap_log_probs(d2_hat, gamma, log2_power=self.cfg.readout_log2_power)
        return alg_gap_target_log_probs(
            d2_hat, targets_chunk, gamma, log2_power=self.cfg.readout_log2_power
        )

    def forward_action_log_probs(  # noqa: PLR0914
        self,
        ids: Tensor,
        targets: Tensor,
        positions: Tensor | None = None,
        *,
        chunk_size: int = 256,
    ) -> Tensor:
        """Differentiable target log-probs over selected predictor points via chunked gap readout.

        Runs the full document-aware backbone, then selects predictor rows (`positions` as `(B, L)`
        boolean mask, `(M, 2)` `(batch, seq)` indices, or `None` for all `(B, L)` positions),
        preserves all `V` vocabulary rows in every normalization, and checkpoints readout chunks
        in backward so memory stays bounded.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        batch, seq_len = ids.shape
        if positions is None:
            sel_targets = targets.reshape(batch * seq_len)
            out_shape: tuple[int, ...] = (batch, seq_len)
        elif positions.dtype == torch.bool:
            sel_targets = targets[positions]
            out_shape = (int(sel_targets.shape[0]),)
        else:
            if positions.ndim != 2 or positions.shape[1] != 2:
                raise ValueError(
                    f"Integer positions must have shape (M, 2), got {tuple(positions.shape)}"
                )
            b_idx, t_idx = positions[:, 0], positions[:, 1]
            sel_targets = targets[(b_idx, t_idx)]
            out_shape = (int(sel_targets.shape[0]),)

        n_sel = int(sel_targets.shape[0])
        if n_sel == 0:
            return torch.zeros(
                out_shape, device=ids.device, dtype=work_float_dtype(self.token_emb.dtype)
            )

        pred_pts, frame = self._forward_points(ids, checkpoint_layers=int(ids.shape[1]) > 2048)
        if positions is None:
            sel_pts = pred_pts.reshape(batch * seq_len, self.cfg.num_channels, self.cfg.spatial_dim)
        elif positions.dtype == torch.bool:
            sel_pts = pred_pts[positions]
        else:
            sel_pts = pred_pts[(positions[:, 0], positions[:, 1])]

        use_ckpt = torch.is_grad_enabled() and (
            sel_pts.requires_grad or self.token_emb.requires_grad or self.log_gamma.requires_grad
        )
        chunks: list[Tensor] = []
        for start in range(0, n_sel, chunk_size):
            end = min(n_sel, start + chunk_size)
            pts_c = sel_pts[start:end]
            tgt_c = sel_targets[start:end]
            if use_ckpt:
                lp_c = _checkpoint_preserving_ctx(
                    self._selected_chunk_lp,
                    pts_c,
                    frame.vocab_centroid,
                    frame.vocab_centered_flat,
                    frame.vocab_sq_norms,
                    frame.vocab_scale_sq,
                    tgt_c,
                )
            else:
                lp_c = self._selected_chunk_lp(
                    pts_c,
                    frame.vocab_centroid,
                    frame.vocab_centered_flat,
                    frame.vocab_sq_norms,
                    frame.vocab_scale_sq,
                    tgt_c,
                )
            chunks.append(lp_c)
        return torch.cat(chunks, dim=0).reshape(out_shape)

    def _selected_chunk_lp_and_kl(  # noqa: PLR0913, PLR0917
        self,
        pts_chunk: Tensor,
        ref_pts_chunk: Tensor,
        targets_chunk: Tensor,
        vocab_centroid: Tensor,
        vocab_centered_flat: Tensor,
        vocab_sq_norms: Tensor,
        vocab_scale_sq: Tensor,
        ref_vocab_centroid: Tensor,
        ref_vocab_centered_flat: Tensor,
        ref_vocab_sq_norms: Tensor,
        ref_vocab_scale_sq: Tensor,
        ref_model: AROLanguageModel,
    ) -> tuple[Tensor, Tensor]:
        lp_v = self._selected_chunk_lp(
            pts_chunk, vocab_centroid, vocab_centered_flat, vocab_sq_norms, vocab_scale_sq
        )
        with torch.no_grad():
            ref_lp_chunk = ref_model._selected_chunk_lp(
                ref_pts_chunk,
                ref_vocab_centroid,
                ref_vocab_centered_flat,
                ref_vocab_sq_norms,
                ref_vocab_scale_sq,
            )
        probs_v = torch.exp(lp_v)
        kl_c = (probs_v * (lp_v - ref_lp_chunk)).sum(dim=-1)
        lp_c = lp_v.gather(-1, targets_chunk.unsqueeze(-1)).squeeze(-1)
        return lp_c, kl_c

    def forward_action_log_probs_and_kl(
        self,
        ids: Tensor,
        targets: Tensor,
        mask: Tensor,
        *,
        ref_model: AROLanguageModel,
        chunk_size: int = 64,
    ) -> tuple[Tensor, Tensor]:
        """Compute selected target log-probs `(M,)` and exact reverse KL `KL(pi_theta || pi_ref)` `(M,)`.

        Checkpoints the complete per-chunk `(lp, kl)` calculation (including reference log-probs)
        so zero vocabulary-sized tensors are retained across chunks in backward.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        sel_targets = targets[mask]
        n_sel = int(sel_targets.shape[0])
        if n_sel == 0:
            z = torch.zeros((0,), device=ids.device, dtype=work_float_dtype(self.token_emb.dtype))
            return z, z
        pred_pts, frame = self._forward_points(ids, checkpoint_layers=int(ids.shape[1]) > 2048)
        with torch.no_grad():
            ref_pts, ref_frame = ref_model._forward_points(ids)
        sel_pts = pred_pts[mask]
        sel_ref_pts = ref_pts[mask]

        use_ckpt = torch.is_grad_enabled() and (
            sel_pts.requires_grad or self.token_emb.requires_grad or self.log_gamma.requires_grad
        )
        lp_chunks: list[Tensor] = []
        kl_chunks: list[Tensor] = []
        for start in range(0, n_sel, chunk_size):
            end = min(n_sel, start + chunk_size)
            if use_ckpt:
                lp_c, kl_c = _checkpoint_preserving_ctx(
                    self._selected_chunk_lp_and_kl,
                    sel_pts[start:end],
                    sel_ref_pts[start:end],
                    sel_targets[start:end],
                    frame.vocab_centroid,
                    frame.vocab_centered_flat,
                    frame.vocab_sq_norms,
                    frame.vocab_scale_sq,
                    ref_frame.vocab_centroid,
                    ref_frame.vocab_centered_flat,
                    ref_frame.vocab_sq_norms,
                    ref_frame.vocab_scale_sq,
                    ref_model,
                )
            else:
                lp_c, kl_c = self._selected_chunk_lp_and_kl(
                    sel_pts[start:end],
                    sel_ref_pts[start:end],
                    sel_targets[start:end],
                    frame.vocab_centroid,
                    frame.vocab_centered_flat,
                    frame.vocab_sq_norms,
                    frame.vocab_scale_sq,
                    ref_frame.vocab_centroid,
                    ref_frame.vocab_centered_flat,
                    ref_frame.vocab_sq_norms,
                    ref_frame.vocab_scale_sq,
                    ref_model,
                )
            lp_chunks.append(lp_c)
            kl_chunks.append(kl_c)
        return torch.cat(lp_chunks, dim=0), torch.cat(kl_chunks, dim=0)

    def forward_token_nll(
        self,
        token_ids: Tensor,
        targets: Tensor,
        *,
        max_chunk_tokens: int = 2048,
        checkpoint_compiled_layers: bool = False,
    ) -> Tensor:
        """Compute exact per-token NLL `(B, L)` chunking readout logits to `<= max_chunk_tokens` (`P0-9`)."""
        pred_pts, frame = self._forward_points(token_ids, checkpoint_compiled_layers=checkpoint_compiled_layers)
        batch, seq_len = token_ids.shape
        t_chunk = max(1, max_chunk_tokens // max(1, batch))
        out_chunks: list[Tensor] = []
        for t0 in range(0, seq_len, t_chunk):
            t1 = min(seq_len, t0 + t_chunk)
            d2_c = self.vocab_gap_scores(pred_pts[:, t0:t1], frame)
            out_chunks.append(
                -alg_gap_target_log_probs(
                    d2_c,
                    targets[:, t0:t1],
                    self._readout_gamma(d2_c.dtype),
                    log2_power=self.cfg.readout_log2_power,
                )
            )
        return torch.cat(out_chunks, dim=1)

    @override
    def forward(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
    ) -> Tensor:
        """Compute normalized evaluation/NLL log-probabilities `(B, L, V)`."""
        pred_pts, frame = self._forward_points(token_ids, emb_override=emb_override)
        d2_hat = self.vocab_gap_scores(pred_pts, frame)
        return alg_gap_log_probs(
            d2_hat, self._readout_gamma(d2_hat.dtype), log2_power=self.cfg.readout_log2_power
        )

    def _get_or_build_eval_session(self) -> StaticInferenceSession:
        versions = self.param_versions()
        if self._cached_session is not None and self._cached_session[0] == versions:
            return self._cached_session[1]
        from aro.inference import StaticInferenceSession  # noqa: PLC0415

        session = StaticInferenceSession(self)
        self._cached_session = (versions, session)
        return session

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
        """Autoregressively generate new tokens (zero `exp`/`log`; `temperature <= 0` is greedy)."""
        if not self.training:
            session = self._get_or_build_eval_session()
            if prompt_ids.shape[1] + max_new_tokens <= self.cfg.max_seq_len:
                return session.generate(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                )
            return session.generate_rolling(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
        out = prompt_ids.clone()
        greedy = temperature <= 0.0
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            next_tok = sample_from_probs(
                self.forward_pure_probs(ctx, temperature=1.0 if greedy else temperature)[:, -1, :],
                greedy=greedy,
                top_k=top_k,
                generator=generator,
            )
            out = torch.cat([out, next_tok], dim=1)
        return out


@torch.no_grad()
def lm_log_probs(model: AROLanguageModel, ids: Tensor) -> Tensor:
    """Return evaluation next-token log-probabilities `(B, L, V)`."""
    return model.forward(ids)
