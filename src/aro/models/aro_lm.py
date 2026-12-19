"""ARO-LM: Causal Axiomatic Relational Language Model in arbitrary N dimensions.

Supports both the locked v0.4 dual-stream reference and the 100% pure-geometry,
zero-Transformer, zero-transcendental `ARO-Pure` architecture (Lean 4 Parts 1-12):
  - Anonymous vocabulary points `token_emb: (V, C, N)` with zero pre-determined concept orthogonality.
  - Emergent secs. 20-21 orthonormal spatial reference frame `Q(E)` built purely from existing
    vocabulary points via zero-sum contrasts and Modified Gram-Schmidt (Part 10).
  - Strictly causal prefix scaling and centroid (sec. 10 No Imaginary Points, Part 6).
  - Paired bipolar syntactic role attention and optional 2-step constructive midpoint refinement
    (Parts 7, 11, 12).
  - Weight-tied scale-normalized squared Euclidean nearest-point readout with either legacy
    softmax or pure algebraic sec. 13-gap Cauchy probabilities (`alg_gap`, zero `exp`, Part 12).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Literal, cast, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro.geometry import (
    EmergentSpatialFrame,
    alg_gap_log_probs,
    alg_gap_nll,
    alg_gap_weights,
    alg_positive,
    alg_tanh,
    build_emergent_spatial_frame,
    causal_or_global_centroid,
    frame_role_axes,
    inv_alg_positive,
    safe_div,
    safe_sqrt,
    vocab_rms_scale,
    work_float_dtype,
    zero_sum_contrast_matrix,
)
from aro.inference import StaticInferenceSession
from aro.kernels import (
    document_mean,
    fast_hopper_enabled,
    fused_vocab_alg_gap_nll,
    get_aro_runtime_mode,
    is_non_compiler_dispatch_active,
    packed_projection,
    panel_vocab_nll,
    scalar_projection,
)
from aro.layers import AROLayer, AROLayerConfig, apply_channel_matrix
from aro.models.aro_relational import geometric_scalar_features
from aro.nn_utils import TypedLinear, TypedRMSNorm, sample_from_probs, sample_next_token
from aro.observer import non_coincidence_energy
from aro.recursive_mediator import (
    RecursiveMediatorBranch,
    RecursiveMediatorConfig,
    RecursiveRunOptions,
)
from aro.witness import GeometricWitnessConfig, GeometricWitnessLayer

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from torch import Tensor

    from aro.geometry import TimeRulerMode
    from aro.layers import (
        AttentionDiagnostics,
        LocalCtxCompatMode,
        ProjectionPrecision,
        ScalarMetricMode,
    )
    from aro.recursive_mediator import MediatorState, RecursiveBranchTrace
    from aro.witness import WitnessMemoryMode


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
    time_ruler_mode: TimeRulerMode = "log"
    use_bipolar_roles: bool = True
    use_spatial_frame: bool = True
    attn_kernel: Literal["exp_rbf", "algebraic"] = "exp_rbf"
    attn_weight_norm: Literal["algebraic", "softmax"] = "algebraic"
    attn_log2_power: int = 4
    gate_mode: Literal["sigmoid_tanh", "algebraic"] = "sigmoid_tanh"
    scalar_ffn_activation: Literal["auto", "algebraic", "rational_silu", "silu"] = "auto"
    readout_mode: Literal["softmax", "alg_gap", "alg_exp"] = "softmax"
    readout_log2_power: int = 5
    readout_norm_bias_lambda: float = 0.0
    untie_output_emb: bool = False
    scalar_separate_qk: bool = False
    scalar_metric_head_dims: tuple[int, ...] | None = None
    scalar_qk_rmsnorm: bool = False
    scalar_metric_mode: ScalarMetricMode = "dist_sq"
    midpoint_refinement: bool = False
    midpoint_eta: float = 0.5
    use_witness: bool = False
    witness_hops: int = 2
    witness_heads: int = 2
    witness_match_channels: int = 16
    witness_window: int = 4
    use_recursive_mediator: bool = False
    recursive_rounds: int = 3
    recursive_hops: int = 2
    recursive_channels: int = 24
    recursive_struct_heads: int = 4
    recursive_use_addr_pointers: bool = False
    recursive_learned_boundary: bool = False
    recursive_evidence_gate: bool = False
    recursive_use_contextual_struct: bool = False
    recursive_adaptive_halt: bool = False
    recursive_use_relation_match: bool = True
    recursive_ctx_norm: bool = False
    recursive_ctx_center: bool | None = None
    recursive_ctx_rms: bool | None = None
    emergent_frame_dim: int | None = None
    emergent_frame_method: Literal["mgs", "qr"] = "mgs"
    scalar_ffn_hidden_dims: tuple[int, ...] | None = None
    use_gram_ffn: bool = False
    gram_hidden_dim: int = 128
    witness_memory_mode: WitnessMemoryMode = "unordered"
    witness_anchor_only_window: bool = False
    local_ctx_compat_mode: LocalCtxCompatMode = "none"
    local_ctx_compat_dim: int = 16
    local_ctx_compat_ramp_scale: float = 32.0
    projection_precision: ProjectionPrecision = "fp32"
    legacy_frame_sqrt: bool = False
    eod_token_id: int | None = None

    def __post_init__(self) -> None:
        """Validate scalar configuration invariants."""
        if self.eod_token_id is not None:
            if not 0 <= self.eod_token_id < self.vocab_size:
                raise ValueError("eod_token_id outside vocabulary")
            if self.use_recursive_mediator or (self.use_witness and self.witness_memory_mode != "unordered"):
                raise ValueError("Packed EOD isolation requires a flat model with optional unordered witness")
        if self.projection_precision not in {"fp32", "bf16_a", "bf16_b"}:
            raise ValueError(f"Unsupported projection_precision {self.projection_precision!r}")
        if not math.isfinite(self.readout_norm_bias_lambda):
            raise ValueError(
                f"readout_norm_bias_lambda must be finite, got {self.readout_norm_bias_lambda}"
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

    @staticmethod
    def _parse_local_ctx_compat_mode(raw_val: object) -> LocalCtxCompatMode:
        val = str(raw_val)
        if val == "multiplicative":
            return "multiplicative"
        if val == "additive":
            return "additive"
        if val == "none":
            return "none"
        raise ValueError(f"Unsupported local_ctx_compat_mode {val!r}")

    @staticmethod
    def _parse_witness_mode(raw_val: object) -> WitnessMemoryMode:
        val = str(raw_val)
        if val == "affine_overwrite":
            return "affine_overwrite"
        if val == "delta_rule":
            return "delta_rule"
        if val == "unordered":
            return "unordered"
        raise ValueError(f"Unsupported witness_memory_mode {val!r}")

    @staticmethod
    def _parse_readout_mode(raw_val: object) -> Literal["softmax", "alg_gap", "alg_exp"]:
        val = str(raw_val)
        if val == "alg_gap":
            return "alg_gap"
        if val == "alg_exp":
            return "alg_exp"
        if val == "softmax":
            return "softmax"
        raise ValueError(f"Unsupported readout_mode {val!r}")

    @staticmethod
    def _parse_attn_weight_norm(raw_val: object) -> Literal["algebraic", "softmax"]:
        val = str(raw_val)
        if val == "algebraic":
            return "algebraic"
        if val == "softmax":
            return "softmax"
        raise ValueError(f"Unsupported attn_weight_norm {val!r}")

    @staticmethod
    def _parse_scalar_ffn_activation(
        raw_val: object,
    ) -> Literal["auto", "algebraic", "rational_silu", "silu"]:
        val = str(raw_val)
        if val == "auto":
            return "auto"
        if val == "algebraic":
            return "algebraic"
        if val == "rational_silu":
            return "rational_silu"
        if val == "silu":
            return "silu"
        raise ValueError(f"Unsupported scalar_ffn_activation {val!r}")

    @staticmethod
    def _parse_time_ruler_mode(raw_val: object) -> TimeRulerMode:
        val = str(raw_val)
        if val == "linear":
            return "linear"
        if val == "log":
            return "log"
        if val == "rational_subquad":
            return "rational_subquad"
        raise ValueError(f"Unsupported time_ruler_mode {val!r}")

    @staticmethod
    def _parse_scalar_metric_mode(raw_val: object) -> ScalarMetricMode:
        val = str(raw_val)
        if val == "dist_sq":
            return "dist_sq"
        if val == "neg_two_dot":
            return "neg_two_dot"
        raise ValueError(f"Unsupported scalar_metric_mode {val!r}")

    @staticmethod
    def _parse_optional_int_tuple(raw_val: object) -> tuple[int, ...] | None:
        if raw_val is None:
            return None
        return tuple(int(str(x)) for x in cast("Sequence[object]", raw_val))

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, object],
        *,
        strict: bool = False,
        profile: Literal["scaling", "checkpoint", "modal"] = "scaling",
    ) -> AROLMConfig:
        """Construct a validated `AROLMConfig` from a serialized dictionary."""
        if strict:
            allowed = {f.name for f in fields(cls)}
            unknown = sorted(set(raw) - allowed)
            if unknown:
                raise ValueError(f"Unknown AROLMConfig keys: {unknown}")
        frame_dim_raw = raw.get("emergent_frame_dim")
        frame_method_raw = str(raw.get("emergent_frame_method", "mgs"))
        if frame_method_raw not in {"mgs", "qr"}:
            raise ValueError(f"Unsupported emergent_frame_method {frame_method_raw!r}")
        is_ckpt = profile == "checkpoint"
        # Unversioned archives used the loading host's native FP32 sqrt.
        legacy_frame_sqrt = raw.get("legacy_frame_sqrt", is_ckpt)
        if not isinstance(legacy_frame_sqrt, bool):
            raise TypeError("legacy_frame_sqrt must be a boolean")
        def_seq = 128 if profile == "scaling" else 256
        def_tr = "log" if is_ckpt else "linear"
        def_ak = "exp_rbf" if is_ckpt else "algebraic"
        def_gm = "sigmoid_tanh" if is_ckpt else "algebraic"
        def_rm = "softmax" if is_ckpt else "alg_gap"
        def_sel = not is_ckpt
        return cls(
            vocab_size=int(str(raw["vocab_size"])),
            eod_token_id=None if raw.get("eod_token_id") is None else int(str(raw["eod_token_id"])),
            max_seq_len=int(str(raw.get("max_seq_len", def_seq))),
            num_channels=int(str(raw.get("num_channels", 144))),
            spatial_dim=int(str(raw.get("spatial_dim", 8))),
            n_layers=int(str(raw.get("n_layers", 6))),
            n_heads=int(str(raw.get("n_heads", 6))),
            scalar_dim=int(str(raw.get("scalar_dim", 0))),
            scalar_mult=int(str(raw.get("scalar_mult", 2))),
            dropout=float(str(raw.get("dropout", 0.0))),
            time_ruler_mode=cls._parse_time_ruler_mode(raw.get("time_ruler_mode", def_tr)),
            use_bipolar_roles=bool(raw.get("use_bipolar_roles")),
            use_spatial_frame=bool(raw.get("use_spatial_frame")),
            attn_kernel="algebraic" if raw.get("attn_kernel", def_ak) == "algebraic" else "exp_rbf",
            attn_weight_norm=cls._parse_attn_weight_norm(raw.get("attn_weight_norm", "algebraic")),
            attn_log2_power=int(str(raw.get("attn_log2_power", 4))),
            gate_mode="algebraic" if raw.get("gate_mode", def_gm) == "algebraic" else "sigmoid_tanh",
            scalar_ffn_activation=cls._parse_scalar_ffn_activation(
                raw.get("scalar_ffn_activation", "auto")
            ),
            readout_mode=cls._parse_readout_mode(raw.get("readout_mode", def_rm)),
            readout_log2_power=int(str(raw.get("readout_log2_power", 5))),
            readout_norm_bias_lambda=float(str(raw.get("readout_norm_bias_lambda", 0.0))),
            untie_output_emb=bool(raw.get("untie_output_emb")),
            scalar_separate_qk=bool(raw.get("scalar_separate_qk")),
            scalar_metric_head_dims=cls._parse_optional_int_tuple(
                raw.get("scalar_metric_head_dims")
            ),
            scalar_qk_rmsnorm=bool(raw.get("scalar_qk_rmsnorm")),
            scalar_metric_mode=cls._parse_scalar_metric_mode(
                raw.get("scalar_metric_mode", "dist_sq")
            ),
            midpoint_refinement=bool(raw.get("midpoint_refinement")),
            midpoint_eta=float(str(raw.get("midpoint_eta", 0.5))),
            use_witness=bool(raw.get("use_witness", profile == "modal")),
            witness_hops=int(str(raw.get("witness_hops", 2))),
            witness_heads=int(str(raw.get("witness_heads", 2))),
            witness_match_channels=int(str(raw.get("witness_match_channels", 16))),
            witness_window=int(str(raw.get("witness_window", 4))),
            use_recursive_mediator=bool(raw.get("use_recursive_mediator", profile == "modal")),
            recursive_rounds=int(str(raw.get("recursive_rounds", 3))),
            recursive_hops=int(str(raw.get("recursive_hops", 2 if is_ckpt else 1))),
            recursive_channels=int(str(raw.get("recursive_channels", 24))),
            recursive_struct_heads=int(str(raw.get("recursive_struct_heads", 4))),
            recursive_use_addr_pointers=bool(raw.get("recursive_use_addr_pointers")),
            recursive_learned_boundary=bool(raw.get("recursive_learned_boundary", def_sel)),
            recursive_evidence_gate=bool(raw.get("recursive_evidence_gate", def_sel)),
            recursive_use_contextual_struct=bool(raw.get("recursive_use_contextual_struct", def_sel)),
            recursive_adaptive_halt=bool(raw.get("recursive_adaptive_halt")),
            recursive_use_relation_match=bool(raw.get("recursive_use_relation_match", True)),
            recursive_ctx_norm=bool(raw.get("recursive_ctx_norm")),
            recursive_ctx_center=(
                None if raw.get("recursive_ctx_center") is None else bool(raw.get("recursive_ctx_center"))
            ),
            recursive_ctx_rms=(
                None if raw.get("recursive_ctx_rms") is None else bool(raw.get("recursive_ctx_rms"))
            ),
            emergent_frame_dim=None if frame_dim_raw is None else int(str(frame_dim_raw)),
            emergent_frame_method="qr" if frame_method_raw == "qr" else "mgs",
            scalar_ffn_hidden_dims=cls._parse_optional_int_tuple(raw.get("scalar_ffn_hidden_dims")),
            use_gram_ffn=bool(raw.get("use_gram_ffn")),
            gram_hidden_dim=int(str(raw.get("gram_hidden_dim", 128))),
            witness_memory_mode=cls._parse_witness_mode(
                raw.get("witness_memory_mode", "unordered")
            ),
            witness_anchor_only_window=bool(raw.get("witness_anchor_only_window")),
            local_ctx_compat_mode=cls._parse_local_ctx_compat_mode(
                raw.get("local_ctx_compat_mode", "none")
            ),
            local_ctx_compat_dim=int(str(raw.get("local_ctx_compat_dim", 16))),
            local_ctx_compat_ramp_scale=float(str(raw.get("local_ctx_compat_ramp_scale", 32.0))),
            projection_precision=cast("ProjectionPrecision", raw.get("projection_precision", "fp32")),
            legacy_frame_sqrt=legacy_frame_sqrt,
        )


@dataclass(frozen=True, slots=True)
class LMWorkspaceOutput:
    """Full geometric workspace output for CLI inspection and diagnostics."""

    logits: Tensor
    probs: Tensor
    predicted_points: Tensor
    vocab_scale: Tensor
    non_coincidence: Tensor
    layer_diagnostics: list[AttentionDiagnostics]
    recursive_states: list[MediatorState] | None = None
    layer_rel_displacements: tuple[float, ...] = ()


@final
class _ScalarFrameReadoutBranch(nn.Module):
    """Sim(N)-invariant channel gate and full-rank secs. 20-21 spatial-frame coordinate readout."""

    num_ch: int
    spatial_dim: int
    use_algebraic: bool
    s_norm: TypedRMSNorm
    s_gate: TypedLinear
    s_to_coords: TypedLinear | None

    def __init__(
        self,
        num_channels: int,
        spatial_dim: int,
        scalar_dim: int,
        *,
        use_spatial_frame: bool,
        gate_mode: Literal["sigmoid_tanh", "algebraic"] = "sigmoid_tanh",
    ) -> None:
        """Initialize scalar gate and optional full-rank relational frame coordinate projection."""
        super().__init__()
        self.num_ch = num_channels
        self.spatial_dim = spatial_dim
        self.use_algebraic = gate_mode == "algebraic"
        self.s_norm = TypedRMSNorm(scalar_dim)
        self.s_gate = TypedLinear(scalar_dim, num_channels, bias=False)
        _ = nn.init.normal_(self.s_gate.weight, std=0.1 / math.sqrt(scalar_dim))
        if use_spatial_frame:
            self.s_to_coords = TypedLinear(scalar_dim, num_channels * spatial_dim, bias=False)
            _ = nn.init.normal_(self.s_to_coords.weight, std=0.3 / math.sqrt(scalar_dim))
        else:
            self.s_to_coords = None

    def compute_gate_and_displacement(
        self,
        s: Tensor,
        frame: EmergentSpatialFrame,
        target_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor | None]:
        """Return `(channel_gate, optional_frame_displacement)` in `target_dtype`."""
        s_n = self.s_norm.forward(s)
        raw_g = scalar_projection(s_n, self.s_gate.weight, bf16=False)
        act_g = alg_tanh(raw_g) if self.use_algebraic else torch.tanh(raw_g)
        gate = (1.0 + act_g).to(target_dtype).unsqueeze(-1)
        if self.s_to_coords is None:
            return gate, None
        batch, seq_len, _ = s.shape
        coords = scalar_projection(s_n, self.s_to_coords.weight, bf16=False).to(target_dtype).view(
            batch, seq_len, self.num_ch, self.spatial_dim
        )
        f_mat = (frame.q_axes * frame.coord_scale.to(frame.q_axes.dtype)).to(target_dtype)
        return gate, torch.matmul(coords, f_mat)


@final
class _SpatialFrameReadout(nn.Module):
    """Lean-verified `spatialFrameReadout` combining local transport and emergent frame addressing."""

    w_loc: nn.Parameter
    scalar_branch: _ScalarFrameReadoutBranch | None

    def __init__(
        self,
        num_channels: int,
        spatial_dim: int,
        scalar_dim: int,
        *,
        use_spatial_frame: bool,
        gate_mode: Literal["sigmoid_tanh", "algebraic"] = "sigmoid_tanh",
    ) -> None:
        """Initialize local channel transport and optional scalar frame readout branch."""
        super().__init__()
        self.w_loc = nn.Parameter(
            torch.randn(num_channels, num_channels) * (0.8 / math.sqrt(num_channels))
        )
        self.scalar_branch = (
            _ScalarFrameReadoutBranch(
                num_channels,
                spatial_dim,
                scalar_dim,
                use_spatial_frame=use_spatial_frame,
                gate_mode=gate_mode,
            )
            if scalar_dim > 0
            else None
        )

    @override
    def forward(self, x: Tensor, s: Tensor | None, frame: EmergentSpatialFrame, starts: Tensor | None = None) -> Tensor:
        """Project `(x, s, frame)` to predicted next-token points `(B, L, C, N)` equivariantly."""
        mu_causal = (
            causal_or_global_centroid(x, causal=True)
            if starts is None else document_mean(x.mean(2), starts).unsqueeze(2)
        )
        rel = x - mu_causal
        frame_disp: Tensor | None = None
        if self.scalar_branch is not None and s is not None:
            gate, frame_disp = self.scalar_branch.compute_gate_and_displacement(s, frame, x.dtype)
            rel = torch.mul(rel, gate)
        # Design choice (Euclidean-respecting, not uniquely forced by secs. 1-24):
        # `w_loc` mixes centered constellation channels linearly across C (preserving O(N)
        # Roundness), without restricting predictions to the convex hull of vocabulary points.
        loc = apply_channel_matrix(self.w_loc, rel)
        if frame_disp is not None:
            return frame.vocab_centroid.to(x.dtype) + loc + frame_disp
        return mu_causal + loc


@final
class AROLanguageModel(nn.Module):
    """Causal Sim(N)-invariant language model built from Lean-verified ARO layers."""

    cfg: AROLMConfig
    token_emb: nn.Parameter
    output_emb: nn.Parameter | None
    frame_contrasts: Tensor
    init_s: TypedLinear | None
    _typed_layers: list[AROLayer]
    _capture_weights: list[Tensor | None] | None = None
    _compiled_layer_fns: list[Callable[..., tuple[Tensor, Tensor | None]]] | None
    _compiled_frame_fn: Callable[[Tensor, Tensor], tuple[Tensor, ...]] | None
    _compiled_readout_fn: Callable[[Tensor, Tensor | None, Tensor, Tensor, Tensor, Tensor | None], Tensor] | None
    _compiled_witness_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor | None], Tensor] | None
    _compiled_loss_fn: Callable[[Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor]], Tensor] | None
    layers: nn.ModuleList
    readout: _SpatialFrameReadout
    witness_layer: GeometricWitnessLayer | None
    witness_blend_raw: nn.Parameter | None
    recursive_branch: RecursiveMediatorBranch | None
    recursive_blend_raw: nn.Parameter | None
    log_gamma: nn.Parameter

    def __init__(self, cfg: AROLMConfig) -> None:
        """Initialize anonymous vocabulary points, emergent spatial frame, and causal ARO stack."""
        super().__init__()
        self.cfg = cfg
        # Design choice (Euclidean-respecting, not uniquely forced by secs. 1-24):
        # Each vocabulary token is a constellation of `num_channels` points in R^N (rather than
        # a single point) so O(N)-equivariant channel matrices have O(C^2) learnable capacity
        # while spatial concept angles in R^N remain completely unconstrained (sec. 20.1).
        frame_dim = cfg.resolved_frame_dim
        self.token_emb = nn.Parameter(
            torch.randn(cfg.vocab_size, cfg.num_channels, cfg.spatial_dim) * 0.5
        )
        self.output_emb = (
            nn.Parameter(self.token_emb.detach().clone()) if cfg.untie_output_emb else None
        )
        contrasts = zero_sum_contrast_matrix(
            frame_dim, cfg.vocab_size, legacy_sqrt=cfg.legacy_frame_sqrt
        )
        self.register_buffer("frame_contrasts", contrasts, persistent=False)
        self.frame_contrasts = contrasts

        in_s_dim = (
            cfg.num_channels * frame_dim if cfg.use_spatial_frame else 2 * cfg.num_channels
        )
        self.init_s = TypedLinear(in_s_dim, cfg.scalar_dim, bias=False) if cfg.scalar_dim > 0 else None
        if (
            cfg.scalar_ffn_hidden_dims is not None
            and len(cfg.scalar_ffn_hidden_dims) != cfg.n_layers
        ):
            raise ValueError(
                f"scalar_ffn_hidden_dims length ({len(cfg.scalar_ffn_hidden_dims)}) "
                + f"must equal n_layers ({cfg.n_layers})"
            )
        if (
            cfg.scalar_metric_head_dims is not None
            and len(cfg.scalar_metric_head_dims) != cfg.n_layers
        ):
            raise ValueError(
                f"scalar_metric_head_dims length ({len(cfg.scalar_metric_head_dims)}) "
                + f"must equal n_layers ({cfg.n_layers})"
            )
        res_scale = 0.5 / math.sqrt(max(1, cfg.n_layers))
        base_layer_cfg = AROLayerConfig(
            num_channels=cfg.num_channels,
            n_heads=cfg.n_heads,
            head_channels=max(1, cfg.num_channels // cfg.n_heads),
            hidden_channels=2 * cfg.num_channels,
            scalar_dim=cfg.scalar_dim,
            scalar_mult=cfg.scalar_mult,
            use_gram_ffn=cfg.use_gram_ffn,
            gram_hidden_dim=cfg.gram_hidden_dim,
            use_time_ruler=True,
            time_ruler_mode=cfg.time_ruler_mode,
            use_bipolar_roles=cfg.use_bipolar_roles,
            causal=True,
            residual_scale=res_scale,
            dropout=cfg.dropout,
            attn_kernel=cfg.attn_kernel,
            attn_weight_norm=cfg.attn_weight_norm,
            attn_log2_power=cfg.attn_log2_power,
            scalar_separate_qk=cfg.scalar_separate_qk,
            scalar_qk_rmsnorm=cfg.scalar_qk_rmsnorm,
            scalar_metric_mode=cfg.scalar_metric_mode,
            gate_mode=cfg.gate_mode,
            scalar_ffn_activation=cfg.scalar_ffn_activation,
            projection_precision=cfg.projection_precision,
            midpoint_refinement=cfg.midpoint_refinement,
            midpoint_eta=cfg.midpoint_eta,
            local_ctx_compat_mode=cfg.local_ctx_compat_mode,
            local_ctx_compat_dim=cfg.local_ctx_compat_dim,
            local_ctx_compat_ramp_scale=cfg.local_ctx_compat_ramp_scale,
        )
        self._typed_layers = [
            AROLayer(
                replace(
                    base_layer_cfg,
                    scalar_ffn_hidden_dim=(
                        None
                        if cfg.scalar_ffn_hidden_dims is None
                        else cfg.scalar_ffn_hidden_dims[idx]
                    ),
                    scalar_metric_head_dim=(
                        None
                        if cfg.scalar_metric_head_dims is None
                        else cfg.scalar_metric_head_dims[idx]
                    ),
                )
            )
            for idx in range(cfg.n_layers)
        ]
        self._compiled_layer_fns = None
        self._compiled_frame_fn = None
        self._compiled_readout_fn = None
        self._compiled_witness_fn = None
        self._compiled_loss_fn = None
        self._force_eager: bool = False
        self.layers = nn.ModuleList(self._typed_layers)
        self.readout = _SpatialFrameReadout(
            cfg.num_channels,
            frame_dim,
            cfg.scalar_dim,
            use_spatial_frame=cfg.use_spatial_frame,
            gate_mode=cfg.gate_mode,
        )
        if cfg.use_witness:
            self.witness_layer = GeometricWitnessLayer(
                GeometricWitnessConfig(
                    num_channels=cfg.num_channels,
                    n_heads=cfg.witness_heads,
                    match_channels=cfg.witness_match_channels,
                    local_window=cfg.witness_window,
                    memory_mode=cfg.witness_memory_mode,
                    anchor_only_window=cfg.witness_anchor_only_window,
                )
            )
            self.witness_blend_raw = nn.Parameter(torch.tensor(inv_alg_positive(0.35)))
        else:
            self.witness_layer = None
            self.witness_blend_raw = None
        if cfg.use_recursive_mediator:
            self.recursive_branch = RecursiveMediatorBranch(
                cfg.num_channels,
                RecursiveMediatorConfig(
                    vocab_size=cfg.vocab_size,
                    num_channels=cfg.recursive_channels,
                    spatial_dim=cfg.spatial_dim,
                    n_construct_rounds=cfg.recursive_rounds,
                    n_witness_hops=cfg.recursive_hops,
                    n_struct_heads=cfg.recursive_struct_heads,
                    match_channels=min(16, cfg.recursive_channels),
                    gate_channels=min(8, cfg.recursive_channels),
                    sphere_vocab=False,
                    freeze_identity_emb=False,
                    anon_token_ids=(),
                    struct_groups=(),
                    wh_token_ids=(),
                    use_addr_pointers=cfg.recursive_use_addr_pointers,
                    use_displacement_transport=False,
                    allow_null_hop0=not cfg.recursive_evidence_gate,
                    use_learned_boundary=cfg.recursive_learned_boundary,
                    use_evidence_gate=cfg.recursive_evidence_gate,
                    use_adaptive_halt=cfg.recursive_adaptive_halt,
                    use_relation_match=cfg.recursive_use_relation_match,
                    use_ctx_norm=cfg.recursive_ctx_norm,
                    use_ctx_center=cfg.recursive_ctx_center,
                    use_ctx_rms=cfg.recursive_ctx_rms,
                ),
            )
            init_blend = 3.0 if cfg.recursive_evidence_gate else 0.35
            self.recursive_blend_raw = nn.Parameter(torch.tensor(inv_alg_positive(init_blend)))
        else:
            self.recursive_branch = None
            self.recursive_blend_raw = None
        init_gamma = (
            inv_alg_positive(16.0) if cfg.readout_mode in {"alg_gap", "alg_exp"} else 2.8
        )
        self.log_gamma = nn.Parameter(torch.tensor(init_gamma))

    @property
    def outputs_log_probs(self) -> bool:
        """Whether `forward()` already returns normalized log-probabilities (zero `exp`/`softmax`)."""
        return self.cfg.readout_mode == "alg_gap"

    @property
    def _needs_spatial_axes(self) -> bool:
        """Whether emergent Gram-Schmidt spatial axes `Q` are consumed by this config."""
        return self.cfg.use_bipolar_roles or (self.cfg.scalar_dim > 0 and self.cfg.use_spatial_frame)

    @property
    def aro_layers(self) -> tuple[AROLayer, ...]:
        """Typed tuple of causal `AROLayer` blocks in stack order."""
        return tuple(self._typed_layers)

    def _encode_initial_scalars(self, x: Tensor, frame: EmergentSpatialFrame) -> Tensor | None:
        """Compute Sim(N)-invariant initial scalar features in the Observer's emergent frame."""
        if self.init_s is None:
            return None
        if self.cfg.use_spatial_frame:
            rel_e = x - frame.vocab_centroid.to(x.dtype)
            inv_coords = safe_div(
                torch.matmul(rel_e, frame.q_axes.to(x.dtype).T),
                frame.coord_scale.to(x.dtype),
            )
            return scalar_projection(inv_coords.flatten(-2), self.init_s.weight, bf16=False)
        return self.init_s.forward(geometric_scalar_features(x))

    @staticmethod
    def normalized_vocab_dist_sq(  # noqa: PLR0913
        pred_pts: Tensor,
        emb: Tensor,
        v_scale: Tensor,
        *,
        frame: EmergentSpatialFrame | None = None,
        output_emb: Tensor | None = None,
        norm_bias_lambda: float = 0.0,
    ) -> Tensor:
        """Compute translation-canceling scale-normalized squared distances `(B, L, V)`.

        When `output_emb` is provided (untied readout), final distances are computed against
        `output_emb` centered around the input table's origin and normalized by the input table's
        RMS scale so joint Sim(N) transformations of `(emb, output_emb)` remain strictly invariant.
        When `norm_bias_lambda != 0.0`, subtracts `norm_bias_lambda * ||(e_v - mu) / D||^2`
        before row-minimum gap formation while preserving exact Sim(N) invariance.
        """
        work_dtype = work_float_dtype(pred_pts.dtype)
        if frame is not None:
            origin = frame.vocab_centroid.to(work_dtype)
            denom = frame.vocab_scale_sq
            if output_emb is None:
                e_w = frame.vocab_centered_flat
                e_sq = frame.vocab_sq_norms.view(1, 1, -1)
            else:
                e_w = (output_emb.to(work_dtype) - origin).flatten(-2)
                e_sq = (e_w * e_w).sum(dim=-1).view(1, 1, -1)
        else:
            origin = emb.mean(dim=0).to(work_dtype)
            target_emb = emb if output_emb is None else output_emb
            e_w = (target_emb.to(work_dtype) - origin).flatten(-2)
            e_sq = (e_w * e_w).sum(dim=-1).view(1, 1, -1)
            denom = (v_scale * v_scale).to(work_dtype)
        p_w = (pred_pts.to(work_dtype) - origin).flatten(-2)
        dot = (
            scalar_projection(p_w, e_w, bf16=True)
            if fast_hopper_enabled() and work_dtype == torch.float32
            else torch.matmul(p_w, e_w.transpose(0, 1))
        )
        p_sq = (p_w * p_w).sum(dim=-1, keepdim=True)
        dist_sq = (p_sq + e_sq - 2.0 * dot).clamp_min(0.0)
        d2_hat = safe_div(dist_sq, denom)
        if abs(norm_bias_lambda) > 0.0:
            d2_hat = torch.sub(d2_hat, norm_bias_lambda * safe_div(e_sq, denom))
        return d2_hat

    def _resolve_output_emb(self, output_emb_override: Tensor | None) -> Tensor | None:
        return output_emb_override if output_emb_override is not None else self.output_emb

    def _readout_vocab_stats(
        self,
        frame: EmergentSpatialFrame,
        *,
        output_emb_override: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out_emb = self._resolve_output_emb(output_emb_override)
        if out_emb is None:
            return (
                frame.vocab_centroid,
                frame.vocab_centered_flat,
                frame.vocab_sq_norms,
                frame.vocab_scale_sq,
            )
        work_dtype = frame.vocab_scale_sq.dtype
        e_out_w = (out_emb.to(work_dtype) - frame.vocab_centroid.to(work_dtype)).flatten(-2)
        e_out_sq = (e_out_w * e_out_w).sum(dim=-1)
        return (frame.vocab_centroid, e_out_w, e_out_sq, frame.vocab_scale_sq)

    def points_to_log_probs(self, pred_pts: Tensor, v_scale: Tensor) -> Tensor:
        """Convert predicted points `(B, L, C, N)` to normalized next-token log-probs `(B, L, V)`."""
        d2_hat = self.normalized_vocab_dist_sq(
            pred_pts,
            self.token_emb,
            v_scale,
            output_emb=self.output_emb,
            norm_bias_lambda=self.cfg.readout_norm_bias_lambda,
        )
        return to_lm_log_probs(
            self._metric_readout_from_d2(d2_hat), already_log_probs=self.outputs_log_probs
        )

    def _readout_gamma(self, dtype: torch.dtype) -> Tensor:
        """Compute positive readout sharpness `gamma` matching the configured parameterization."""
        if self.cfg.readout_mode in {"alg_gap", "alg_exp"}:
            return alg_positive(self.log_gamma.to(dtype))
        return torch.exp(self.log_gamma.clamp(-2.0, 4.5)).to(dtype)

    def _metric_readout_from_d2(self, d2_hat: Tensor) -> Tensor:
        """Compute negative-d2 logits or read-only/NLL algebraic log-probs from `d2_hat`."""
        gamma = self._readout_gamma(d2_hat.dtype)
        if self.cfg.readout_mode == "alg_gap":
            # Read-only / NLL log-prob conversion (`log`/`log1p`); pure geometric forward and
            # inference use `forward_pure_probs()` / `_metric_probs_from_d2()` with zero `log`/`exp`.
            return alg_gap_log_probs(d2_hat, gamma, log2_power=self.cfg.readout_log2_power)
        return -gamma * d2_hat

    def _metric_probs_from_d2(self, d2_hat: Tensor) -> Tensor:
        """Compute exact next-token probabilities `(B, L, V)` (zero `exp`/`log` in `alg_gap` mode)."""
        gamma = self._readout_gamma(d2_hat.dtype)
        if self.cfg.readout_mode == "alg_gap":
            return alg_gap_weights(d2_hat, gamma, log2_power=self.cfg.readout_log2_power)
        return fn.softmax(-gamma * d2_hat, dim=-1)

    def _apply_witness_tensors(
        self,
        pred_stack: Tensor,
        x0: Tensor,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        starts: Tensor | None = None,
    ) -> Tensor:
        """Blend optional parallel contextual witness endpoint using pure tensor args (compile-safe)."""
        if self.witness_layer is None or self.witness_blend_raw is None:
            return pred_stack
        x_wit = x0
        match_conf = torch.zeros(x0.shape[:2], device=x0.device, dtype=work_float_dtype(x0.dtype))
        source_cache = self.witness_layer.prepare_source_cache(
            x0, vocab_centroid=vocab_centroid, vocab_scale=vocab_scale, starts=starts
        )
        for hop_idx in range(self.cfg.witness_hops):
            x_wit, hop_conf = self.witness_layer.forward_with_match(
                x_wit,
                vocab_centroid=vocab_centroid,
                vocab_scale=vocab_scale,
                witness_source=source_cache,
                is_followup_hop=hop_idx > 0,
            )
            match_conf = torch.maximum(match_conf, hop_conf)
        b_pos = alg_positive(self.witness_blend_raw.to(match_conf.dtype))
        blend = b_pos / (b_pos + 1.0)
        alpha_w = (blend * match_conf).to(pred_stack.dtype).unsqueeze(-1).unsqueeze(-1)
        return (1.0 - alpha_w) * pred_stack + alpha_w * x_wit

    def _use_compiled_regions(self) -> bool:
        """Use compiled training regions only during active training outside eager/audit overrides."""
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
        rec = self.recursive_branch
        prev_rec = rec.force_eager if rec is not None else False
        if rec is not None:
            rec.force_eager = True
        try:
            yield
        finally:
            self._force_eager = prev
            if rec is not None:
                rec.force_eager = prev_rec

    def _apply_witness_branch(
        self,
        pred_stack: Tensor,
        x0: Tensor,
        frame: EmergentSpatialFrame,
        starts: Tensor | None = None,
    ) -> Tensor:
        """Blend optional parallel contextual witness endpoint into `pred_stack` (Sim(N)-equiv)."""
        if self._compiled_witness_fn is not None and self._use_compiled_regions():
            return self._compiled_witness_fn(pred_stack, x0, frame.vocab_centroid, frame.vocab_scale, starts)
        return self._apply_witness_tensors(pred_stack, x0, frame.vocab_centroid, frame.vocab_scale, starts)

    def blend_recursive_output(
        self,
        pred_flat: Tensor,
        rec_pts: Tensor,
        match_conf: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Blend recursive endpoint into `pred_flat` using the learned algebraic write gate."""
        if self.recursive_blend_raw is None:
            raise ValueError("Model does not have a RecursiveMediatorBranch attached")
        b_pos = alg_positive(self.recursive_blend_raw.to(match_conf.dtype))
        blend = b_pos / (b_pos + 1.0)
        eff_alpha = (blend * match_conf).to(pred_flat.dtype)
        a4 = eff_alpha.unsqueeze(-1).unsqueeze(-1)
        return (1.0 - a4) * pred_flat + a4 * rec_pts, eff_alpha

    def _apply_recursive_branch(
        self,
        pred_stack: Tensor,
        token_ids: Tensor,
        emb: Tensor,
        frame: EmergentSpatialFrame,
        *,
        options: RecursiveRunOptions | None = None,
    ) -> tuple[Tensor, list[MediatorState] | None]:
        """Blend optional parallel recursive-mediator endpoint into `pred_stack` (Sim(N)-equiv)."""
        if self.recursive_branch is None or self.recursive_blend_raw is None:
            return pred_stack, None
        x_rec, match_conf, r_states = self.recursive_branch.forward_branch(
            token_ids,
            emb,
            frame.vocab_centroid,
            frame.vocab_scale,
            options=options,
        )
        blended, _ = self.blend_recursive_output(pred_stack, x_rec, match_conf)
        return blended, r_states

    @staticmethod
    def _with_struct_points(
        options: RecursiveRunOptions | None, struct_x: Tensor | None
    ) -> RecursiveRunOptions | None:
        if struct_x is None:
            return options
        base = RecursiveRunOptions() if options is None else options
        return replace(base, struct_points=struct_x)

    def _prepare_frame_tensors(self, token_ids: Tensor, emb: Tensor) -> tuple[Tensor, ...]:
        frame = build_emergent_spatial_frame(
            emb,
            self.frame_contrasts,
            compute_axes=self._needs_spatial_axes,
            frame_method=self.cfg.emergent_frame_method,
        )
        x0 = emb[token_ids]
        s = self._encode_initial_scalars(x0, frame)
        roles = frame_role_axes(frame, self.cfg.num_channels) if self.cfg.use_bipolar_roles else None
        empty = emb.new_empty((0,))
        return (
            x0,
            empty if s is None else s,
            empty if roles is None else roles,
            frame.q_axes,
            frame.coord_scale,
            frame.vocab_centroid,
            frame.vocab_scale,
            frame.vocab_centered_flat,
            frame.vocab_sq_norms,
            frame.vocab_scale_sq,
        )

    def _readout_tensors(  # noqa: PLR0913, PLR0917
        self,
        x: Tensor,
        s: Tensor | None,
        q_axes: Tensor,
        coord_scale: Tensor,
        vocab_centroid: Tensor,
        starts: Tensor | None = None,
    ) -> Tensor:
        empty = vocab_centroid.new_empty((0,))
        frame = EmergentSpatialFrame(
            q_axes=q_axes,
            coord_scale=coord_scale,
            vocab_centroid=vocab_centroid,
            vocab_scale=coord_scale,
            vocab_centered_flat=empty,
            vocab_sq_norms=empty,
            vocab_scale_sq=coord_scale,
        )
        return self.readout.forward(x, s, frame, starts)

    def _vocab_loss_from_tensors(
        self,
        pred_pts: Tensor,
        targets: Tensor,
        vocab_stats: tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> Tensor:
        vocab_centroid, vocab_centered_flat, vocab_sq_norms, vocab_scale_sq = vocab_stats
        work_dtype = work_float_dtype(pred_pts.dtype)
        p_w = (pred_pts.to(work_dtype) - vocab_centroid.to(work_dtype)).flatten(-2)
        if self.cfg.readout_mode == "alg_gap" and self.cfg.vocab_size > 4096 and (
            get_aro_runtime_mode() == "stage2b" or targets.numel() * self.cfg.vocab_size > 1 << 26
        ):
            return panel_vocab_nll(
                p_w, vocab_centered_flat, vocab_sq_norms, vocab_scale_sq,
                targets=targets, gamma=alg_positive(self.log_gamma.to(work_dtype)),
                log2_power=self.cfg.readout_log2_power, norm_bias_lambda=self.cfg.readout_norm_bias_lambda,
            )
        dot = scalar_projection(p_w, vocab_centered_flat, bf16=False)
        p_sq = (p_w * p_w).sum(dim=-1)
        if self.cfg.readout_mode == "alg_gap":
            gamma = alg_positive(self.log_gamma.to(work_dtype))
            lam = self.cfg.readout_norm_bias_lambda
            if get_aro_runtime_mode() == "stage2b":
                return fused_vocab_alg_gap_nll(
                    dot,
                    p_sq,
                    vocab_sq_norms,
                    vocab_scale_sq,
                    targets=targets,
                    gamma=gamma,
                    log2_power=self.cfg.readout_log2_power,
                    norm_bias_lambda=lam,
                )
            e_sq_v = vocab_sq_norms.view(1, 1, -1)
            dist_sq = (p_sq.unsqueeze(-1) + e_sq_v - 2.0 * dot).clamp_min(0.0)
            d2_hat = safe_div(dist_sq, vocab_scale_sq)
            if abs(lam) > 0.0:
                d2_hat = torch.sub(d2_hat, lam * safe_div(e_sq_v, vocab_scale_sq))
            return alg_gap_nll(
                d2_hat,
                targets,
                gamma,
                log2_power=self.cfg.readout_log2_power,
            )
        e_sq_v = vocab_sq_norms.view(1, 1, -1)
        dist_sq = (p_sq.unsqueeze(-1) + e_sq_v - 2.0 * dot).clamp_min(0.0)
        d2_hat = safe_div(dist_sq, vocab_scale_sq)
        if abs(self.cfg.readout_norm_bias_lambda) > 0.0:
            d2_hat = torch.sub(
                d2_hat, self.cfg.readout_norm_bias_lambda * safe_div(e_sq_v, vocab_scale_sq)
            )
        logits = self._metric_readout_from_d2(d2_hat)
        return fn.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    @contextmanager
    def packed_qkv_for_capture(self) -> Generator[None]:
        """Pack once after device placement, before capture or any optimizer step.

        Each leaf keeps its identity, name, gradient and optimizer state. The graph
        reads the same storage the optimizer updates. Eager calls after capture
        revert to ordinary cat so a later device move cannot leave a stale cache.
        """
        if self._capture_weights is not None:
            raise RuntimeError("Nested QKV capture")
        packs: list[Tensor | None] = []
        with torch.no_grad():
            for layer in self._typed_layers:
                branch = layer.attn.scalar_branch
                if branch is None:
                    packs.append(None)
                    continue
                weights = branch.projection_weights()
                packed = torch.cat(weights)
                views = torch.split(packed, [w.shape[0] for w in weights])
                for weight, view in zip(weights, views, strict=True):
                    _ = weight.set_(view.untyped_storage(), view.storage_offset(), view.size(), view.stride())
                packs.append(packed)
        self._capture_weights = packs
        try:
            yield
        finally:
            self._capture_weights = None

    def compile_backbone_layers(self) -> None:
        """Compile modular backbone, frame, readout, witness, and vocab-loss regions independently."""
        self._compiled_layer_fns = [
            cast("Callable[..., tuple[Tensor, Tensor | None]]", torch.compile(layer.forward))
            for layer in self._typed_layers
        ]
        self._compiled_frame_fn = (
            None
            if (self.cfg.use_spatial_frame and self.cfg.emergent_frame_method == "qr")
            else cast(
                "Callable[[Tensor, Tensor], tuple[Tensor, ...]]",
                torch.compile(self._prepare_frame_tensors),
            )
        )
        self._compiled_readout_fn = cast(
            "Callable[[Tensor, Tensor | None, Tensor, Tensor, Tensor, Tensor | None], Tensor]",
            torch.compile(self._readout_tensors),
        )
        self._compiled_witness_fn = (
            cast(
                "Callable[[Tensor, Tensor, Tensor, Tensor, Tensor | None], Tensor]",
                torch.compile(self._apply_witness_tensors),
            )
            if self.witness_layer is not None
            else None
        )
        self._compiled_loss_fn = cast(
            "Callable[[Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor]], Tensor]",
            torch.compile(self._vocab_loss_from_tensors),
        )
        if self.recursive_branch is not None:
            self.recursive_branch.compile_recursive_core()

    def _unpack_frame_prep(
        self,
        token_ids: Tensor,
        emb: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, EmergentSpatialFrame]:
        use_compiled = self._use_compiled_regions()
        prep_fn = (
            self._compiled_frame_fn
            if (use_compiled and self._compiled_frame_fn is not None)
            else self._prepare_frame_tensors
        )
        packed = prep_fn(token_ids, emb)
        frame = EmergentSpatialFrame(
            q_axes=packed[3],
            coord_scale=packed[4],
            vocab_centroid=packed[5],
            vocab_scale=packed[6],
            vocab_centered_flat=packed[7],
            vocab_sq_norms=packed[8],
            vocab_scale_sq=packed[9],
        )
        s: Tensor | None = packed[1] if self.init_s is not None else None
        roles: Tensor | None = packed[2] if self.cfg.use_bipolar_roles else None
        return packed[0], s, roles, frame

    def run_flat_pathway(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, EmergentSpatialFrame]:
        """Run the causal flat backbone + witness pathway and return `(pred_flat, struct_x, frame)`."""
        emb = self.token_emb if emb_override is None else emb_override
        return self._run_flat_pathway(token_ids, emb)

    def _document_starts(self, token_ids: Tensor) -> Tensor | None:
        # The separator predicts the first token of the next document. Give
        # it an isolated state too, so even that target cannot see the prefix.
        if self.cfg.eod_token_id is None:
            return None
        eod = token_ids == self.cfg.eod_token_id
        reset = eod | fn.pad(eod[:, :-1], (1, 0))
        pos = torch.arange(token_ids.shape[1], device=token_ids.device)
        return torch.where(reset, pos, 0).cummax(1).values

    def _run_flat_pathway(
        self,
        token_ids: Tensor,
        emb: Tensor,
    ) -> tuple[Tensor, Tensor | None, EmergentSpatialFrame]:
        starts = self._document_starts(token_ids)
        x0, s, roles, frame = self._unpack_frame_prep(token_ids, emb)
        x = x0
        struct_x: Tensor | None = None
        target_struct_idx = max(0, len(self._typed_layers) - 2)
        use_compiled = self._use_compiled_regions()
        layer_fns = (
            self._compiled_layer_fns
            if (use_compiled and self._compiled_layer_fns is not None)
            else [layer.forward for layer in self._typed_layers]
        )
        for idx, layer_fn in enumerate(layer_fns):
            packed = None if self._capture_weights is None else self._capture_weights[idx]
            if packed is not None:
                branch = self._typed_layers[idx].attn.scalar_branch
                if branch is None:
                    raise RuntimeError("Packed QKV requires a scalar attention branch")
                packed = packed_projection(packed, branch.projection_weights())
            x, s = layer_fn(
                x, s, ref_scale=frame.vocab_scale, frame_axes=roles, packed_scalar=packed, starts=starts
            )
            if self.cfg.recursive_use_contextual_struct and idx == target_struct_idx:
                struct_x = x
        pred_readout = (
            self._compiled_readout_fn(x, s, frame.q_axes, frame.coord_scale, frame.vocab_centroid, starts)
            if (use_compiled and self._compiled_readout_fn is not None)
            else self.readout.forward(x, s, frame, starts)
        )
        return self._apply_witness_branch(pred_readout, x0, frame, starts), struct_x, frame

    def _forward_points(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        recursive_options: RecursiveRunOptions | None = None,
    ) -> tuple[Tensor, Tensor, EmergentSpatialFrame]:
        """Run the causal ARO stack and return `(pred_pts, emb, frame)` with zero `log`/`exp`."""
        emb = self.token_emb if emb_override is None else emb_override
        pred_flat, struct_x, frame = self._run_flat_pathway(token_ids, emb)
        pred_pts, _ = self._apply_recursive_branch(
            pred_flat,
            token_ids,
            emb,
            frame,
            options=self._with_struct_points(recursive_options, struct_x),
        )
        return pred_pts, emb, frame

    @torch.no_grad()
    def trace_recursive_branch(
        self,
        token_ids: Tensor,
        *,
        recursive_options: RecursiveRunOptions | None = None,
    ) -> tuple[RecursiveBranchTrace, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        """Run exact contextual flat+recursive forward returning `(trace, p_flat, p_final, alpha, scale, struct_x)`."""
        if self.recursive_branch is None or self.recursive_blend_raw is None:
            raise ValueError("Model does not have a RecursiveMediatorBranch attached")
        emb = self.token_emb
        pred_flat, struct_x, frame = self._run_flat_pathway(token_ids, emb)
        eff_opt = self._with_struct_points(recursive_options, struct_x)
        tr = self.recursive_branch.forward_branch_with_trace(
            token_ids, emb, frame.vocab_centroid, frame.vocab_scale, options=eff_opt
        )
        blended, eff_alpha = self.blend_recursive_output(pred_flat, tr.pred_pts, tr.match_conf)
        return tr, pred_flat, blended, eff_alpha, frame.vocab_scale, struct_x

    def forward_pure_probs(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        output_emb_override: Tensor | None = None,
        recursive_options: RecursiveRunOptions | None = None,
    ) -> Tensor:
        """Canonical pure-geometry forward returning normalized probabilities (zero `log`/`exp`)."""
        pred_pts, emb, frame = self._forward_points(
            token_ids, emb_override=emb_override, recursive_options=recursive_options
        )
        d2_hat = self.normalized_vocab_dist_sq(
            pred_pts,
            emb,
            frame.vocab_scale,
            frame=frame,
            output_emb=self._resolve_output_emb(output_emb_override),
            norm_bias_lambda=self.cfg.readout_norm_bias_lambda,
        )
        return self._metric_probs_from_d2(d2_hat)

    def _run_layers_with_diagnostics(
        self,
        x0: Tensor,
        s0: Tensor | None,
        frame: EmergentSpatialFrame,
        roles: Tensor | None,
        starts: Tensor | None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, list[AttentionDiagnostics], tuple[float, ...]]:
        x, s = x0, s0
        struct_x: Tensor | None = None
        diagnostics: list[AttentionDiagnostics] = []
        displacements: list[float] = []
        v_scale_f = max(1e-12, float(frame.vocab_scale.detach().item()))
        for idx, layer in enumerate(self._typed_layers):
            x_prev = x
            x, s, diag = layer.forward_with_diagnostics(
                x, s, ref_scale=frame.vocab_scale, frame_axes=roles, starts=starts
            )
            diff = (x.detach() - x_prev.detach()).to(work_float_dtype(x.dtype))
            displacements.append(
                math.sqrt(float((diff * diff).sum(dim=(-2, -1)).mean().item())) / v_scale_f
            )
            diagnostics.append(diag)
            if self.cfg.recursive_use_contextual_struct and idx == max(0, len(self._typed_layers) - 2):
                struct_x = x
        return x, s, struct_x, diagnostics, tuple(displacements)

    def forward_with_workspace(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        output_emb_override: Tensor | None = None,
        include_log_probs: bool = True,
        recursive_options: RecursiveRunOptions | None = None,
    ) -> LMWorkspaceOutput:
        """Run full causal ARO-LM forward pass returning workspace diagnostics and probabilities."""
        emb = self.token_emb if emb_override is None else emb_override
        frame = build_emergent_spatial_frame(
            emb,
            self.frame_contrasts,
            compute_axes=self._needs_spatial_axes,
            frame_method=self.cfg.emergent_frame_method,
        )
        roles = frame_role_axes(frame, self.cfg.num_channels) if self.cfg.use_bipolar_roles else None
        x0 = emb[token_ids]
        starts = self._document_starts(token_ids)
        x, s, struct_x, diagnostics, displacements = self._run_layers_with_diagnostics(
            x0, self._encode_initial_scalars(x0, frame), frame, roles, starts
        )
        pred_pts = self._apply_witness_branch(self.readout.forward(x, s, frame, starts), x0, frame, starts)
        pred_pts, rec_states = self._apply_recursive_branch(
            pred_pts,
            token_ids,
            emb,
            frame,
            options=self._with_struct_points(recursive_options, struct_x),
        )
        d2_hat = self.normalized_vocab_dist_sq(
            pred_pts,
            emb,
            frame.vocab_scale,
            frame=frame,
            output_emb=self._resolve_output_emb(output_emb_override),
            norm_bias_lambda=self.cfg.readout_norm_bias_lambda,
        )
        return LMWorkspaceOutput(
            logits=self._metric_readout_from_d2(d2_hat) if include_log_probs else -d2_hat,
            probs=self._metric_probs_from_d2(d2_hat),
            predicted_points=pred_pts,
            vocab_scale=frame.vocab_scale,
            non_coincidence=non_coincidence_energy(pred_pts.detach(), margin=0.2),
            layer_diagnostics=diagnostics,
            recursive_states=rec_states,
            layer_rel_displacements=displacements,
        )

    def forward_loss(self, token_ids: Tensor, targets: Tensor) -> Tensor:
        """Compute exact training NLL loss without materializing full `(B, L, V)` log-probs."""
        pred_pts, _, frame = self._forward_points(token_ids)
        loss_fn = (
            self._compiled_loss_fn
            if (self._compiled_loss_fn is not None and self._use_compiled_regions())
            else self._vocab_loss_from_tensors
        )
        return loss_fn(pred_pts, targets, self._readout_vocab_stats(frame))

    @override
    def forward(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        output_emb_override: Tensor | None = None,
        recursive_options: RecursiveRunOptions | None = None,
    ) -> Tensor:
        """Compute next-token logits or evaluation/NLL log-probs `(B, L, V)`."""
        pred_pts, emb, frame = self._forward_points(
            token_ids, emb_override=emb_override, recursive_options=recursive_options
        )
        d2_hat = self.normalized_vocab_dist_sq(
            pred_pts,
            emb,
            frame.vocab_scale,
            frame=frame,
            output_emb=self._resolve_output_emb(output_emb_override),
            norm_bias_lambda=self.cfg.readout_norm_bias_lambda,
        )
        return self._metric_readout_from_d2(d2_hat)

    @torch.no_grad()
    def nearest_tokens(self, point: Tensor, top_k: int = 5) -> list[tuple[int, float]]:
        """Return `(token_id, normalized_distance)` for the `top_k` closest readout vocab points."""
        v_scale = vocab_rms_scale(self.token_emb)
        readout_emb = self.token_emb if self.output_emb is None else self.output_emb
        diff = readout_emb - point.unsqueeze(0)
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

    @property
    def supports_static_session(self) -> bool:
        """Whether `StaticInferenceSession` supports this flat architecture directly."""
        return (
            self.recursive_branch is None
            and self.cfg.eod_token_id is None
            and not self.cfg.use_gram_ffn
            and self.cfg.witness_memory_mode == "unordered"
        )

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
        if not self.training and self.supports_static_session:
            session = StaticInferenceSession(self)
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
        use_pure_probs = self.cfg.readout_mode == "alg_gap"
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            if use_pure_probs:
                next_tok = sample_from_probs(
                    self.forward_pure_probs(ctx)[:, -1, :],
                    greedy=temperature <= 0.0,
                    top_k=top_k,
                    generator=generator,
                )
            else:
                next_tok = sample_next_token(
                    self.forward(ctx)[:, -1, :],
                    temperature=temperature,
                    top_k=top_k,
                    generator=generator,
                )
            out = torch.cat([out, next_tok], dim=1)
        return out


def compute_lm_loss(
    model_out: Tensor,
    targets: Tensor,
    *,
    already_log_probs: bool,
    reduction: Literal["mean", "none"] = "mean",
) -> Tensor:
    """Compute exact NLL loss without `exp`/`softmax` when `model_out` is already log-probs."""
    if already_log_probs:
        return fn.nll_loss(model_out, targets, reduction=reduction)
    return fn.cross_entropy(model_out, targets, reduction=reduction)


def to_lm_log_probs(model_out: Tensor, *, already_log_probs: bool) -> Tensor:
    """Return normalized log-probabilities without redundant `log_softmax` when already normalized."""
    if already_log_probs:
        return model_out
    return fn.log_softmax(model_out, dim=-1)
