"""Recursive Pure-Euclidean `(E, S, R, D)` + Occurrence-Address Mediator Constructor (Codex Step 2).

Implements pure-Euclidean recursive contextual point construction directly from the axioms
of `space_from_any_triangle.md` (secs. 3, 7, 10, 13, 18-19, 22-23) with zero `exp`, zero
`log`, zero `softmax`, zero `RMSNorm`, exact arbitrary-N `Sim(N)` equivariance, and exact
entity-renaming structural invariance:

  1. **Two Equivariant Input Geometries (`X` identity vs `Z` anonymous structure):**
     - Identity cloud `X_i in R^{C x N}` preserves referent and relation identity for copying,
       fixed-metric equality matching, and output scoring.
     - Structural cloud `Z_i in R^{C x N}` has its own independent equivariant reference frame
       `(mu_z, s_z)` and optionally maps open-class entity tokens (`anon_token_ids`) to a single
       shared structural point `z_content`, guaranteeing zero structural renaming error.
  2. **Four Euclidean Registers + Causal Time-Ruler Occurrence Addresses:**
     - `E_i^(t)` (referent / object / query entity) and `S_i^(t)` (subject / parent entity) in `X`.
     - `R_i^(t)` (explicit independently preserved relation / verb point) in `X`.
     - `D_i^(t)` (per-group sec. 18 convex barycenter structural state) strictly in `conv(Z)`.
     - Strictly causal occurrence-simplex frame pointers (`U_i, P_i in Delta^{L-1}`):
       active frame distribution `U_i^(t)` (initialized to canonical basis `e_i`, `sum = 1`),
       persistent parent sub-distribution `P_i^(t)` (initialized to `0`, `sum = V_{p, i} in [0, 1]`),
       enabling exact, smooth, non-teleporting `lookup(U) = U @ state`, `pop(U) = U @ P`, and
       `pop_e(U) = pop(U) @ E` even when the same entity repeats at multiple stack depths.
  3. **Joint Fixed-Metric Witness Retrieval with Observable Query-Boundary Separation:**
     - Matches `||E_i - S_j||^2 / s_X^2 + lambda_R * ||R_i - R_j||^2 / s_X^2` (forward) and
       `||E_i - E_j||^2 / s_X^2 + lambda_R * ||R_i - R_j||^2 / s_X^2` (inverse) plus a shared
       structural completion score `comp(Z_j, D_j)` and structural direction gate `dir(Z_i, D_i)`.
     - Excludes query-internal positions (`j < last_wh(i)`) using only visible `who`/`whom` tokens.
     - Supports direct endpoint barycenter retrieval (default) and displacement transport ablation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, final, override

import torch
from torch import nn

from aro.geometry import (
    alg_gap_weights,
    alg_gap_weights_and_min,
    alg_positive,
    alg_sigmoid,
    cached_arange_1,
    cached_causal_delta,
    cached_eye_float,
    cached_shifted_index,
    cached_valid_past_mask,
    causal_or_global_centroid,
    inv_alg_positive,
    pairwise_point_dist_sq,
    safe_div,
    safe_sqrt,
    work_float_dtype,
)
from aro.kernels import fused_alg_gap_weights_and_stats, is_non_compiler_dispatch_active

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor


@dataclass(frozen=True, slots=True)
class RecursiveMediatorConfig:
    """Hyperparameters and ablation switches for `RecursiveMediatorAROLM`."""

    vocab_size: int
    num_channels: int = 24
    spatial_dim: int = 8
    n_construct_rounds: int = 3
    n_witness_hops: int = 2
    n_struct_heads: int = 4
    match_channels: int = 12
    gate_channels: int = 8
    attn_log2_power: int = 4
    gate_log2_power: int = 4
    readout_log2_power: int = 5
    recency_tiebreak: float = 0.05
    sphere_vocab: bool = True
    freeze_identity_emb: bool = True
    anon_token_ids: tuple[int, ...] = ()
    struct_groups: tuple[tuple[int, ...], ...] = ()
    wh_token_ids: tuple[int, ...] = ()
    use_addr_pointers: bool = True
    use_displacement_transport: bool = False
    allow_null_hop0: bool = False
    use_learned_boundary: bool = False
    use_evidence_gate: bool = False
    use_adaptive_halt: bool = False
    use_relation_match: bool = True
    use_ctx_norm: bool = False
    use_ctx_center: bool | None = None
    use_ctx_rms: bool | None = None

    @property
    def resolved_ctx_center(self) -> bool:
        """Whether structural points use causal contextual centering instead of static `mu_v`."""
        return self.use_ctx_norm if self.use_ctx_center is None else self.use_ctx_center

    @property
    def resolved_ctx_rms(self) -> bool:
        """Whether structural residuals are normalized by cumulative prefix RMS."""
        return self.use_ctx_norm if self.use_ctx_rms is None else self.use_ctx_rms


@dataclass(frozen=True, slots=True)
class RecursiveRoundTrace:
    """Observable per-round structural weights for renaming consistency and diagnostics."""

    struct_attn: Tensor  # (B, H_s, L, L)
    sel_e_weights: Tensor  # (B, L, n_ref_cand)
    sel_s_weights: Tensor  # (B, L, n_ref_cand)
    sel_r_weights: Tensor  # (B, L, 3 + H_s)


@dataclass(frozen=True, slots=True)
class WitnessHopTrace:
    """Observable per-hop witness retrieval, boundary distribution, dispersion, and write gate."""

    pred_pts: Tensor  # (B, L, C_x, N)
    match_conf: Tensor  # (B, L) in [0, 1]
    boundary_probs: Tensor | None  # (B, L, L) causal query-start simplex if learned boundary enabled
    alpha_fwd: Tensor  # (B, 1, L, L)
    alpha_inv: Tensor  # (B, 1, L, L)
    dir_weights: Tensor  # (B, L, 2 or 3)
    dispersion: Tensor  # (B, L) dimensionless endpoint dispersion U_i >= 0


@dataclass(frozen=True, slots=True)
class RecursiveBranchTrace:
    """Full observable trace returned by `RecursiveMediatorBranch.forward_branch_with_trace`."""

    pred_pts: Tensor
    match_conf: Tensor
    round_states: list[MediatorState]
    round_traces: list[RecursiveRoundTrace]
    hop_traces: list[WitnessHopTrace]
    halt_weights: Tensor | None = None


@dataclass(frozen=True, slots=True)
class MediatorState:
    """Contextual `(E, S, R, D)` Euclidean points + causal occurrence-simplex pointers `(U, P, V_p)`."""

    referent: Tensor  # (B, L, C, N) in X space
    partner: Tensor  # (B, L, C, N) in X space
    relation: Tensor  # (B, L, C, N) in X space
    description: Tensor  # (B, L, C, N) in Z space
    active_addr: Tensor  # (B, L, L) causal simplex distribution over occurrences (k <= i, sum = 1)
    parent_addr: Tensor  # (B, L, L) strictly-past parent sub-distribution (k < i, sum = V_p)
    parent_valid: Tensor  # (B, L) in [0, 1] explicit empty-frame indicator (= parent_addr.sum(-1))


_ALL_SWAP_FIELDS: tuple[str, ...] = (
    "referent",
    "partner",
    "relation",
    "description",
    "active_addr",
    "parent_addr",
    "parent_valid",
)


@dataclass(frozen=True, slots=True)
class SwapIntervention:
    """Causal intervention injecting selected donor state fields at one round and token mask."""

    round_index: int
    donor_state: MediatorState
    position_mask: Tensor  # (B, L) bool
    fields: tuple[str, ...] = _ALL_SWAP_FIELDS


@dataclass(frozen=True, slots=True)
class RecursiveRunOptions:
    """Inference and ablation overrides for `RecursiveMediatorAROLM` and `RecursiveMediatorBranch`."""

    n_rounds: int | None = None
    n_hops: int | None = None
    recursive_access: bool = True
    swap: SwapIntervention | None = None
    struct_points: Tensor | None = None


@dataclass(frozen=True, slots=True)
class _GateSpec:
    """Layout specification for `_StructuralCandidateGate`."""

    n_cand: int
    default_slot: int
    struct_start: int
    struct_mult: int
    past_start: int
    init_beta: float = 2.5
    init_keep_d2: float = 0.55
    init_scale: float = 0.65


@dataclass(frozen=True, slots=True)
class _StructGateInputs:
    """Strictly entity-blind structural gate inputs in `Z` space."""

    z_c: Tensor
    left_z_c: Tensor
    desc_c: Tensor
    p_d_c: Tensor
    norm_sq: Tensor
    addr_d0: Tensor | None = None
    addr_d_c: Tensor | None = None
    min_d2_addr: Tensor | None = None


@dataclass(frozen=True, slots=True)
class _AddrLookup:
    """Output of exact occurrence-simplex `lookup(U_i)` and `lookup(U_{i-1})` + `pop(U)`."""

    u_stack: Tensor  # (B, 2, L, L) [U_i, U_{i-1}]
    addr_d: Tensor  # (B, 2, L, C_z, N) U @ D strictly in conv(Z)
    pop_u: Tensor  # (B, 2, L, L) pop_addr + (1 - pop_valid) * e_i (sums to 1)
    pop_valid: Tensor  # (B, 2, L) in [0, 1]
    min_d2_addr: Tensor  # (B, 2, L) 2*(1 - past_mass) uninitialized frame penalty


@dataclass(frozen=True, slots=True)
class _RoundFrame:
    """Immutable per-sequence observations and separate `(X, Z)` equivariant reference frames."""

    x0: Tensor
    z0: Tensor
    mu_z: Tensor
    scale_z: Tensor


@dataclass(frozen=True, slots=True)
class _WitnessFrame:
    """Separate `(X, Z)` reference frames plus observable token IDs for `ConstructedWitnessLayer`."""

    token_ids: Tensor
    z0: Tensor
    scale_x: Tensor
    mu_z: Tensor
    scale_z: Tensor
    mu_x: Tensor | None = None


@dataclass(frozen=True, slots=True)
class _RoundContext:
    """Causal structural and occurrence-simplex weights produced in one construction round."""

    p_d_s: Tensor
    p_addr_s: Tensor
    min_d2_s: Tensor
    addr: _AddrLookup | None


def _alg_temp(raw: Tensor) -> Tensor:
    """Pure-algebraic quartic positive temperature `alg_positive(x)^4` (zero `exp`/`log`)."""
    pos = alg_positive(raw)
    sq = torch.square(pos)
    return torch.square(sq)


def _inv_alg_temp(val: float) -> float:
    """Exact inverse of `_alg_temp` for scalar initialization."""
    return inv_alg_positive(math.sqrt(math.sqrt(val)))


def _project_heads(weight: Tensor, x: Tensor) -> Tensor:
    """Project `x: (B, L, C, N)` across `H` heads via `weight: (H, M, C)` -> `(B, H, L, M, N)`."""
    batch, seq_len, num_ch, dim = x.shape
    n_heads, m_ch, _ = weight.shape
    w_flat = weight.to(x.dtype).reshape(n_heads * m_ch, num_ch)
    x_mat = x.permute(0, 2, 1, 3).reshape(batch, num_ch, seq_len * dim)
    out = torch.matmul(w_flat.unsqueeze(0), x_mat)
    return out.view(batch, n_heads, m_ch, seq_len, dim).permute(0, 1, 3, 2, 4)


def _project_struct_heads_bl(weight: Tensor, p_d_c: Tensor, *, struct_mult: int) -> Tensor:
    """Apply `weight: (struct_mult*H, G, C)` to `p_d_c: (B, H, L, C, N)` -> `(B, L, struct_mult*H, G, N)`."""
    bsz, n_h, seq_len, num_ch, dim = p_d_c.shape
    g_ch = int(weight.shape[1])
    w_mat = (
        weight.to(p_d_c.dtype)
        .view(struct_mult, n_h, g_ch, num_ch)
        .permute(1, 0, 2, 3)
        .reshape(n_h, struct_mult * g_ch, num_ch)
    )
    p_mat = p_d_c.permute(1, 3, 0, 2, 4).reshape(n_h, num_ch, bsz * seq_len * dim)
    out = torch.matmul(w_mat, p_mat).view(n_h, struct_mult, g_ch, bsz, seq_len, dim)
    return out.permute(3, 4, 1, 0, 2, 5).reshape(bsz, seq_len, struct_mult * n_h, g_ch, dim)


def _project_struct_heads_bhl(weight: Tensor, p_d_c: Tensor) -> Tensor:
    """Apply `weight: (H, G, C)` to `p_d_c: (B, H, L, C, N)` -> `(B, H, L, G, N)`."""
    bsz, n_h, seq_len, num_ch, dim = p_d_c.shape
    g_ch = int(weight.shape[1])
    p_mat = p_d_c.permute(1, 3, 0, 2, 4).reshape(n_h, num_ch, bsz * seq_len * dim)
    out = torch.matmul(weight.to(p_d_c.dtype), p_mat).view(n_h, g_ch, bsz, seq_len, dim)
    return out.permute(2, 0, 3, 1, 4)


def _mix_head_addrs(weights: Tensor, addrs: Tensor) -> Tensor:
    """Contract `weights: (B, L, K)` with `addrs: (B, K, L, L)` -> `(B, L, L)` without batched GEMV."""
    return (weights.transpose(1, 2).unsqueeze(-1) * addrs).sum(dim=1)


def _valid_past_mask(seq_len: int, device: torch.device) -> Tensor:
    """Strictly off-diagonal causal mask `j < i` (with position `0` allowed self)."""
    return cached_valid_past_mask(seq_len, device)


def _query_fact_mask(token_ids: Tensor, wh_token_ids: tuple[int, ...]) -> Tensor:
    """Build strictly causal witness mask `(B, 1, L, L)` excluding query tokens after `who`/`whom`."""
    bsz, seq_len = token_ids.shape
    base = _valid_past_mask(seq_len, token_ids.device).expand(bsz, 1, seq_len, seq_len)
    if not wh_token_ids:
        return base
    is_wh = torch.zeros((bsz, seq_len), device=token_ids.device, dtype=torch.bool)
    for wid in wh_token_ids:
        is_wh |= token_ids == wid
    pos = torch.arange(seq_len, device=token_ids.device, dtype=torch.long).view(1, seq_len)
    wh_pos = torch.where(is_wh, pos, torch.full_like(pos, -1))
    last_wh, _ = torch.cummax(wh_pos, dim=1)  # (B, L), -1 when no question has started yet
    key_idx = pos.view(1, 1, 1, seq_len)
    in_q = (last_wh >= 0).view(bsz, 1, seq_len, 1)
    before_wh = key_idx < last_wh.view(bsz, 1, seq_len, 1)
    # Inside a question (with at least one token before `who`/`whom`), restrict strictly to `j < last_wh`.
    has_pre_wh = (last_wh > 0).view(bsz, 1, seq_len, 1)
    return torch.where(in_q & has_pre_wh, before_wh, base)


def _length_free_causal_age(seq_len: int, tau: Tensor, dtype: torch.dtype) -> Tensor:
    """Compute sequence-length-independent algebraic age `delta / (delta + tau_h)`."""
    delta = cached_causal_delta(seq_len, tau.device, dtype)
    t_view = tau.to(dtype).view(1, -1, 1, 1)
    return delta / (delta + t_view)


def _project_vocab_sphere(emb: Tensor) -> Tensor:
    """Apply Lean Part 13.4 sec. 23 common-radius sphere projection to a point cloud."""
    wd = work_float_dtype(emb.dtype)
    emb_w = emb.to(wd)
    mu = emb_w.mean(dim=0, keepdim=True)
    rel = emb_w - mu
    r_rms = safe_sqrt((rel * rel).sum(dim=(-2, -1)).mean())
    r_each = safe_sqrt((rel * rel).sum(dim=(-2, -1), keepdim=True))
    return (mu + rel * safe_div(r_rms, r_each)).to(emb.dtype)


def _left_shift_one(x: Tensor) -> Tensor:
    """Return strictly causal immediate-left neighbor `x[:, max(0, i-1)]` for `(B, L, ...)`."""
    return x[:, cached_shifted_index(x.shape[1], 1, x.device)]


def _build_struct_id_map(
    vocab_size: int, anon_token_ids: tuple[int, ...], struct_groups: tuple[tuple[int, ...], ...] = ()
) -> tuple[Tensor, int]:
    """Map vocabulary IDs to compact structural IDs collapsing each group to one shared `Z` point."""
    groups = struct_groups or ((anon_token_ids,) if anon_token_ids else ())
    if not groups:
        return torch.arange(vocab_size, dtype=torch.long), vocab_size
    tok_to_group: dict[int, int] = {}
    for g_idx, grp in enumerate(groups):
        for tid in grp:
            tok_to_group[tid] = g_idx
    next_id = len(groups)
    mapping: list[int] = []
    for tid in range(vocab_size):
        if tid in tok_to_group:
            mapping.append(tok_to_group[tid])
        else:
            mapping.append(next_id)
            next_id += 1
    return torch.tensor(mapping, dtype=torch.long), next_id


@final
class _StructuralCandidateGate(nn.Module):
    """Strictly entity-blind Sim(N)-invariant convex gate over `n_cand` candidates.

    Driven exclusively by anonymous structural geometry `(Z_i - mu_z, D_i - mu_z, P_D[h] - mu_z)`.
    A contiguous slice `[struct_start : struct_start + struct_mult * H_s]` conditions additionally on
    matched structural descriptions `P_D[h]`. The `default_slot` uses a constant scalar threshold
    `keep_d2` for clean identity preservation.
    """

    n_cand: int
    default_slot: int
    n_struct_heads: int
    struct_start: int
    struct_mult: int
    past_start: int
    gate_log2_power: int
    w_z: nn.Parameter
    w_left_z: nn.Parameter
    w_d: nn.Parameter
    w_struct: nn.Parameter
    bias: nn.Parameter
    keep_d2_raw: nn.Parameter
    beta_raw: nn.Parameter

    def __init__(self, cfg: RecursiveMediatorConfig, spec: _GateSpec) -> None:
        """Initialize strictly structural algebraic candidate gate."""
        super().__init__()
        self.n_cand = spec.n_cand
        self.default_slot = spec.default_slot
        self.n_struct_heads = cfg.n_struct_heads
        self.struct_start = spec.struct_start
        self.struct_mult = spec.struct_mult
        self.past_start = spec.past_start
        self.gate_log2_power = cfg.gate_log2_power
        scale = spec.init_scale / math.sqrt(float(3 * cfg.num_channels))
        self.w_z = nn.Parameter(torch.randn(spec.n_cand, cfg.gate_channels, cfg.num_channels) * scale)
        self.w_left_z = nn.Parameter(torch.randn(spec.n_cand, cfg.gate_channels, cfg.num_channels) * scale)
        self.w_d = nn.Parameter(torch.randn(spec.n_cand, cfg.gate_channels, cfg.num_channels) * scale)
        self.w_struct = nn.Parameter(
            torch.randn(spec.struct_mult * cfg.n_struct_heads, cfg.gate_channels, cfg.num_channels) * scale
        )
        self.bias = nn.Parameter(torch.full((spec.n_cand,), 0.05))
        self.keep_d2_raw = nn.Parameter(torch.tensor(inv_alg_positive(spec.init_keep_d2)))
        self.beta_raw = nn.Parameter(torch.tensor(_inv_alg_temp(spec.init_beta)))

    def weights(self, gate: _StructGateInputs, pen_cand: Tensor) -> Tensor:
        """Return convex barycenter weights `(B, L, n_cand)` strictly from structural geometry."""
        work_dtype = gate.norm_sq.dtype
        z_self = (
            _project_heads(self.w_z, gate.z_c)
            + _project_heads(self.w_left_z, gate.left_z_c)
            + _project_heads(self.w_d, gate.desc_c)
        ).transpose(1, 2)
        z_st = _project_struct_heads_bl(self.w_struct, gate.p_d_c, struct_mult=self.struct_mult)
        s0 = self.struct_start
        s1 = s0 + self.struct_mult * self.n_struct_heads
        z_all = torch.cat([z_self[:, :, :s0], z_self[:, :, s0:s1] + z_st, z_self[:, :, s1:]], dim=2)
        scores = (
            safe_div((z_all.to(work_dtype) ** 2).sum(dim=(-2, -1)), gate.norm_sq)
            + safe_div(pen_cand, 1.0 + pen_cand)
            + alg_positive(self.bias.to(work_dtype)).view(1, 1, -1)
        )
        keep_val = alg_positive(self.keep_d2_raw.to(work_dtype)).expand(scores.shape[0], scores.shape[1])
        scores = scores.clone()
        scores[:, :, self.default_slot] = keep_val
        cand_mask = torch.ones(scores.shape, device=scores.device, dtype=torch.bool)
        cand_mask[:, 0, self.past_start :] = False
        return alg_gap_weights(
            scores, _alg_temp(self.beta_raw.to(work_dtype)), log2_power=self.gate_log2_power, mask=cand_mask
        )


@final
class _GroupedStructDescSelector(nn.Module):
    """Per-group pure sec. 18 causal barycenter selector for `D` strictly inside `conv(Z)`."""

    n_groups: int
    group_width: int
    gate_log2_power: int
    w_z: nn.Parameter
    w_d: nn.Parameter
    w_struct: nn.Parameter
    w_addr: nn.Parameter | None
    bias: nn.Parameter
    keep_d2_raw: nn.Parameter
    beta_raw: nn.Parameter

    def __init__(self, cfg: RecursiveMediatorConfig) -> None:
        """Initialize grouped sec. 18 barycenter selector in anonymous structural space `Z`."""
        super().__init__()
        if cfg.num_channels % cfg.n_struct_heads != 0:
            msg = f"num_channels ({cfg.num_channels}) must be divisible by n_struct_heads ({cfg.n_struct_heads})"
            raise ValueError(msg)
        self.n_groups = cfg.n_struct_heads
        self.group_width = cfg.num_channels // cfg.n_struct_heads
        self.gate_log2_power = cfg.gate_log2_power
        n_scored = 3 if cfg.use_addr_pointers else 2
        scale = 0.65 / math.sqrt(float(2 * cfg.num_channels))
        self.w_z = nn.Parameter(torch.randn(n_scored * self.n_groups, cfg.gate_channels, cfg.num_channels) * scale)
        self.w_d = nn.Parameter(torch.randn(n_scored * self.n_groups, cfg.gate_channels, cfg.num_channels) * scale)
        self.w_struct = nn.Parameter(torch.randn(self.n_groups, cfg.gate_channels, cfg.num_channels) * scale)
        self.w_addr = (
            nn.Parameter(torch.randn(self.n_groups, cfg.gate_channels, cfg.num_channels) * scale)
            if cfg.use_addr_pointers
            else None
        )
        self.bias = nn.Parameter(torch.full((self.n_groups, n_scored), 0.05))
        self.keep_d2_raw = nn.Parameter(torch.full((self.n_groups,), inv_alg_positive(0.65)))
        self.beta_raw = nn.Parameter(torch.full((self.n_groups,), _inv_alg_temp(2.5)))

    def _group_weights(self, gate: _StructGateInputs, min_d2_s: Tensor) -> Tensor:
        work_dtype = gate.norm_sq.dtype
        bsz, seq_len, _, dim = gate.desc_c.shape
        n_g = self.n_groups
        n_scored = 3 if self.w_addr is not None else 2
        z_self = (_project_heads(self.w_z, gate.z_c) + _project_heads(self.w_d, gate.desc_c)).view(
            bsz, n_g, n_scored, seq_len, -1, dim
        )
        z_st = _project_struct_heads_bhl(self.w_struct, gate.p_d_c)
        bias_pos = alg_positive(self.bias.to(work_dtype))
        s_list = [
            safe_div((z_self[:, :, 0].to(work_dtype) ** 2).sum(dim=(-2, -1)), gate.norm_sq)
            + bias_pos[:, 0].view(1, n_g, 1),
            alg_positive(self.keep_d2_raw.to(work_dtype)).view(1, n_g, 1).expand(bsz, n_g, seq_len),
            safe_div(((z_self[:, :, 1] + z_st).to(work_dtype) ** 2).sum(dim=(-2, -1)), gate.norm_sq)
            + safe_div(min_d2_s, 1.0 + min_d2_s)
            + bias_pos[:, 1].view(1, n_g, 1),
        ]
        if self.w_addr is not None and gate.addr_d_c is not None and gate.min_d2_addr is not None:
            z_a = _project_heads(self.w_addr, gate.addr_d_c)
            m_a0 = gate.min_d2_addr[:, 0:1, :]
            s_list.append(
                safe_div(((z_self[:, :, 2] + z_a).to(work_dtype) ** 2).sum(dim=(-2, -1)), gate.norm_sq)
                + safe_div(m_a0, 1.0 + m_a0)
                + bias_pos[:, 2].view(1, n_g, 1)
            )
        scores = torch.stack(s_list, dim=-1)
        cand_mask = torch.ones(scores.shape, device=scores.device, dtype=torch.bool)
        cand_mask[:, :, 0, 2:] = False
        return alg_gap_weights(
            scores,
            _alg_temp(self.beta_raw.to(work_dtype)).view(1, n_g, 1, 1),
            log2_power=self.gate_log2_power,
            mask=cand_mask,
        )

    def select(self, z0: Tensor, desc: Tensor, p_d_s: Tensor, gate: _StructGateInputs, min_d2_s: Tensor) -> Tensor:
        """Return per-group convex barycenter `(B, L, C, N)` strictly inside `conv(Z)`."""
        bsz, seq_len, num_c, dim = desc.shape
        n_g, g_w = self.n_groups, self.group_width
        w = self._group_weights(gate, min_d2_s).to(desc.dtype)
        z_g = z0.view(bsz, seq_len, n_g, g_w, dim).permute(0, 2, 1, 3, 4)
        d_g = desc.view(bsz, seq_len, n_g, g_w, dim).permute(0, 2, 1, 3, 4)
        p_g = torch.stack([p_d_s[:, g, :, g * g_w : (g + 1) * g_w, :] for g in range(n_g)], dim=1)
        out_g = w[:, :, :, 0, None, None] * z_g + w[:, :, :, 1, None, None] * d_g + w[:, :, :, 2, None, None] * p_g
        if gate.addr_d0 is not None:
            a_g = gate.addr_d0.view(bsz, seq_len, n_g, g_w, dim).permute(0, 2, 1, 3, 4)
            out_g = torch.add(out_g, w[:, :, :, 3, None, None] * a_g)
        return out_g.permute(0, 2, 1, 3, 4).reshape(bsz, seq_len, num_c, dim)


@final
class RecursiveMediatorLayer(nn.Module):
    """One strictly causal, entity-blind, Sim(N)-equivariant `(E, S, R, D)` + address round."""

    cfg: RecursiveMediatorConfig
    u_z: nn.Parameter
    v_z: nn.Parameter
    u_d: nn.Parameter
    v_d: nn.Parameter
    rec_struct_raw: nn.Parameter
    tau_struct_raw: nn.Parameter
    beta_struct_raw: nn.Parameter
    sel_e: _StructuralCandidateGate
    sel_s: _StructuralCandidateGate
    sel_r: _StructuralCandidateGate
    sel_d: _GroupedStructDescSelector
    sel_u: _StructuralCandidateGate | None
    sel_p: _StructuralCandidateGate | None

    def __init__(self, cfg: RecursiveMediatorConfig) -> None:
        """Initialize strictly structural matchers, address lookup, and convex selectors."""
        super().__init__()
        self.cfg = cfg
        h_s = cfg.n_struct_heads
        num_c = cfg.num_channels
        m_c = cfg.match_channels
        pair_scale = 1.0 / math.sqrt(float(2 * num_c))

        self.u_z = nn.Parameter(torch.randn(h_s, m_c, num_c) * pair_scale)
        self.v_z = nn.Parameter(torch.randn(h_s, m_c, num_c) * pair_scale)
        self.u_d = nn.Parameter(torch.randn(h_s, m_c, num_c) * pair_scale)
        self.v_d = nn.Parameter(torch.randn(h_s, m_c, num_c) * pair_scale)
        rec_base = max(cfg.recency_tiebreak, 1e-3)
        rec_s = [min(0.60, 9.0 * rec_base) * (0.75**h) for h in range(h_s)]
        tau_s = [2.0 * (3.5**h) for h in range(h_s)]
        self.rec_struct_raw = nn.Parameter(torch.tensor([inv_alg_positive(r) for r in rec_s]))
        self.tau_struct_raw = nn.Parameter(torch.tensor([inv_alg_positive(t) for t in tau_s]))
        self.beta_struct_raw = nn.Parameter(torch.full((h_s,), _inv_alg_temp(6.0)))

        # Referent selectors (`E`, `S`): [X_i, E_i, S_i, E_{i-1}, S_{i-1}, p_e_s, p_s_s, (addr_e, pop_e)]
        n_ref_cand = 5 + 2 * h_s + (4 if cfg.use_addr_pointers else 0)
        self.sel_e = _StructuralCandidateGate(
            cfg, _GateSpec(n_cand=n_ref_cand, default_slot=1, struct_start=5, struct_mult=2, past_start=3)
        )
        self.sel_s = _StructuralCandidateGate(
            cfg, _GateSpec(n_cand=n_ref_cand, default_slot=2, struct_start=5, struct_mult=2, past_start=3)
        )
        # Explicit relation register (`R`): [X_i, R_i, X_{i-1}, p_r_obs[0..H_s-1]]
        # Reads directly from immutable `X^0` so verbs can never be erased by `<bos>` across rounds.
        self.sel_r = _StructuralCandidateGate(
            cfg,
            _GateSpec(n_cand=3 + h_s, default_slot=1, struct_start=3, struct_mult=1, past_start=2, init_keep_d2=0.45),
        )
        self.sel_d = _GroupedStructDescSelector(cfg)

        if cfg.use_addr_pointers:
            # Active frame `U`: [own_eye, keep U_i, a_s[0..H_s-1], pop(U_i), pop(U_{i-1})]
            self.sel_u = _StructuralCandidateGate(
                cfg,
                _GateSpec(
                    n_cand=2 + h_s + 2,
                    default_slot=1,
                    struct_start=2,
                    struct_mult=1,
                    past_start=2,
                    init_beta=1.5,
                    init_keep_d2=0.75,
                    init_scale=0.35,
                ),
            )
            # Persistent parent `P`: [empty 0, keep P_i, a_s[0..H_s-1]] (constructed once & preserved)
            self.sel_p = _StructuralCandidateGate(
                cfg,
                _GateSpec(
                    n_cand=2 + h_s,
                    default_slot=1,
                    struct_start=2,
                    struct_mult=1,
                    past_start=2,
                    init_beta=1.5,
                    init_keep_d2=0.75,
                    init_scale=0.35,
                ),
            )
        else:
            self.sel_u = None
            self.sel_p = None

    def _struct_attention(
        self, state: MediatorState, source: MediatorState, frame: _RoundFrame
    ) -> tuple[Tensor, Tensor]:
        """Compute strictly causal structural attention `a_s` and min match distance in `Z` space."""
        wd = work_float_dtype(state.description.dtype)
        seq_len = state.description.shape[1]
        mu_z = frame.mu_z.to(state.description.dtype).view(1, 1, -1, state.description.shape[-1])
        z_c = frame.z0 - mu_z
        q_s = _project_heads(self.u_z, z_c) + _project_heads(self.u_d, state.description - mu_z)
        k_s = _project_heads(self.v_z, z_c) + _project_heads(self.v_d, source.description - mu_z)
        norm_sq = (frame.scale_z.to(wd) ** 2) * (float(self.cfg.match_channels) / float(self.cfg.num_channels))
        d2_s = torch.add(
            safe_div(pairwise_point_dist_sq(q_s, k_s), norm_sq),
            alg_positive(self.rec_struct_raw.to(wd)).view(1, -1, 1, 1)
            * _length_free_causal_age(seq_len, alg_positive(self.tau_struct_raw.to(wd)), wd),
        )
        a_s, min_s_raw, _, _ = fused_alg_gap_weights_and_stats(
            d2_s,
            _alg_temp(self.beta_struct_raw.to(wd)).view(1, -1, 1, 1),
            log2_power=self.cfg.attn_log2_power,
            mask_mode="strict_past",
            compute_stats=False,
        )
        return a_s, min_s_raw.squeeze(-1).clamp_min(0.0)

    @staticmethod
    def _addr_lookup(state: MediatorState, source: MediatorState) -> _AddrLookup:
        """Execute exact occurrence-simplex `lookup(U_i)`, `lookup(U_{i-1})`, and `pop(U) = U @ P`."""
        wd = state.active_addr.dtype
        bsz, seq_len, _ = state.active_addr.shape
        dev = state.active_addr.device
        past0 = torch.tril(state.active_addr, diagonal=-1).sum(dim=-1)
        past1 = torch.mul(
            _left_shift_one(torch.tril(source.active_addr, diagonal=-1).sum(dim=-1)),
            (torch.arange(seq_len, device=dev) > 0).to(wd).unsqueeze(0),
        )
        u_stack = torch.stack([state.active_addr, _left_shift_one(source.active_addr)], dim=1)  # (B, 2, L, L)
        pop_raw = torch.matmul(u_stack, source.parent_addr.unsqueeze(1))  # (B, 2, L, L)
        pop_valid = pop_raw.sum(dim=-1)  # (B, 2, L) in [0, 1]
        pop_u = pop_raw + (1.0 - pop_valid.unsqueeze(-1)) * cached_eye_float(
            seq_len, dev, wd
        ).view(1, 1, seq_len, seq_len)
        d_shape = (bsz, 2, *source.description.shape[1:])
        return _AddrLookup(
            u_stack=u_stack,
            addr_d=torch.matmul(u_stack.to(source.description.dtype), source.description.unsqueeze(1).flatten(-2)).view(
                d_shape
            ),
            pop_u=pop_u,
            pop_valid=pop_valid,
            min_d2_addr=2.0 * (1.0 - torch.stack([past0, past1], dim=1)),
        )

    def _retrieve_context(self, state: MediatorState, source: MediatorState, frame: _RoundFrame) -> _RoundContext:
        """Retrieve causal structural attention weights, `p_d_s`, and occurrence-simplex lookups."""
        bsz = state.active_addr.shape[0]
        a_s_wd, min_s = self._struct_attention(state, source, frame)
        sd_shape = (bsz, self.cfg.n_struct_heads, *source.description.shape[1:])
        return _RoundContext(
            p_d_s=torch.matmul(
                a_s_wd.to(source.description.dtype), source.description.unsqueeze(1).flatten(-2)
            ).view(sd_shape),
            p_addr_s=a_s_wd.to(state.active_addr.dtype),
            min_d2_s=min_s,
            addr=self._addr_lookup(state, source) if self.cfg.use_addr_pointers else None,
        )

    def _update_addresses(
        self, state: MediatorState, ctx: _RoundContext, gate: _StructGateInputs
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Update active simplex `U` (init/keep/pop) and persistent parent `(P, V_p)`."""
        if self.sel_u is None or self.sel_p is None or ctx.addr is None:
            return state.active_addr, state.parent_addr, state.parent_valid

        wd = gate.norm_sq.dtype
        bsz, seq_len = state.active_addr.shape[:2]
        dev = state.active_addr.device
        own_eye = cached_eye_float(seq_len, dev, wd).unsqueeze(0).expand(bsz, -1, -1)
        min_s_t = ctx.min_d2_s.transpose(1, 2)
        pop_pen = 0.5 * (1.0 - ctx.addr.pop_valid.transpose(1, 2))
        u_pen = torch.cat([torch.zeros((bsz, seq_len, 2), device=dev, dtype=wd), min_s_t, pop_pen], dim=-1)
        u_cands = torch.cat(
            [
                own_eye.unsqueeze(2),
                state.active_addr.unsqueeze(2),
                ctx.p_addr_s.transpose(1, 2),
                ctx.addr.pop_u.transpose(1, 2),
            ],
            dim=2,
        )
        new_u = (self.sel_u.weights(gate, u_pen).unsqueeze(-1) * u_cands).sum(dim=2)
        p_w = self.sel_p.weights(
            gate, torch.cat([torch.zeros((bsz, seq_len, 2), device=dev, dtype=wd), min_s_t], dim=-1)
        )
        p_cands = torch.cat(
            [
                torch.zeros((bsz, seq_len, 1, seq_len), device=dev, dtype=wd),
                state.parent_addr.unsqueeze(2),
                ctx.p_addr_s.transpose(1, 2),
            ],
            dim=2,
        )
        new_p = (p_w.unsqueeze(-1) * p_cands).sum(dim=2)
        return new_u, new_p, new_p.sum(dim=-1)

    def _contract_ref(
        self,
        w_wd: Tensor,
        state: MediatorState,
        source: MediatorState,
        ctx: _RoundContext,
        frame: _RoundFrame,
    ) -> Tensor:
        """Exact algebraic contraction `sum_k w_k cand_k` without materializing `(H_s, C_x, N)`."""
        h_s = self.cfg.n_struct_heads
        dt = frame.x0.dtype
        w = w_wd.to(dt)
        m_e = _mix_head_addrs(w_wd[:, :, 5 : 5 + h_s], ctx.p_addr_s)
        if ctx.addr is not None:
            off = 5 + 2 * h_s
            m_e = (
                m_e
                + _mix_head_addrs(w_wd[:, :, off : off + 2], ctx.addr.u_stack)
                + _mix_head_addrs(w_wd[:, :, off + 2 : off + 4], ctx.addr.pop_u)
            )
        m_s = _mix_head_addrs(w_wd[:, :, 5 + h_s : 5 + 2 * h_s], ctx.p_addr_s)
        return (
            w[:, :, 0, None, None] * frame.x0
            + w[:, :, 1, None, None] * state.referent
            + w[:, :, 2, None, None] * state.partner
            + w[:, :, 3, None, None] * _left_shift_one(source.referent)
            + w[:, :, 4, None, None] * _left_shift_one(source.partner)
            + torch.matmul(m_e.to(dt), source.referent.flatten(-2)).view_as(frame.x0)
            + torch.matmul(m_s.to(dt), source.partner.flatten(-2)).view_as(frame.x0)
        )

    def _update_identity_points(
        self,
        state: MediatorState,
        source: MediatorState,
        ctx: _RoundContext,
        frame: _RoundFrame,
        gate: _StructGateInputs,
    ) -> tuple[Tensor, Tensor, Tensor, RecursiveRoundTrace]:
        """Update pure identity points `(E, S, R)` and return `(new_e, new_s, new_r, trace)`."""
        wd = gate.norm_sq.dtype
        bsz, seq_len = state.active_addr.shape[:2]
        min_s_t = ctx.min_d2_s.transpose(1, 2)
        pen_parts = [torch.zeros((bsz, seq_len, 5), device=min_s_t.device, dtype=wd), min_s_t, min_s_t]
        if ctx.addr is not None:
            pen_parts.extend(
                [ctx.addr.min_d2_addr.transpose(1, 2), 0.5 * (1.0 - ctx.addr.pop_valid.transpose(1, 2))]
            )
        ref_pen = torch.cat(pen_parts, dim=-1)
        w_e = self.sel_e.weights(gate, ref_pen)
        w_s = self.sel_s.weights(gate, ref_pen)
        r_pen = torch.cat([torch.zeros((bsz, seq_len, 3), device=min_s_t.device, dtype=wd), min_s_t], dim=-1)
        w_r_wd = self.sel_r.weights(gate, r_pen)
        dt = frame.x0.dtype
        w_r = w_r_wd.to(dt)
        new_r = (
            w_r[:, :, 0, None, None] * frame.x0
            + w_r[:, :, 1, None, None] * state.relation
            + w_r[:, :, 2, None, None] * _left_shift_one(frame.x0)
            + torch.matmul(
                _mix_head_addrs(w_r_wd[:, :, 3:], ctx.p_addr_s).to(dt), frame.x0.flatten(-2)
            ).view_as(frame.x0)
        )
        return (
            self._contract_ref(w_e, state, source, ctx, frame),
            self._contract_ref(w_s, state, source, ctx, frame),
            new_r,
            RecursiveRoundTrace(struct_attn=ctx.p_addr_s, sel_e_weights=w_e, sel_s_weights=w_s, sel_r_weights=w_r_wd),
        )

    def _build_gate_inputs(self, state: MediatorState, ctx: _RoundContext, frame: _RoundFrame) -> _StructGateInputs:
        wd = work_float_dtype(state.description.dtype)
        mu_z = frame.mu_z.to(state.description.dtype).view(1, 1, -1, state.description.shape[-1])
        z_c = frame.z0 - mu_z
        left_mask = (torch.arange(z_c.shape[1], device=z_c.device) > 0).to(z_c.dtype).view(1, -1, 1, 1)
        addr_d0 = ctx.addr.addr_d[:, 0] if ctx.addr is not None else None
        return _StructGateInputs(
            z_c=z_c,
            left_z_c=_left_shift_one(z_c) * left_mask,
            desc_c=state.description - mu_z,
            p_d_c=ctx.p_d_s - mu_z.unsqueeze(1),
            norm_sq=(frame.scale_z.to(wd) ** 2) * (float(self.cfg.gate_channels) / float(self.cfg.num_channels)),
            addr_d0=addr_d0,
            addr_d_c=addr_d0 - mu_z if addr_d0 is not None else None,
            min_d2_addr=ctx.addr.min_d2_addr if ctx.addr is not None else None,
        )

    def forward_with_trace(
        self, state: MediatorState, *, source: MediatorState, frame: _RoundFrame
    ) -> tuple[MediatorState, RecursiveRoundTrace]:
        """Run one pure sec. 18 round and return `(new_state, round_trace)`."""
        ctx = self._retrieve_context(state, source, frame)
        gate = self._build_gate_inputs(state, ctx, frame)
        new_desc = self.sel_d.select(frame.z0, state.description, ctx.p_d_s, gate, ctx.min_d2_s)
        new_e, new_s, new_r, r_trace = self._update_identity_points(state, source, ctx, frame, gate)
        new_u, new_p, new_vp = self._update_addresses(state, ctx, gate)
        return (
            MediatorState(
                referent=new_e,
                partner=new_s,
                relation=new_r,
                description=new_desc,
                active_addr=new_u,
                parent_addr=new_p,
                parent_valid=new_vp,
            ),
            r_trace,
        )

    @override
    def forward(self, state: MediatorState, *, source: MediatorState, frame: _RoundFrame) -> MediatorState:
        """Run one pure sec. 18 strictly causal, entity-blind, Sim(N)-equivariant round."""
        new_state, _ = self.forward_with_trace(state, source=source, frame=frame)
        return new_state


@final
class _LearnedQueryBoundary(nn.Module):
    """Codex Change C: causal learned fact/query start distribution `b_ik` and eligibility `e_ij`."""

    attn_log2_power: int
    w_bq_z: nn.Parameter
    w_bq_d: nn.Parameter
    w_bk_z: nn.Parameter
    w_bk_d: nn.Parameter
    beta_bnd_raw: nn.Parameter
    lambda_bnd_raw: nn.Parameter
    rec_bnd_raw: nn.Parameter
    tau_bnd_raw: nn.Parameter

    def __init__(self, cfg: RecursiveMediatorConfig) -> None:
        super().__init__()
        self.attn_log2_power = cfg.attn_log2_power
        small = 0.15 / math.sqrt(float(cfg.num_channels))
        self.w_bq_z = nn.Parameter(torch.randn(1, cfg.gate_channels, cfg.num_channels) * small)
        self.w_bq_d = nn.Parameter(torch.randn(1, cfg.gate_channels, cfg.num_channels) * small)
        self.w_bk_z = nn.Parameter(torch.randn(1, cfg.gate_channels, cfg.num_channels) * small)
        self.w_bk_d = nn.Parameter(torch.randn(1, cfg.gate_channels, cfg.num_channels) * small)
        self.beta_bnd_raw = nn.Parameter(torch.tensor(_inv_alg_temp(3.0)))
        self.lambda_bnd_raw = nn.Parameter(torch.tensor(inv_alg_positive(4.0)))
        self.rec_bnd_raw = nn.Parameter(torch.tensor(inv_alg_positive(0.35)))
        self.tau_bnd_raw = nn.Parameter(torch.tensor(inv_alg_positive(12.0)))

    def penalty_and_probs(self, z_c: Tensor, d_c: Tensor, g_norm: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(boundary_penalty (B,1,L,L), start_probs (B,L,L))` strictly causally (`k < i`)."""
        wd = g_norm.dtype
        bq = _project_heads(self.w_bq_z, z_c) + _project_heads(self.w_bq_d, d_c)
        bk = _project_heads(self.w_bk_z, z_c) + _project_heads(self.w_bk_d, d_c)
        seq_len = z_c.shape[1]
        causal_lt = _valid_past_mask(seq_len, z_c.device)
        d2_bnd = torch.add(
            safe_div(pairwise_point_dist_sq(bq, bk), g_norm),
            alg_positive(self.rec_bnd_raw.to(wd))
            * _length_free_causal_age(seq_len, alg_positive(self.tau_bnd_raw.to(wd)).view(1), wd),
        )
        b_probs = alg_gap_weights(
            d2_bnd,
            _alg_temp(self.beta_bnd_raw.to(wd)).view(1, 1, 1, 1),
            log2_power=self.attn_log2_power,
            mask=causal_lt,
        )
        elig = (1.0 - torch.cumsum(b_probs, dim=-1)).clamp(0.0, 1.0)
        return alg_positive(self.lambda_bnd_raw.to(wd)) * (1.0 - elig), b_probs.squeeze(1)


@final
class _EvidenceWriteGate(nn.Module):
    """Codex Change D: evidence-quality write gate using min distance, dispersion `U_i`, and `Z`."""

    gate_log2_power: int
    w_use_z: nn.Parameter
    w_use_d: nn.Parameter
    lambda_disp_raw: nn.Parameter
    use_null_raw: nn.Parameter
    beta_use_raw: nn.Parameter

    def __init__(self, cfg: RecursiveMediatorConfig) -> None:
        super().__init__()
        self.gate_log2_power = cfg.gate_log2_power
        u_scale = 0.6 / math.sqrt(float(cfg.num_channels))
        self.w_use_z = nn.Parameter(torch.randn(1, cfg.gate_channels, cfg.num_channels) * u_scale)
        self.w_use_d = nn.Parameter(torch.randn(1, cfg.gate_channels, cfg.num_channels) * u_scale)
        self.lambda_disp_raw = nn.Parameter(torch.tensor(inv_alg_positive(4.0)))
        self.use_null_raw = nn.Parameter(torch.tensor(inv_alg_positive(0.20)))
        self.beta_use_raw = nn.Parameter(torch.tensor(_inv_alg_temp(3.0)))

    def decompose_write_gate(
        self,
        z_c: Tensor,
        d_c: Tensor,
        g_norm: Tensor,
        d_star: Tensor,
        u_disp: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return `(d_star, lambda_u_disp, trig_pen, c_use, c_null, gate_conf)` with production math."""
        wd = d_star.dtype
        use_z = _project_heads(self.w_use_z, z_c) + _project_heads(self.w_use_d, d_c)
        trig_pen = safe_div((use_z.to(wd) ** 2).sum(dim=(-2, -1)), g_norm).squeeze(1)
        pos0_mask = (torch.arange(d_star.shape[1], device=d_star.device) == 0).to(wd).unsqueeze(0)
        lambda_u_disp = alg_positive(self.lambda_disp_raw.to(wd)) * u_disp
        c_use = d_star + lambda_u_disp + trig_pen + 100.0 * pos0_mask
        c_null = alg_positive(self.use_null_raw.to(wd)).view(1, 1).expand_as(c_use)
        gate_conf = alg_gap_weights(
            torch.stack([c_use, c_null], dim=-1),
            _alg_temp(self.beta_use_raw.to(wd)),
            log2_power=self.gate_log2_power,
        )[:, :, 0]
        return d_star, lambda_u_disp, trig_pen, c_use, c_null, gate_conf

    def write_gate(self, z_c: Tensor, d_c: Tensor, g_norm: Tensor, d_star: Tensor, u_disp: Tensor) -> Tensor:
        """Compute selective write gate `g_i in (0, 1)` (near 0 on generic text or high dispersion)."""
        return self.decompose_write_gate(z_c, d_c, g_norm, d_star, u_disp)[-1]


@dataclass(frozen=True, slots=True)
class _PreparedHopBank:
    """Hop-invariant witness penalties, boundary probabilities, and valid mask reused across hops."""

    wf: _WitnessFrame
    vx_sq: Tensor
    base_fwd: Tensor
    base_inv: Tensor
    b_probs: Tensor | None
    valid_mask: Tensor
    z_c: Tensor
    d_c: Tensor
    g_norm: Tensor


@dataclass(frozen=True, slots=True)
class _HopSelectionInputs:
    """Bundled forward/inverse candidates, min distances, and dispersions for hop selection."""

    y_fwd: Tensor
    y_inv: Tensor
    min_fwd: Tensor
    min_inv: Tensor
    disp_fwd: Tensor
    disp_inv: Tensor


@final
class ConstructedWitnessLayer(nn.Module):
    """Joint fixed-identity witness retrieval over canonical `(S=subj, R=verb, E=obj)` clauses.

    Implements Codex secs. 1.3-1.4 and Step 3 Changes C-D cleanly:
      - Joint fixed-metric match `||E_i - S_j||^2 / s_X^2 + lambda_R ||R_i - R_j||^2 / s_X^2` (fwd)
        and `||E_i - E_j||^2 / s_X^2 + lambda_R ||R_i - R_j||^2 / s_X^2` (inv).
      - Single shared structural completion score `comp(Z_j, D_j)` and structural direction preference
        `dir_fwd(Z_i, D_i)` / `dir_inv(Z_i, D_i)` strictly in `Z` space (zero entity leakage).
      - Optional causal learned fact/query boundary (`_LearnedQueryBoundary`) preventing self-match.
      - Optional evidence-quality abstention gate (`_EvidenceWriteGate`) using endpoint dispersion `U_i`.
    """

    cfg: RecursiveMediatorConfig
    w_comp_z: nn.Parameter
    w_comp_d: nn.Parameter
    w_dir_fwd_z: nn.Parameter
    w_dir_fwd_d: nn.Parameter
    w_dir_inv_z: nn.Parameter
    w_dir_inv_d: nn.Parameter
    lambda_rel_raw: nn.Parameter
    tau_witness_raw: nn.Parameter
    beta_match_raw: nn.Parameter
    beta_gate_raw: nn.Parameter
    null_d2_raw: nn.Parameter
    learned_boundary: _LearnedQueryBoundary | None
    evidence_gate: _EvidenceWriteGate | None

    def __init__(self, cfg: RecursiveMediatorConfig) -> None:
        """Initialize structural projections, match temperatures, and optional boundary/evidence gates."""
        super().__init__()
        self.cfg = cfg
        num_c = cfg.num_channels
        g_c = cfg.gate_channels
        small = 0.15 / math.sqrt(float(num_c))

        # Non-zero small init avoids the quadratic d/dW ||Wx||^2 = 0 saddle at W = 0.
        self.w_comp_z = nn.Parameter(torch.randn(1, g_c, num_c) * small)
        self.w_comp_d = nn.Parameter(torch.randn(1, g_c, num_c) * small)
        self.w_dir_fwd_z = nn.Parameter(torch.randn(1, g_c, num_c) * small)
        self.w_dir_fwd_d = nn.Parameter(torch.randn(1, g_c, num_c) * small)
        self.w_dir_inv_z = nn.Parameter(torch.randn(1, g_c, num_c) * small)
        self.w_dir_inv_d = nn.Parameter(torch.randn(1, g_c, num_c) * small)

        self.lambda_rel_raw = nn.Parameter(torch.tensor(inv_alg_positive(1.0)))
        self.tau_witness_raw = nn.Parameter(torch.tensor(inv_alg_positive(32.0)))
        self.beta_match_raw = nn.Parameter(torch.tensor(_inv_alg_temp(4.0)))
        self.beta_gate_raw = nn.Parameter(torch.tensor(_inv_alg_temp(4.0)))
        self.null_d2_raw = nn.Parameter(
            torch.tensor(inv_alg_positive(0.85)),
            requires_grad=not cfg.use_evidence_gate,
        )
        self.learned_boundary = _LearnedQueryBoundary(cfg) if cfg.use_learned_boundary else None
        self.evidence_gate = _EvidenceWriteGate(cfg) if cfg.use_evidence_gate else None

    def _struct_centered(self, state: MediatorState, wf: _WitnessFrame) -> tuple[Tensor, Tensor, Tensor]:
        wd = work_float_dtype(state.description.dtype)
        mu_z = wf.mu_z.to(state.description.dtype).view(1, 1, -1, state.description.shape[-1])
        g_norm = (wf.scale_z.to(wd) ** 2) * (float(self.cfg.gate_channels) / float(self.cfg.num_channels))
        return wf.z0 - mu_z, state.description - mu_z, g_norm

    def _struct_pens(self, z_c: Tensor, d_c: Tensor, g_norm: Tensor) -> tuple[Tensor, Tensor]:
        wd = g_norm.dtype
        comp_z = _project_heads(self.w_comp_z, z_c) + _project_heads(self.w_comp_d, d_c)
        dir_fz = _project_heads(self.w_dir_fwd_z, z_c) + _project_heads(self.w_dir_fwd_d, d_c)
        dir_iz = _project_heads(self.w_dir_inv_z, z_c) + _project_heads(self.w_dir_inv_d, d_c)
        comp_pen = safe_div((comp_z.to(wd) ** 2).sum(dim=(-2, -1)), g_norm).unsqueeze(2)
        dir_f = safe_div((dir_fz.to(wd) ** 2).sum(dim=(-2, -1)), g_norm).unsqueeze(-1)
        dir_i = safe_div((dir_iz.to(wd) ** 2).sum(dim=(-2, -1)), g_norm).unsqueeze(-1)
        return comp_pen + dir_f, comp_pen + dir_i

    def prepare_hop_bank(self, state: MediatorState, wf: _WitnessFrame) -> _PreparedHopBank:
        """Precompute hop-invariant structural penalties, relation distances, and boundary once."""
        wd = work_float_dtype(state.referent.dtype)
        vx_sq = wf.scale_x.to(wd) ** 2
        z_c, d_c, g_norm = self._struct_centered(state, wf)
        base_fwd, base_inv = self._struct_pens(z_c, d_c, g_norm)
        if self.cfg.use_relation_match:
            lam_r = alg_positive(self.lambda_rel_raw.to(wd))
            rel_h = state.relation.unsqueeze(1)
            d2_rel = lam_r * safe_div(pairwise_point_dist_sq(rel_h, rel_h), vx_sq)
            base_fwd = torch.add(base_fwd, d2_rel)
            base_inv = torch.add(base_inv, d2_rel)
        if self.cfg.recency_tiebreak > 0.0:
            tie = (0.25 * self.cfg.recency_tiebreak) * _length_free_causal_age(
                state.referent.shape[1], alg_positive(self.tau_witness_raw.to(wd)).view(1), wd
            )
            base_fwd = torch.add(base_fwd, tie)
            base_inv = torch.add(base_inv, tie)
        b_probs: Tensor | None = None
        if self.learned_boundary is not None:
            bnd_pen, b_probs = self.learned_boundary.penalty_and_probs(z_c, d_c, g_norm)
            base_fwd = torch.add(base_fwd, bnd_pen)
            base_inv = torch.add(base_inv, bnd_pen)
        return _PreparedHopBank(
            wf=wf,
            vx_sq=vx_sq,
            base_fwd=base_fwd,
            base_inv=base_inv,
            b_probs=b_probs,
            valid_mask=_query_fact_mask(wf.token_ids, self.cfg.wh_token_ids),
            z_c=z_c,
            d_c=d_c,
            g_norm=g_norm,
        )

    @staticmethod
    def _hop_dists(
        q_cur: Tensor,
        state: MediatorState,
        bank: _PreparedHopBank,
        *,
        prev_alpha: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute forward/inverse joint fixed-metric witness distances `(B, 1, L, L)`."""
        wd = bank.vx_sq.dtype
        q_h = q_cur.unsqueeze(1)
        d2_fwd = safe_div(pairwise_point_dist_sq(q_h, state.partner.unsqueeze(1)), bank.vx_sq) + bank.base_fwd
        d2_inv = safe_div(pairwise_point_dist_sq(q_h, state.referent.unsqueeze(1)), bank.vx_sq) + bank.base_inv
        if prev_alpha is not None:
            # Pure-Euclidean anti-reversal: penalize immediate opposite-direction reuse of same clause.
            d2_fwd = torch.add(d2_fwd, 2.0 * prev_alpha[1].to(wd))
            d2_inv = torch.add(d2_inv, 2.0 * prev_alpha[0].to(wd))
        return d2_fwd, d2_inv

    def _hop_endpoints(self, q_cur: Tensor, state: MediatorState, a_fwd: Tensor, a_inv: Tensor) -> tuple[Tensor, Tensor]:
        if self.cfg.use_displacement_transport:
            r_flat = (state.referent - state.partner).unsqueeze(1).flatten(-2)
            return q_cur + torch.matmul(a_fwd, r_flat).view_as(q_cur), q_cur - torch.matmul(a_inv, r_flat).view_as(q_cur)
        return (
            torch.matmul(a_fwd, state.referent.unsqueeze(1).flatten(-2)).view_as(q_cur),
            torch.matmul(a_inv, state.partner.unsqueeze(1).flatten(-2)).view_as(q_cur),
        )

    @staticmethod
    def _endpoint_dispersion(alpha: Tensor, values: Tensor, y_out: Tensor, wf: _WitnessFrame) -> Tensor:
        """Exact dimensionless Euclidean dispersion `sum_j alpha_ij ||V_j - Y_i||^2 / s_X^2`."""
        wd = alpha.dtype
        mu_x = (
            wf.mu_x.to(wd).view(1, 1, values.shape[2], values.shape[3])
            if wf.mu_x is not None
            else values.to(wd).mean(dim=(0, 1), keepdim=True)
        )
        v_sq = ((values.to(wd) - mu_x) ** 2).sum(dim=(-2, -1))
        y_sq = ((y_out.to(wd) - mu_x) ** 2).sum(dim=(-2, -1))
        mean_v_sq = (alpha.squeeze(1) * v_sq.unsqueeze(-2)).sum(dim=-1)
        return safe_div((mean_v_sq - y_sq).clamp_min(0.0), wf.scale_x.to(wd) ** 2)

    def _select_hop_output(
        self,
        q_cur: Tensor,
        bank: _PreparedHopBank,
        sel: _HopSelectionInputs,
        *,
        is_followup_hop: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Select `(pred_pts, match_conf, dir_weights, dispersion)` via evidence or legacy null gate."""
        wd = sel.min_fwd.dtype
        if self.evidence_gate is not None:
            dir_w = alg_gap_weights(
                torch.stack([sel.min_fwd, sel.min_inv], dim=-1),
                _alg_temp(self.beta_gate_raw.to(wd)),
                log2_power=self.cfg.gate_log2_power,
            )
            pred = (
                dir_w.to(q_cur.dtype).unsqueeze(-1).unsqueeze(-1) * torch.stack([sel.y_fwd, sel.y_inv], dim=2)
            ).sum(dim=2)
            d_star = dir_w[:, :, 0] * sel.min_fwd + dir_w[:, :, 1] * sel.min_inv
            u_disp = dir_w[:, :, 0] * sel.disp_fwd + dir_w[:, :, 1] * sel.disp_inv
            return (
                pred,
                self.evidence_gate.write_gate(bank.z_c, bank.d_c, bank.g_norm, d_star, u_disp),
                dir_w,
                u_disp,
            )

        use_null = is_followup_hop or self.cfg.allow_null_hop0
        if use_null:
            d2_null = alg_positive(self.null_d2_raw.to(wd)).view(1, 1).expand(q_cur.shape[0], q_cur.shape[1])
            scores = torch.stack([sel.min_fwd, sel.min_inv, d2_null], dim=-1)
            cands = torch.stack([sel.y_fwd, sel.y_inv, q_cur], dim=2)
        else:
            scores = torch.stack([sel.min_fwd, sel.min_inv], dim=-1)
            cands = torch.stack([sel.y_fwd, sel.y_inv], dim=2)
        gate_w = alg_gap_weights(scores, _alg_temp(self.beta_gate_raw.to(wd)), log2_power=self.cfg.gate_log2_power)
        hop_conf = (1.0 - gate_w[:, :, 2]) if use_null else torch.ones(q_cur.shape[:2], device=q_cur.device, dtype=wd)
        pred = (gate_w.to(q_cur.dtype).unsqueeze(-1).unsqueeze(-1) * cands).sum(dim=2)
        u_disp = gate_w[:, :, 0] * sel.disp_fwd + gate_w[:, :, 1] * sel.disp_inv
        return pred, hop_conf, gate_w, u_disp

    def forward_hop_with_bank(
        self,
        q_cur: Tensor,
        state: MediatorState,
        bank: _PreparedHopBank,
        *,
        is_followup_hop: bool,
        prev_alpha: tuple[Tensor, Tensor] | None = None,
    ) -> WitnessHopTrace:
        """Run one witness retrieval hop reusing a precomputed `_PreparedHopBank`."""
        d2_fwd, d2_inv = self._hop_dists(q_cur, state, bank, prev_alpha=prev_alpha)
        beta_m = _alg_temp(self.beta_match_raw.to(d2_fwd.dtype)).view(1, 1, 1, 1)
        if not self.cfg.wh_token_ids:
            a_fwd, min_fwd_raw, _, _ = fused_alg_gap_weights_and_stats(
                d2_fwd,
                beta_m,
                log2_power=self.cfg.attn_log2_power,
                mask_mode="strict_past",
                compute_stats=False,
            )
            a_inv, min_inv_raw, _, _ = fused_alg_gap_weights_and_stats(
                d2_inv,
                beta_m,
                log2_power=self.cfg.attn_log2_power,
                mask_mode="strict_past",
                compute_stats=False,
            )
        else:
            a_fwd, min_fwd_raw = alg_gap_weights_and_min(
                d2_fwd,
                beta_m,
                log2_power=self.cfg.attn_log2_power,
                mask=bank.valid_mask,
                assume_nonempty_rows=True,
            )
            a_inv, min_inv_raw = alg_gap_weights_and_min(
                d2_inv,
                beta_m,
                log2_power=self.cfg.attn_log2_power,
                mask=bank.valid_mask,
                assume_nonempty_rows=True,
            )
        y_fwd, y_inv = self._hop_endpoints(q_cur, state, a_fwd.to(q_cur.dtype), a_inv.to(q_cur.dtype))
        sel = _HopSelectionInputs(
            y_fwd=y_fwd,
            y_inv=y_inv,
            min_fwd=min_fwd_raw.squeeze(-1).squeeze(1),
            min_inv=min_inv_raw.squeeze(-1).squeeze(1),
            disp_fwd=self._endpoint_dispersion(a_fwd, state.referent, y_fwd, bank.wf),
            disp_inv=self._endpoint_dispersion(a_inv, state.partner, y_inv, bank.wf),
        )
        pred, conf, dir_w, u_disp = self._select_hop_output(
            q_cur, bank, sel, is_followup_hop=is_followup_hop
        )
        return WitnessHopTrace(
            pred_pts=pred,
            match_conf=conf,
            boundary_probs=bank.b_probs,
            alpha_fwd=a_fwd,
            alpha_inv=a_inv,
            dir_weights=dir_w,
            dispersion=u_disp,
        )

    def forward_hop(
        self,
        q_cur: Tensor,
        state: MediatorState,
        wf: _WitnessFrame,
        *,
        is_followup_hop: bool,
        bank: _PreparedHopBank | None = None,
    ) -> Tensor:
        """Run one forward/inverse joint witness retrieval hop."""
        eff_bank = self.prepare_hop_bank(state, wf) if bank is None else bank
        return self.forward_hop_with_bank(
            q_cur, state, eff_bank, is_followup_hop=is_followup_hop
        ).pred_pts


@final
class RecursiveMediatorAROLM(nn.Module):
    """Pure-Euclidean two-geometry `(E, S, R, D)` + occurrence-address recursive witness model."""

    cfg: RecursiveMediatorConfig
    token_emb: nn.Parameter
    struct_emb: nn.Parameter
    struct_id_map: nn.Buffer
    constructor: RecursiveMediatorLayer
    witness: ConstructedWitnessLayer
    log_gamma: nn.Parameter

    def __init__(self, cfg: RecursiveMediatorConfig) -> None:
        """Initialize separate `(X, Z)` spherical clouds, recursive constructor, and joint witness."""
        super().__init__()
        self.cfg = cfg
        id_map, n_struct = _build_struct_id_map(cfg.vocab_size, cfg.anon_token_ids, cfg.struct_groups)
        self.struct_id_map = nn.Buffer(id_map, persistent=True)

        self.token_emb = nn.Parameter(
            torch.randn(cfg.vocab_size, cfg.num_channels, cfg.spatial_dim) * 0.5,
            requires_grad=not cfg.freeze_identity_emb,
        )
        self.struct_emb = nn.Parameter(torch.randn(n_struct, cfg.num_channels, cfg.spatial_dim) * 0.5)
        self.constructor = RecursiveMediatorLayer(cfg)
        self.witness = ConstructedWitnessLayer(cfg)
        self.log_gamma = nn.Parameter(torch.tensor(inv_alg_positive(16.0)))

    @staticmethod
    def cloud_stats(emb: Tensor) -> tuple[Tensor, Tensor]:
        """Return exact scale-equivariant `(centroid, rms_pairwise_scale)` for any point cloud."""
        wd = work_float_dtype(emb.dtype)
        mu = emb.to(wd).mean(dim=0)
        diff = emb.to(wd) - mu.unsqueeze(0)
        var = 2.0 * (diff * diff).sum(dim=(-2, -1)).mean()
        pos = var > 0.0
        safe_var = torch.where(pos, var, torch.ones_like(var))
        v_scale = torch.where(pos, torch.sqrt(safe_var), torch.ones_like(var))
        return mu, v_scale

    @staticmethod
    def normalized_dist_sq(pred_pts: Tensor, emb: Tensor, v_scale: Tensor) -> Tensor:
        """Compute translation-canceling scale-normalized squared distances `(B, L, V)`."""
        wd = work_float_dtype(pred_pts.dtype)
        mu = emb.to(wd).mean(dim=0)
        p_w = (pred_pts.to(wd) - mu).flatten(-2)
        e_w = (emb.to(wd) - mu).flatten(-2)
        dist_sq = (
            (p_w * p_w).sum(dim=-1, keepdim=True)
            + (e_w * e_w).sum(dim=-1).view(1, 1, -1)
            - 2.0 * torch.matmul(p_w, e_w.transpose(0, 1))
        ).clamp_min(0.0)
        return safe_div(dist_sq, v_scale * v_scale)

    @staticmethod
    def apply_swap(state: MediatorState, swap: SwapIntervention) -> MediatorState:
        """Apply a causal `SwapIntervention` at selected positions and state fields."""
        fset = set(swap.fields)
        m4 = swap.position_mask.unsqueeze(-1).unsqueeze(-1)
        m3 = swap.position_mask.unsqueeze(-1)
        m2 = swap.position_mask
        return MediatorState(
            referent=torch.where(m4, swap.donor_state.referent, state.referent) if "referent" in fset else state.referent,
            partner=torch.where(m4, swap.donor_state.partner, state.partner) if "partner" in fset else state.partner,
            relation=torch.where(m4, swap.donor_state.relation, state.relation) if "relation" in fset else state.relation,
            description=torch.where(m4, swap.donor_state.description, state.description)
            if "description" in fset
            else state.description,
            active_addr=torch.where(m3, swap.donor_state.active_addr, state.active_addr)
            if "active_addr" in fset
            else state.active_addr,
            parent_addr=torch.where(m3, swap.donor_state.parent_addr, state.parent_addr)
            if "parent_addr" in fset
            else state.parent_addr,
            parent_valid=torch.where(m2, swap.donor_state.parent_valid, state.parent_valid)
            if "parent_valid" in fset
            else state.parent_valid,
        )

    def _resolve_clouds(
        self, emb_override: Tensor | None, struct_emb_override: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        raw_x = self.token_emb if emb_override is None else emb_override
        raw_z = self.struct_emb if struct_emb_override is None else struct_emb_override
        emb_x = _project_vocab_sphere(raw_x) if self.cfg.sphere_vocab else raw_x
        emb_z = _project_vocab_sphere(raw_z) if self.cfg.sphere_vocab else raw_z
        return emb_x, emb_z

    def predict_from_state(
        self,
        state: MediatorState,
        wf: _WitnessFrame,
        *,
        n_hops: int | None = None,
    ) -> Tensor:
        """Run joint witness traversal from any constructed `MediatorState`."""
        q_cur = state.referent
        hops = self.cfg.n_witness_hops if n_hops is None else n_hops
        bank = self.witness.prepare_hop_bank(state, wf)
        for hop_idx in range(hops):
            q_cur = self.witness.forward_hop(q_cur, state, wf, is_followup_hop=hop_idx > 0, bank=bank)
        return q_cur

    @staticmethod
    def init_base_state(x0: Tensor, z0: Tensor) -> MediatorState:
        """Initialize the base round-0 `(E, S, R, D, U, P, V_p)` workspace state."""
        wd = work_float_dtype(x0.dtype)
        bsz, seq_len = x0.shape[:2]
        init_addr = cached_eye_float(seq_len, x0.device, wd).unsqueeze(0).expand(bsz, -1, -1)
        return MediatorState(
            referent=x0,
            partner=x0,
            relation=x0,
            description=z0,
            active_addr=init_addr,
            parent_addr=torch.zeros((bsz, seq_len, seq_len), device=x0.device, dtype=wd),
            parent_valid=torch.zeros((bsz, seq_len), device=x0.device, dtype=wd),
        )

    def forward_with_states(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        struct_emb_override: Tensor | None = None,
        options: RecursiveRunOptions | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, list[MediatorState]]:
        """Run `n_rounds` recursive constructions + `n_hops` joint witness traversals."""
        opt = options if options is not None else RecursiveRunOptions()
        emb_x, emb_z = self._resolve_clouds(emb_override, struct_emb_override)
        _, scale_x = self.cloud_stats(emb_x)
        mu_z, scale_z = self.cloud_stats(emb_z)
        x0 = emb_x[token_ids]
        z0 = emb_z[self.struct_id_map[token_ids]]
        base_state = self.init_base_state(x0, z0)
        frame = _RoundFrame(x0=x0, z0=z0, mu_z=mu_z, scale_z=scale_z)
        state = base_state
        round_states: list[MediatorState] = []

        rounds = self.cfg.n_construct_rounds if opt.n_rounds is None else opt.n_rounds
        for r_idx in range(rounds):
            state = self.constructor.forward(state, source=state if opt.recursive_access else base_state, frame=frame)
            if opt.swap is not None and opt.swap.round_index == r_idx:
                state = self.apply_swap(state, opt.swap)
            round_states.append(state)

        wf = _WitnessFrame(token_ids=token_ids, z0=z0, scale_x=scale_x, mu_z=mu_z, scale_z=scale_z)
        return self.predict_from_state(state, wf, n_hops=opt.n_hops), emb_x, scale_x, round_states

    def forward_pure_probs(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        struct_emb_override: Tensor | None = None,
        options: RecursiveRunOptions | None = None,
    ) -> Tensor:
        """Canonical pure-geometry forward returning algebraic probabilities (zero `log`/`exp`)."""
        pred_pts, emb_x, scale_x, _ = self.forward_with_states(
            token_ids, emb_override=emb_override, struct_emb_override=struct_emb_override, options=options
        )
        d2_hat = self.normalized_dist_sq(pred_pts, emb_x, scale_x)
        gamma = alg_positive(self.log_gamma.to(d2_hat.dtype))
        return alg_gap_weights(d2_hat, gamma, log2_power=self.cfg.readout_log2_power)


@final
class _AdaptiveHaltHead(nn.Module):
    """Pure-algebraic Sim(N)-equivariant affine adaptive halting over hop trajectories."""

    model_channels: int
    num_channels: int
    gate_channels: int
    halt_params: nn.Parameter
    w_halt_x: nn.Parameter
    w_halt_z: nn.Parameter
    w_halt_d: nn.Parameter

    def __init__(self, model_channels: int, cfg: RecursiveMediatorConfig) -> None:
        super().__init__()
        self.model_channels = model_channels
        self.num_channels = cfg.num_channels
        self.gate_channels = cfg.gate_channels
        g_c = cfg.gate_channels
        self.halt_params = nn.Parameter(torch.tensor([2.0, 1.0, 1.0, 0.25, -0.5]))
        self.w_halt_x = nn.Parameter(
            torch.randn(g_c, model_channels) * (0.15 / math.sqrt(float(model_channels)))
        )
        z_scale = 0.15 / math.sqrt(float(cfg.num_channels))
        self.w_halt_z = nn.Parameter(torch.randn(g_c, cfg.num_channels) * z_scale)
        self.w_halt_d = nn.Parameter(torch.randn(g_c, cfg.num_channels) * z_scale)

    def _hop_halt_prob(
        self,
        ht: WitnessHopTrace,
        prev_pts: Tensor,
        q_goal: Tensor,
        ctx: tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> Tensor:
        mu_x, scale_x, vx_sq, hp = ctx
        wd = q_goal.dtype
        cur_pts = ht.pred_pts.to(wd)
        y_proj = safe_div(torch.matmul(self.w_halt_x.to(wd), cur_pts - mu_x), scale_x)
        stop_d2 = ((y_proj - q_goal) ** 2).sum(dim=(-2, -1)) / float(self.gate_channels)
        step_d2 = safe_div(((cur_pts - prev_pts) ** 2).sum(dim=(-2, -1)), vx_sq)
        return alg_sigmoid(
            hp[0] * ht.match_conf.to(wd)
            - hp[1] * ht.dispersion.to(wd)
            - hp[2] * stop_d2
            - hp[3] * step_d2
            + hp[4]
        )

    def combine(
        self,
        state: MediatorState,
        wf: _WitnessFrame,
        vocab_centroid: Tensor,
        hop_traces: list[WitnessHopTrace],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute affine stick-breaking combination `sum_t w_t X_t` (`sum_t w_t = 1`, Sim(N)-equiv)."""
        first_pts = hop_traces[0].pred_pts
        wd = work_float_dtype(first_pts.dtype)
        mu_z = wf.mu_z.to(wd).view(1, 1, self.num_channels, -1)
        q_goal = safe_div(
            torch.matmul(self.w_halt_z.to(wd), wf.z0.to(wd) - mu_z)
            + torch.matmul(self.w_halt_d.to(wd), state.description.to(wd) - mu_z),
            wf.scale_z.to(wd),
        )
        scale_x = wf.scale_x.to(wd)
        ctx = (
            vocab_centroid.to(wd).view(1, 1, self.model_channels, -1),
            scale_x,
            scale_x * scale_x,
            self.halt_params.to(wd),
        )
        rem = torch.ones_like(hop_traces[0].match_conf, dtype=wd)
        prev_pts = state.referent.to(wd)
        weights: list[Tensor] = []
        last_idx = len(hop_traces) - 1
        for idx, ht in enumerate(hop_traces):
            if idx < last_idx:
                h_t = self._hop_halt_prob(ht, prev_pts, q_goal, ctx)
                weights.append(rem * h_t)
                rem = (1.0 - h_t) * rem
            else:
                weights.append(rem)
            prev_pts = ht.pred_pts.to(wd)
        w_stack = torch.stack(weights, dim=-1)  # (B, L, H), exact sum == 1
        pts_stack = torch.stack([ht.pred_pts.to(wd) for ht in hop_traces], dim=-1)
        conf_stack = torch.stack([ht.match_conf.to(wd) for ht in hop_traces], dim=-1)
        pred_affine = (pts_stack * w_stack.unsqueeze(-2).unsqueeze(-2)).sum(dim=-1).to(
            first_pts.dtype
        )
        return pred_affine, (conf_stack * w_stack).sum(dim=-1), w_stack


@final
class RecursiveMediatorBranch(nn.Module):
    """Compact parameter-matched Sim(N)-equivariant recursive mediator branch for `AROLanguageModel`.

    Shares `AROLanguageModel.token_emb` (zero extra vocabulary parameters, zero toy-grammar priors):
    identity channels `(E, S, R)` operate directly in full `model_channels` vocabulary point space
    (zero rank bottleneck, exact token endpoint preservation), while structural channels `(Z, D)`
    project centered vocabulary constellations into `cfg.num_channels` via one equivariant channel
    map `w_z_in`. Runs `n_rounds` shared `RecursiveMediatorLayer` updates plus `n_hops` joint
    fixed-metric witness traversals with null gating for generic text tokens.
    """

    cfg: RecursiveMediatorConfig
    model_channels: int
    w_z_in: nn.Parameter
    constructor: RecursiveMediatorLayer
    witness: ConstructedWitnessLayer
    adaptive_halt: _AdaptiveHaltHead | None
    _compiled_ctor_fn: Callable[..., tuple[MediatorState, RecursiveRoundTrace]] | None
    _compiled_bank_fn: Callable[[MediatorState, _WitnessFrame], _PreparedHopBank] | None
    _compiled_hop0_fn: Callable[[Tensor, MediatorState, _PreparedHopBank], WitnessHopTrace] | None
    _compiled_hop_next_fn: Callable[
        [Tensor, MediatorState, _PreparedHopBank, tuple[Tensor, Tensor]], WitnessHopTrace
    ] | None
    force_eager: bool

    def __init__(self, model_channels: int, cfg: RecursiveMediatorConfig) -> None:
        """Initialize structural channel projection, recursive constructor, and joint witness."""
        super().__init__()
        self.cfg = cfg
        self.model_channels = model_channels
        c_rec = cfg.num_channels
        in_scale = 1.0 / math.sqrt(float(model_channels))
        self.w_z_in = nn.Parameter(torch.randn(c_rec, model_channels) * in_scale)
        self.constructor = RecursiveMediatorLayer(cfg)
        self.witness = ConstructedWitnessLayer(cfg)
        self.adaptive_halt = (
            _AdaptiveHaltHead(model_channels, cfg) if cfg.use_adaptive_halt else None
        )
        self._compiled_ctor_fn = None
        self._compiled_bank_fn = None
        self._compiled_hop0_fn = None
        self._compiled_hop_next_fn = None
        self.force_eager = False

    def _use_compiled_core(self) -> bool:
        return (
            self.training
            and not self.force_eager
            and not is_non_compiler_dispatch_active()
        )

    def _run_hop0(
        self, q_cur: Tensor, state: MediatorState, bank: _PreparedHopBank
    ) -> WitnessHopTrace:
        return self.witness.forward_hop_with_bank(
            q_cur, state, bank, is_followup_hop=False, prev_alpha=None
        )

    def _run_hop_next(
        self,
        q_cur: Tensor,
        state: MediatorState,
        bank: _PreparedHopBank,
        prev_alpha: tuple[Tensor, Tensor],
    ) -> WitnessHopTrace:
        return self.witness.forward_hop_with_bank(
            q_cur, state, bank, is_followup_hop=True, prev_alpha=prev_alpha
        )

    def compile_recursive_core(self) -> None:
        """Compile reusable constructor, witness hop-bank, hop-0, and follow-up hop regions."""
        self._compiled_ctor_fn = cast(
            "Callable[..., tuple[MediatorState, RecursiveRoundTrace]]",
            torch.compile(self.constructor.forward_with_trace),
        )
        self._compiled_bank_fn = cast(
            "Callable[[MediatorState, _WitnessFrame], _PreparedHopBank]",
            torch.compile(self.witness.prepare_hop_bank),
        )
        self._compiled_hop0_fn = cast(
            "Callable[[Tensor, MediatorState, _PreparedHopBank], WitnessHopTrace]",
            torch.compile(self._run_hop0),
        )
        self._compiled_hop_next_fn = cast(
            "Callable[[Tensor, MediatorState, _PreparedHopBank, tuple[Tensor, Tensor]], WitnessHopTrace]",
            torch.compile(self._run_hop_next),
        )

    def _run_construction(
        self,
        frame: _RoundFrame,
        opt: RecursiveRunOptions,
    ) -> tuple[MediatorState, list[MediatorState], list[RecursiveRoundTrace]]:
        base_state = RecursiveMediatorAROLM.init_base_state(frame.x0, frame.z0)
        state = base_state
        round_states: list[MediatorState] = []
        round_traces: list[RecursiveRoundTrace] = []
        rounds = self.cfg.n_construct_rounds if opt.n_rounds is None else opt.n_rounds
        use_compiled = self._use_compiled_core()
        ctor_fn = (
            self._compiled_ctor_fn
            if (use_compiled and self._compiled_ctor_fn is not None)
            else self.constructor.forward_with_trace
        )
        for r_idx in range(rounds):
            state, r_trace = ctor_fn(
                state, source=state if opt.recursive_access else base_state, frame=frame
            )
            if opt.swap is not None and opt.swap.round_index == r_idx:
                state = RecursiveMediatorAROLM.apply_swap(state, opt.swap)
            round_states.append(state)
            round_traces.append(r_trace)
        return state, round_states, round_traces

    def _run_witness_hops(
        self,
        state: MediatorState,
        wf: _WitnessFrame,
        hops: int,
    ) -> tuple[Tensor, Tensor, list[WitnessHopTrace]]:
        q_cur = state.referent
        match_conf = torch.zeros(wf.token_ids.shape, device=wf.token_ids.device, dtype=work_float_dtype(q_cur.dtype))
        hop_traces: list[WitnessHopTrace] = []
        prev_alpha: tuple[Tensor, Tensor] | None = None
        if hops <= 0:
            return q_cur, match_conf, hop_traces
        use_compiled = self._use_compiled_core()
        bank_fn = (
            self._compiled_bank_fn
            if (use_compiled and self._compiled_bank_fn is not None)
            else self.witness.prepare_hop_bank
        )
        hop0_fn = (
            self._compiled_hop0_fn
            if (use_compiled and self._compiled_hop0_fn is not None)
            else self._run_hop0
        )
        hop_next_fn = (
            self._compiled_hop_next_fn
            if (use_compiled and self._compiled_hop_next_fn is not None)
            else self._run_hop_next
        )
        bank = bank_fn(state, wf)
        for hop_idx in range(hops):
            ht = (
                hop0_fn(q_cur, state, bank)
                if hop_idx == 0 or prev_alpha is None
                else hop_next_fn(q_cur, state, bank, prev_alpha)
            )
            q_cur = ht.pred_pts
            match_conf = ht.match_conf if self.cfg.use_evidence_gate else torch.maximum(match_conf, ht.match_conf)
            prev_alpha = (ht.alpha_fwd, ht.alpha_inv)
            hop_traces.append(ht)
        return q_cur, match_conf, hop_traces

    def _center_struct_points(
        self,
        struct_points: Tensor,
        mu_v: Tensor,
        vocab_scale: Tensor,
        target_dtype: torch.dtype,
    ) -> Tensor:
        s_pts = struct_points.to(target_dtype)
        rel_raw = (
            s_pts - causal_or_global_centroid(s_pts, causal=True)
            if self.cfg.resolved_ctx_center
            else s_pts - mu_v.unsqueeze(1)
        )
        if not self.cfg.resolved_ctx_rms:
            return rel_raw
        wd = work_float_dtype(s_pts.dtype)
        rel_ctx = rel_raw.to(wd)
        counts = cached_arange_1(s_pts.shape[1], s_pts.device, wd).view(1, -1)
        rms_ctx = safe_sqrt((rel_ctx * rel_ctx).sum(dim=(-2, -1)).cumsum(dim=1) / counts)
        scale_adj = safe_div(vocab_scale.to(wd), rms_ctx).unsqueeze(-1).unsqueeze(-1)
        return (rel_ctx * scale_adj).to(target_dtype)

    def _build_branch_frames(
        self,
        token_ids: Tensor,
        emb: Tensor,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        struct_points: Tensor | None,
    ) -> tuple[_RoundFrame, _WitnessFrame]:
        mu_v = vocab_centroid.to(emb.dtype).view(1, self.model_channels, -1)
        emb_origin = emb.mean(dim=(0, 1))
        emb_z = emb_origin.view(1, 1, -1) + torch.matmul(self.w_z_in.to(emb.dtype), emb - mu_v)
        mu_z, scale_z = RecursiveMediatorAROLM.cloud_stats(emb_z)
        if struct_points is None:
            z0 = emb_z[token_ids]
        else:
            centered_struct = self._center_struct_points(
                struct_points, mu_v, vocab_scale, emb.dtype
            )
            z0 = emb_origin.view(1, 1, 1, -1) + torch.matmul(
                self.w_z_in.to(emb.dtype), centered_struct
            )
        frame = _RoundFrame(x0=emb[token_ids], z0=z0, mu_z=mu_z, scale_z=scale_z)
        wf = _WitnessFrame(
            token_ids=token_ids,
            z0=z0,
            scale_x=vocab_scale,
            mu_z=mu_z,
            scale_z=scale_z,
            mu_x=vocab_centroid,
        )
        return frame, wf

    def forward_branch_with_trace(
        self,
        token_ids: Tensor,
        emb: Tensor,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        *,
        options: RecursiveRunOptions | None = None,
    ) -> RecursiveBranchTrace:
        """Run recursive mediator branch and return full observable `RecursiveBranchTrace`.

        When `options.struct_points` `(B, L, model_channels, N)` is supplied (e.g. strictly causal
        contextual points from the ARO-Pure backbone), structural stream `Z_0` projects from
        `struct_points` while identity registers `(E, S, R)` still initialize from exact raw
        `emb[token_ids]`, and `mu_z, scale_z` remain static vocabulary statistics for exact
        causality and Sim(N)-equivariance.
        """
        opt = options if options is not None else RecursiveRunOptions()
        frame, wf = self._build_branch_frames(token_ids, emb, vocab_centroid, vocab_scale, opt.struct_points)
        state, round_states, round_traces = self._run_construction(frame, opt)
        hops = self.cfg.n_witness_hops if opt.n_hops is None else opt.n_hops
        pred_pts, match_conf, hop_traces = self._run_witness_hops(state, wf, hops)
        halt_weights: Tensor | None = None
        if self.adaptive_halt is not None and hop_traces:
            pred_pts, match_conf, halt_weights = self.adaptive_halt.combine(
                state, wf, vocab_centroid, hop_traces
            )
        return RecursiveBranchTrace(
            pred_pts=pred_pts,
            match_conf=match_conf,
            round_states=round_states,
            round_traces=round_traces,
            hop_traces=hop_traces,
            halt_weights=halt_weights,
        )

    def _collect_hop_outputs(
        self,
        hop_traces: list[WitnessHopTrace],
    ) -> list[tuple[Tensor, Tensor]]:
        outputs: list[tuple[Tensor, Tensor]] = []
        running_conf: Tensor | None = None
        for ht in hop_traces:
            if self.cfg.use_evidence_gate or running_conf is None:
                running_conf = ht.match_conf
            else:
                running_conf = torch.maximum(running_conf, ht.match_conf)
            outputs.append((ht.pred_pts, running_conf))
        return outputs

    @torch.no_grad()
    def sweep_depth_traces(
        self,
        token_ids: Tensor,
        emb: Tensor,
        frame_stats: tuple[Tensor, Tensor],
        *,
        struct_points: Tensor | None = None,
        sweep_dims: tuple[int, int, int] = (3, 3, 1),
    ) -> tuple[dict[str, tuple[Tensor, Tensor]], list[WitnessHopTrace]]:
        """Re-use one construction & hop sweep to score `(T, H, rec)` grid identically to full runs."""
        max_rounds, max_hops, round_sweep_hops = sweep_dims
        frame, wf = self._build_branch_frames(
            token_ids, emb, frame_stats[0], frame_stats[1], struct_points
        )
        _, round_states, _ = self._run_construction(
            frame, RecursiveRunOptions(n_rounds=max_rounds, recursive_access=True)
        )
        results: dict[str, tuple[Tensor, Tensor]] = {}
        _, _, max_hop_traces = self._run_witness_hops(round_states[max_rounds - 1], wf, max_hops)
        for h_idx, pair in enumerate(self._collect_hop_outputs(max_hop_traces), start=1):
            results[f"T{max_rounds}_H{h_idx}_recTrue"] = pair
        for t_val in range(1, max_rounds):
            p_t, conf_t, _ = self._run_witness_hops(round_states[t_val - 1], wf, round_sweep_hops)
            results[f"T{t_val}_H{round_sweep_hops}_recTrue"] = (p_t, conf_t)
        state_no_rec, _, _ = self._run_construction(
            frame, RecursiveRunOptions(n_rounds=max_rounds, recursive_access=False)
        )
        p_nr, conf_nr, _ = self._run_witness_hops(state_no_rec, wf, round_sweep_hops)
        results[f"T{max_rounds}_H{round_sweep_hops}_recFalse"] = (p_nr, conf_nr)
        return results, max_hop_traces

    def forward_branch(
        self,
        token_ids: Tensor,
        emb: Tensor,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        *,
        options: RecursiveRunOptions | None = None,
    ) -> tuple[Tensor, Tensor, list[MediatorState]]:
        """Run recursive mediator branch and return `(pred_pts, match_conf, round_states)`."""
        tr = self.forward_branch_with_trace(token_ids, emb, vocab_centroid, vocab_scale, options=options)
        return tr.pred_pts, tr.match_conf, tr.round_states
