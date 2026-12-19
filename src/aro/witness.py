"""Explicit Contextual Geometric Relation-Witness Layer (Lean Part 14.4).

Implements Codex Experiment 5 purely from the Euclidean axioms of `space_from_any_triangle.md`
(secs. 3, 7, 10, 13, 17-19, 22-23) with zero `exp`, zero `log`, zero `softmax`, zero `RMSNorm`,
and strict `Sim(N)` equivariance in arbitrary spatial dimension N >= 1:

  1. **Causal Local Anchor & Relation Construction (secs. 10, 18):**
     At every context slot `j`, each witness head forms a strictly past anchor point
     `A_j = sum_{d=1..K} w_anc[d] X_{j-d}`, partner endpoint `B_j = X_j`, and relation context
     `C_j = sum_{d=0..K} w_rel[d] X_{j-d}` (using pure algebraic normalized positive weights).
  2. **Directed Relation Witness Vector (secs. 3, 7):**
     `r_j = B_j - A_j` (strictly Translation-invariant, O(N)-equivariant, 1-homogeneous).
  3. **Content-Addressed Twin Forward / Inverse Matching (secs. 13, 22, 23):**
     At query `i`, each head constructs query entity `Q_i` and query relation `R_i`, then
     computes strictly off-diagonal (`j < i`) scale-normalized Euclidean match distances:
       - Forward (`+`): matches `Q_i` to `A_j` and `W_rel_fwd(R_i - mu_E)` to `W_rel_key(C_j - mu_E)`.
       - Inverse (`-`): matches `Q_i` to `B_j` and `W_rel_inv(R_i - mu_E)` to `W_rel_key(C_j - mu_E)`.
  4. **Constructive Endpoint Transport & Algebraic Gate (secs. 7, 13, 19):**
       - Forward endpoint:  `P^+_i = Q_i + sum_{j < i} alpha^+_{ij} (B_j - A_j)`
       - Inverse endpoint:  `P^-_i = Q_i - sum_{j < i} alpha^-_{ij} (B_j - A_j)`
     A single pure-algebraic sec. 13-gap gate over `(min d2^+_h, min d2^-_h, d2_null)` selects
     the matching witness orientation — or passes `X_i` through unchanged when no witness matches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, final, override

import torch
from torch import nn

from aro.geometry import (
    alg_gap_weights,
    alg_gap_weights_and_min,
    alg_positive,
    alg_sigmoid,
    cached_causal_delta,
    cached_pos0_mask,
    cached_shifted_index,
    cached_valid_past_mask,
    inv_alg_positive,
    safe_div,
    safe_sqrt,
    work_float_dtype,
)
from aro.kernels import (
    document_distances,
    fused_affine_overwrite_weights,
    fused_alg_gap_weights_and_stats,
    get_aro_runtime_mode,
    witness_pairwise_dist_sq,
)
from aro.layers import apply_channel_matrix

if TYPE_CHECKING:
    from torch import Tensor


type WitnessMemoryMode = Literal["unordered", "affine_overwrite", "delta_rule"]


@dataclass(frozen=True, slots=True)
class GeometricWitnessConfig:
    """Configuration for `GeometricWitnessLayer`."""

    num_channels: int
    n_heads: int = 2
    match_channels: int = 16
    local_window: int = 4
    attn_log2_power: int = 4
    gate_log2_power: int = 4
    recency_tiebreak: float = 0.04
    recency_scale: float = 128.0
    memory_mode: WitnessMemoryMode = "unordered"
    anchor_only_window: bool = False
    non_anchor_window: int = 4


@dataclass(frozen=True, slots=True)
class WitnessLMConfig:
    """Configuration for standalone iterative `WitnessAugmentedAROLM`."""

    vocab_size: int
    num_channels: int = 24
    spatial_dim: int = 8
    n_hops: int = 2
    n_heads: int = 2
    match_channels: int = 16
    local_window: int = 4
    readout_log2_power: int = 5


@dataclass(frozen=True, slots=True)
class WitnessDiagnostics:
    """Observable witness-match telemetry emitted by `GeometricWitnessLayer`."""

    gate_weights: Tensor
    fwd_alpha: Tensor
    inv_alpha: Tensor
    min_fwd_d2: Tensor
    min_inv_d2: Tensor


@dataclass(frozen=True, slots=True)
class WitnessSourceCache:
    """Per-forward-pass autograd-attached cache of witness-source tensors reused across hops."""

    source: Tensor
    source_bank: Tensor
    a_ent: Tensor
    b_ent: Tensor
    d2_rel_fwd: Tensor
    d2_rel_inv: Tensor
    r_wit: Tensor
    norm_sq: Tensor
    recency_tie: Tensor | None
    valid_past: Tensor
    starts: Tensor | None = None
    delta_state_fwd: Tensor | None = None
    delta_state_inv: Tensor | None = None
    delta_r_centered: Tensor | None = None
    vocab_centroid: Tensor | None = None


def _alg_simplex_weights(raw: Tensor, *, active_slots: int | None = None) -> Tensor:
    """Map arbitrary reals `(H, K)` onto sharp positive weights summing to 1 (zero `exp`)."""
    pos = alg_positive(raw)
    sharp = torch.square(torch.square(pos))
    if active_slots is not None and active_slots < sharp.shape[-1]:
        mask = torch.zeros_like(sharp)
        mask[:, :active_slots] = 1.0
        sharp *= mask
    return sharp / sharp.sum(dim=-1, keepdim=True)


def _distance(q: Tensor, k: Tensor, starts: Tensor | None) -> Tensor:
    return witness_pairwise_dist_sq(q, k) if starts is None else document_distances(q, k, starts)


def _causal_shifted_stack(x: Tensor, max_offset: int, starts: Tensor | None = None) -> Tensor:
    """Build `(max_offset + 1, B, L, C, N)` bank of causal offset slices `x[:, max(0, t - d)]`."""
    seq_len = x.shape[1]
    slices = [x]
    for offset in range(1, max_offset + 1):
        idx = cached_shifted_index(seq_len, offset, x.device)
        slices.append(x[:, idx] if starts is None else x.gather(
            1, torch.maximum(starts, idx)[(..., None, None)].expand_as(x)
        ))
    return torch.stack(slices, dim=0)


def _barycenter_from_bank(bank: Tensor, weights: Tensor, *, min_offset: int) -> Tensor:
    """Compute `(B, H, L, C, N)` barycenter from precomputed offset `bank` via one GEMM."""
    n_heads, k_win = weights.shape
    sub = bank[min_offset : min_offset + k_win]
    batch, seq_len, num_ch, dim = sub.shape[1:]
    out = torch.matmul(
        weights.to(bank.dtype), sub.reshape(k_win, batch * seq_len * num_ch * dim)
    )
    return out.view(n_heads, batch, seq_len, num_ch, dim).transpose(0, 1)


def _project_heads(weight: Tensor, x_heads: Tensor) -> Tensor:
    """Apply per-head channel projection `weight: (H, M, C)` to `x_heads: (B, H, L, C, N)`."""
    batch, n_heads, seq_len, num_ch, dim = x_heads.shape
    m_ch = weight.shape[1]
    w_cast = weight.to(x_heads.dtype).unsqueeze(0).expand(batch, n_heads, m_ch, num_ch)
    x_flat = x_heads.permute(0, 1, 3, 2, 4).reshape(batch, n_heads, num_ch, seq_len * dim)
    out = torch.matmul(w_cast, x_flat)
    return out.view(batch, n_heads, m_ch, seq_len, dim).permute(0, 1, 3, 2, 4)


def _valid_past_mask(seq_len: int, device: torch.device) -> Tensor:
    """Strictly off-diagonal causal mask `j < i` (with position `0` allowed self for normalization)."""
    return cached_valid_past_mask(seq_len, device)


@final
class _DeltaRuleMemoryParams(nn.Module):
    """Parameter bundle for key-selective Sim(N)-equivariant geometric delta-rule memory."""

    w_ent: nn.Parameter
    w_rel_k: nn.Parameter
    w_rel_qf: nn.Parameter
    w_rel_qi: nn.Parameter
    beta_raw: nn.Parameter

    def __init__(self, n_heads: int, num_channels: int) -> None:
        super().__init__()
        scale = 1.0 / math.sqrt(float(num_channels))
        self.w_ent = nn.Parameter(torch.randn(n_heads, 1, num_channels) * scale)
        rel_d = torch.randn(n_heads, 1, num_channels) * scale
        self.w_rel_k = nn.Parameter(rel_d.clone())
        self.w_rel_qf = nn.Parameter(rel_d.clone())
        self.w_rel_qi = nn.Parameter(rel_d.clone())
        self.beta_raw = nn.Parameter(torch.full((n_heads,), 2.0))


@final
class GeometricWitnessLayer(nn.Module):
    """Strictly causal, Sim(N)-equivariant contextual relation-witness reasoning layer."""

    cfg: GeometricWitnessConfig
    anc_raw: nn.Parameter
    rel_raw: nn.Parameter
    q_ent_raw: nn.Parameter
    q_rel_raw: nn.Parameter
    w_ent: nn.Parameter
    w_rel_key: nn.Parameter
    w_rel_fwd: nn.Parameter
    w_rel_inv: nn.Parameter
    beta_match_raw: nn.Parameter
    beta_gate_raw: nn.Parameter
    null_d2_raw: nn.Parameter
    write_tau_raw: nn.Parameter | None
    delta_params: _DeltaRuleMemoryParams | None

    def __init__(self, cfg: GeometricWitnessConfig) -> None:
        """Initialize local barycenter offset weights, match projections, and algebraic gates."""
        super().__init__()
        self.cfg = cfg
        n_h = cfg.n_heads
        k_w = cfg.local_window
        num_c = cfg.num_channels
        m_c = cfg.match_channels

        # Design choice (Euclidean-respecting, secs. 18-19): distinct head offset initializations
        # support triple spans (`d=2`) and adjacent modifier-noun spans (`d=1`) on hop 0;
        # follow-up hops read the constructed intermediate point `X^(k)_i` directly.
        anc_init = torch.full((n_h, k_w), -2.0)
        q_ent_init = torch.full((n_h, k_w + 1), -2.0)
        rel_init = torch.full((n_h, k_w + 1), -2.0)
        q_rel_init = torch.full((n_h, k_w + 1), -2.0)
        for h_idx in range(n_h):
            anc_slot = (h_idx + 1) % k_w
            anc_init[(h_idx, anc_slot)] = 2.0
            q_ent_init[(h_idx, min(k_w, anc_slot + 1))] = 2.0
            rel_init[(h_idx, min(1, k_w))] = 2.0
            q_rel_init[(h_idx, min(1, k_w))] = 2.0
        self.anc_raw = nn.Parameter(anc_init)
        self.rel_raw = nn.Parameter(rel_init)
        self.q_ent_raw = nn.Parameter(q_ent_init)
        self.q_rel_raw = nn.Parameter(q_rel_init)

        # Initialize w_ent and w_rel_key/fwd/inv cleanly; sharing initial w_rel_fwd = w_rel_key
        # gives zero-distance identity relation matching (`has == has`, `partner == partner`) at init.
        scale = 1.0 / math.sqrt(float(num_c))
        self.w_ent = nn.Parameter(torch.randn(n_h, m_c, num_c) * scale)
        rel_base = torch.randn(n_h, m_c, num_c) * scale
        self.w_rel_key = nn.Parameter(rel_base.clone())
        self.w_rel_fwd = nn.Parameter(rel_base.clone())
        self.w_rel_inv = nn.Parameter(rel_base.clone())

        self.beta_match_raw = nn.Parameter(
            torch.full((n_h,), inv_alg_positive(24.0)),
            requires_grad=(cfg.memory_mode != "delta_rule"),
        )
        self.beta_gate_raw = nn.Parameter(torch.tensor(inv_alg_positive(12.0)))
        self.null_d2_raw = nn.Parameter(torch.tensor(inv_alg_positive(0.35)))
        self.write_tau_raw = (
            nn.Parameter(torch.tensor(inv_alg_positive(0.6)))
            if cfg.memory_mode == "affine_overwrite"
            else None
        )
        self.delta_params = (
            _DeltaRuleMemoryParams(n_h, num_c) if cfg.memory_mode == "delta_rule" else None
        )

    @staticmethod
    def _unit_spatial_dir(raw: Tensor) -> Tensor:
        wd = work_float_dtype(raw.dtype)
        r_w = raw.to(wd)
        return safe_div(r_w, safe_sqrt((r_w * r_w).sum(dim=-1, keepdim=True)))

    @staticmethod
    def scan_delta_memory_states(
        k_hat: Tensor,
        v_pts: Tensor,
        beta: Tensor,
    ) -> Tensor:
        """Build strictly past `(B, H, L, C, N, N)` delta-rule memory states `S_{t-1}`."""
        bsz, n_h, seq_len, num_c, dim = v_pts.shape
        wd = k_hat.dtype
        v_w = v_pts.to(wd)
        s_mem = torch.zeros((bsz, n_h, num_c, dim, dim), device=v_pts.device, dtype=wd)
        beta_v = beta.view(1, n_h, 1, 1, 1)
        past_states: list[Tensor] = []
        for t in range(seq_len):
            past_states.append(s_mem)
            k_t = k_hat[:, :, t]
            pred_k = torch.matmul(s_mem, k_t.unsqueeze(-1).unsqueeze(-3)).squeeze(-1)
            err_k = v_w[:, :, t] - pred_k
            s_mem = torch.add(
                s_mem,
                beta_v * torch.matmul(err_k.unsqueeze(-1), k_t.unsqueeze(-2).unsqueeze(-3)),
            )
        return torch.stack(past_states, dim=2)

    @classmethod
    def _build_delta_source_states(
        cls,
        dp: _DeltaRuleMemoryParams,
        pts: tuple[Tensor, Tensor, Tensor],
        mu_e: Tensor,
    ) -> tuple[Tensor, Tensor]:
        a_pts, b_pts, c_pts = pts
        wd = work_float_dtype(a_pts.dtype)
        c_dir = _project_heads(dp.w_rel_k, c_pts - mu_e).squeeze(3)
        k_fwd = cls._unit_spatial_dir(_project_heads(dp.w_ent, a_pts - mu_e).squeeze(3) + c_dir)
        k_inv = cls._unit_spatial_dir(_project_heads(dp.w_ent, b_pts - mu_e).squeeze(3) + c_dir)
        beta = alg_sigmoid(dp.beta_raw.to(wd))
        disp = b_pts - a_pts
        return (
            cls.scan_delta_memory_states(k_fwd, disp, beta),
            cls.scan_delta_memory_states(k_inv, -disp, beta),
        )

    def _non_anchor_slots(self) -> int | None:
        if not self.cfg.anchor_only_window or self.cfg.local_window <= self.cfg.non_anchor_window:
            return None
        return self.cfg.non_anchor_window + 1

    def bank_weights(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return `(anc_w, rel_w, q_ent_w, q_rel_w)` with optional pre-normalization anchor-only mask."""
        na_slots = self._non_anchor_slots()
        return (
            _alg_simplex_weights(self.anc_raw),
            _alg_simplex_weights(self.rel_raw, active_slots=na_slots),
            _alg_simplex_weights(self.q_ent_raw, active_slots=na_slots),
            _alg_simplex_weights(self.q_rel_raw, active_slots=na_slots),
        )

    def _prepare_bank_points(self, witness_source: Tensor, starts: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        source_bank = _causal_shifted_stack(witness_source, self.cfg.local_window, starts)
        anc_w, rel_w, _, q_rel_w = self.bank_weights()
        a_pts = _barycenter_from_bank(source_bank, anc_w, min_offset=1)
        b_pts = witness_source.unsqueeze(1).expand_as(a_pts)
        c_pts = _barycenter_from_bank(source_bank, rel_w, min_offset=0)
        r_pts = _barycenter_from_bank(source_bank, q_rel_w, min_offset=0)
        return source_bank, a_pts, b_pts, c_pts, r_pts

    def prepare_source_cache(  # noqa: PLR0914
        self,
        witness_source: Tensor,
        *,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        starts: Tensor | None = None,
    ) -> WitnessSourceCache:
        """Precompute witness-source gathers, projections, and relation distances once per forward pass."""
        source_bank, a_pts, b_pts, c_pts, r_pts = self._prepare_bank_points(witness_source, starts)
        work_dtype = work_float_dtype(witness_source.dtype)
        mu_e = vocab_centroid.to(c_pts.dtype).view(1, 1, 1, c_pts.shape[3], c_pts.shape[4])
        c_rel = _project_heads(self.w_rel_key, c_pts - mu_e)
        r_centered = r_pts - mu_e
        norm_sq = (vocab_scale.to(work_dtype) ** 2) * (
            float(self.cfg.match_channels) / float(self.cfg.num_channels)
        )
        seq_len = witness_source.shape[1]
        recency_tie = (
            (self.cfg.recency_tiebreak / max(1.0, self.cfg.recency_scale))
            * cached_causal_delta(seq_len, witness_source.device, work_dtype)
            if self.cfg.recency_tiebreak > 0.0
            else None
        )
        r_proj_fwd, r_proj_inv = _project_heads(
            torch.cat([self.w_rel_fwd, self.w_rel_inv], dim=1), r_centered
        ).chunk(2, dim=3)
        delta_states = (
            self._build_delta_source_states(self.delta_params, (a_pts, b_pts, c_pts), mu_e)
            if self.delta_params is not None
            else (None, None)
        )
        valid = _valid_past_mask(seq_len, witness_source.device)
        if starts is not None:
            idx = torch.arange(seq_len, device=starts.device)
            past = (idx >= starts[(..., None)]) & (idx < idx[:, None])
            valid = (past | ((starts == idx)[(..., None)] & (idx == idx[:, None])))[:, None]
        return WitnessSourceCache(
            source=witness_source,
            source_bank=source_bank,
            a_ent=_project_heads(self.w_ent, a_pts),
            b_ent=_project_heads(self.w_ent, b_pts),
            d2_rel_fwd=_distance(r_proj_fwd, c_rel, starts),
            d2_rel_inv=_distance(r_proj_inv, c_rel, starts),
            r_wit=(b_pts - a_pts).flatten(-2),
            norm_sq=norm_sq,
            recency_tie=recency_tie,
            valid_past=valid, starts=starts,
            delta_state_fwd=delta_states[0],
            delta_state_inv=delta_states[1],
            delta_r_centered=r_centered if self.delta_params is not None else None,
            vocab_centroid=mu_e if self.delta_params is not None else None,
        )

    def _build_query_points(
        self,
        x: Tensor,
        cache: WitnessSourceCache,
        *,
        is_followup_hop: bool,
    ) -> Tensor:
        """Build query entity points `(B, H, L, C, N)`, reusing `cache.source_bank` when `x` matches."""
        if is_followup_hop:
            return x.unsqueeze(1).expand(-1, self.cfg.n_heads, -1, -1, -1)
        bank = (
            cache.source_bank
            if x is cache.source
            else _causal_shifted_stack(x, self.cfg.local_window, cache.starts)
        )
        return _barycenter_from_bank(
            bank, _alg_simplex_weights(self.q_ent_raw, active_slots=self._non_anchor_slots()), min_offset=0
        )

    def _compute_match_distances(
        self,
        q_pts: Tensor,
        cache: WitnessSourceCache,
    ) -> tuple[Tensor, Tensor]:
        """Compute scale-normalized forward & inverse squared match distances `(B, H, L, L)`."""
        q_ent = _project_heads(self.w_ent, q_pts)
        d2_fwd = safe_div(_distance(q_ent, cache.a_ent, cache.starts) + cache.d2_rel_fwd, cache.norm_sq)
        d2_inv = safe_div(_distance(q_ent, cache.b_ent, cache.starts) + cache.d2_rel_inv, cache.norm_sq)
        if cache.recency_tie is not None:
            d2_fwd = torch.add(d2_fwd, cache.recency_tie)
            d2_inv = torch.add(d2_inv, cache.recency_tie)
        return d2_fwd, d2_inv

    def _select_witness_gate(
        self,
        x: Tensor,
        p_fwd: Tensor,
        p_inv: Tensor,
        min_fwd: Tensor,
        min_inv: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Select between forward, inverse, and identity pass-through via algebraic sec. 13-gap."""
        work_dtype = min_fwd.dtype
        d2_null = (
            alg_positive(self.null_d2_raw.to(work_dtype))
            .view(1, 1, 1)
            .expand(x.shape[0], 1, x.shape[1])
        )
        gate_d2 = torch.cat([min_fwd, min_inv, d2_null], dim=1).transpose(1, 2)
        gate_w = alg_gap_weights(
            gate_d2, alg_positive(self.beta_gate_raw.to(work_dtype)), log2_power=self.cfg.gate_log2_power
        )
        cand_pts = torch.cat([p_fwd, p_inv, x.unsqueeze(1)], dim=1)
        x_out = (gate_w.transpose(1, 2).to(x.dtype).unsqueeze(-1).unsqueeze(-1) * cand_pts).sum(dim=1)
        match_conf = (1.0 - gate_w[:, :, -1]).clamp(0.0, 1.0)
        return x_out, match_conf, gate_w

    @staticmethod
    def affine_overwrite_weights(
        d2: Tensor,
        beta_m: Tensor,
        tau_write: Tensor,
        valid_past: Tensor,
    ) -> Tensor:
        """Exact closed-form weights `m_{ij} prod_{k=j+1}^{i-1} (1 - m_{ik})` of affine overwrite."""
        return fused_affine_overwrite_weights(d2, beta_m, tau_write, valid_past)

    def _compute_transport_endpoints(
        self,
        q_pts: Tensor,
        cache: WitnessSourceCache,
        dists_and_alphas: tuple[Tensor, Tensor, Tensor, Tensor],
        beta_m: Tensor,
    ) -> tuple[Tensor, Tensor]:
        d2_fwd, d2_inv, alpha_fwd, alpha_inv = dists_and_alphas
        if self.write_tau_raw is not None:
            tau_w = alg_positive(self.write_tau_raw.to(beta_m.dtype))
            w_f = self.affine_overwrite_weights(d2_fwd, beta_m, tau_w, cache.valid_past)
            w_i = self.affine_overwrite_weights(d2_inv, beta_m, tau_w, cache.valid_past)
            return (
                q_pts + torch.matmul(w_f.to(cache.r_wit.dtype), cache.r_wit).view_as(q_pts),
                q_pts - torch.matmul(w_i.to(cache.r_wit.dtype), cache.r_wit).view_as(q_pts),
            )
        dp = self.delta_params
        if (
            dp is not None
            and cache.delta_state_fwd is not None
            and cache.delta_state_inv is not None
            and cache.delta_r_centered is not None
            and cache.vocab_centroid is not None
        ):
            q_e = _project_heads(dp.w_ent, q_pts - cache.vocab_centroid).squeeze(3)
            q_rf = _project_heads(dp.w_rel_qf, cache.delta_r_centered).squeeze(3)
            q_ri = _project_heads(dp.w_rel_qi, cache.delta_r_centered).squeeze(3)
            qf_hat = self._unit_spatial_dir(q_e + q_rf).unsqueeze(-1).unsqueeze(-3)
            qi_hat = self._unit_spatial_dir(q_e + q_ri).unsqueeze(-1).unsqueeze(-3)
            disp_f = torch.matmul(cache.delta_state_fwd, qf_hat).squeeze(-1).to(q_pts.dtype)
            disp_i = torch.matmul(cache.delta_state_inv, qi_hat).squeeze(-1).to(q_pts.dtype)
            return q_pts + disp_f, q_pts + disp_i
        return (
            q_pts + torch.matmul(alpha_fwd.to(cache.r_wit.dtype), cache.r_wit).view_as(q_pts),
            q_pts - torch.matmul(alpha_inv.to(cache.r_wit.dtype), cache.r_wit).view_as(q_pts),
        )

    def _witness_gap_weights(
        self, d2: Tensor, beta_m: Tensor, valid_past: Tensor, starts: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if starts is None and get_aro_runtime_mode() == "stage2b":
            res = fused_alg_gap_weights_and_stats(
                d2,
                beta_m,
                log2_power=self.cfg.attn_log2_power,
                mask_mode="strict_past",
                compute_stats=False,
            )
            return res[0], res[1]
        return alg_gap_weights_and_min(
            d2,
            beta_m,
            log2_power=self.cfg.attn_log2_power,
            mask=valid_past,
            assume_nonempty_rows=True,
        )

    def _witness_core(  # noqa: PLR0914
        self,
        x: Tensor,
        *,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        witness_source: Tensor | WitnessSourceCache | None = None,
        is_followup_hop: bool = False,
    ) -> tuple[Tensor, Tensor, WitnessDiagnostics]:
        """Run contextual relation-witness reasoning returning `(x_out, match_conf, diag)`."""
        cache = (
            witness_source
            if isinstance(witness_source, WitnessSourceCache)
            else self.prepare_source_cache(
                x if witness_source is None else witness_source,
                vocab_centroid=vocab_centroid,
                vocab_scale=vocab_scale,
            )
        )
        q_pts = self._build_query_points(x, cache, is_followup_hop=is_followup_hop)
        d2_fwd, d2_inv = self._compute_match_distances(q_pts, cache)
        beta_m = alg_positive(self.beta_match_raw.to(work_float_dtype(x.dtype))).view(
            1, self.cfg.n_heads, 1, 1
        )
        alpha_fwd, min_fwd_raw = self._witness_gap_weights(d2_fwd, beta_m, cache.valid_past, cache.starts)
        alpha_inv, min_inv_raw = self._witness_gap_weights(d2_inv, beta_m, cache.valid_past, cache.starts)
        first = cached_pos0_mask(x.shape[1], x.device) if cache.starts is None else (
            cache.starts == torch.arange(x.shape[1], device=x.device)
        )[:, None]
        min_fwd = torch.where(first, 1e4, min_fwd_raw.squeeze(-1))
        min_inv = torch.where(first, 1e4, min_inv_raw.squeeze(-1))
        endpoints = self._compute_transport_endpoints(
            q_pts, cache, (d2_fwd, d2_inv, alpha_fwd, alpha_inv), beta_m
        )
        x_out, match_conf, gate_w = self._select_witness_gate(
            x, endpoints[0], endpoints[1], min_fwd, min_inv
        )
        return (
            x_out,
            match_conf,
            WitnessDiagnostics(
                gate_weights=gate_w.detach(),
                fwd_alpha=alpha_fwd.detach(),
                inv_alpha=alpha_inv.detach(),
                min_fwd_d2=min_fwd.detach(),
                min_inv_d2=min_inv.detach(),
            ),
        )

    def forward_with_match_and_diagnostics(
        self,
        x: Tensor,
        *,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        witness_source: Tensor | WitnessSourceCache | None = None,
        is_followup_hop: bool = False,
    ) -> tuple[Tensor, Tensor, WitnessDiagnostics]:
        """Run contextual relation-witness reasoning returning `(x_out, match_conf, diagnostics)`."""
        return self._witness_core(
            x,
            vocab_centroid=vocab_centroid,
            vocab_scale=vocab_scale,
            witness_source=witness_source,
            is_followup_hop=is_followup_hop,
        )

    def forward_with_match(
        self,
        x: Tensor,
        *,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        witness_source: Tensor | WitnessSourceCache | None = None,
        is_followup_hop: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Run contextual relation-witness reasoning returning `(x_out, match_confidence)`."""
        x_out, match_conf, _ = self._witness_core(
            x,
            vocab_centroid=vocab_centroid,
            vocab_scale=vocab_scale,
            witness_source=witness_source,
            is_followup_hop=is_followup_hop,
        )
        return x_out, match_conf

    def forward_with_diagnostics(
        self,
        x: Tensor,
        *,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        witness_source: Tensor | WitnessSourceCache | None = None,
        is_followup_hop: bool = False,
    ) -> tuple[Tensor, WitnessDiagnostics]:
        """Run contextual relation-witness reasoning and return `(x_out, diagnostics)`."""
        x_out, _, diag = self._witness_core(
            x,
            vocab_centroid=vocab_centroid,
            vocab_scale=vocab_scale,
            witness_source=witness_source,
            is_followup_hop=is_followup_hop,
        )
        return x_out, diag

    @override
    def forward(
        self,
        x: Tensor,
        *,
        vocab_centroid: Tensor,
        vocab_scale: Tensor,
        witness_source: Tensor | None = None,
        is_followup_hop: bool = False,
    ) -> Tensor:
        """Run contextual relation-witness reasoning without retaining diagnostic handles."""
        x_out, _ = self.forward_with_diagnostics(
            x,
            vocab_centroid=vocab_centroid,
            vocab_scale=vocab_scale,
            witness_source=witness_source,
            is_followup_hop=is_followup_hop,
        )
        return x_out


@final
class WitnessAugmentedAROLM(nn.Module):
    """Pure-geometry iterative contextual `GeometricWitnessLayer` reasoning model.

    Applies ONE shared relation-witness operator iteratively across `n_hops` sec. 19 chaining
    steps over immutable observed witnesses `X^0` (arbitrary hop depth at inference time with
    exact fixed-point halting when no further witness matches).
    """

    cfg: WitnessLMConfig
    token_emb: nn.Parameter
    witness_layer: GeometricWitnessLayer
    w_out_res: nn.Parameter
    log_gamma: nn.Parameter

    def __init__(self, cfg: WitnessLMConfig) -> None:
        """Initialize anonymous vocabulary cloud and shared iterative `GeometricWitnessLayer`."""
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Parameter(
            torch.randn(cfg.vocab_size, cfg.num_channels, cfg.spatial_dim) * 0.5
        )
        self.witness_layer = GeometricWitnessLayer(
            GeometricWitnessConfig(
                num_channels=cfg.num_channels,
                n_heads=cfg.n_heads,
                match_channels=cfg.match_channels,
                local_window=cfg.local_window,
            )
        )
        # Near-identity channel readout residual so exact witness endpoints pass cleanly to vocab lookup
        self.w_out_res = nn.Parameter(torch.zeros(cfg.num_channels, cfg.num_channels))
        self.log_gamma = nn.Parameter(torch.tensor(inv_alg_positive(16.0)))

    @staticmethod
    def _vocab_stats(emb: Tensor) -> tuple[Tensor, Tensor]:
        work_dtype = work_float_dtype(emb.dtype)
        mu = emb.to(work_dtype).mean(dim=0)
        diff = emb.to(work_dtype) - mu.unsqueeze(0)
        v_scale = torch.sqrt((2.0 * (diff * diff).sum(dim=(-2, -1)).mean()).clamp_min(1e-12))
        return mu, v_scale

    def forward_points(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        n_hops: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, list[WitnessDiagnostics]]:
        """Run `n_hops` iterative witness steps returning `(pred_pts, emb, vocab_scale, diags)`."""
        emb = self.token_emb if emb_override is None else emb_override
        mu_e, v_scale = self._vocab_stats(emb)
        x0 = emb[token_ids]
        x = x0
        diags: list[WitnessDiagnostics] = []
        hops = self.cfg.n_hops if n_hops is None else n_hops
        source_cache = self.witness_layer.prepare_source_cache(
            x0, vocab_centroid=mu_e, vocab_scale=v_scale
        )
        for hop_idx in range(hops):
            x, diag = self.witness_layer.forward_with_diagnostics(
                x,
                vocab_centroid=mu_e,
                vocab_scale=v_scale,
                witness_source=source_cache,
                is_followup_hop=hop_idx > 0,
            )
            diags.append(diag)
        pred_pts = x + apply_channel_matrix(self.w_out_res, x - mu_e.to(x.dtype))
        return pred_pts, emb, v_scale, diags

    @staticmethod
    def normalized_dist_sq(pred_pts: Tensor, emb: Tensor, v_scale: Tensor) -> Tensor:
        """Compute translation-canceling scale-normalized squared distances `(B, L, V)`."""
        work_dtype = work_float_dtype(pred_pts.dtype)
        mu = emb.to(work_dtype).mean(dim=0)
        p_w = (pred_pts.to(work_dtype) - mu).flatten(-2)
        e_w = (emb.to(work_dtype) - mu).flatten(-2)
        dist_sq = (
            (p_w * p_w).sum(dim=-1, keepdim=True)
            + (e_w * e_w).sum(dim=-1).view(1, 1, -1)
            - 2.0 * torch.matmul(p_w, e_w.transpose(0, 1))
        ).clamp_min(0.0)
        return safe_div(dist_sq, v_scale * v_scale)

    def forward_pure_probs(
        self,
        token_ids: Tensor,
        *,
        emb_override: Tensor | None = None,
        n_hops: int | None = None,
    ) -> Tensor:
        """Canonical pure-geometry forward returning algebraic probabilities (zero `log`/`exp`)."""
        pred_pts, emb, v_scale, _ = self.forward_points(
            token_ids, emb_override=emb_override, n_hops=n_hops
        )
        d2_hat = self.normalized_dist_sq(pred_pts, emb, v_scale)
        gamma = alg_positive(self.log_gamma.to(d2_hat.dtype))
        return alg_gap_weights(d2_hat, gamma, log2_power=self.cfg.readout_log2_power)
