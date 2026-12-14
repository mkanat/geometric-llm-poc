"""Algebraic, Sim(N)-equivariant geometric trainer for ARO-Pure (zero autograd, Lean Part 13).

Trains `AROLanguageModel` strictly inside `torch.no_grad()` using algebraic Euclidean operations —
zero `torch.autograd`, zero `AdamW`, and zero `log`/`exp`/`softmax` during learning:
  - Readout residual: sec. 18-inspired algebraic barycenter residual `E[y*] - sum_v P_alg(v) E[v]`
    (empirically closely aligned with negative cross-entropy gradient direction at readout while
    remaining purely algebraic, with Lean Part 13.6 fixed-weight relative-distance descent).
  - Channel-mixing matrices (`w_loc`, `w3`, `w1`, `w2`, `w_out`, `w_v`, `w_proj`, `w_role_pairs`):
    Sim(N)-invariant regularized Euclidean least squares (ridge/damped Gauss-Newton) solving
    `U (V V^T + lam I) = Delta V^T` (Lean Part 13.5), progressive residual subtraction, and
    approximate reverse-mode credit assignment via linear Euclidean inner-product adjoints
    (`W^T`, `alpha^T - I`; omitting gate and attention-weight derivatives, Lean Part 13.7).
  - Vocabulary points (`token_emb`): count-normalized barycentric pull/push, sampled sec. 17
    Non-Coincidence separation, and sec. 23 centroid-sphere projection (`projectToSphere`).
  - Readout sharpness (`log_gamma`): 3-way sec. 19 finite probe minimizing pure algebraic
    Brier error `||P_alg - e_y||^2` (zero `log`, zero `exp`).
  - Evaluation reports pure geometric metrics alongside explicitly read-only validation
    perplexity (`val_ppl`) for direct comparison against GPT.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

import torch
from tokenizers import Tokenizer

from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_weights,
    alg_positive,
    alg_sigmoid,
    alg_tanh,
    bounded_norm_ratio,
    build_emergent_spatial_frame,
    causal_or_global_centroid,
    channel_pairwise_dist_sq,
    cosine_sim_dimless,
    frame_role_axes,
    pairwise_rms_scale,
    safe_div,
    safe_sqrt,
    work_float_dtype,
)
from aro.layers import apply_channel_matrix
from aro.nn_utils import seed_all
from aro.observer import non_coincidence_energy
from aro.train.train_lm import (
    generate_samples,
    load_token_tensor,
    measure_lm_sim_invariance,
    sample_lm_batch,
)

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from aro.layers import AROLayer, GeometricEquivariantBlock
    from aro.models.aro_lm import AROLanguageModel


@dataclass(frozen=True, slots=True)
class GeomLearnConfig:
    """Hyperparameters for strictly zero-autograd pure-geometry training."""

    train_bin: Path
    val_bin: Path
    tokenizer_path: Path
    checkpoint_path: Path
    history_path: Path | None = None
    seq_len: int = 128
    batch_size: int = 32
    steps: int = 1500
    eval_every: int = 250
    eval_batches: int = 16
    weight_lr: float = 0.08
    min_weight_lr: float = 0.01
    point_lr: float = 0.05
    role_lr: float = 0.02
    w_proj_lr_scale: float = 0.25
    preserve_role_scale: bool = True
    target_role_rho: float = 0.75
    nc_lr: float = 0.01
    nc_margin: float = 0.35
    nc_pairs: int = 256
    gram_reg: float = 0.5
    inv_reg: float = 0.25
    proj_eps: float = 1e-6
    gamma_probe_delta: float = 0.25
    gamma_probe_step: float = 0.15
    warmup_steps: int = 50
    num_threads: int = 16
    seed: int = 42


@dataclass(frozen=True, slots=True)
class GeomEvalMetrics:
    """Pure geometric metrics plus read-only perplexity for comparison against GPT."""

    top1_acc: float
    mean_target_dist: float
    mean_gap_margin: float
    brier_error: float
    non_coincidence_energy: float
    vocab_scale: float
    readonly_val_nll: float
    readonly_val_ppl: float


@dataclass(frozen=True, slots=True)
class GeomStepLog:
    """Logged metrics at an evaluation checkpoint during zero-autograd geometric training."""

    step: int
    train_top1_acc: float
    train_target_dist: float
    train_gap_margin: float
    eval_metrics: GeomEvalMetrics
    tokens_per_sec: float


@dataclass(frozen=True, slots=True)
class GeomTrainSummary:
    """Final summary of a zero-autograd pure-geometry training run."""

    num_params: int
    final_eval: GeomEvalMetrics
    sim_invariance_error: float
    elapsed_seconds: float
    tokens_seen: int
    history: list[GeomStepLog]
    samples: dict[str, str]


@dataclass(frozen=True, slots=True)
class GramHyperparams:
    """Scale-invariant step size and ridge damping for `gram_channel_update`."""

    d_scale: Tensor
    lr: float
    reg: float
    eps: float


@dataclass(frozen=True, slots=True)
class _LayerTrace:
    """Single-pass geometric state captured during one no-grad forward of an `AROLayer`."""

    x_in: Tensor
    x_rel: Tensor
    alpha: Tensor
    u_proj: Tensor
    v_proj: Tensor
    agg: Tensor
    vc: Tensor
    g1: Tensor
    g2_ratio: Tensor
    z: Tensor
    x_out: Tensor


@dataclass(frozen=True, slots=True)
class _StepBatchStats:
    """Pure geometric training statistics returned by one zero-autograd update step."""

    top1_acc: float
    mean_target_dist: float
    mean_gap_margin: float


@dataclass(frozen=True, slots=True)
class _LayerStepParams:
    """Bundled Sim(N) scale and step sizes for one zero-autograd layer update."""

    frame_axes: Tensor | None
    v_scale: Tensor
    w_lr: float
    role_lr: float
    w_proj_lr: float
    preserve_role_scale: bool
    target_role_rho: float
    gram_reg: float
    inv_reg: float
    eps: float


@dataclass(frozen=True, slots=True)
class _VocabStepData:
    """Bundled batch predictions and algebraic belief weights for vocabulary point updates."""

    pred_pts: Tensor
    yb: Tensor
    p_alg: Tensor
    v_scale: Tensor


def linear_step_scale(step: int, cfg: GeomLearnConfig) -> float:
    """Pure algebraic linear warmup and linear decay schedule (zero `cos`)."""
    if step < cfg.warmup_steps:
        return cfg.weight_lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    denom = max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, float(step - cfg.warmup_steps) / float(denom))
    return cfg.weight_lr + progress * (cfg.min_weight_lr - cfg.weight_lr)


@torch.no_grad()
def gram_channel_update(
    weight: Tensor,
    delta: Tensor,
    inputs: Tensor,
    hp: GramHyperparams,
) -> Tensor:
    """Apply Lean Part 13.5 Sim(N)-invariant regularized Euclidean least-squares channel update.

    Solves `(V V^T + lam I) X = (Delta V^T)^T` after scale normalization to `O(1)` diagonal
    (for conditioning across arbitrary scales) and updates `W <- W + lr * X^T`, returning `dW`.
    """
    work_dtype = work_float_dtype(weight.dtype)
    n_samples, c_out, dim = delta.shape
    c_in = inputs.shape[1]
    d_mat = delta.to(work_dtype).permute(1, 0, 2).reshape(c_out, n_samples * dim)
    v_mat = inputs.to(work_dtype).permute(1, 0, 2).reshape(c_in, n_samples * dim)
    s_mat = torch.matmul(v_mat, v_mat.transpose(0, 1))
    scale_w = hp.d_scale.to(work_dtype)
    # Design choice (Euclidean-respecting, sec. 22 Scale-Flat): normalize Gram system by its
    # mean diagonal plus a scale-homogeneous floor so `reg_gram` stays O(1)-conditioned across
    # arbitrary scales `lam > 0` (`torch.inverse` is strictly typed in PyTorch 2.15 stubs).
    diag_scale = torch.diagonal(s_mat).mean() + (
        hp.eps * float(n_samples) * (scale_w * scale_w) / float(c_in)
    )
    reg_gram = safe_div(s_mat, diag_scale) + hp.reg * torch.eye(
        c_in, device=s_mat.device, dtype=work_dtype
    )
    g_norm = safe_div(torch.matmul(d_mat, v_mat.transpose(0, 1)), diag_scale)
    dw = (hp.lr * torch.matmul(g_norm, torch.inverse(reg_gram))).to(weight.dtype)
    _ = weight.add_(dw)
    return dw


@torch.no_grad()
def project_to_centroid_sphere(emb_new: Tensor, emb_old: Tensor) -> Tensor:
    """Apply Lean Part 13.4 sec. 23 centroid-centered sphere projection (Sim(N)-equivariant).

    Projects each point onto the sphere of radius `R_rms(emb_old)` centered at `mean(emb_new)`
    (returning `emb_new` unchanged if `emb_old` is degenerate with zero radius).
    """
    mu_old = emb_old.mean(dim=0, keepdim=True)
    diff_old = emb_old - mu_old
    r_target = safe_sqrt((diff_old * diff_old).sum(dim=(-2, -1)).mean())
    if float(r_target.item()) <= 0.0:
        return emb_new

    mu_new = emb_new.mean(dim=0, keepdim=True)
    diff_new = emb_new - mu_new
    floor_sq = (1e-12 * r_target) ** 2
    r_new = torch.sqrt((diff_new * diff_new).sum(dim=(-2, -1), keepdim=True).clamp_min(floor_sq))
    return mu_new + diff_new * (r_target / r_new)


@torch.no_grad()
def _regularized_channel_pinv(weight: Tensor, inv_reg: float) -> Tensor:
    """Compute Sim(N)-invariant regularized Euclidean pseudo-inverse `(W^T W + lam I)^-1 W^T`."""
    work_dtype = work_float_dtype(weight.dtype)
    w_w = weight.to(work_dtype)
    c_in = w_w.shape[1]
    wtw = torch.matmul(w_w.transpose(0, 1), w_w)
    # Design choice (Euclidean-respecting): normalize by mean diagonal before Tikhonov damping
    # so the SPD system stays O(1)-conditioned and avoids amplifying near-null directions.
    diag_scale = torch.diagonal(wtw).mean().clamp_min(1e-12)
    eye = torch.eye(c_in, device=w_w.device, dtype=work_dtype)
    return torch.matmul(
        torch.inverse(safe_div(wtw, diag_scale) + inv_reg * eye),
        safe_div(w_w.transpose(0, 1), diag_scale),
    ).to(weight.dtype)


@torch.no_grad()
def _trace_one_layer(
    layer: AROLayer,
    x: Tensor,
    ref_scale: Tensor,
    frame_axes: Tensor | None,
) -> _LayerTrace:
    """Run one `AROLayer` forward once without autograd and cache local geometric displacements."""
    x_mid, attn_tr = layer.attn.forward_with_trace(x, ref_scale=ref_scale, frame_axes=frame_axes)
    ffn = cast("GeometricEquivariantBlock", layer.geom_ffn)
    work_dtype = work_float_dtype(x_mid.dtype)
    vc = x_mid - causal_or_global_centroid(x_mid, causal=True)
    u = apply_channel_matrix(ffn.w1, vc)
    k = apply_channel_matrix(ffn.w2, vc)
    cos_theta, nu, nk = cosine_sim_dimless(u.to(work_dtype), k.to(work_dtype))
    g1 = alg_sigmoid(
        cos_theta * ffn.g1_w.to(work_dtype).view(1, 1, -1, 1)
        + ffn.g1_b.to(work_dtype).view(1, 1, -1, 1)
    )
    g2_ratio = alg_tanh(
        cos_theta * ffn.g2_w.to(work_dtype).view(1, 1, -1, 1)
    ) * bounded_norm_ratio(nu, nk, max_ratio=4.0)
    z = g1.to(x_mid.dtype) * u + g2_ratio.to(x_mid.dtype) * k
    return _LayerTrace(
        x_in=x,
        x_rel=attn_tr.x_rel,
        alpha=attn_tr.alpha,
        u_proj=attn_tr.u_proj,
        v_proj=attn_tr.v_proj,
        agg=attn_tr.agg,
        vc=vc,
        g1=g1,
        g2_ratio=g2_ratio,
        z=z,
        x_out=x_mid + ffn.res_alpha_vec.to(x_mid.dtype) * apply_channel_matrix(ffn.w3, z),
    )


@torch.no_grad()
def _barycenter_residual_and_stats(
    yb: Tensor,
    pred_pts: Tensor,
    model: AROLanguageModel,
    d2_hat: Tensor,
) -> tuple[Tensor, Tensor, _StepBatchStats]:
    """Build Lean Part 13.6 sec. 18 Algebraic Barycenter Residual `E[y*] - sum_v P_alg(v) E[v]`."""
    gamma_cur = alg_positive(model.log_gamma.to(d2_hat.dtype))
    p_alg = alg_gap_weights(d2_hat, gamma_cur, log2_power=model.cfg.readout_log2_power)
    n_tok = pred_pts.shape[0] * pred_pts.shape[1]
    emb_flat = model.token_emb.to(p_alg.dtype).flatten(-2)
    e_bary = torch.matmul(p_alg.reshape(n_tok, -1), emb_flat).view_as(pred_pts)
    delta_out = (model.token_emb[yb].to(e_bary.dtype) - e_bary).to(pred_pts.dtype)

    target_d2 = d2_hat.gather(-1, yb.unsqueeze(-1)).squeeze(-1)
    best_wrong_d2 = d2_hat.scatter(-1, yb.unsqueeze(-1), float("inf")).amin(dim=-1)
    stats = _StepBatchStats(
        top1_acc=float((target_d2 < best_wrong_d2).to(torch.float32).mean().item()),
        mean_target_dist=float(safe_sqrt(target_d2).mean().item()),
        mean_gap_margin=float((safe_sqrt(best_wrong_d2) - safe_sqrt(target_d2)).mean().item()),
    )
    return delta_out, p_alg, stats


@torch.no_grad()
def _best_causal_indices(vh: Tensor, dh: Tensor, causal_future: Tensor) -> Tensor:
    """Return strictly causal past token index `j* <= i` maximizing `<dh_i, V_j - V_i>`."""
    scores = torch.matmul(dh, vh.transpose(-1, -2)) - (dh * vh).sum(dim=-1, keepdim=True)
    return scores.masked_fill(causal_future, float("-inf")).argmax(dim=-1)


@torch.no_grad()
def _gather_disp(tensor: Tensor, best_j: Tensor) -> Tensor:
    """Gather `tensor[:, best_j, :, :] - tensor` along sequence dimension 1."""
    idx = best_j.unsqueeze(-1).unsqueeze(-1).expand_as(tensor)
    return torch.gather(tensor, dim=1, index=idx) - tensor


@torch.no_grad()
def _collect_pair_alignments(
    trace: _LayerTrace,
    pair_idx: int,
    pair_tensors: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    need_proj_targets: bool,
) -> tuple[Tensor, list[Tensor], list[Tensor]]:
    """Gather desired bipolar role shift and optional `w_proj` alignment targets for one pair."""
    v_proj, d_agg, causal_future, cur_r = pair_tensors
    u_pair = trace.u_proj[:, :, pair_idx, :, :].to(cur_r.dtype)
    shifts: list[Tensor] = []
    disp_x_list: list[Tensor] = []
    err_u_list: list[Tensor] = []
    for sign, head_idx in ((1.0, 2 * pair_idx), (-1.0, 2 * pair_idx + 1)):
        best_j = _best_causal_indices(v_proj[:, :, head_idx], d_agg[:, :, head_idx], causal_future)
        du = _gather_disp(u_pair, best_j)
        shifts.append(du.mean(dim=(0, 1)))
        if need_proj_targets:
            dx = _gather_disp(trace.x_rel.to(cur_r.dtype), best_j)
            disp_x_list.append(dx.reshape(-1, dx.shape[2], dx.shape[3]))
            target_du = (sign * cur_r).view(1, 1, du.shape[2], du.shape[3]) - du
            err_u_list.append(target_du.reshape(-1, du.shape[2], du.shape[3]))
    return 0.5 * (shifts[0] - shifts[1]), disp_x_list, err_u_list


@torch.no_grad()
def _preserve_pair_role_and_proj_scale(
    w_role_pair: Tensor,
    p_slice: Tensor,
    u_pair: Tensor,
    roles_w: Tensor,
    params: _LayerStepParams,
) -> None:
    """Prevent coupled `W_proj = 0, r = 0` collapse (Lean Part 14.2 / Codex Exp. 2 `R4`)."""
    if params.role_lr > 0.0:
        d2_u = channel_pairwise_dist_sq(u_pair.unsqueeze(1)).squeeze(1)
        mean_dh = pairwise_rms_scale(d2_u.unsqueeze(1), causal=True).mean()
        new_r = torch.matmul(w_role_pair.to(roles_w.dtype), roles_w)
        r_norm = safe_sqrt((new_r * new_r).sum())
        r_scale = torch.where(
            (r_norm > 1e-12) & (mean_dh > 1e-12),
            (params.target_role_rho * mean_dh) / r_norm.clamp_min(1e-12),
            torch.ones_like(r_norm),
        )
        _ = w_role_pair.mul_(r_scale.to(w_role_pair.dtype))
    if params.w_proj_lr > 0.0:
        cur_n = safe_sqrt((p_slice * p_slice).sum())
        # Target Frobenius norm matching unit-variance random channel initialization (`sqrt(m_ch)`).
        target_n = math.sqrt(float(p_slice.shape[0]))
        p_scale = torch.where(
            cur_n > 1e-12, target_n / cur_n.clamp_min(1e-12), torch.ones_like(cur_n)
        )
        _ = p_slice.mul_(p_scale.to(p_slice.dtype))


def _strict_past_future_mask(seq_len: int, device: torch.device) -> Tensor:
    """Mask out `j >= i` for `i > 0` so zero-displacement self-attention never wins."""
    mask = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=0)
    mask[(0, 0)] = False
    return mask.unsqueeze(0)


@torch.no_grad()
def _update_bipolar_roles_and_proj(
    layer: AROLayer,
    trace: _LayerTrace,
    delta_agg: Tensor,
    params: _LayerStepParams,
) -> None:
    """Update paired bipolar role axes and/or `w_proj` independently via sec. 19 alignment."""
    w_roles = layer.attn.w_role_pairs
    if w_roles is None or params.frame_axes is None:
        return
    if params.role_lr <= 0.0 and params.w_proj_lr <= 0.0:
        return
    attn = layer.attn
    work_dtype = work_float_dtype(trace.x_in.dtype)
    pair_ctx = (
        trace.v_proj.to(work_dtype).flatten(-2),
        delta_agg.view_as(trace.v_proj).to(work_dtype).flatten(-2),
        _strict_past_future_mask(trace.x_in.shape[1], trace.x_in.device),
    )
    roles_w = params.frame_axes.to(work_dtype)
    role_hp = GramHyperparams(
        d_scale=params.v_scale, lr=params.role_lr, reg=params.gram_reg, eps=params.eps
    )
    proj_hp = GramHyperparams(
        d_scale=params.v_scale, lr=params.w_proj_lr, reg=params.gram_reg, eps=params.eps
    )

    for pair_idx in range(attn.n_metric_heads):
        cur_r = torch.matmul(w_roles[pair_idx].to(work_dtype), roles_w)
        desired_r, disp_x_list, err_u_list = _collect_pair_alignments(
            trace, pair_idx, (*pair_ctx, cur_r), need_proj_targets=params.w_proj_lr > 0.0
        )
        p_slice = attn.w_proj[
            pair_idx * attn.metric_head_ch : (pair_idx + 1) * attn.metric_head_ch
        ]
        if params.role_lr > 0.0:
            _ = gram_channel_update(
                w_roles[pair_idx], (desired_r - cur_r).unsqueeze(0), roles_w.unsqueeze(0), role_hp
            )
        if params.w_proj_lr > 0.0:
            # Design choice (Euclidean-respecting): align projected query-key displacement
            # `W_proj (x_{j*} - x_i)` toward the current bipolar pole `+/- r` via Gram projection
            # at conservative rate `w_proj_lr`, keeping query/key geometry Sim(N)-invariant.
            _ = gram_channel_update(
                p_slice, torch.cat(err_u_list, dim=0), torch.cat(disp_x_list, dim=0), proj_hp
            )
        if params.preserve_role_scale:
            u_pair = trace.u_proj[:, :, pair_idx, :, :].to(roles_w.dtype)
            _preserve_pair_role_and_proj_scale(w_roles[pair_idx], p_slice, u_pair, roles_w, params)


@torch.no_grad()
def _update_ffn_weights(
    layer: AROLayer,
    trace: _LayerTrace,
    delta_cur: Tensor,
    params: _LayerStepParams,
) -> Tensor:
    """Update `GeometricEquivariantBlock` `(w3, w1, w2)` and transport residual via adjoint."""
    n_tok = trace.x_in.shape[0] * trace.x_in.shape[1]
    num_ch, dim = trace.x_in.shape[2], trace.x_in.shape[3]
    ffn = cast("GeometricEquivariantBlock", layer.geom_ffn)
    w_old = (ffn.w3.clone(), ffn.w1.clone(), ffn.w2.clone())
    res_ffn = float(ffn.res_alpha_vec.item())
    dw3 = gram_channel_update(
        ffn.w3,
        delta_cur.reshape(n_tok, num_ch, dim),
        (res_ffn * trace.z).reshape(n_tok, ffn.hid_ch, dim),
        GramHyperparams(d_scale=params.v_scale, lr=params.w_lr, reg=params.gram_reg, eps=params.eps),
    )
    delta_z = res_ffn * apply_channel_matrix(w_old[0].transpose(0, 1), delta_cur)
    half_hp = GramHyperparams(
        d_scale=params.v_scale, lr=0.5 * params.w_lr, reg=params.gram_reg, eps=params.eps
    )
    vc_flat = trace.vc.reshape(n_tok, num_ch, dim)
    _ = gram_channel_update(
        ffn.w1, (trace.g1.to(delta_z.dtype) * delta_z).reshape(n_tok, ffn.hid_ch, dim), vc_flat, half_hp
    )
    _ = gram_channel_update(
        ffn.w2,
        (trace.g2_ratio.to(delta_z.dtype) * delta_z).reshape(n_tok, ffn.hid_ch, dim),
        vc_flat,
        half_hp,
    )
    # Progressive residual subtraction + Lean Part 13.7 linear Euclidean inner-product adjoint
    # through fixed channel maps `(W_3, W_1, W_2)` (zero autograd, zero gate derivatives).
    delta_rem = delta_cur - res_ffn * apply_channel_matrix(dw3, trace.z)
    d_z_adj = res_ffn * apply_channel_matrix(w_old[0].transpose(0, 1), delta_rem)
    return (
        delta_rem
        + apply_channel_matrix(w_old[1].transpose(0, 1), trace.g1.to(d_z_adj.dtype) * d_z_adj)
        + apply_channel_matrix(w_old[2].transpose(0, 1), trace.g2_ratio.to(d_z_adj.dtype) * d_z_adj)
    )


@torch.no_grad()
def _update_attn_v_and_adjoint(
    layer: AROLayer,
    trace: _LayerTrace,
    delta_agg: Tensor,
    half_hp: GramHyperparams,
) -> Tensor:
    """Update per-head `w_v` via Gram projection and return Lean Part 13.7 attention adjoint."""
    attn = layer.attn
    w_v_old = attn.w_v.clone()
    x_rel_flat = trace.x_rel.flatten(-2)
    adj_sum = torch.zeros_like(trace.x_in)
    for head_idx in range(attn.n_heads):
        h_start = head_idx * attn.head_ch
        h_end = h_start + attn.head_ch
        alpha_h = trace.alpha[:, head_idx, :, :].to(x_rel_flat.dtype)
        d_bary = (torch.matmul(alpha_h, x_rel_flat) - x_rel_flat).view(
            -1, trace.x_in.shape[2], trace.x_in.shape[3]
        )
        d_agg_h = delta_agg[:, :, h_start:h_end, :]
        _ = gram_channel_update(
            attn.w_v[h_start:h_end], d_agg_h.reshape(-1, attn.head_ch, d_agg_h.shape[-1]), d_bary, half_hp
        )
        # Lean Part 13.7 exact Euclidean inner-product adjoint `(alpha_h^T d - d)` transporting
        # target displacement back from attending positions `i >= j` to attended past tokens `j`.
        d_h_flat = d_agg_h.flatten(-2)
        adj_h = (torch.matmul(alpha_h.transpose(-1, -2), d_h_flat) - d_h_flat).view_as(d_agg_h)
        adj_sum += apply_channel_matrix(w_v_old[h_start:h_end].transpose(0, 1), adj_h)
    return adj_sum


@torch.no_grad()
def _update_attn_weights(
    layer: AROLayer,
    trace: _LayerTrace,
    delta_cur: Tensor,
    params: _LayerStepParams,
) -> Tensor:
    """Update `MetricGapAttention` `(w_out, w_v, w_role_pairs, w_proj)` and transport residual."""
    n_tok = trace.x_in.shape[0] * trace.x_in.shape[1]
    num_ch, dim = trace.x_in.shape[2], trace.x_in.shape[3]
    attn = layer.attn
    w_out_old = attn.w_out.clone()
    res_attn = float(attn.res_alpha_vec.item())
    dw_out = gram_channel_update(
        attn.w_out,
        delta_cur.reshape(n_tok, num_ch, dim),
        (res_attn * trace.agg).reshape(n_tok, attn.n_heads * attn.head_ch, dim),
        GramHyperparams(d_scale=params.v_scale, lr=params.w_lr, reg=params.gram_reg, eps=params.eps),
    )
    delta_agg = res_attn * apply_channel_matrix(w_out_old.transpose(0, 1), delta_cur)
    half_hp = GramHyperparams(
        d_scale=params.v_scale, lr=0.5 * params.w_lr, reg=params.gram_reg, eps=params.eps
    )
    adj_sum = _update_attn_v_and_adjoint(layer, trace, delta_agg, half_hp)
    _update_bipolar_roles_and_proj(layer, trace, delta_agg, params)
    return delta_cur - res_attn * apply_channel_matrix(dw_out, trace.agg) + adj_sum


@torch.no_grad()
def _apply_nc_guard(
    emb_new: Tensor,
    v_scale: Tensor,
    cfg: GeomLearnConfig,
    lr_scale: float,
    generator: torch.Generator,
) -> None:
    """Separate sampled distinct vocabulary point pairs violating sec. 17 Non-Coincidence."""
    if cfg.nc_pairs <= 0 or cfg.nc_lr <= 0.0:
        return
    vocab_size = emb_new.shape[0]
    work_dtype = emb_new.dtype
    idx_a = torch.randint(0, vocab_size, (cfg.nc_pairs,), generator=generator, device=emb_new.device)
    idx_b = torch.randint(0, vocab_size, (cfg.nc_pairs,), generator=generator, device=emb_new.device)
    diff = emb_new[idx_a] - emb_new[idx_b]
    dist = safe_sqrt((diff * diff).sum(dim=(-2, -1)))
    thresh = cfg.nc_margin * v_scale.to(work_dtype)
    too_close = (idx_a != idx_b) & (dist < thresh)
    nc_disp = (
        too_close.to(work_dtype) * safe_div(thresh - dist, thresh) * (cfg.nc_lr * lr_scale)
    ).view(-1, 1, 1) * diff
    _ = emb_new.index_add_(0, idx_a, nc_disp)
    _ = emb_new.index_add_(0, idx_b, -nc_disp)


@torch.no_grad()
def _barycentric_vocab_step(emb_old: Tensor, data: _VocabStepData) -> Tensor:
    """Compute normalized sec. 18/19 balanced barycentric pull/push displacement for `token_emb`."""
    vocab_size, num_ch, dim = emb_old.shape
    work_dtype = emb_old.dtype
    pred_flat = data.pred_pts.to(work_dtype).reshape(-1, num_ch, dim)
    y_flat = data.yb.reshape(-1)
    p_flat = data.p_alg.to(work_dtype).reshape(int(pred_flat.shape[0]), vocab_size)
    pull_sum = torch.zeros_like(emb_old)
    pull_cnt = torch.zeros((vocab_size,), device=emb_old.device, dtype=work_dtype)
    _ = pull_sum.index_add_(0, y_flat, pred_flat)
    _ = pull_cnt.index_add_(
        0, y_flat, torch.ones((int(pred_flat.shape[0]),), device=emb_old.device, dtype=work_dtype)
    )
    p_pred_sum = torch.matmul(p_flat.transpose(0, 1), pred_flat.flatten(-2)).view(
        vocab_size, num_ch, dim
    )
    p_mass = p_flat.sum(dim=0)
    net_disp = (pull_sum - p_pred_sum) - (pull_cnt - p_mass).view(vocab_size, 1, 1) * emb_old
    return safe_div(net_disp, (pull_cnt + p_mass + 1.0).view(vocab_size, 1, 1))


@torch.no_grad()
def _update_vocabulary_points(
    emb: Tensor,
    data: _VocabStepData,
    cfg: GeomLearnConfig,
    lr_scale: float,
    generator: torch.Generator,
) -> None:
    """Update vocabulary points via sec. 18/19 balanced barycentric pull/push + sec. 23 sphere."""
    emb_old = emb.to(work_float_dtype(emb.dtype)).clone()
    # 1. Balanced sec. 18/19 Barycentric Pull/Push (pull & push cancel when P_alg == p(v | ctx))
    emb_new = emb_old + (cfg.point_lr * lr_scale) * _barycentric_vocab_step(emb_old, data)
    # 2. sec. 17 Non-Coincidence guard on sampled distinct vocabulary pairs
    _apply_nc_guard(emb_new, data.v_scale, cfg, lr_scale, generator)
    # 3. Lean Part 13.4 sec. 23 Centroid-Sphere Projection (zero radial implosion / zero drift)
    _ = emb.copy_(project_to_centroid_sphere(emb_new, emb_old).to(emb.dtype))


@torch.no_grad()
def probe_readout_gamma(
    model: AROLanguageModel,
    d2_hat: Tensor,
    yb: Tensor,
    cfg: GeomLearnConfig,
    lr_scale: float = 1.0,
) -> None:
    """Tune `log_gamma` via 3-way sec. 19 finite probe on pure algebraic Brier error (zero `log`)."""
    flat_all_d2 = d2_hat.reshape(-1, d2_hat.shape[-1])
    flat_all_y = yb.reshape(-1)
    stride = max(1, flat_all_d2.shape[0] // 256)
    flat_d2 = flat_all_d2[::stride][:256]
    flat_y = flat_all_y[::stride][:256]
    raw_cur = float(model.log_gamma.item())
    power_log2 = model.cfg.readout_log2_power

    def _brier(raw_val: float) -> float:
        gamma = alg_positive(torch.tensor(raw_val, device=flat_d2.device, dtype=flat_d2.dtype))
        probs = alg_gap_weights(flat_d2, gamma, log2_power=power_log2)
        p_true = probs.gather(-1, flat_y.unsqueeze(-1)).squeeze(-1)
        return float(((probs * probs).sum(dim=-1) - 2.0 * p_true + 1.0).mean().item())

    err_cur = _brier(raw_cur)
    err_hi = _brier(raw_cur + cfg.gamma_probe_delta)
    err_lo = _brier(raw_cur - cfg.gamma_probe_delta)
    step_mag = cfg.gamma_probe_step * lr_scale
    if err_hi < err_cur and err_hi < err_lo:
        _ = model.log_gamma.fill_(raw_cur + step_mag)
    elif err_lo < err_cur and err_lo < err_hi:
        _ = model.log_gamma.fill_(raw_cur - step_mag)


@torch.no_grad()
def _forward_trace_stack(
    model: AROLanguageModel,
    xb: Tensor,
    v_scale: Tensor,
    roles: Tensor | None,
) -> tuple[list[_LayerTrace], Tensor, Tensor]:
    """Run all `AROLayer` blocks and readout without autograd, returning traces and predictions."""
    x = model.token_emb[xb]
    traces: list[_LayerTrace] = []
    for layer in model.aro_layers:
        trace = _trace_one_layer(layer, x, v_scale, roles)
        traces.append(trace)
        x = trace.x_out
    mu_causal = causal_or_global_centroid(x, causal=True)
    rel_out = x - mu_causal
    pred_pts = mu_causal + apply_channel_matrix(model.readout.w_loc, rel_out)
    return traces, rel_out, pred_pts


@torch.no_grad()
def _update_stack_weights(
    model: AROLanguageModel,
    traces: list[_LayerTrace],
    readout_tensors: tuple[Tensor, Tensor, Tensor],
    layer_params: _LayerStepParams,
) -> None:
    """Update readout `w_loc` and every `AROLayer` top-to-bottom via Gram projection."""
    rel_out, pred_pts, delta_out = readout_tensors
    n_tok = pred_pts.shape[0] * pred_pts.shape[1]
    w_loc_old = model.readout.w_loc.clone()
    dw_loc = gram_channel_update(
        model.readout.w_loc,
        delta_out.reshape(n_tok, pred_pts.shape[2], pred_pts.shape[3]),
        rel_out.reshape(n_tok, pred_pts.shape[2], pred_pts.shape[3]),
        GramHyperparams(
            d_scale=layer_params.v_scale,
            lr=layer_params.w_lr,
            reg=layer_params.gram_reg,
            eps=layer_params.eps,
        ),
    )
    delta_out_rem = delta_out - apply_channel_matrix(dw_loc, rel_out)
    inv_w_loc = _regularized_channel_pinv(w_loc_old, layer_params.inv_reg)
    delta_cur = apply_channel_matrix(inv_w_loc, delta_out_rem)
    for layer, trace in zip(reversed(model.aro_layers), reversed(traces), strict=True):
        delta_cur = _update_ffn_weights(layer, trace, delta_cur, layer_params)
        delta_cur = _update_attn_weights(layer, trace, delta_cur, layer_params)


@torch.no_grad()
def geom_learn_step(
    model: AROLanguageModel,
    batch_pair: tuple[Tensor, Tensor],
    step: int,
    cfg: GeomLearnConfig,
    generator: torch.Generator,
) -> _StepBatchStats:
    """Execute one strictly zero-autograd, Sim(N)-equivariant pure-geometry learning step."""
    xb, yb = batch_pair
    frame = build_emergent_spatial_frame(model.token_emb, model.frame_contrasts)
    roles = frame_role_axes(frame, model.cfg.num_channels) if model.cfg.use_bipolar_roles else None
    traces, rel_out, pred_pts = _forward_trace_stack(model, xb, frame.vocab_scale, roles)
    d2_hat = model.normalized_vocab_dist_sq(pred_pts, model.token_emb, frame.vocab_scale)
    delta_out, p_alg, stats = _barycenter_residual_and_stats(yb, pred_pts, model, d2_hat)

    w_lr = linear_step_scale(step, cfg)
    lr_scale = w_lr / max(1e-8, cfg.weight_lr)
    _update_stack_weights(
        model,
        traces,
        (rel_out, pred_pts, delta_out),
        _LayerStepParams(
            frame_axes=roles,
            v_scale=frame.vocab_scale,
            w_lr=w_lr,
            role_lr=cfg.role_lr * lr_scale,
            w_proj_lr=cfg.w_proj_lr_scale * w_lr,
            preserve_role_scale=cfg.preserve_role_scale,
            target_role_rho=cfg.target_role_rho,
            gram_reg=cfg.gram_reg,
            inv_reg=cfg.inv_reg,
            eps=cfg.proj_eps,
        ),
    )
    _update_vocabulary_points(
        model.token_emb,
        _VocabStepData(pred_pts=pred_pts, yb=yb, p_alg=p_alg, v_scale=frame.vocab_scale),
        cfg,
        lr_scale,
        generator,
    )
    probe_readout_gamma(model, d2_hat, yb, cfg, lr_scale=lr_scale)
    return stats


@torch.no_grad()
def _eval_one_batch(model: AROLanguageModel, xb: Tensor, yb: Tensor) -> tuple[float, ...]:
    """Compute `(acc, dist, gap, brier, nc, scale, ro_nll)` for one validation batch."""
    ws = model.forward_with_workspace(xb, include_log_probs=False)
    d2_hat = model.normalized_vocab_dist_sq(ws.predicted_points, model.token_emb, ws.vocab_scale)
    d2_target = d2_hat.gather(-1, yb.unsqueeze(-1)).squeeze(-1)
    d2_wrong = d2_hat.scatter(-1, yb.unsqueeze(-1), float("inf")).amin(dim=-1)
    p_true = ws.probs.gather(-1, yb.unsqueeze(-1)).squeeze(-1)
    gamma = alg_positive(model.log_gamma.to(d2_hat.dtype))
    # Read-only NLL strictly for apples-to-apples perplexity comparison against GPT
    log_p = alg_gap_log_probs(d2_hat, gamma, log2_power=model.cfg.readout_log2_power)
    return (
        float((d2_target < d2_wrong).to(torch.float32).mean().item()),
        float(safe_sqrt(d2_target).mean().item()),
        float((safe_sqrt(d2_wrong) - safe_sqrt(d2_target)).mean().item()),
        float(((ws.probs * ws.probs).sum(dim=-1) - 2.0 * p_true + 1.0).mean().item()),
        float(non_coincidence_energy(ws.predicted_points, margin=0.2).mean().item()),
        float(ws.vocab_scale.item()),
        float((-log_p.gather(-1, yb.unsqueeze(-1)).squeeze(-1)).mean().item()),
    )


@torch.no_grad()
def evaluate_geom_metrics(
    model: AROLanguageModel,
    val_data: Tensor,
    cfg: GeomLearnConfig,
) -> GeomEvalMetrics:
    """Evaluate pure geometric metrics plus read-only `val_ppl` on deterministic validation batches."""
    _ = model.eval()
    gen = torch.Generator().manual_seed(cfg.seed + 999)
    sums = [0.0] * 7
    for _ in range(cfg.eval_batches):
        xb, yb = sample_lm_batch(val_data, cfg.batch_size, cfg.seq_len, gen)
        vals = _eval_one_batch(model, xb, yb)
        for idx, val in enumerate(vals):
            sums[idx] += val
    n_b = float(cfg.eval_batches)
    mean_nll = sums[6] / n_b
    return GeomEvalMetrics(
        top1_acc=sums[0] / n_b,
        mean_target_dist=sums[1] / n_b,
        mean_gap_margin=sums[2] / n_b,
        brier_error=sums[3] / n_b,
        non_coincidence_energy=sums[4] / n_b,
        vocab_scale=sums[5] / n_b,
        readonly_val_nll=mean_nll,
        readonly_val_ppl=math.exp(min(20.0, mean_nll)),
    )


def _serialize_geom_cfg(cfg: GeomLearnConfig) -> dict[str, object]:
    return {
        "train_bin": str(cfg.train_bin),
        "val_bin": str(cfg.val_bin),
        "tokenizer_path": str(cfg.tokenizer_path),
        "checkpoint_path": str(cfg.checkpoint_path),
        "history_path": str(cfg.history_path) if cfg.history_path is not None else None,
        "seq_len": cfg.seq_len,
        "batch_size": cfg.batch_size,
        "steps": cfg.steps,
        "eval_every": cfg.eval_every,
        "eval_batches": cfg.eval_batches,
        "weight_lr": cfg.weight_lr,
        "min_weight_lr": cfg.min_weight_lr,
        "point_lr": cfg.point_lr,
        "role_lr": cfg.role_lr,
        "w_proj_lr_scale": cfg.w_proj_lr_scale,
        "preserve_role_scale": cfg.preserve_role_scale,
        "target_role_rho": cfg.target_role_rho,
        "nc_lr": cfg.nc_lr,
        "nc_margin": cfg.nc_margin,
        "nc_pairs": cfg.nc_pairs,
        "gram_reg": cfg.gram_reg,
        "inv_reg": cfg.inv_reg,
        "proj_eps": cfg.proj_eps,
        "gamma_probe_delta": cfg.gamma_probe_delta,
        "gamma_probe_step": cfg.gamma_probe_step,
        "warmup_steps": cfg.warmup_steps,
        "num_threads": cfg.num_threads,
        "seed": cfg.seed,
    }


def _save_geom_checkpoint(
    model: AROLanguageModel,
    summary: GeomTrainSummary,
    cfg: GeomLearnConfig,
) -> None:
    cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "model_kind": "aro",
        "model_cfg": asdict(model.cfg),
        "geom_cfg": _serialize_geom_cfg(cfg),
        "state_dict": model.state_dict(),
        "summary": asdict(summary),
    }
    torch.save(payload, cfg.checkpoint_path)
    if cfg.history_path is not None:
        cfg.history_path.parent.mkdir(parents=True, exist_ok=True)
        _ = cfg.history_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")


def _finalize_geom_summary(
    model: AROLanguageModel,
    val_data: Tensor,
    cfg: GeomLearnConfig,
    run_info: tuple[list[GeomStepLog], float, list[str] | None],
) -> GeomTrainSummary:
    history, elapsed, prompts = run_info
    tokenizer = Tokenizer.from_file(str(cfg.tokenizer_path))
    sample_prompts = (
        prompts
        if prompts is not None
        else [
            "Once upon a time, a little girl named Lily",
            "The big dog ran to the park and",
        ]
    )
    samples = generate_samples(model, tokenizer, sample_prompts, max_new_tokens=24)
    xb_check, _ = sample_lm_batch(
        val_data, 2, min(16, cfg.seq_len), torch.Generator().manual_seed(0)
    )
    return GeomTrainSummary(
        num_params=sum(p.numel() for p in model.parameters()),
        final_eval=history[-1].eval_metrics,
        sim_invariance_error=measure_lm_sim_invariance(model, xb_check),
        elapsed_seconds=elapsed,
        tokens_seen=cfg.steps * cfg.batch_size * cfg.seq_len,
        history=history,
        samples=samples,
    )


def _validate_pure_model(model: AROLanguageModel) -> None:
    """Reject non-pure model configurations before starting algebraic geometric training."""
    mcfg = model.cfg
    if (
        mcfg.readout_mode != "alg_gap"
        or mcfg.attn_kernel != "algebraic"
        or mcfg.gate_mode != "algebraic"
        or mcfg.scalar_dim != 0
    ):
        msg = "train_pure_geometric requires a pure-geometry AROLanguageModel configuration."
        raise ValueError(msg)


def train_pure_geometric(
    model: AROLanguageModel,
    cfg: GeomLearnConfig,
    prompts: list[str] | None = None,
) -> GeomTrainSummary:
    """Train `AROLanguageModel` end-to-end with zero autograd, zero AdamW, and zero log loss."""
    _validate_pure_model(model)
    torch.set_num_threads(cfg.num_threads)
    seed_all(cfg.seed)
    train_data = load_token_tensor(cfg.train_bin)
    val_data = load_token_tensor(cfg.val_bin)
    data_gen = torch.Generator().manual_seed(cfg.seed)
    nc_gen = torch.Generator().manual_seed(cfg.seed + 31415)
    history: list[GeomStepLog] = []
    t_start = time.perf_counter()
    last_eval_t = t_start
    steps_since_eval = 0

    _ = model.eval()
    for step in range(1, cfg.steps + 1):
        batch_pair = sample_lm_batch(train_data, cfg.batch_size, cfg.seq_len, data_gen)
        stats = geom_learn_step(model, batch_pair, step - 1, cfg, nc_gen)
        steps_since_eval += 1
        if step == 1 or step % cfg.eval_every == 0 or step == cfg.steps:
            tps = (steps_since_eval * cfg.batch_size * cfg.seq_len) / max(
                1e-6, time.perf_counter() - last_eval_t
            )
            ev = evaluate_geom_metrics(model, val_data, cfg)
            history.append(
                GeomStepLog(
                    step=step,
                    train_top1_acc=stats.top1_acc,
                    train_target_dist=stats.mean_target_dist,
                    train_gap_margin=stats.mean_gap_margin,
                    eval_metrics=ev,
                    tokens_per_sec=tps,
                )
            )
            print(
                f"[ARO-GEOM] step {step:4d}/{cfg.steps} | "
                + f"top1={ev.top1_acc * 100:5.2f}% d_tgt={ev.mean_target_dist:.3f} "
                + f"gap={ev.mean_gap_margin:+.3f} brier={ev.brier_error:.4f} "
                + f"nc={ev.non_coincidence_energy:.5f} | "
                + f"ro_ppl={ev.readonly_val_ppl:6.2f} | {tps:,.0f} tok/s",
                flush=True,
            )
            last_eval_t = time.perf_counter()
            steps_since_eval = 0

    summary = _finalize_geom_summary(
        model, val_data, cfg, (history, time.perf_counter() - t_start, prompts)
    )
    _save_geom_checkpoint(model, summary, cfg)
    return summary
