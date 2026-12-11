"""Zero-autograd, Sim(N)-equivariant pure-geometry training loop for ARO-Pure (Lean Part 13).

Trains `AROLanguageModel` strictly inside `torch.no_grad()` using ONLY Euclidean geometric
operations — zero backpropagation, zero `AdamW`, zero weight decay toward the origin, and
zero `log`/`exp`/`softmax` during learning:
  - Vocabulary points (`token_emb`): sec. 19 midpoint contraction toward predicted points,
    sec. 19/23 bisector extension away from closest margin-violating wrong points, and
    sec. 17 Non-Coincidence pairwise separation.
  - Channel-mixing matrices (`w_loc`, `w3`, `w1`, `w2`, `w_out`, `w_v`, `w_role_pairs`):
    Sim(N)-invariant Euclidean orthogonal-projection updates (`kaczmarzChannelUpdate`).
  - Readout sharpness (`log_gamma`): 2-point sec. 19 finite probe minimizing pure algebraic
    Brier error `||P_alg - e_y||^2` (zero `log`, zero `exp`).
  - Evaluation reports pure geometric metrics (top-1 nearest-point accuracy, normalized target
    distance, sec. 13 gap margin, Non-Coincidence energy, Brier error) alongside read-only
    validation perplexity (`val_ppl`) for direct comparison against GPT.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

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
    cosine_sim_dimless,
    frame_role_axes,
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

    from aro.layers import AROLayer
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
    point_pull_lr: float = 0.05
    point_push_lr: float = 0.04
    role_lr: float = 0.02
    nc_lr: float = 0.01
    nc_margin: float = 0.35
    nc_pairs: int = 256
    margin: float = 0.25
    bisector_sep: float = 0.5
    num_negatives: int = 4
    proj_eps: float = 0.1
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
class KaczmarzHyperparams:
    """Scale-normalized step size and stabilizer for `kaczmarz_channel_update`."""

    d_scale: Tensor
    lr: float
    eps: float


@dataclass(frozen=True, slots=True)
class _LayerTrace:
    """Local geometric state captured during one no-grad forward pass of an `AROLayer`."""

    x_in: Tensor
    alpha: Tensor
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
    eps: float


@dataclass(frozen=True, slots=True)
class _VocabStepData:
    """Bundled batch predictions and violating negatives for vocabulary point updates."""

    pred_pts: Tensor
    yb: Tensor
    neg_ids: Tensor
    viol_w: Tensor
    v_scale: Tensor


def linear_step_scale(step: int, cfg: GeomLearnConfig) -> float:
    """Pure algebraic linear warmup and linear decay schedule (zero `cos`)."""
    if step < cfg.warmup_steps:
        return cfg.weight_lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    denom = max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, float(step - cfg.warmup_steps) / float(denom))
    return cfg.weight_lr + progress * (cfg.min_weight_lr - cfg.weight_lr)


@torch.no_grad()
def kaczmarz_channel_update(
    weight: Tensor,
    delta: Tensor,
    inputs: Tensor,
    hp: KaczmarzHyperparams,
) -> None:
    """Apply Lean Part 13 Sim(N)-invariant Euclidean orthogonal-projection update in place.

    Updates `W <- W + lr * (sum_m <delta_m, inputs_m>_R^N) / (sum_m ||inputs_m||_F^2 / C_in + eps * M * d_scale^2)`.
    """
    work_dtype = work_float_dtype(weight.dtype)
    d_w = delta.to(work_dtype)
    v_w = inputs.to(work_dtype)
    n_samples, c_out, dim = d_w.shape
    c_in = v_w.shape[1]
    d_mat = d_w.permute(1, 0, 2).reshape(c_out, n_samples * dim)
    v_mat = v_w.permute(1, 0, 2).reshape(c_in, n_samples * dim)
    num = torch.matmul(d_mat, v_mat.transpose(0, 1))
    scale_w = hp.d_scale.to(work_dtype)
    den = (v_w * v_w).sum() / float(c_in) + hp.eps * float(n_samples) * (scale_w * scale_w)
    _ = weight.add_((hp.lr * safe_div(num, den)).to(weight.dtype))


@torch.no_grad()
def _trace_attn_agg(layer: AROLayer, x: Tensor, alpha: Tensor) -> Tensor:
    """Compute attention head displacement aggregation `agg` matching `MetricGapAttention`."""
    batch, seq_len, _, dim = x.shape
    attn = layer.attn
    v_flat = (
        apply_channel_matrix(attn.w_v, x - x[:, :1, :, :])
        .view(batch, seq_len, attn.n_heads, attn.head_ch, dim)
        .permute(0, 2, 1, 3, 4)
        .flatten(-2)
    )
    agg_flat = torch.matmul(alpha.to(v_flat.dtype), v_flat) - v_flat
    return (
        agg_flat.view(batch, attn.n_heads, seq_len, attn.head_ch, dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, attn.n_heads * attn.head_ch, dim)
    )


@torch.no_grad()
def _trace_one_layer(
    layer: AROLayer,
    x: Tensor,
    ref_scale: Tensor,
    frame_axes: Tensor | None,
) -> _LayerTrace:
    """Run one `AROLayer` forward without autograd and cache local geometric displacements."""
    x_mid, _, diag = layer.attn.forward_with_diagnostics(
        x, None, ref_scale=ref_scale, frame_axes=frame_axes
    )
    ffn = layer.geom_ffn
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
        alpha=diag.alpha,
        agg=_trace_attn_agg(layer, x, diag.alpha),
        vc=vc,
        g1=g1,
        g2_ratio=g2_ratio,
        z=z,
        x_out=x_mid + ffn.res_alpha_vec.to(x_mid.dtype) * apply_channel_matrix(ffn.w3, z),
    )


@torch.no_grad()
def _build_bisector_target(
    yb: Tensor,
    emb: Tensor,
    d2_hat: Tensor,
    cfg: GeomLearnConfig,
) -> tuple[Tensor, Tensor, Tensor, _StepBatchStats]:
    """Build sec. 19/23 bisector-separated target points and pure geometric step stats."""
    d2_target = d2_hat.gather(-1, yb.unsqueeze(-1))
    k_neg = min(cfg.num_negatives, emb.shape[0] - 1)
    d2_neg, neg_ids = torch.topk(
        d2_hat.scatter(-1, yb.unsqueeze(-1), float("inf")), k=k_neg, dim=-1, largest=False
    )
    viol = (d2_target + cfg.margin - d2_neg).clamp_min(0.0)
    viol_w = safe_div(viol, viol.sum(dim=-1, keepdim=True) + cfg.margin)

    e_y = emb[yb]
    sep_disp = torch.zeros_like(e_y)
    for k_idx in range(k_neg):
        wk = viol_w[(..., k_idx)].to(e_y.dtype).unsqueeze(-1).unsqueeze(-1)
        sep_disp += wk * (e_y - emb[neg_ids[(..., k_idx)]])
    t_final = e_y + cfg.bisector_sep * sep_disp

    best_wrong_d2 = d2_neg[(..., 0)]
    target_d2 = d2_target.squeeze(-1)
    stats = _StepBatchStats(
        top1_acc=float((target_d2 < best_wrong_d2).to(torch.float32).mean().item()),
        mean_target_dist=float(safe_sqrt(target_d2).mean().item()),
        mean_gap_margin=float((safe_sqrt(best_wrong_d2) - safe_sqrt(target_d2)).mean().item()),
    )
    return t_final, neg_ids, viol_w, stats


@torch.no_grad()
def _compute_pair_desired_shift(
    u_pair: Tensor,
    v_pair: tuple[Tensor, Tensor],
    d_pair: tuple[Tensor, Tensor],
    causal_future: Tensor,
) -> Tensor:
    """Compute average desired bipolar displacement `(U_{j*} - U_i)` across a twin `(+r, -r)` pair."""
    batch, seq_len, m_ch, dim = u_pair.shape
    shifts: list[Tensor] = []
    for vh, dh in zip(v_pair, d_pair, strict=True):
        scores = torch.matmul(dh, vh.transpose(-1, -2)) - (dh * vh).sum(dim=-1, keepdim=True)
        best_j = scores.masked_fill(causal_future, float("-inf")).argmax(dim=-1)
        gather_idx = best_j.unsqueeze(-1).unsqueeze(-1).expand(batch, seq_len, m_ch, dim)
        shifts.append((torch.gather(u_pair, dim=1, index=gather_idx) - u_pair).mean(dim=(0, 1)))
    return 0.5 * (shifts[0] - shifts[1])


@torch.no_grad()
def _update_bipolar_roles(
    layer: AROLayer,
    trace: _LayerTrace,
    delta_agg: Tensor,
    params: _LayerStepParams,
) -> None:
    """Update paired bipolar role axes via sec. 19 displacement alignment (zero autograd)."""
    w_roles = layer.attn.w_role_pairs
    if w_roles is None or params.frame_axes is None or params.role_lr <= 0.0:
        return
    batch, seq_len, _, dim = trace.x_in.shape
    x_rel = trace.x_in - trace.x_in[:, :1, :, :]
    attn = layer.attn
    work_dtype = work_float_dtype(x_rel.dtype)
    u_proj = apply_channel_matrix(attn.w_proj, x_rel).view(
        batch, seq_len, attn.n_metric_heads, attn.metric_head_ch, dim
    )
    v_proj = (
        apply_channel_matrix(attn.w_v, x_rel)
        .view(batch, seq_len, attn.n_heads, attn.head_ch, dim)
        .to(work_dtype)
        .flatten(-2)
    )
    d_agg = delta_agg.view(batch, seq_len, attn.n_heads, attn.head_ch, dim).to(work_dtype).flatten(-2)
    causal_future = torch.triu(
        torch.ones((seq_len, seq_len), device=x_rel.device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)
    roles_w = params.frame_axes.to(work_dtype)
    role_hp = KaczmarzHyperparams(d_scale=params.v_scale, lr=params.role_lr, eps=params.eps)

    for pair_idx in range(attn.n_metric_heads):
        desired_r = _compute_pair_desired_shift(
            u_proj[:, :, pair_idx, :, :].to(work_dtype),
            (v_proj[:, :, 2 * pair_idx], v_proj[:, :, 2 * pair_idx + 1]),
            (d_agg[:, :, 2 * pair_idx], d_agg[:, :, 2 * pair_idx + 1]),
            causal_future,
        )
        kaczmarz_channel_update(
            w_roles[pair_idx],
            (desired_r - torch.matmul(w_roles[pair_idx].to(work_dtype), roles_w)).unsqueeze(0),
            roles_w.unsqueeze(0),
            role_hp,
        )


@torch.no_grad()
def _update_ffn_weights(
    layer: AROLayer,
    trace: _LayerTrace,
    delta_cur: Tensor,
    params: _LayerStepParams,
) -> None:
    """Update `GeometricEquivariantBlock` matrices `(w3, w1, w2)` via Euclidean projection."""
    n_tok = trace.x_in.shape[0] * trace.x_in.shape[1]
    num_ch, dim = trace.x_in.shape[2], trace.x_in.shape[3]
    ffn = layer.geom_ffn
    w3_old = ffn.w3.clone()
    full_hp = KaczmarzHyperparams(d_scale=params.v_scale, lr=params.w_lr, eps=params.eps)
    half_hp = KaczmarzHyperparams(d_scale=params.v_scale, lr=0.5 * params.w_lr, eps=params.eps)
    kaczmarz_channel_update(
        ffn.w3,
        delta_cur.reshape(n_tok, num_ch, dim),
        (float(ffn.res_alpha_vec.item()) * trace.z).reshape(n_tok, ffn.hid_ch, dim),
        full_hp,
    )
    delta_z = apply_channel_matrix(w3_old.transpose(0, 1), delta_cur)
    vc_flat = trace.vc.reshape(n_tok, num_ch, dim)
    kaczmarz_channel_update(
        ffn.w1, (trace.g1.to(delta_z.dtype) * delta_z).reshape(n_tok, ffn.hid_ch, dim), vc_flat, half_hp
    )
    kaczmarz_channel_update(
        ffn.w2,
        (trace.g2_ratio.to(delta_z.dtype) * delta_z).reshape(n_tok, ffn.hid_ch, dim),
        vc_flat,
        half_hp,
    )


@torch.no_grad()
def _update_attn_weights(
    layer: AROLayer,
    trace: _LayerTrace,
    delta_cur: Tensor,
    params: _LayerStepParams,
) -> None:
    """Update `MetricGapAttention` matrices `(w_out, w_v, w_role_pairs)` via Euclidean projection."""
    n_tok = trace.x_in.shape[0] * trace.x_in.shape[1]
    num_ch, dim = trace.x_in.shape[2], trace.x_in.shape[3]
    attn = layer.attn
    w_out_old = attn.w_out.clone()
    full_hp = KaczmarzHyperparams(d_scale=params.v_scale, lr=params.w_lr, eps=params.eps)
    half_hp = KaczmarzHyperparams(d_scale=params.v_scale, lr=0.5 * params.w_lr, eps=params.eps)
    kaczmarz_channel_update(
        attn.w_out,
        delta_cur.reshape(n_tok, num_ch, dim),
        (float(attn.res_alpha_vec.item()) * trace.agg).reshape(
            n_tok, attn.n_heads * attn.head_ch, dim
        ),
        full_hp,
    )
    delta_agg = apply_channel_matrix(w_out_old.transpose(0, 1), delta_cur)
    x_rel_flat = (trace.x_in - trace.x_in[:, :1, :, :]).flatten(-2)
    for head_idx in range(attn.n_heads):
        h_start = head_idx * attn.head_ch
        h_end = h_start + attn.head_ch
        alpha_h = trace.alpha[:, head_idx, :, :].to(x_rel_flat.dtype)
        d_bary = (torch.matmul(alpha_h, x_rel_flat) - x_rel_flat).view(n_tok, num_ch, dim)
        kaczmarz_channel_update(
            attn.w_v[h_start:h_end],
            delta_agg[:, :, h_start:h_end, :].reshape(n_tok, attn.head_ch, dim),
            d_bary,
            half_hp,
        )
    _update_bipolar_roles(layer, trace, delta_agg, params)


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
def _accumulate_bisector_push(
    emb_old: Tensor,
    pred_flat: Tensor,
    data: _VocabStepData,
) -> Tensor:
    """Accumulate normalized sec. 19/23 bisector push vectors for violating wrong tokens."""
    vocab_size, num_ch, dim = emb_old.shape
    work_dtype = emb_old.dtype
    n_tok = int(pred_flat.shape[0])
    push_sum = torch.zeros((vocab_size, num_ch, dim), device=emb_old.device, dtype=work_dtype)
    push_w = torch.zeros((vocab_size,), device=emb_old.device, dtype=work_dtype)
    for k_idx in range(int(data.neg_ids.shape[-1])):
        n_ids = data.neg_ids[(..., k_idx)].reshape(-1)
        w_k = data.viol_w[(..., k_idx)].to(work_dtype).reshape(-1)
        _ = push_sum.index_add_(0, n_ids, w_k.view(n_tok, 1, 1) * (emb_old[n_ids] - pred_flat))
        _ = push_w.index_add_(0, n_ids, w_k)
    return safe_div(push_sum, push_w.view(vocab_size, 1, 1) + 1.0)


@torch.no_grad()
def _update_vocabulary_points(
    emb: Tensor,
    data: _VocabStepData,
    cfg: GeomLearnConfig,
    lr_scale: float,
    generator: torch.Generator,
) -> None:
    """Update vocabulary points via sec. 19 midpoint pull, sec. 23 bisector push, and sec. 17 NC."""
    vocab_size, num_ch, dim = emb.shape
    work_dtype = work_float_dtype(emb.dtype)
    emb_old = emb.to(work_dtype).clone()
    pred_flat = data.pred_pts.to(work_dtype).reshape(-1, num_ch, dim)
    y_flat = data.yb.reshape(-1)

    # 1. sec. 19 Midpoint contraction: E[y] <- (1 - eta) E[y] + eta * mean(pred_pts for y)
    pull_sum = torch.zeros((vocab_size, num_ch, dim), device=emb.device, dtype=work_dtype)
    pull_cnt = torch.zeros((vocab_size,), device=emb.device, dtype=work_dtype)
    _ = pull_sum.index_add_(0, y_flat, pred_flat)
    _ = pull_cnt.index_add_(
        0, y_flat, torch.ones((int(y_flat.shape[0]),), device=emb.device, dtype=work_dtype)
    )
    pull_eta = cfg.point_pull_lr * lr_scale
    emb_new = torch.where(
        (pull_cnt > 0.0).view(vocab_size, 1, 1),
        (1.0 - pull_eta) * emb_old + pull_eta * safe_div(pull_sum, pull_cnt.view(vocab_size, 1, 1)),
        emb_old,
    )

    # 2. sec. 19/23 Bisector extension: push violating wrong points away from pred_pts
    emb_new += (cfg.point_push_lr * lr_scale) * _accumulate_bisector_push(emb_old, pred_flat, data)

    # 3. sec. 17 Non-Coincidence guard on sampled distinct vocabulary pairs
    _apply_nc_guard(emb_new, data.v_scale, cfg, lr_scale, generator)
    _ = emb.copy_(emb_new.to(emb.dtype))


@torch.no_grad()
def probe_readout_gamma(
    model: AROLanguageModel,
    d2_hat: Tensor,
    yb: Tensor,
    cfg: GeomLearnConfig,
) -> None:
    """Tune `log_gamma` via 2-point sec. 19 finite probe on pure algebraic Brier error (zero `log`)."""
    flat_d2 = d2_hat.reshape(-1, d2_hat.shape[-1])[:256]
    flat_y = yb.reshape(-1)[:256]
    raw_cur = float(model.log_gamma.item())
    power_log2 = model.cfg.readout_log2_power

    def _brier(raw_val: float) -> float:
        gamma = alg_positive(torch.tensor(raw_val, device=flat_d2.device, dtype=flat_d2.dtype))
        probs = alg_gap_weights(flat_d2, gamma, log2_power=power_log2)
        p_true = probs.gather(-1, flat_y.unsqueeze(-1)).squeeze(-1)
        return float(((probs * probs).sum(dim=-1) - 2.0 * p_true + 1.0).mean().item())

    err_hi = _brier(raw_cur + cfg.gamma_probe_delta)
    err_lo = _brier(raw_cur - cfg.gamma_probe_delta)
    if err_hi < err_lo:
        _ = model.log_gamma.fill_(raw_cur + cfg.gamma_probe_step)
    elif err_lo < err_hi:
        _ = model.log_gamma.fill_(raw_cur - cfg.gamma_probe_step)


@torch.no_grad()
def _forward_trace_stack(
    model: AROLanguageModel,
    xb: Tensor,
    v_scale: Tensor,
    roles: Tensor | None,
) -> tuple[list[_LayerTrace], Tensor, Tensor, Tensor]:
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
    return traces, x, rel_out, pred_pts


@torch.no_grad()
def _update_stack_weights(
    model: AROLanguageModel,
    traces: list[_LayerTrace],
    readout_tensors: tuple[Tensor, Tensor, Tensor, Tensor],
    layer_params: _LayerStepParams,
) -> None:
    """Update readout `w_loc` and every `AROLayer` top-to-bottom via Euclidean projection."""
    x_last, rel_out, pred_pts, t_final = readout_tensors
    n_tok = pred_pts.shape[0] * pred_pts.shape[1]
    w_loc_old = model.readout.w_loc.clone()
    delta_out = t_final - pred_pts
    kaczmarz_channel_update(
        model.readout.w_loc,
        delta_out.reshape(n_tok, pred_pts.shape[2], pred_pts.shape[3]),
        rel_out.reshape(n_tok, pred_pts.shape[2], pred_pts.shape[3]),
        KaczmarzHyperparams(d_scale=layer_params.v_scale, lr=layer_params.w_lr, eps=layer_params.eps),
    )
    delta_cur = 0.5 * apply_channel_matrix(w_loc_old.transpose(0, 1), delta_out) + 0.5 * (
        t_final - x_last
    )
    for layer, trace in zip(reversed(model.aro_layers), reversed(traces), strict=True):
        _update_ffn_weights(layer, trace, delta_cur, layer_params)
        _update_attn_weights(layer, trace, delta_cur, layer_params)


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
    traces, x_last, rel_out, pred_pts = _forward_trace_stack(model, xb, frame.vocab_scale, roles)
    d2_hat = model.normalized_vocab_dist_sq(pred_pts, model.token_emb, frame.vocab_scale)
    t_final, neg_ids, viol_w, stats = _build_bisector_target(yb, model.token_emb, d2_hat, cfg)

    w_lr = linear_step_scale(step, cfg)
    lr_scale = w_lr / max(1e-8, cfg.weight_lr)
    _update_stack_weights(
        model,
        traces,
        (x_last, rel_out, pred_pts, t_final),
        _LayerStepParams(
            frame_axes=roles,
            v_scale=frame.vocab_scale,
            w_lr=w_lr,
            role_lr=cfg.role_lr * lr_scale,
            eps=cfg.proj_eps,
        ),
    )
    _update_vocabulary_points(
        model.token_emb,
        _VocabStepData(
            pred_pts=pred_pts, yb=yb, neg_ids=neg_ids, viol_w=viol_w, v_scale=frame.vocab_scale
        ),
        cfg,
        lr_scale,
        generator,
    )
    probe_readout_gamma(model, d2_hat, yb, cfg)
    return stats


@torch.no_grad()
def _eval_one_batch(model: AROLanguageModel, xb: Tensor, yb: Tensor) -> tuple[float, ...]:
    """Compute `(acc, dist, gap, brier, nc, scale, ro_nll)` for one validation batch."""
    ws = model.forward_with_workspace(xb)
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


def _save_geom_checkpoint(
    model: AROLanguageModel,
    summary: GeomTrainSummary,
    cfg: GeomLearnConfig,
) -> None:
    cfg.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "model_kind": "aro",
        "model_cfg": asdict(model.cfg),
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


def train_pure_geometric(
    model: AROLanguageModel,
    cfg: GeomLearnConfig,
    prompts: list[str] | None = None,
) -> GeomTrainSummary:
    """Train `AROLanguageModel` end-to-end with zero autograd, zero AdamW, and zero log loss."""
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
