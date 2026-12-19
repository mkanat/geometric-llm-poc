"""Durable strict-IEEE FP32/FP64 heavy scaling & Stage 3 evaluation library (CPU + Modal L40S).

Consolidates our canonical measurement instruments under version control and 100% branch coverage:
  - Token-weighted paired document-level bootstrap 95% CIs (`paired_doc_bootstrap_ci`).
  - Distribution summaries (`mean`, `median`, `p90`, `p95`, `max`, `worst_decile_mean`) for heavy-tail
    OOD domains like 99-book PG-19 (`summarize_distribution`).
  - Genuine rolling-128 (`L=128` sliding window on identical final 32 target tokens) vs. intact
    `512/1024` and corrupted oldest-half `1024` extrapolation (`evaluate_rolling_long_context`).
  - Complete scale-normalized geometric observables (all 13 observables from `SCALING.md`, including
    `time_ruler_coeffs`, `witness_blend_alpha`, and `readout_gamma`) + qualitative nearest-neighbor
    clusters and greedy prompt completions (`evaluate_full_observables`, `evaluate_qualitative_obs`).
  - Stage 3 recursive evaluator separating oracle-depth (`H = P`) from autonomous-depth (`J5` halting),
    endpoint vs. final accuracy, write-gate calibration across prose / answerable / unanswerable
    prompts, causal donor swaps, and official bAbI QA1-3 (`evaluate_stage3_batch`).
  - Ephemeral cost-guarded Modal `L40S` batch wrappers (`run_modal_heavy_eval`,
    `run_modal_stage3_eval`) on dedicated `aro-eval` app for clean billing separation.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import modal
import numpy as np
import torch
from tokenizers import Tokenizer

from aro.cli import load_lm_checkpoint
from aro.data.babi_eval import (
    evaluate_babi_examples,
    load_babi_file,
    sample_stratified_babi,
)
from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.data.deep_reasoning_background import extract_val_documents
from aro.data.scaling_corpus import compute_bpb, verify_corpus_manifest
from aro.geometry import alg_positive, safe_div, work_float_dtype
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, to_lm_log_probs
from aro.nn_utils import configure_highest_precision, resolve_device
from aro.recursive_mediator import RecursiveRunOptions
from aro.telemetry import uncapped_ppl
from aro.train.deep_reasoning_interventions import (
    InterventionSpec,
    NoScorableGroupsError,
    clone_model_with_overrides,
    run_causal_donor_interventions,
)
from aro.train.deep_reasoning_metrics import (
    ExampleScore,
    aggregate_suite_metrics,
    compute_depth_interaction,
    paired_bootstrap_diff,
)
from aro.train.eval_scaling import (
    evaluate_suite_batched_fast,
    load_scaling_checkpoint,
    measure_geometric_observables,
)
from aro.train.modal_train import (
    DATA_VOLUME_NAME,
    DEFAULT_CPU_CORES,
    DEFAULT_MEMORY_GIB,
    DEFAULT_MODAL_GPU,
    REMOTE_DATA_MOUNT,
    REMOTE_RUNS_MOUNT,
    RUNS_VOLUME_NAME,
    build_modal_image,
)
from aro.train.train_lm import load_token_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from aro.data.babi_eval import BabiExample
    from aro.data.deep_reasoning import DeepReasoningSuite
    from aro.data.deep_reasoning_oracle import RenderedExample
    from aro.data.deep_reasoning_templates import PoolSplit
    from aro.models.baselines import StandardGPTBaseline
    from aro.train.deep_reasoning_metrics import SuiteMetrics

eval_app = modal.App("aro-eval")
_eval_image = build_modal_image()
_data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True, version=2)
_runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True, version=2)

_UNANSWERABLE_PROMPTS: tuple[str, ...] = (
    "The coat was red. The ring was blue. What color was the lamp? It was",
    "Lily carried the stone. Tom carried the shell. What did Ben carry? The",
    "The shoe was in the jar. The spoon was in the pan. Where was the clock? In the",
    "Anna was in the park. Max was in the garden. Where was Sam? In the",
    "The dog chased the cat. The bear helped the fox. The wolf saw who? The",
    "The plate was green. The bell was yellow. What color was the sock? It was",
    "Lucy carried the dress. Jack carried the shirt. Who carried the flower?",
    "The leaf was in the barn. The stick was in the tent. Where was the star? In the",
)

_QUAL_PROMPTS: tuple[tuple[str, str], ...] = (
    ("edu_science", "The Earth orbits the Sun once every"),
    (
        "reasoning_copy",
        "Maria carried the bronze key to the library. Later, Maria opened the door with the",
    ),
)

_NN_PROBE_WORDS: tuple[str, ...] = (" water", " king", " blue", " because")


def _np_floats(arr: np.ndarray) -> list[float]:
    return cast("list[float]", arr.tolist())


def _tensor_floats(t: Tensor) -> list[float]:
    flat = t.detach().cpu().reshape(-1)
    return [float(flat[i].item()) for i in range(int(flat.numel()))]


def _tensor_ints(t: Tensor) -> list[int]:
    flat = t.detach().cpu().reshape(-1)
    return [int(flat[i].item()) for i in range(int(flat.numel()))]


def _tensor_bools(t: Tensor) -> list[bool]:
    flat = t.detach().cpu().reshape(-1)
    return [bool(flat[i].item()) for i in range(int(flat.numel()))]


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    """Compute distribution summary (`mean`, `median`, `p90`, `p95`, `max`, `worst_decile_mean`)."""
    if not values:
        raise ValueError("values must be non-empty")
    arr = np.asarray(values, dtype=np.float64)
    n_dec = max(1, len(arr) // 10)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "worst_decile_mean": float(np.sort(arr)[-n_dec:].mean()),
    }


def paired_doc_bootstrap_ci(
    docs_a: Sequence[Sequence[float]],
    docs_b: Sequence[Sequence[float]],
    *,
    num_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute token-weighted paired document-level 95% bootstrap CI for `mean(A) - mean(B)`."""
    if not docs_a or len(docs_a) != len(docs_b):
        raise ValueError("docs_a and docs_b must be non-empty and equal length")
    cnts = np.array([row[0] for row in docs_a], dtype=np.float64)
    sa = np.array([row[1] for row in docs_a], dtype=np.float64)
    sb = np.array([row[1] for row in docs_b], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(docs_a), size=(num_resamples, len(docs_a)))
    diffs = (sa[idx].sum(axis=1) - sb[idx].sum(axis=1)) / cnts[idx].sum(axis=1)
    return {
        "diff_nll": float((sa.sum() - sb.sum()) / cnts.sum()),
        "ci95_lo": float(np.percentile(diffs, 2.5)),
        "ci95_hi": float(np.percentile(diffs, 97.5)),
    }


def build_eval_session(
    model: AROLanguageModel | StandardGPTBaseline,
    *,
    compile_backbone: bool,
    disable_witness: bool = False,
) -> StaticInferenceSession | None:
    """Create a `StaticInferenceSession` for flat `AROLanguageModel`, optionally compiled."""
    if not isinstance(model, AROLanguageModel) or not model.supports_static_session:
        return None
    session = StaticInferenceSession(model, disable_witness=disable_witness)
    if compile_backbone:
        session.compile_backbone_for_eval()
    return session


def _model_log_probs(model: AROLanguageModel | StandardGPTBaseline, xb: Tensor) -> Tensor:
    if isinstance(model, AROLanguageModel):
        return to_lm_log_probs(model.forward(xb), already_log_probs=model.outputs_log_probs)
    logits = model.forward(xb)
    return torch.log_softmax(logits.to(work_float_dtype(logits.dtype)), dim=-1)


def _model_tail_log_probs(
    model: AROLanguageModel | StandardGPTBaseline,
    xb: Tensor,
    *,
    n_tail: int,
    session: StaticInferenceSession | None,
) -> Tensor:
    if session is not None:
        return session.forward_tail_log_probs(xb, n_tail=n_tail)
    return _model_log_probs(model, xb)[:, -n_tail:, :]


def _eval_rolling_baseline(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[Sequence[int]],
    device: torch.device,
    base_and_win: tuple[int, int],
    session: StaticInferenceSession | None = None,
) -> np.ndarray:
    base_len, target_window = base_and_win
    max_seq = len(docs[0])
    doc_losses: list[Tensor] = []
    for doc in docs:
        xb_r = torch.tensor(
            [doc[t - base_len : t] for t in range(max_seq - target_window, max_seq)],
            dtype=torch.long,
            device=device,
        )
        yb_r = torch.tensor(
            [doc[t] for t in range(max_seq - target_window, max_seq)],
            dtype=torch.long,
            device=device,
        )
        lp_r = _model_tail_log_probs(model, xb_r, n_tail=1, session=session)[:, 0, :]
        doc_losses.append(-lp_r.gather(dim=-1, index=yb_r.unsqueeze(-1)).squeeze(-1).mean())
    return torch.stack(doc_losses).to(dtype=torch.float64).cpu().numpy()


def _eval_intact_and_corrupt(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[Sequence[int]],
    device: torch.device,
    base_and_win: tuple[int, int],
    session: StaticInferenceSession | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base_len, target_window = base_and_win
    max_seq = len(docs[0])
    n_docs = len(docs)
    half_len = max(base_len, (max_seq - 1) // 2)
    half_chunks: list[Tensor] = []
    full_chunks: list[Tensor] = []
    cor_chunks: list[Tensor] = []
    for b0 in range(0, n_docs, 8):
        b1 = min(n_docs, b0 + 8)
        seqs = (
            (
                half_chunks,
                torch.tensor(
                    [docs[i][max_seq - (half_len + 1) : max_seq] for i in range(b0, b1)],
                    dtype=torch.long,
                    device=device,
                ),
            ),
            (
                full_chunks,
                torch.tensor(
                    [docs[i][:max_seq] for i in range(b0, b1)], dtype=torch.long, device=device
                ),
            ),
            (
                cor_chunks,
                torch.tensor(
                    [
                        [*docs[(i + 1) % n_docs][:half_len], *docs[i][half_len:max_seq]]
                        for i in range(b0, b1)
                    ],
                    dtype=torch.long,
                    device=device,
                ),
            ),
        )
        for chunks, seq_t in seqs:
            lp = _model_tail_log_probs(
                model, seq_t[:, :-1], n_tail=target_window, session=session
            )
            tgt = seq_t[:, -target_window:]
            chunks.append(-lp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).mean(dim=-1))
    return (
        torch.cat(half_chunks).to(dtype=torch.float64).cpu().numpy(),
        torch.cat(full_chunks).to(dtype=torch.float64).cpu().numpy(),
        torch.cat(cor_chunks).to(dtype=torch.float64).cpu().numpy(),
    )


@torch.no_grad()
def evaluate_rolling_long_context(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[Sequence[int]],
    device: torch.device,
    *,
    base_and_win: tuple[int, int] = (128, 32),
    local_ctrl: bool = False,
) -> dict[str, object]:
    """Evaluate genuine rolling-`base_len` vs. intact half/full & corrupted oldest-half context."""
    if not docs:
        raise ValueError("docs must be non-empty")
    session = build_eval_session(model, compile_backbone=device.type == "cuda")
    roll = _eval_rolling_baseline(model, docs, device, base_and_win, session)
    if local_ctrl:
        nll_half, nll_full, cor_full = roll.copy(), roll.copy(), roll.copy()
    else:
        nll_half, nll_full, cor_full = _eval_intact_and_corrupt(
            model, docs, device, base_and_win, session
        )

    n_docs = len(docs)
    idx = np.random.default_rng(42).integers(0, n_docs, size=(2000, n_docs))
    gc = roll - nll_full
    gd = cor_full - nll_full
    gc_means = gc[idx].mean(axis=1)
    gd_means = gd[idx].mean(axis=1)
    roll_list = _np_floats(roll)
    full_list = _np_floats(nll_full)
    return {
        "num_docs": n_docs,
        "context_len": len(docs[0]) - 1,
        "rolling_nll": float(roll.mean()),
        "intact_half_nll": float(nll_half.mean()),
        "intact_full_nll": float(nll_full.mean()),
        "corrupt_full_nll": float(cor_full.mean()),
        "rolling_dist": summarize_distribution(roll_list),
        "intact_full_dist": summarize_distribution(full_list),
        "g_context": float(gc.mean()),
        "g_context_ci95": [float(np.percentile(gc_means, 2.5)), float(np.percentile(gc_means, 97.5))],
        "g_context_wins": int((gc > 0).sum()),
        "g_distant": float(gd.mean()),
        "g_distant_ci95": [float(np.percentile(gd_means, 2.5)), float(np.percentile(gd_means, 97.5))],
        "g_distant_pos": int((gd > 0).sum()),
        "per_doc_rolling": roll_list,
        "per_doc_full": full_list,
        "per_doc_corrupt": _np_floats(cor_full),
    }


def _parameter_rms_norms(model: AROLanguageModel | StandardGPTBaseline) -> dict[str, float]:
    wd = work_float_dtype(model.token_emb.dtype)
    emb_rms = float(torch.sqrt((model.token_emb.detach().to(wd) ** 2).mean()).item())
    body_sq = 0.0
    body_n = 0
    for name, p in model.named_parameters():
        if name == "token_emb":
            continue
        body_sq += float((p.detach().to(wd) ** 2).sum().item())
        body_n += p.numel()
    return {"emb_rms": emb_rms, "body_rms": math.sqrt(body_sq / float(max(1, body_n)))}


def _vocab_hubness_metrics(token_emb: Tensor) -> dict[str, float]:
    """Measure 1-NN hub concentration, unique-NN ratio, and reciprocal top-5 NN rate on `C x N`."""
    wd = work_float_dtype(token_emb.dtype)
    flat = token_emb.detach().to(wd).reshape(token_emb.shape[0], -1)
    v_size = int(flat.shape[0])
    lo = min(64, max(0, v_size - 2))
    n_probe = min(256, v_size - lo)
    probes = torch.linspace(lo, v_size - 1, steps=n_probe, dtype=torch.long, device=flat.device)
    d2 = torch.cdist(flat[probes], flat, p=2.0).square()
    d2[(torch.arange(n_probe, device=flat.device), probes)] = float("inf")
    nn1 = d2.argmin(dim=-1)
    counts = torch.bincount(nn1, minlength=v_size)
    # Reciprocal top-5 check: does each probe appear in its 1-NN's top-5 nearest neighbors?
    d2_rev = torch.cdist(flat[nn1], flat, p=2.0).square()
    d2_rev[(torch.arange(n_probe, device=flat.device), nn1)] = float("inf")
    k_rev = min(5, v_size - 1)
    top_rev = d2_rev.topk(k=k_rev, dim=-1, largest=False).indices
    recip = (top_rev == probes.unsqueeze(-1)).any(dim=-1).to(wd).mean()
    return {
        "vocab_hubness_top1_max_share": float(counts.max().item()) / float(n_probe),
        "vocab_unique_nn_ratio": float((counts > 0).sum().item()) / float(n_probe),
        "vocab_reciprocal_nn_rate": float(recip.item()),
    }


@torch.no_grad()
def evaluate_full_observables(
    model: AROLanguageModel | StandardGPTBaseline,
    dev_data: Tensor,
    device: torch.device,
    *,
    seq_len: int = 128,
) -> dict[str, object] | None:
    """Compute all scale-normalized geometric observables plus learned witness/readout scalars."""
    geom_x = torch.stack([dev_data[i * seq_len : (i + 1) * seq_len] for i in range(4)], dim=0).to(
        dtype=torch.long, device=device
    )
    geom_y = torch.stack(
        [dev_data[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(4)], dim=0
    ).to(dtype=torch.long, device=device)
    gm = measure_geometric_observables(model, geom_x, geom_y)
    if gm is None or not isinstance(model, AROLanguageModel):
        return None
    wd = work_float_dtype(model.token_emb.dtype)
    wb_alpha: float | None = None
    if model.witness_blend_raw is not None:
        bp = alg_positive(model.witness_blend_raw.detach().to(wd))
        wb_alpha = float(safe_div(bp, bp + 1.0).item())
    r_gamma = (
        float(alg_positive(model.log_gamma.detach().to(wd)).item())
        if model.cfg.readout_mode in {"alg_gap", "alg_exp"}
        else float(torch.exp(model.log_gamma.detach().to(wd).clamp(-2.0, 4.5)).item())
    )
    return {
        "vocab_rms_scale": gm.vocab_rms_scale,
        "vocab_dist_cv": gm.vocab_dist_cv,
        "spatial_effective_dim": gm.spatial_effective_dim,
        "d_eff_over_n": gm.spatial_effective_dim / float(model.cfg.spatial_dim),
        "spatial_eigenvalues": list(gm.spatial_eigenvalues),
        "vocab_nn_sep_ratio": gm.vocab_nn_sep_ratio,
        "correct_vs_foil_d2_gap": gm.correct_vs_foil_d2_gap,
        "head_attn_entropy_per_layer": list(gm.head_attn_entropy_per_layer),
        "head_weighted_dist_per_layer": list(gm.head_weighted_dist_per_layer),
        "time_ruler_coeffs": list(gm.time_ruler_coeffs),
        "layer_rel_displacement": list(gm.layer_rel_displacement),
        "witness_blend_alpha": wb_alpha,
        "readout_gamma": r_gamma,
        "sim_invariance_error": gm.sim_invariance_error,
        **_vocab_hubness_metrics(model.token_emb),
    }


def _aggregate_doc_losses(
    per_tok_nll: list[float], per_tok_eod: list[bool]
) -> list[list[float]]:
    docs_arr: list[list[float]] = []
    cn = 0
    cs = 0.0
    for v, is_e in zip(per_tok_nll, per_tok_eod, strict=True):
        cn += 1
        cs += v
        if is_e:
            docs_arr.append([float(cn), cs])
            cn = 0
            cs = 0.0
    if cn > 0:
        docs_arr.append([float(cn), cs])
    return docs_arr


def _score_panel_chunk(
    model: AROLanguageModel | StandardGPTBaseline,
    xb: Tensor,
    yb: Tensor,
    ctx: _HeavyEvalContext,
) -> tuple[tuple[float, float, float, float, float], list[float], list[bool]]:
    lps = _model_log_probs(model, xb)
    yb_f = yb.reshape(-1)
    nll_t = -lps.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1).reshape(-1)
    is_f = ctx.top256_dev[yb_f]
    chunk_stats = (
        float((lps.argmax(dim=-1).reshape(-1) == yb_f).sum().item()),
        float(nll_t[is_f].sum().item()),
        float(is_f.sum().item()),
        float(nll_t[~is_f].sum().item()),
        float((~is_f).sum().item()),
    )
    return chunk_stats, _tensor_floats(nll_t), _tensor_bools(yb_f == ctx.eod_id)


def _panel_xy_chunks(dev_data: Tensor, seq_len: int, n_targets: int) -> list[tuple[Tensor, Tensor]]:
    n_win = n_targets // seq_len
    chunks: list[tuple[Tensor, Tensor]] = [
        (
            torch.stack([dev_data[i * seq_len : (i + 1) * seq_len] for i in range(w0, min(n_win, w0 + 32))], dim=0),
            torch.stack(
                [dev_data[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(w0, min(n_win, w0 + 32))],
                dim=0,
            ),
        )
        for w0 in range(0, n_win, 32)
    ]
    tail = n_targets - n_win * seq_len
    if tail > 0:
        off = n_win * seq_len
        chunks.append((dev_data[off : off + tail].unsqueeze(0), dev_data[off + 1 : off + 1 + tail].unsqueeze(0)))
    return chunks


@torch.no_grad()
def _score_dev_panel(
    model: AROLanguageModel | StandardGPTBaseline,
    ctx: _HeavyEvalContext,
) -> dict[str, object]:
    n_targets = min(ctx.cfg.num_lm_targets, int(ctx.dev_data.numel()) - 1)
    per_tok_nll: list[float] = []
    per_tok_eod: list[bool] = []
    stats = [0.0, 0.0, 0.0, 0.0, 0.0]  # hits, f_sum, f_cnt, r_sum, r_cnt
    for xb_cpu, yb_cpu in _panel_xy_chunks(ctx.dev_data, ctx.cfg.seq_len, n_targets):
        cs, nlls, eods = _score_panel_chunk(
            model, xb_cpu.to(dtype=torch.long, device=ctx.dev), yb_cpu.to(dtype=torch.long, device=ctx.dev), ctx
        )
        for k in range(5):
            stats[k] += cs[k]
        per_tok_nll.extend(nlls)
        per_tok_eod.extend(eods)
    mean_nll = float(sum(per_tok_nll)) / float(len(per_tok_nll))
    return {
        "scored_targets": len(per_tok_nll),
        "dev_nll": mean_nll,
        "dev_bpb": compute_bpb(mean_nll, ctx.split_toks, ctx.split_bytes),
        "dev_bpb_kind": "split_ratio_estimate",
        "dev_ppl": uncapped_ppl(mean_nll),
        "dev_top1_acc": stats[0] / float(len(per_tok_nll)),
        "dev_freq_nll": stats[1] / max(1.0, stats[2]),
        "dev_rare_nll": stats[3] / max(1.0, stats[4]),
        "docs": _aggregate_doc_losses(per_tok_nll, per_tok_eod),
    }


@torch.no_grad()
def evaluate_qualitative_obs(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    suites: Sequence[tuple[str, DeepReasoningSuite]],
    babi_tasks: dict[str, tuple[BabiExample, ...]],
    device: torch.device,
) -> dict[str, object]:
    """Run compact zero-shot reasoning, bAbI, greedy completions, and vocabulary neighbor probes."""
    r_out: dict[str, object] = {}
    for sname, sobj in suites:
        res_map = evaluate_suite_batched_fast(model, tokenizer, sobj, batch_size=16)
        m = next(iter(res_map.values()))
        r_out[sname] = {
            "question_acc": m.question_acc,
            "all4_acc": m.all_four_acc,
            "mean_margin": m.mean_margin,
        }
    b_out: dict[str, object] = {}
    for tname, exs in babi_tasks.items():
        brep = evaluate_babi_examples(model, tokenizer, exs, checkpoint_label="obs")
        b_out[tname] = {"acc": brep.full_test_acc, "q_only": brep.question_only_acc}
    samples: dict[str, str] = {}
    for p_lbl, p_txt in _QUAL_PROMPTS:
        p_ids = torch.tensor([tokenizer.encode(p_txt).ids], dtype=torch.long, device=device)
        gen_ids = model.generate(p_ids, max_new_tokens=16, temperature=0.0, top_k=1)
        samples[p_lbl] = tokenizer.decode(_tensor_ints(gen_ids[0]))
    nn_words: dict[str, list[tuple[str, float]]] = {}
    if isinstance(model, AROLanguageModel):
        for probe_w in _NN_PROBE_WORDS:
            wids = tokenizer.encode(probe_w).ids
            if len(wids) == 1:
                nns = model.nearest_tokens(model.token_emb[wids[0]], top_k=5)
                nn_words[probe_w.strip()] = [(tokenizer.decode([tid]), round(d, 3)) for tid, d in nns]
    return {
        "zero_shot_reasoning": r_out,
        "zero_shot_babi": b_out,
        "greedy_samples": samples,
        "vocab_nearest_neighbors": nn_words,
    }


def _load_long_docs(path: Path, min_len: int, max_docs: int) -> list[list[int]]:
    if not path.exists():
        return []
    raw = cast("list[dict[str, object]]", json.loads(path.read_text(encoding="utf-8")))
    docs = [
        cast("list[int]", d["token_ids"])[:min_len]
        for d in raw
        if len(cast("list[int]", d["token_ids"])) >= min_len
    ]
    return docs[:max_docs] if max_docs > 0 else docs


def _load_babi_tasks(
    data_root: Path,
    tok: Tokenizer,
    babi_count: int,
    *,
    strict_official: bool = False,
) -> dict[str, tuple[BabiExample, ...]]:
    if babi_count < 0:
        return {}
    babi_dir = data_root / "scaling_v1/babi"
    babi_tasks: dict[str, tuple[BabiExample, ...]] = {}
    for tname, fname in (
        ("qa1", "qa1_single-supporting-fact_test.txt"),
        ("qa2", "qa2_two-supporting-facts_test.txt"),
        ("qa3", "qa3_three-supporting-facts_test.txt"),
    ):
        fp = babi_dir / fname
        if fp.exists():
            all_ex = load_babi_file(fp, tname, tok)
            babi_tasks[tname] = (
                all_ex if babi_count <= 0 else sample_stratified_babi(all_ex, babi_count, seed=42)
            )
    if strict_official and (
        set(babi_tasks) != {"qa1", "qa2", "qa3"} or any(len(v) != 1000 for v in babi_tasks.values())
    ):
        counts = {k: len(v) for k, v in babi_tasks.items()}
        raise ValueError(f"Expected official 1000-example bAbI qa1/qa2/qa3, got {counts}")
    return babi_tasks


def _build_obs_assets(
    data_root: Path,
    tok: Tokenizer | None,
    *,
    num_groups: int,
    babi_count: int,
) -> tuple[list[tuple[str, DeepReasoningSuite]], dict[str, tuple[BabiExample, ...]]]:
    if tok is None:
        return [], {}
    suites = [
        (sname, build_deep_reasoning_suite(cfg, tok))
        for sname, cfg in (
            ("A_lex", DeepSuiteConfig("atomic", "lexical_transfer", "dev", num_groups, 1, 2, seed=42)),
            ("A_tmpl", DeepSuiteConfig("atomic", "template_transfer", "dev", num_groups, 1, 2, seed=43)),
            ("C_p2_tmpl", DeepSuiteConfig("compositional_joins", "template_transfer", "dev", num_groups, 2, 2, seed=44)),
            ("E_d2_tmpl", DeepSuiteConfig("recursive_syntax", "template_transfer", "dev", num_groups, 2, 2, seed=45)),
        )
    ]
    return suites, _load_babi_tasks(data_root, tok, babi_count)


@dataclass(frozen=True, slots=True)
class HeavyEvalConfig:
    """Configuration for `evaluate_heavy_batch` (CPU or CUDA, strict IEEE fp32/fp64)."""

    corpus_subdir: str = "scaling_v1/fineweb_edu_500m"
    tokenizer_relpath: str = "scaling_v1/tokenizer_v2_lossless_4096.json"
    split_name: str = "dev"
    num_lm_targets: int = 131_072
    seq_len: int = 128
    long_doc_len: int = 1025
    long_doc_max: int = 128
    long_target_window: int = 32
    obs_groups: int = 16
    obs_babi_count: int = 24

    @staticmethod
    def from_payload(raw: dict[str, object]) -> HeavyEvalConfig:
        """Construct a typed `HeavyEvalConfig` from a JSON dictionary."""
        return HeavyEvalConfig(
            corpus_subdir=str(raw.get("corpus_subdir", "scaling_v1/fineweb_edu_500m")),
            tokenizer_relpath=str(
                raw.get("tokenizer_relpath", "scaling_v1/tokenizer_v2_lossless_4096.json")
            ),
            split_name=str(raw.get("split_name", "dev")),
            num_lm_targets=int(str(raw.get("num_lm_targets", 131_072))),
            seq_len=int(str(raw.get("seq_len", 128))),
            long_doc_len=int(str(raw.get("long_doc_len", 1025))),
            long_doc_max=int(str(raw.get("long_doc_max", 128))),
            long_target_window=int(str(raw.get("long_target_window", 32))),
            obs_groups=int(str(raw.get("obs_groups", 16))),
            obs_babi_count=int(str(raw.get("obs_babi_count", 24))),
        )


@dataclass(slots=True)
class _HeavyEvalContext:
    cfg: HeavyEvalConfig
    dev: torch.device
    dev_data: Tensor
    eod_id: int
    split_toks: int
    split_bytes: int
    top256_dev: Tensor
    long_docs: list[list[int]]
    pg19_docs: list[list[int]]
    tok: Tokenizer | None
    obs_suites: list[tuple[str, DeepReasoningSuite]]
    obs_babi: dict[str, tuple[BabiExample, ...]]


def _prepare_heavy_context(
    jobs: Sequence[dict[str, object]],
    data_root: Path,
    cfg: HeavyEvalConfig,
    device: str,
) -> _HeavyEvalContext:
    configure_highest_precision()
    dev = resolve_device(device)
    corpus_dir = data_root / cfg.corpus_subdir
    manifest = verify_corpus_manifest(corpus_dir, verify_train=False)
    split_stats = manifest.final if cfg.split_name == "final" else manifest.dev
    dev_data = load_token_tensor(corpus_dir / split_stats.filename)
    bucket_src = (
        load_token_tensor(corpus_dir / manifest.dev.filename)
        if cfg.split_name == "final"
        else dev_data
    )
    bucket_slice = bucket_src[: min(cfg.num_lm_targets, int(bucket_src.numel()))].to(torch.long)
    tok_p = data_root / cfg.tokenizer_relpath
    tok = Tokenizer.from_file(str(tok_p)) if tok_p.exists() else None
    v_size = (
        tok.get_vocab_size()
        if tok is not None
        else max(int(dev_data.to(torch.long).max().item()), int(bucket_slice.max().item())) + 1
    )
    freq_counts = torch.bincount(bucket_slice, minlength=v_size)
    top256 = torch.zeros(v_size, dtype=torch.bool)
    top256[torch.topk(freq_counts, k=min(256, v_size)).indices] = True
    any_obs = any(bool(j.get("run_obs")) for j in jobs)
    obs_suites, obs_babi = (
        _build_obs_assets(data_root, tok, num_groups=cfg.obs_groups, babi_count=cfg.obs_babi_count)
        if any_obs
        else ([], {})
    )
    return _HeavyEvalContext(
        cfg=cfg,
        dev=dev,
        dev_data=dev_data,
        eod_id=manifest.eod_token_id,
        split_toks=split_stats.num_tokens,
        split_bytes=split_stats.num_utf8_bytes,
        top256_dev=top256.to(dev),
        long_docs=_load_long_docs(corpus_dir / "long_docs.json", cfg.long_doc_len, cfg.long_doc_max),
        pg19_docs=_load_long_docs(
            data_root / "scaling_v1/pg19_eval/long_docs.json", cfg.long_doc_len, 0
        ),
        tok=tok,
        obs_suites=obs_suites,
        obs_babi=obs_babi,
    )


def _eval_one_heavy_job(job: dict[str, object], ctx: _HeavyEvalContext) -> dict[str, object]:
    t0 = time.perf_counter()
    ckpt_path = Path(str(job["ckpt_path"]))
    model, _, _ = load_scaling_checkpoint(ckpt_path, device=str(ctx.dev))
    _ = model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    emb_p = model.token_emb.numel()
    entry: dict[str, object] = {
        "ckpt_path": str(ckpt_path),
        "num_params": n_params,
        "num_emb_params": emb_p,
        "num_body_params": n_params - emb_p,
        "norms": _parameter_rms_norms(model),
    }
    if bool(job.get("run_131k", True)):
        entry.update(_score_dev_panel(model, ctx))
    base_win = (ctx.cfg.seq_len, ctx.cfg.long_target_window)
    local_ctrl = bool(job.get("run_local_gpt_ctrl"))
    if bool(job.get("run_lc128")) and ctx.long_docs:
        entry["lc128"] = evaluate_rolling_long_context(
            model, ctx.long_docs, ctx.dev, base_and_win=base_win, local_ctrl=local_ctrl
        )
    if (
        bool(job.get("ablate_witness"))
        and isinstance(model, AROLanguageModel)
        and model.witness_layer is not None
        and ctx.long_docs
    ):
        orig_w = model.witness_layer
        model.witness_layer = None
        try:
            entry["lc128_witness_off"] = evaluate_rolling_long_context(
                model, ctx.long_docs, ctx.dev, base_and_win=base_win, local_ctrl=False
            )
        finally:
            model.witness_layer = orig_w
    if bool(job.get("run_pg19")) and ctx.pg19_docs:
        entry["pg19"] = evaluate_rolling_long_context(
            model, ctx.pg19_docs, ctx.dev, base_and_win=base_win, local_ctrl=local_ctrl
        )
    if bool(job.get("run_geom")):
        geom_obs = evaluate_full_observables(model, ctx.dev_data, ctx.dev, seq_len=ctx.cfg.seq_len)
        if geom_obs is not None:
            entry["geom"] = geom_obs
    if bool(job.get("run_obs")) and ctx.tok is not None:
        entry["obs"] = evaluate_qualitative_obs(model, ctx.tok, ctx.obs_suites, ctx.obs_babi, ctx.dev)
    entry["eval_elapsed_s"] = time.perf_counter() - t0
    return entry


@torch.no_grad()
def evaluate_heavy_batch(
    jobs: Sequence[dict[str, object]],
    *,
    data_root: Path,
    cfg: HeavyEvalConfig | None = None,
    device: str = "auto",
) -> dict[str, object]:
    """Evaluate a batch of scaling checkpoints in strict IEEE FP32/FP64 with full observability."""
    ctx = _prepare_heavy_context(jobs, data_root, HeavyEvalConfig() if cfg is None else cfg, device)
    return {str(job["key"]): _eval_one_heavy_job(job, ctx) for job in jobs}


@dataclass(frozen=True, slots=True)
class _S3ChunkOut:
    lps: Tensor
    ep_d2: Tensor | None
    gates: list[float]
    depths: list[float]


def _expected_halt_depths(halt_weights: Tensor | None, rows: Tensor, pos: Tensor) -> list[float]:
    if halt_weights is None:
        return []
    wh = halt_weights[(rows, pos)]
    d_ax = torch.arange(1, wh.shape[-1] + 1, device=wh.device, dtype=wh.dtype).unsqueeze(0)
    return _tensor_floats((wh * d_ax).sum(dim=-1))


@dataclass(frozen=True, slots=True)
class _Stage3CondSpec:
    n_hops: int | None = None
    oracle_hop_idx: int | None = None
    n_rounds: int | None = None
    recursive_access: bool = True


def _forward_stage3_chunk(
    model: AROLanguageModel | StandardGPTBaseline,
    ids: Tensor,
    pos: Tensor,
    cond: _Stage3CondSpec,
) -> _S3ChunkOut:
    rows = torch.arange(ids.shape[0], device=ids.device)
    if not (isinstance(model, AROLanguageModel) and model.recursive_branch is not None):
        return _S3ChunkOut(_model_log_probs(model, ids)[(rows, pos)], None, [], [])

    pred_flat, struct_x, frame = model.run_flat_pathway(ids)
    eff_h = model.cfg.recursive_hops if cond.n_hops is None else cond.n_hops
    tr = model.recursive_branch.forward_branch_with_trace(
        ids,
        model.token_emb,
        frame.vocab_centroid,
        frame.vocab_scale,
        options=RecursiveRunOptions(
            n_rounds=cond.n_rounds,
            n_hops=eff_h,
            recursive_access=cond.recursive_access,
            struct_points=struct_x,
        ),
    )
    if cond.oracle_hop_idx is not None and tr.hop_traces:
        ht = tr.hop_traces[min(cond.oracle_hop_idx, len(tr.hop_traces) - 1)]
        rec_pts, conf = ht.pred_pts[(rows, pos)], ht.match_conf[(rows, pos)]
    else:
        rec_pts, conf = tr.pred_pts[(rows, pos)], tr.match_conf[(rows, pos)]
    blended, eff_a = model.blend_recursive_output(
        pred_flat[(rows, pos)].unsqueeze(1), rec_pts.unsqueeze(1), conf.unsqueeze(1)
    )
    return _S3ChunkOut(
        model.points_to_log_probs(blended, frame.vocab_scale).squeeze(1),
        model.normalized_vocab_dist_sq(
            rec_pts.unsqueeze(1), model.token_emb, frame.vocab_scale
        ).squeeze(1),
        _tensor_floats(eff_a.squeeze(1)),
        _expected_halt_depths(tr.halt_weights, rows, pos),
    )


def _example_score_from_row(
    gid: str, ex: RenderedExample, lps_row: Tensor, ep_row: Tensor | None
) -> ExampleScore:
    lp_ok = float(lps_row[ex.correct_token_id].item())
    lp_bad = float(lps_row[ex.foil_token_id].item())
    c_lps = [float(lps_row[cid].item()) for cid in ex.candidate_token_ids]
    best_c = ex.candidate_token_ids[c_lps.index(max(c_lps))]
    ep_ok: bool | None = None
    ep_m: float | None = None
    if ep_row is not None:
        d_ok = float(ep_row[ex.correct_token_id].item())
        d_bad = float(ep_row[ex.foil_token_id].item())
        ep_ok, ep_m = d_ok < d_bad, d_bad - d_ok
    return ExampleScore(
        example_id=ex.example_id,
        group_id=gid,
        binary_correct=(lp_ok - lp_bad) > 0.0,
        candidate_correct=best_c == ex.correct_token_id,
        margin=lp_ok - lp_bad,
        vocab_rank=int((lps_row > lp_ok).sum().item()) + 1,
        endpoint_binary_correct=ep_ok,
        endpoint_margin=ep_m,
    )


@torch.no_grad()
def _score_stage3_condition(
    model: AROLanguageModel | StandardGPTBaseline,
    examples: list[tuple[str, RenderedExample]],
    seqs: list[list[int]],
    device: torch.device,
    cond: _Stage3CondSpec,
) -> tuple[dict[str, object], SuiteMetrics, float, float]:
    scores: list[ExampleScore] = []
    gates: list[float] = []
    depths: list[float] = []
    for b0 in range(0, len(examples), 32):
        chunk = examples[b0 : b0 + 32]
        c_seqs = seqs[b0 : b0 + 32]
        max_l = max(len(s) for s in c_seqs)
        ids = torch.zeros((len(c_seqs), max_l), dtype=torch.long, device=device)
        pos = torch.zeros((len(c_seqs),), dtype=torch.long, device=device)
        for i, s in enumerate(c_seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            pos[i] = len(s) - 1
        out = _forward_stage3_chunk(model, ids, pos, cond)
        gates.extend(out.gates)
        depths.extend(out.depths)
        for i, (gid, ex) in enumerate(chunk):
            ep_row = out.ep_d2[i] if out.ep_d2 is not None else None
            scores.append(_example_score_from_row(gid, ex, out.lps[i], ep_row))
    m = aggregate_suite_metrics(tuple(scores), ())
    return (
        {
            "question_acc": m.question_acc,
            "candidate_acc": m.candidate_set_acc,
            "all4_acc": m.all_four_acc,
            "mean_margin": m.mean_margin,
            "endpoint_acc": m.endpoint_acc,
            "endpoint_vs_final_gap": m.endpoint_vs_final_gap,
            "n_groups": m.num_groups,
            "group_accs": [g.question_acc for g in m.group_scores],
        },
        m,
        float(sum(gates) / float(max(1, len(gates)))),
        float(sum(depths) / float(max(1, len(depths)))) if depths else 0.0,
    )


@dataclass(frozen=True, slots=True)
class Stage3EvalConfig:
    """Configuration for `evaluate_stage3_batch` (oracle vs. autonomous depth, swaps, bAbI)."""

    corpus_subdir: str = "scaling_v1/tinystories_200m"
    tokenizer_relpath: str = "scaling_v1/tokenizer_v2_lossless_4096.json"
    pool_split: PoolSplit = "dev"
    num_groups: int = 32
    lm_windows: int = 512
    lm_seq_len: int = 128
    babi_max_examples: int = 100
    swap_groups: int = 64
    num_resamples: int = 2000
    strict_official_babi: bool = False

    @staticmethod
    def from_payload(raw: dict[str, object]) -> Stage3EvalConfig:
        """Construct a typed `Stage3EvalConfig` from a JSON dictionary."""
        ps_raw = str(raw.get("pool_split", "dev"))
        ps: PoolSplit = "test" if ps_raw == "test" else "dev"
        return Stage3EvalConfig(
            corpus_subdir=str(raw.get("corpus_subdir", "scaling_v1/tinystories_200m")),
            tokenizer_relpath=str(
                raw.get("tokenizer_relpath", "scaling_v1/tokenizer_v2_lossless_4096.json")
            ),
            pool_split=ps,
            num_groups=int(str(raw.get("num_groups", 32))),
            lm_windows=int(str(raw.get("lm_windows", 512))),
            lm_seq_len=int(str(raw.get("lm_seq_len", 128))),
            babi_max_examples=int(str(raw.get("babi_max_examples", 100))),
            swap_groups=int(str(raw.get("swap_groups", 64))),
            num_resamples=int(str(raw.get("num_resamples", 2000))),
            strict_official_babi=bool(raw.get("strict_official_babi")),
        )


@dataclass(slots=True)
class _Stage3EvalContext:
    cfg: Stage3EvalConfig
    dev: torch.device
    tok: Tokenizer
    dev_data: Tensor
    suites: list[tuple[str, DeepReasoningSuite, int]]
    babi_tasks: dict[str, tuple[BabiExample, ...]]


def _build_stage3_suites(
    tok: Tokenizer, dev_data: Tensor, cfg: Stage3EvalConfig, eod_token_id: int
) -> list[tuple[str, DeepReasoningSuite, int]]:
    ps, ng = cfg.pool_split, cfg.num_groups
    val_docs = extract_val_documents(
        dev_data[: min(200_000, int(dev_data.numel()))],
        tok,
        eod_token_id=eod_token_id,
        pool_split=ps,
        max_docs=128,
    )
    specs: list[tuple[str, DeepSuiteConfig, int]] = [
        ("A_lex", DeepSuiteConfig("atomic", "lexical_transfer", ps, ng, 1, 2, seed=101), 1),
        ("A_tmpl", DeepSuiteConfig("atomic", "template_transfer", ps, ng, 1, 2, seed=102), 1),
        ("C_p1_lex", DeepSuiteConfig("compositional_joins", "lexical_transfer", ps, ng, 1, 2, seed=115), 1),
        ("C_p1_tmpl", DeepSuiteConfig("compositional_joins", "template_transfer", ps, ng, 1, 2, seed=103), 1),
        ("C_p2_lex", DeepSuiteConfig("compositional_joins", "lexical_transfer", ps, ng, 2, 2, seed=104), 2),
        ("C_p2_k3_6f", DeepSuiteConfig("compositional_joins", "lexical_transfer", ps, ng, 2, 3, seed=123), 2),
        ("C_p2_same_rel", DeepSuiteConfig("compositional_joins", "lexical_transfer", ps, ng, 2, 2, seed=116, variant="same_relation"), 2),
        ("C_p2_tmpl", DeepSuiteConfig("compositional_joins", "template_transfer", ps, ng, 2, 2, seed=105), 2),
        ("C_p2_tmpl_f2", DeepSuiteConfig("compositional_joins", "template_transfer", ps, ng, 2, 2, seed=117, template_index=1), 2),
        ("C_p3_lex", DeepSuiteConfig("compositional_joins", "lexical_transfer", ps, ng, 3, 2, seed=118), 3),
        ("C_p3_tmpl", DeepSuiteConfig("compositional_joins", "template_transfer", ps, ng, 3, 2, seed=106), 3),
        ("C_p4_extrap", DeepSuiteConfig("compositional_joins", "structural_extrapolation", ps, ng, 4, 2, seed=107), 4),
        ("D_u2_tmpl", DeepSuiteConfig("state_updates", "template_transfer", ps, ng, 2, 2, seed=108, variant="ownership_transfer"), 1),
        ("D_u4_extrap", DeepSuiteConfig("state_updates", "structural_extrapolation", ps, ng, 4, 2, seed=109, variant="ownership_transfer"), 1),
        ("D_bal_u2", DeepSuiteConfig("state_updates", "template_transfer", ps, ng, 2, 2, seed=119, variant="balanced_transfer"), 1),
        ("D_bal_u4", DeepSuiteConfig("state_updates", "structural_extrapolation", ps, ng, 4, 2, seed=120, variant="balanced_transfer"), 1),
        ("D_bal_v2_u3", DeepSuiteConfig("state_updates", "template_transfer", ps, ng, 3, 3, seed=124, variant="balanced_transfer_v2"), 1),
        ("D_bal_v2_u5", DeepSuiteConfig("state_updates", "structural_extrapolation", ps, ng, 5, 3, seed=125, variant="balanced_transfer_v2"), 1),
        ("D_order_v3_u4", DeepSuiteConfig("state_updates", "template_transfer", ps, ng, 4, 3, seed=126, variant="order_overwrite"), 1),
        ("D_order_v3_u6", DeepSuiteConfig("state_updates", "structural_extrapolation", ps, ng, 6, 3, seed=127, variant="order_overwrite"), 1),
        ("E_d0_lex", DeepSuiteConfig("recursive_syntax", "lexical_transfer", ps, ng, 0, 2, seed=121), 1),
        ("E_d2_lex", DeepSuiteConfig("recursive_syntax", "lexical_transfer", ps, ng, 2, 2, seed=122), 1),
        ("E_d0_tmpl", DeepSuiteConfig("recursive_syntax", "template_transfer", ps, ng, 0, 2, seed=110), 1),
        ("E_d2_tmpl", DeepSuiteConfig("recursive_syntax", "template_transfer", ps, ng, 2, 2, seed=111), 1),
        ("E_d3_extrap", DeepSuiteConfig("recursive_syntax", "structural_extrapolation", ps, ng, 3, 2, seed=112), 1),
        ("B_256", DeepSuiteConfig("long_retrieval", "template_transfer", ps, min(24, ng), 1, 2, target_length=256, seed=113, background_source="tinystories_val"), 1),
        ("F_dist_p2", DeepSuiteConfig("distributed_composition", "template_transfer", ps, min(24, ng), 2, 2, target_length=192, seed=114, background_source="tinystories_val", fact_placement="distributed"), 2),
    ]
    return [(name, build_deep_reasoning_suite(sc, tok, val_docs=val_docs), hops) for name, sc, hops in specs]


@torch.no_grad()
def _eval_prose_lm_and_gates(
    model: AROLanguageModel | StandardGPTBaseline,
    ctx: _Stage3EvalContext,
) -> tuple[float, float, float]:
    seq_l = ctx.cfg.lm_seq_len
    n_w = min(ctx.cfg.lm_windows, max(1, (int(ctx.dev_data.numel()) - 1) // seq_l))
    lm_sum = 0.0
    p_gate_sum = 0.0
    p_gate_n = 0
    has_rec = isinstance(model, AROLanguageModel) and model.recursive_branch is not None
    for w0 in range(0, n_w, 32):
        w1 = min(n_w, w0 + 32)
        xb = torch.stack(
            [ctx.dev_data[i * seq_l : (i + 1) * seq_l] for i in range(w0, w1)], dim=0
        ).to(dtype=torch.long, device=ctx.dev)
        yb = torch.stack(
            [ctx.dev_data[i * seq_l + 1 : (i + 1) * seq_l + 1] for i in range(w0, w1)], dim=0
        ).to(dtype=torch.long, device=ctx.dev)
        if isinstance(model, AROLanguageModel):
            lm_sum += float(model.forward_loss(xb, yb).item()) * float(xb.shape[0])
            if has_rec and w0 < 128:
                p_gate_sum += float(model.trace_recursive_branch(xb)[3].mean().item())
                p_gate_n += 1
        else:
            lg = model.forward(xb)
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
            lm_sum += float(loss.item()) * float(xb.shape[0])

    unans_gate = 0.0
    if has_rec and isinstance(model, AROLanguageModel):
        ug_vals = [
            float(
                model.trace_recursive_branch(
                    torch.tensor([ctx.tok.encode(p).ids], dtype=torch.long, device=ctx.dev)
                )[3][(0, -1)].item()
            )
            for p in _UNANSWERABLE_PROMPTS
        ]
        unans_gate = sum(ug_vals) / float(len(ug_vals))
    return lm_sum / float(n_w), p_gate_sum / float(max(1, p_gate_n)), unans_gate


def _eval_one_stage3_suite_cell(
    model: AROLanguageModel | StandardGPTBaseline,
    examples: list[tuple[str, RenderedExample]],
    seqs: list[list[int]],
    req_hops: int,
    device: torch.device,
) -> tuple[dict[str, object], SuiteMetrics | None]:
    if not (isinstance(model, AROLanguageModel) and model.recursive_branch is not None):
        m_au, _, g_au, _ = _score_stage3_condition(model, examples, seqs, device, _Stage3CondSpec())
        return {"autonomous": m_au, "autonomous_eff_gate": g_au}, None

    m_or, sm_or, g_or, _ = _score_stage3_condition(
        model,
        examples,
        seqs,
        device,
        _Stage3CondSpec(n_hops=req_hops, oracle_hop_idx=req_hops - 1),
    )
    # Leak-free trained autonomous budget (fixed H_max = cfg.recursive_hops, zero req_hops access)
    m_h3, sm_h3, g_h3, ed_h3 = _score_stage3_condition(
        model, examples, seqs, device, _Stage3CondSpec(n_hops=model.cfg.recursive_hops)
    )
    cell: dict[str, object] = {
        "oracle": m_or,
        "oracle_eff_gate": g_or,
        "auto_h3": m_h3,
        "auto_h3_eff_gate": g_h3,
    }
    if ed_h3 > 0.0:
        cell["auto_h3_mean_expected_depth"] = ed_h3
    if model.cfg.recursive_hops >= 3:
        # Leak-free extended autonomous budget (fixed H_max = 4 across ALL suites)
        m_h4, _, g_h4, ed_h4 = _score_stage3_condition(
            model, examples, seqs, device, _Stage3CondSpec(n_hops=4)
        )
        cell["auto_h4"] = m_h4
        cell["auto_h4_eff_gate"] = g_h4
        if ed_h4 > 0.0:
            cell["auto_h4_mean_expected_depth"] = ed_h4
    return cell, (sm_h3 if model.cfg.recursive_adaptive_halt else sm_or)


def _eval_stage3_suites(
    model: AROLanguageModel | StandardGPTBaseline, ctx: _Stage3EvalContext
) -> tuple[dict[str, object], dict[str, object]]:
    suite_out: dict[str, object] = {}
    base_metrics: dict[str, SuiteMetrics] = {}
    suite_tokens: dict[str, tuple[list[tuple[str, RenderedExample]], list[list[int]], int]] = {}
    for sname, s_obj, req_hops in ctx.suites:
        examples = [(g.group_id, ex) for g in s_obj.groups for ex in g.examples]
        seqs = [ctx.tok.encode(ex.prompt).ids for g in s_obj.groups for ex in g.examples]
        suite_tokens[sname] = (examples, seqs, req_hops)
        cell, sm_base = _eval_one_stage3_suite_cell(model, examples, seqs, req_hops, ctx.dev)
        suite_out[sname] = cell
        if sm_base is not None:
            base_metrics[sname] = sm_base

    interactions = (
        _eval_stage3_depth_interactions(model, ctx, suite_tokens, base_metrics)
        if (isinstance(model, AROLanguageModel) and model.recursive_branch is not None)
        else {}
    )
    return suite_out, interactions


def _eval_stage3_depth_interactions(
    model: AROLanguageModel,
    ctx: _Stage3EvalContext,
    suite_tokens: dict[str, tuple[list[tuple[str, RenderedExample]], list[list[int]], int]],
    base_metrics: dict[str, SuiteMetrics],
) -> dict[str, object]:
    """Run recursive-access (`access=False`) and construction-depth (`T=1`) ablations with CIs."""
    use_auto = model.cfg.recursive_adaptive_halt

    def _cond(req_hops: int, *, n_rounds: int | None = None, access: bool = True) -> _Stage3CondSpec:
        if use_auto:
            return _Stage3CondSpec(
                n_hops=model.cfg.recursive_hops, n_rounds=n_rounds, recursive_access=access
            )
        return _Stage3CondSpec(
            n_hops=req_hops,
            oracle_hop_idx=req_hops - 1,
            n_rounds=n_rounds,
            recursive_access=access,
        )

    no_acc: dict[str, SuiteMetrics] = {}
    t1_acc: dict[str, SuiteMetrics] = {}
    pairs = (
        ("p1_vs_p2_lex", "C_p1_lex", "C_p2_lex", "A_lex"),
        ("p1_vs_p3_lex", "C_p1_lex", "C_p3_lex", "A_lex"),
        ("d0_vs_d2_lex", "E_d0_lex", "E_d2_lex", "A_lex"),
        ("p1_vs_p2", "C_p1_tmpl", "C_p2_tmpl", "A_tmpl"),
        ("p1_vs_p3", "C_p1_tmpl", "C_p3_tmpl", "A_tmpl"),
        ("d0_vs_d2", "E_d0_tmpl", "E_d2_tmpl", "A_tmpl"),
    )
    all_sh = {p[1] for p in pairs}
    all_dp = {p[2] for p in pairs}
    for sname in sorted(all_sh | all_dp):
        ex_s, seq_s, req_h = suite_tokens[sname]
        _, no_acc[sname], _, _ = _score_stage3_condition(
            model, ex_s, seq_s, ctx.dev, _cond(req_h, access=False)
        )
        if sname in all_dp:
            _, t1_acc[sname], _, _ = _score_stage3_condition(
                model, ex_s, seq_s, ctx.dev, _cond(req_h, n_rounds=1, access=True)
            )

    out: dict[str, object] = {"mode": "auto_h3" if use_auto else "oracle"}
    for tag, sh_name, dp_name, atom_name in pairs:
        rep = compute_depth_interaction(
            (sh_name, base_metrics[sh_name], no_acc[sh_name]),
            (dp_name, base_metrics[dp_name], no_acc[dp_name], t1_acc[dp_name]),
            atomic_acc=base_metrics[atom_name].question_acc,
            num_resamples=ctx.cfg.num_resamples,
        )
        out[tag] = asdict(rep)
    # Explicit hop-depth traversal contrasts (H2 vs H1 on P2_lex, H3 vs H2 on P3_lex)
    hop_out: dict[str, object] = {}
    for h_tag, sname, h_hi, h_lo in (
        ("p2_lex_h2_vs_h1", "C_p2_lex", 2, 1),
        ("p3_lex_h3_vs_h2", "C_p3_lex", 3, 2),
    ):
        ex_s, seq_s, _ = suite_tokens[sname]
        _, sm_hi, _, _ = _score_stage3_condition(
            model, ex_s, seq_s, ctx.dev, _Stage3CondSpec(n_hops=h_hi, oracle_hop_idx=h_hi - 1)
        )
        _, sm_lo, _, _ = _score_stage3_condition(
            model, ex_s, seq_s, ctx.dev, _Stage3CondSpec(n_hops=h_lo, oracle_hop_idx=h_lo - 1)
        )
        hop_out[h_tag] = asdict(
            paired_bootstrap_diff(
                tuple(g.question_acc for g in sm_hi.group_scores),
                tuple(g.question_acc for g in sm_lo.group_scores),
                num_resamples=ctx.cfg.num_resamples,
                seed=42,
            )
        )
    out["hop_contrasts"] = hop_out
    return out


def _eval_stage3_swaps(
    model: AROLanguageModel, ctx: _Stage3EvalContext
) -> dict[str, object]:
    ctrls = (
        "counterfactual_donor",
        "self_swap",
        "irrelevant_clause",
        "unrelated_matched_role",
        "unrelated_matched_span",
    )
    s_p2 = build_deep_reasoning_suite(
        DeepSuiteConfig("compositional_joins", "lexical_transfer", ctx.cfg.pool_split, ctx.cfg.swap_groups, 2, 2, seed=205),
        ctx.tok,
    )
    s_p3 = build_deep_reasoning_suite(
        DeepSuiteConfig("compositional_joins", "lexical_transfer", ctx.cfg.pool_split, ctx.cfg.swap_groups, 3, 2, seed=206),
        ctx.tok,
    )
    runs: list[tuple[str, DeepReasoningSuite, str, int]] = [
        ("p2_lex", s_p2, "supporting", 2),
        ("p3_lex_int", s_p3, "intermediate", 3),
    ]
    if model.cfg.recursive_adaptive_halt:
        runs.append(("p2_lex_auto", s_p2, "supporting", model.cfg.recursive_hops))
    out: dict[str, object] = {}
    for prefix, suite_obj, pos_tgt, nh in runs:
        tgt = "intermediate" if pos_tgt == "intermediate" else "supporting"
        for ctrl in ctrls:
            spec = InterventionSpec(
                control_kind=ctrl,
                round_index=model.cfg.recursive_rounds - 1,
                fields_name="all_points",
                position_target=tgt,
                n_hops=nh,
            )
            try:
                res = run_causal_donor_interventions(model, ctx.tok, suite_obj.groups, spec)
            except NoScorableGroupsError as exc:
                # Record the empty control instead of discarding every other Stage 3 result.
                out[f"{prefix}_{ctrl}"] = {"skipped": str(exc)}
            else:
                out[f"{prefix}_{ctrl}"] = asdict(res)
    return out


def _eval_witness_off_d_suites(
    model: AROLanguageModel, ctx: _Stage3EvalContext
) -> dict[str, object]:
    ab = clone_model_with_overrides(model, witness_hops=0)
    out: dict[str, object] = {}
    for sname, s_obj, _ in ctx.suites:
        if sname in {
            "D_u2_tmpl",
            "D_u4_extrap",
            "D_bal_u2",
            "D_bal_u4",
            "D_bal_v2_u3",
            "D_bal_v2_u5",
            "D_order_v3_u4",
            "D_order_v3_u6",
        }:
            ex_s = [(g.group_id, ex) for g in s_obj.groups for ex in g.examples]
            seq_s = [ctx.tok.encode(ex.prompt).ids for g in s_obj.groups for ex in g.examples]
            m_d, _, _, _ = _score_stage3_condition(ab, ex_s, seq_s, ctx.dev, _Stage3CondSpec())
            out[sname] = m_d
    return out


@torch.no_grad()
def _eval_one_stage3_job(job: dict[str, object], ctx: _Stage3EvalContext) -> dict[str, object]:
    t0 = time.perf_counter()
    key = str(job["key"])
    model, kind = load_lm_checkpoint(Path(str(job["ckpt_path"])), device=str(ctx.dev))
    _ = model.eval()
    lm_nll, prose_g, unans_g = _eval_prose_lm_and_gates(model, ctx)
    has_rec = isinstance(model, AROLanguageModel) and model.recursive_branch is not None
    swaps_out = (
        _eval_stage3_swaps(model, ctx)
        if (bool(job.get("run_swaps")) and has_rec and isinstance(model, AROLanguageModel))
        else {}
    )
    babi_out = {
        tname: {
            "full_acc": rep.full_test_acc,
            "single_tok_acc": rep.single_token_answer_acc,
            "q_only_acc": rep.question_only_acc,
            "recent_loc_acc": rep.most_recent_location_acc,
            "n": rep.num_examples,
            "per_ok": [int(x) for x in rep.per_example_correct],
        }
        for tname, exs in ctx.babi_tasks.items()
        for rep in (evaluate_babi_examples(model, ctx.tok, exs, checkpoint_label=key),)
    }
    suites_out, depth_interactions = _eval_stage3_suites(model, ctx)
    w_off_d = (
        _eval_witness_off_d_suites(model, ctx)
        if (bool(job.get("ablate_witness")) and isinstance(model, AROLanguageModel) and model.cfg.use_witness)
        else {}
    )
    halt_mode = (
        "none"
        if not (has_rec and isinstance(model, AROLanguageModel))
        else ("learned_depth_weighting" if model.cfg.recursive_adaptive_halt else "fixed_depth")
    )
    return {
        "model_kind": kind,
        "halt_mode": halt_mode,
        "dev_lm_nll": lm_nll,
        "dev_lm_ppl": math.exp(min(20.0, lm_nll)),
        "prose_eff_gate": prose_g,
        "unanswerable_eff_gate": unans_g,
        "suites": suites_out,
        "depth_interactions": depth_interactions,
        "swaps": swaps_out,
        "witness_off_d_suites": w_off_d,
        "babi": babi_out,
        "elapsed_s": time.perf_counter() - t0,
    }


@torch.no_grad()
def evaluate_stage3_batch(
    jobs: Sequence[dict[str, object]],
    *,
    data_root: Path,
    cfg: Stage3EvalConfig | None = None,
    device: str = "auto",
) -> dict[str, object]:
    """Evaluate Stage 3 checkpoints (oracle vs. autonomous depth, gates, swaps, bAbI)."""
    configure_highest_precision()
    eff_cfg = Stage3EvalConfig() if cfg is None else cfg
    dev = resolve_device(device)
    corpus_dir = data_root / eff_cfg.corpus_subdir
    manifest = verify_corpus_manifest(corpus_dir, verify_train=False)
    tok = Tokenizer.from_file(str(data_root / eff_cfg.tokenizer_relpath))
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename)
    ctx = _Stage3EvalContext(
        cfg=eff_cfg,
        dev=dev,
        tok=tok,
        dev_data=dev_data,
        suites=_build_stage3_suites(tok, dev_data, eff_cfg, manifest.eod_token_id),
        babi_tasks=_load_babi_tasks(
            data_root,
            tok,
            eff_cfg.babi_max_examples,
            strict_official=eff_cfg.strict_official_babi,
        ),
    )
    return {str(job["key"]): _eval_one_stage3_job(job, ctx) for job in jobs}


@eval_app.function(
    image=_eval_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=1200,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=5,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol.with_mount_options(read_only=True),
    },
)
def run_modal_heavy_eval(
    jobs: list[dict[str, object]],
    *,
    cfg_payload: dict[str, object] | None = None,
    data_root: str = REMOTE_DATA_MOUNT,
    device: str = "auto",
) -> dict[str, object]:
    """Run strict-IEEE FP32 heavy scaling evaluation on one ephemeral Modal L40S container."""
    cfg = HeavyEvalConfig.from_payload(cfg_payload) if cfg_payload is not None else None
    return evaluate_heavy_batch(jobs, data_root=Path(data_root), cfg=cfg, device=device)


@eval_app.function(
    image=_eval_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=1200,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=5,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol.with_mount_options(read_only=True),
    },
)
def run_modal_stage3_eval(
    jobs: list[dict[str, object]],
    *,
    cfg_payload: dict[str, object] | None = None,
    data_root: str = REMOTE_DATA_MOUNT,
    device: str = "auto",
) -> dict[str, object]:
    """Run strict-IEEE FP32 Stage 3 deep reasoning + swaps + bAbI evaluation on Modal L40S."""
    cfg = Stage3EvalConfig.from_payload(cfg_payload) if cfg_payload is not None else None
    return evaluate_stage3_batch(jobs, data_root=Path(data_root), cfg=cfg, device=device)
