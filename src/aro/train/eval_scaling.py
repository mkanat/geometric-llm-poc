"""Fast Tier B / Tier C scaling evaluator, doc-aware long-context probe, and geometric observables.

Designed for cheap local CPU evaluation (`<= 30 s` for Tier B at `ARO-C S`) with exact numerical
agreement with `aro.train.eval_deep_reasoning`:
  - Fast fixed-target LM panel (`8,192` targets, NLL, PPL, BPB, frequent vs. rare token buckets).
  - Document-aware identical-target long-context extrapolation (`128..1024+`) separating length
    tolerance, useful context extension (`G_context`), and causal distant-context use (`G_distant`).
  - Batched right-padded Deep Reasoning v1 evaluator reusing one flat backbone pass + single
    `sweep_depth_traces` pass across `(T, H, recursive_access)` conditions.
  - All 13 scale-normalized geometric observables (including spatial effective dimension `d_eff`,
    principal-vs-random subspace pruning, and exact `Sim(N)` invariance error).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from tokenizers import Tokenizer

from aro.data.babi_eval import (
    evaluate_babi_examples,
    load_babi_file,
    sample_stratified_babi,
)
from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.data.scaling_corpus import compute_bpb, verify_corpus_manifest
from aro.geometry import (
    alg_positive,
    random_orthogonal,
    work_float_dtype,
)
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, to_lm_log_probs
from aro.nn_utils import module_device
from aro.train.deep_reasoning_metrics import ExampleScore, aggregate_suite_metrics
from aro.train.scaling_runner import instantiate_model_from_cfg
from aro.train.train_lm import load_token_tensor, measure_lm_sim_invariance

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from aro.data.babi_eval import BabiEvalReport
    from aro.data.deep_reasoning import DeepReasoningSuite
    from aro.data.deep_reasoning_oracle import RenderedExample
    from aro.data.deep_reasoning_templates import PoolSplit
    from aro.data.scaling_corpus import PackedCorpusManifest
    from aro.layers import AROLayer, AttentionDiagnostics
    from aro.models.baselines import StandardGPTBaseline
    from aro.recursive_mediator import RecursiveMediatorBranch
    from aro.train.deep_reasoning_metrics import SuiteMetrics

_DEFAULT_UNANSWERABLE_PROMPTS: tuple[str, ...] = (
    "The quiet river flowed past the stone bridge. Who owned the silver crown? The answer is",
    "Anna carried a wooden box across the field. What color was the missing key? It was",
    "The lantern shone above the harbor gate. Where did the sailor hide the map? Near the",
    "Ben painted a fence behind the barn. Which bird sang on the distant hill? The",
)


@dataclass(frozen=True, slots=True)
class FastLMPanelConfig:
    """Windowing configuration for `evaluate_fast_lm_panel`."""

    num_targets: int = 8192
    seq_len: int = 128
    batch_size: int = 32


@dataclass(frozen=True, slots=True)
class FastLMPanelReport:
    """Fixed-target LM panel metrics with frequent- vs. rare-token NLL breakdown."""

    num_targets: int
    mean_nll: float
    ppl: float
    bpb: float
    next_token_acc: float
    freq_token_nll: float
    rare_token_nll: float


@dataclass(frozen=True, slots=True)
class LongContextConfig:
    """Windowing configuration for `evaluate_doc_long_context`."""

    lengths: tuple[int, ...] = (128, 256, 512, 1024)
    target_window: int = 32
    max_docs: int = 4


@dataclass(frozen=True, slots=True)
class LongContextLengthResult:
    """Identical-target long-context evaluation at one context length `L`."""

    context_len: int
    intact_nll: float
    intact_bpb: float
    corrupted_nll: float
    g_context: float
    g_distant: float


@dataclass(frozen=True, slots=True)
class LongContextReport:
    """Document-aware long-context extrapolation report across context lengths."""

    num_docs: int
    target_window: int
    total_targets: int
    base_len: int
    base_nll: float
    results: tuple[LongContextLengthResult, ...]


@dataclass(frozen=True, slots=True)
class SubspacePruneResult:
    """Dev LM NLL after projecting vocabulary embeddings onto a `k`-dim spatial subspace."""

    keep_dim: int
    principal_nll: float
    random_nll: float
    principal_delta: float
    random_delta: float


@dataclass(frozen=True, slots=True)
class GeometricObservables:
    """All 13 scale-normalized geometric observables for an `AROLanguageModel`."""

    vocab_rms_scale: float
    vocab_dist_cv: float
    spatial_effective_dim: float
    spatial_eigenvalues: tuple[float, ...]
    vocab_nn_sep_ratio: float
    correct_vs_foil_d2_gap: float
    head_attn_entropy_per_layer: tuple[float, ...]
    head_weighted_dist_per_layer: tuple[float, ...]
    time_ruler_coeffs: tuple[float, ...]
    layer_rel_displacement: tuple[float, ...]
    sim_invariance_error: float
    recursive_endpoint_dispersion: float
    recursive_dir_fwd: float
    recursive_dir_inv: float
    prose_write_gate: float
    answerable_write_gate: float
    unanswerable_write_gate: float


@dataclass(frozen=True, slots=True)
class TierBSnapshotConfig:
    """Configuration for one Tier B (or Tier C) scaling snapshot evaluation."""

    corpus_dir: Path
    tokenizer_path: Path
    num_lm_targets: int = 8192
    lm_seq_len: int = 128
    lm_batch_size: int = 32
    long_doc_lengths: tuple[int, ...] = (128, 256, 512, 1024)
    long_doc_max_docs: int = 4
    long_doc_target_window: int = 32
    reasoning_groups: int = 8
    reasoning_pool_split: PoolSplit = "dev"
    reasoning_batch_size: int = 16
    babi_dir: Path | None = None
    babi_sample_count: int = 24
    seed: int = 42


@dataclass(frozen=True, slots=True)
class TierBSnapshotReport:
    """Unified Tier B / Tier C scaling snapshot for one checkpoint."""

    checkpoint_path: str
    model_kind: str
    num_params: int
    elapsed_seconds: float
    lm_panel: FastLMPanelReport
    long_context: LongContextReport | None
    reasoning: dict[str, dict[str, SuiteMetrics]]
    babi: dict[str, BabiEvalReport]
    geometric: GeometricObservables | None


def load_scaling_checkpoint(
    checkpoint_path: Path,
    *,
    device: str = "cpu",
) -> tuple[AROLanguageModel | StandardGPTBaseline, str, dict[str, object]]:
    """Load an `AROLanguageModel` or `StandardGPTBaseline` from a scaling or legacy checkpoint."""
    raw = cast(
        "dict[str, object]",
        torch.load(checkpoint_path, map_location=device, weights_only=False),
    )
    kind = str(raw["model_kind"])
    cfg_raw = cast("dict[str, object]", raw["model_cfg"])
    state = cast("dict[str, Tensor]", raw["state_dict"])
    model = instantiate_model_from_cfg(kind, cfg_raw)
    _ = model.load_state_dict(state)
    _ = model.to(device=torch.device(device)).eval()
    return model, kind, raw


@torch.no_grad()
def _forward_log_probs(
    model: AROLanguageModel | StandardGPTBaseline,
    ids: Tensor,
) -> Tensor:
    if isinstance(model, AROLanguageModel):
        return to_lm_log_probs(model.forward(ids), already_log_probs=model.outputs_log_probs)
    raw_logits = model.forward(ids)
    return torch.log_softmax(raw_logits.to(work_float_dtype(raw_logits.dtype)), dim=-1)


def _compute_freq_masks(dev_data: Tensor, vocab_size: int) -> tuple[Tensor, Tensor]:
    counts = torch.bincount(dev_data.to(torch.long), minlength=vocab_size)
    observed = torch.nonzero(counts > 0).squeeze(-1)
    obs_order = observed[torch.argsort(counts[observed], descending=True)]
    n_obs = int(obs_order.numel())
    top_k = max(1, n_obs // 10)
    bot_k = max(1, n_obs // 2)
    freq_mask = torch.zeros(vocab_size, dtype=torch.bool)
    rare_mask = torch.zeros(vocab_size, dtype=torch.bool)
    freq_mask[obs_order[:top_k]] = True
    if n_obs > top_k:
        rare_mask[obs_order[max(top_k, n_obs - bot_k) :]] = True
    return freq_mask, rare_mask


@dataclass(slots=True)
class _LMPanelAccum:
    total_nll: float = 0.0
    total_ok: int = 0
    total_toks: int = 0
    freq_nll: float = 0.0
    freq_cnt: int = 0
    rare_nll: float = 0.0
    rare_cnt: int = 0


def _score_lm_window_chunk(
    model: AROLanguageModel | StandardGPTBaseline,
    dev_data: Tensor,
    window_range: tuple[int, int, int],
    masks: tuple[Tensor, Tensor],
    acc: _LMPanelAccum,
) -> None:
    w0, w1, seq_len = window_range
    freq_mask, rare_mask = masks
    dev = module_device(model)
    xb = torch.stack([dev_data[i * seq_len : (i + 1) * seq_len] for i in range(w0, w1)], dim=0).to(
        device=dev, dtype=torch.long
    )
    yb = torch.stack(
        [dev_data[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(w0, w1)], dim=0
    ).to(device=dev, dtype=torch.long)
    lps = _forward_log_probs(model, xb)
    tok_nll = -lps.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1).cpu()
    yb_cpu = yb.cpu()
    acc.total_nll += float(tok_nll.sum().item())
    acc.total_ok += int((lps.argmax(dim=-1).cpu() == yb_cpu).sum().item())
    acc.total_toks += int(yb_cpu.numel())
    is_freq = freq_mask[yb_cpu]
    is_rare = rare_mask[yb_cpu]
    if bool(is_freq.any().item()):
        acc.freq_nll += float(tok_nll[is_freq].sum().item())
        acc.freq_cnt += int(is_freq.sum().item())
    if bool(is_rare.any().item()):
        acc.rare_nll += float(tok_nll[is_rare].sum().item())
        acc.rare_cnt += int(is_rare.sum().item())


@torch.no_grad()
def evaluate_fast_lm_panel(
    model: AROLanguageModel | StandardGPTBaseline,
    dev_data: Tensor,
    manifest: PackedCorpusManifest,
    cfg: FastLMPanelConfig | None = None,
) -> FastLMPanelReport:
    """Score exact fixed `num_targets` dev tokens with frequent- vs. rare-token NLL breakdown."""
    pcfg = FastLMPanelConfig() if cfg is None else cfg
    _ = model.eval()
    max_windows = max(1, (int(dev_data.numel()) - 1) // pcfg.seq_len)
    num_windows = min(max_windows, max(1, pcfg.num_targets // pcfg.seq_len))
    masks = _compute_freq_masks(dev_data, model.cfg.vocab_size)
    acc = _LMPanelAccum()
    for w0 in range(0, num_windows, pcfg.batch_size):
        _score_lm_window_chunk(
            model, dev_data, (w0, min(num_windows, w0 + pcfg.batch_size), pcfg.seq_len), masks, acc
        )
    mean_nll = acc.total_nll / float(max(1, acc.total_toks))
    return FastLMPanelReport(
        num_targets=acc.total_toks,
        mean_nll=mean_nll,
        ppl=math.exp(min(20.0, mean_nll)),
        bpb=compute_bpb(mean_nll, manifest.dev.num_tokens, manifest.dev.num_utf8_bytes),
        next_token_acc=float(acc.total_ok) / float(max(1, acc.total_toks)),
        freq_token_nll=acc.freq_nll / float(max(1, acc.freq_cnt)),
        rare_token_nll=acc.rare_nll / float(max(1, acc.rare_cnt)),
    )


def _score_window_tail_nll(
    model: AROLanguageModel | StandardGPTBaseline,
    seq: Sequence[int],
    target_window: int,
    dev: torch.device,
    session: StaticInferenceSession | None = None,
) -> float:
    full = torch.tensor([seq], dtype=torch.long, device=dev)
    lps = (
        session.forward_tail_log_probs(full[:, :-1], n_tail=target_window)[0]
        if session is not None
        else _forward_log_probs(model, full[:, :-1])[0, -target_window:, :]
    )
    tgt = full[0, -target_window:]
    return float(-lps.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).mean().item())


def _load_eligible_long_docs(long_docs_path: Path, max_len: int, max_docs: int) -> list[list[int]]:
    raw_docs = cast(
        "list[dict[str, object]]", json.loads(long_docs_path.read_text(encoding="utf-8"))
    )
    docs: list[list[int]] = []
    for entry in raw_docs:
        toks = [int(t) for t in cast("list[int]", entry["token_ids"])]
        if len(toks) >= max_len + 1:
            docs.append(toks[: max_len + 1])
            if len(docs) >= max_docs:
                break
    if not docs:
        raise ValueError(f"No documents in {long_docs_path} have >= {max_len + 1} tokens")
    return docs


def _score_long_context_len(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: list[list[int]],
    ctx_len: int,
    base_and_win: tuple[int, int],
    session: StaticInferenceSession | None = None,
) -> tuple[float, float]:
    base_len, target_window = base_and_win
    dev = module_device(model)
    end = len(docs[0])
    half = ctx_len // 2
    intact_sum = 0.0
    corrupt_sum = 0.0
    for d_idx, doc in enumerate(docs):
        window = doc[end - (ctx_len + 1) : end]
        intact_sum += _score_window_tail_nll(model, window, target_window, dev, session)
        if ctx_len > base_len:
            donor = docs[(d_idx + 1) % len(docs)]
            donor_prefix = (
                donor[end - (ctx_len + 1) : end - (ctx_len + 1) + half]
                if len(docs) > 1
                else list(reversed(window[:half]))
            )
            corrupt_sum += _score_window_tail_nll(
                model, donor_prefix + window[half:], target_window, dev, session
            )
    n_d = float(len(docs))
    inll = intact_sum / n_d
    return inll, (corrupt_sum / n_d) if ctx_len > base_len else inll


def _score_rolling_base_nll(
    model: AROLanguageModel | StandardGPTBaseline,
    doc: Sequence[int],
    base_and_win: tuple[int, int],
    dev: torch.device,
    session: StaticInferenceSession | None = None,
) -> float:
    base_len, target_window = base_and_win
    end = len(doc)
    start_t = end - target_window
    xb = torch.tensor(
        [doc[t - base_len : t] for t in range(start_t, end)], dtype=torch.long, device=dev
    )
    yb = torch.tensor([doc[t] for t in range(start_t, end)], dtype=torch.long, device=dev)
    lps = (
        session.forward_tail_log_probs(xb, n_tail=1)[:, 0, :]
        if session is not None
        else _forward_log_probs(model, xb)[:, -1, :]
    )
    return float(-lps.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1).mean().item())


@torch.no_grad()
def evaluate_doc_long_context(
    model: AROLanguageModel | StandardGPTBaseline,
    long_docs_path: Path,
    manifest: PackedCorpusManifest,
    cfg: LongContextConfig | None = None,
) -> LongContextReport:
    """Evaluate identical final `target_window` targets against a genuine rolling-base_len baseline."""
    lcfg = LongContextConfig() if cfg is None else cfg
    docs = _load_eligible_long_docs(long_docs_path, max(lcfg.lengths), lcfg.max_docs)
    _ = model.eval()
    dev = module_device(model)
    session = (
        StaticInferenceSession(model)
        if isinstance(model, AROLanguageModel) and model.recursive_branch is None
        else None
    )
    base_len = lcfg.lengths[0]
    base_and_win = (base_len, lcfg.target_window)
    base_nll = sum(
        _score_rolling_base_nll(model, d, base_and_win, dev, session) for d in docs
    ) / float(len(docs))
    scored = [
        (
            ctx_len,
            *_score_long_context_len(model, docs, ctx_len, base_and_win, session),
        )
        for ctx_len in lcfg.lengths
    ]
    rows = tuple(
        LongContextLengthResult(
            context_len=ctx_len,
            intact_nll=inll,
            intact_bpb=compute_bpb(inll, manifest.dev.num_tokens, manifest.dev.num_utf8_bytes),
            corrupted_nll=cnll,
            g_context=base_nll - inll,
            g_distant=cnll - inll,
        )
        for ctx_len, inll, cnll in scored
    )
    return LongContextReport(
        num_docs=len(docs),
        target_window=lcfg.target_window,
        total_targets=len(docs) * lcfg.target_window,
        base_len=base_len,
        base_nll=base_nll,
        results=rows,
    )


def build_tier_b_reasoning_suites(
    tokenizer: Tokenizer,
    *,
    num_groups: int = 8,
    seed: int = 42,
    pool_split: PoolSplit = "dev",
) -> dict[str, DeepReasoningSuite]:
    """Build the canonical 8-cell Tier B Deep Reasoning v1 panel."""
    specs: dict[str, DeepSuiteConfig] = {
        "A_lex": DeepSuiteConfig(
            family="atomic",
            split="lexical_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=1,
            seed=seed,
        ),
        "C_p1_tmpl": DeepSuiteConfig(
            family="compositional_joins",
            split="template_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=1,
            num_paths=2,
            seed=seed,
        ),
        "C_p2_tmpl": DeepSuiteConfig(
            family="compositional_joins",
            split="template_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=2,
            num_paths=2,
            seed=seed,
        ),
        "C_p3_tmpl": DeepSuiteConfig(
            family="compositional_joins",
            split="template_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=3,
            num_paths=2,
            seed=seed,
        ),
        "C_p2_lex": DeepSuiteConfig(
            family="compositional_joins",
            split="lexical_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=2,
            num_paths=2,
            seed=seed,
        ),
        "E_d0": DeepSuiteConfig(
            family="recursive_syntax",
            split="template_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=0,
            seed=seed,
        ),
        "E_d2": DeepSuiteConfig(
            family="recursive_syntax",
            split="template_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=2,
            seed=seed,
        ),
        "B_256": DeepSuiteConfig(
            family="long_retrieval",
            split="template_transfer",
            pool_split=pool_split,
            num_groups=num_groups,
            difficulty=2,
            target_length=256,
            seed=seed,
        ),
    }
    return {name: build_deep_reasoning_suite(cfg, tokenizer) for name, cfg in specs.items()}


@dataclass(frozen=True, slots=True)
class _EncodedItem:
    ex: RenderedExample
    group_id: str
    is_constituent: bool
    ids: tuple[int, ...]


def _score_from_log_probs(
    lp_row: Tensor,
    ex: RenderedExample,
    group_id: str,
    ep_d2_row: Tensor | None,
) -> ExampleScore:
    lp_ok = float(lp_row[ex.correct_token_id].item())
    lp_bad = float(lp_row[ex.foil_token_id].item())
    margin = lp_ok - lp_bad
    cand_lps = [float(lp_row[cid].item()) for cid in ex.candidate_token_ids]
    best_cand = ex.candidate_token_ids[cand_lps.index(max(cand_lps))]
    rank = int((lp_row > lp_ok).sum().item()) + 1
    ep_ok: bool | None = None
    ep_margin: float | None = None
    if ep_d2_row is not None:
        d_ok = float(ep_d2_row[ex.correct_token_id].item())
        d_bad = float(ep_d2_row[ex.foil_token_id].item())
        ep_ok = d_ok < d_bad
        ep_margin = d_bad - d_ok
    return ExampleScore(
        example_id=ex.example_id,
        group_id=group_id,
        binary_correct=margin > 0.0,
        candidate_correct=best_cand == ex.correct_token_id,
        margin=margin,
        vocab_rank=rank,
        endpoint_binary_correct=ep_ok,
        endpoint_margin=ep_margin,
    )


def _pad_batch_ids(items: Sequence[_EncodedItem], dev: torch.device) -> tuple[Tensor, Tensor]:
    max_len = max(len(it.ids) for it in items)
    padded = torch.zeros((len(items), max_len), dtype=torch.long, device=dev)
    last_pos = torch.zeros(len(items), dtype=torch.long, device=dev)
    for row_idx, item in enumerate(items):
        seq_len = len(item.ids)
        padded[row_idx, :seq_len] = torch.tensor(item.ids, dtype=torch.long, device=dev)
        last_pos[row_idx] = seq_len - 1
    return padded, last_pos


def _gather_last_positions(tensor_bl: Tensor, last_pos: Tensor) -> Tensor:
    row_idx = torch.arange(tensor_bl.shape[0], device=tensor_bl.device)
    return tensor_bl[(row_idx, last_pos)]


def _append_condition_scores(
    items: Sequence[_EncodedItem],
    cname: str,
    lp_mat: Tensor,
    ep_mat: Tensor | None,
    acc: dict[str, tuple[list[ExampleScore], list[ExampleScore]]],
) -> None:
    prim_list, const_list = acc.setdefault(cname, ([], []))
    for row_idx, item in enumerate(items):
        sc = _score_from_log_probs(
            lp_mat[row_idx],
            item.ex,
            item.group_id,
            None if ep_mat is None else ep_mat[row_idx],
        )
        (const_list if item.is_constituent else prim_list).append(sc)


def _score_recursive_batch(
    model: AROLanguageModel,
    rec: RecursiveMediatorBranch,
    items: Sequence[_EncodedItem],
    batch_tensors: tuple[Tensor, Tensor],
    acc: dict[str, tuple[list[ExampleScore], list[ExampleScore]]],
) -> None:
    padded, last_pos = batch_tensors
    pred_flat, struct_x, frame = model.run_flat_pathway(padded)
    flat_last = _gather_last_positions(pred_flat, last_pos)
    flat_lp = model.points_to_log_probs(flat_last.unsqueeze(1), frame.vocab_scale).squeeze(1)
    _append_condition_scores(items, "T3_H0_recTrue", flat_lp, None, acc)

    cond_outputs, _ = rec.sweep_depth_traces(
        padded,
        model.token_emb,
        (frame.vocab_centroid, frame.vocab_scale),
        struct_points=struct_x,
        sweep_dims=(3, 3, 1),
    )
    for cname, (rec_pts, m_conf) in cond_outputs.items():
        rec_last = _gather_last_positions(rec_pts, last_pos).unsqueeze(1)
        conf_last = _gather_last_positions(m_conf, last_pos).unsqueeze(1)
        blended, _ = model.blend_recursive_output(flat_last.unsqueeze(1), rec_last, conf_last)
        lp_mat = model.points_to_log_probs(blended, frame.vocab_scale).squeeze(1)
        ep_mat = model.normalized_vocab_dist_sq(
            rec_last, model.token_emb, frame.vocab_scale
        ).squeeze(1)
        _append_condition_scores(items, cname, lp_mat, ep_mat, acc)


@torch.no_grad()
def evaluate_suite_batched_fast(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    suite: DeepReasoningSuite,
    *,
    batch_size: int = 16,
    sweep_recursive: bool = True,
) -> dict[str, SuiteMetrics]:
    """Evaluate `suite` using exact causal right-padded batching + single-backbone recursive reuse."""
    _ = model.eval()
    dev = module_device(model)
    items: list[_EncodedItem] = []
    for grp in suite.groups:
        for ex in grp.examples:
            items.append(
                _EncodedItem(
                    ex=ex,
                    group_id=grp.group_id,
                    is_constituent=False,
                    ids=tuple(int(i) for i in tokenizer.encode(ex.prompt).ids),
                )
            )
        for cex in grp.constituent_examples:
            items.append(
                _EncodedItem(
                    ex=cex,
                    group_id=grp.group_id,
                    is_constituent=True,
                    ids=tuple(int(i) for i in tokenizer.encode(cex.prompt).ids),
                )
            )
    items.sort(key=lambda it: len(it.ids))

    acc: dict[str, tuple[list[ExampleScore], list[ExampleScore]]] = {}
    rec_branch = (
        model.recursive_branch
        if isinstance(model, AROLanguageModel) and sweep_recursive
        else None
    )
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        padded, last_pos = _pad_batch_ids(chunk, dev)
        if rec_branch is not None and isinstance(model, AROLanguageModel):
            _score_recursive_batch(model, rec_branch, chunk, (padded, last_pos), acc)
        else:
            lp_last = _gather_last_positions(_forward_log_probs(model, padded), last_pos)
            _append_condition_scores(chunk, "default", lp_last, None, acc)

    return {
        cname: aggregate_suite_metrics(tuple(prim), tuple(const))
        for cname, (prim, const) in acc.items()
    }


def _vocab_geometry_stats(
    emb: Tensor, v_scale: float
) -> tuple[float, float, tuple[float, ...], float]:
    wd = work_float_dtype(emb.dtype)
    centered = emb.detach().to(wd) - emb.detach().to(wd).mean(dim=0, keepdim=True)
    pts_n = centered.reshape(-1, centered.shape[-1])
    cov_np = ((pts_n.transpose(0, 1) @ pts_n) / float(pts_n.shape[0])).cpu().numpy()
    evals = (
        torch.tensor(
            [float(v) for v in np.linalg.eigvalsh(cov_np).flat], dtype=wd
        )
        .clamp_min(0.0)
        .flip(0)
    )
    tr1 = float(evals.sum().item())
    tr2 = float((evals * evals).sum().item())
    d_eff = (tr1 * tr1 / tr2) if tr2 > 0.0 else 0.0

    n_sub = min(256, centered.shape[0])
    sub = centered[:: max(1, centered.shape[0] // n_sub)][:n_sub].flatten(1)
    dmat = torch.cdist(sub, sub) / max(1e-12, v_scale)
    eye = torch.eye(dmat.shape[0], dtype=torch.bool, device=dmat.device)
    off = dmat[~eye]
    return (
        float((off.std() / off.mean().clamp_min(1e-12)).item()),
        d_eff,
        tuple(float(evals[i].item()) for i in range(evals.numel())),
        float(dmat.masked_fill(eye, 1e9).min(dim=-1).values.mean().item()),
    )


def _extract_time_ruler_coeffs(model: AROLanguageModel) -> tuple[float, ...]:
    coeffs: list[float] = []
    for mod in model.layers:
        layer = cast("AROLayer", mod)
        if layer.attn.log_gamma_time is not None:
            wd = work_float_dtype(layer.attn.log_gamma_time.dtype)
            raw = layer.attn.log_gamma_time.detach().to(wd)
            eff = (
                0.05 * alg_positive(raw)
                if layer.attn.cfg.attn_kernel == "algebraic"
                else torch.exp(raw.clamp(-4.0, 3.0))
            )
            coeffs.extend(float(eff[i].item()) for i in range(eff.numel()))
    return tuple(coeffs)


def _mean_prompt_write_gate(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    prompts: Sequence[str],
) -> float:
    dev = model.token_emb.device
    gates: list[float] = []
    for text in prompts:
        ids = torch.tensor([tokenizer.encode(text).ids], dtype=torch.long, device=dev)
        _, _, _, eff_alpha, _, _ = model.trace_recursive_branch(ids)
        gates.append(float(eff_alpha[(0, -1)].item()))
    return sum(gates) / float(max(1, len(gates)))


def _attention_entropy_and_dist(
    layer_diags: Sequence[AttentionDiagnostics], seq_len: int, dev: torch.device
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    wd = work_float_dtype(layer_diags[0].alpha.dtype) if layer_diags else torch.float32
    pos = torch.arange(seq_len, device=dev, dtype=wd)
    delta = (pos.unsqueeze(1) - pos.unsqueeze(0)).abs().view(1, 1, seq_len, seq_len)
    denom = torch.log(pos + 1.0).clamp_min(1.0).view(1, 1, seq_len)
    entropies: list[float] = []
    dists: list[float] = []
    for diag in layer_diags:
        alpha = diag.alpha.detach().to(wd).clamp_min(1e-12)
        entropies.append(float((-(alpha * alpha.log()).sum(dim=-1) / denom).mean().item()))
        dists.append(float((alpha * delta).sum(dim=-1).mean().item()))
    return tuple(entropies), tuple(dists)


@torch.no_grad()
def _workspace_layer_stats(
    model: AROLanguageModel,
    xb: Tensor,
    yb: Tensor,
) -> tuple[float, float, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    ws = model.forward_with_workspace(xb, include_log_probs=False)
    v_scale = float(ws.vocab_scale.item())
    d2_hat = -ws.logits
    true_d2 = d2_hat.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1)
    foil_d2 = d2_hat.scatter(dim=-1, index=yb.unsqueeze(-1), value=1e9).min(dim=-1).values
    d2_gap = float((foil_d2 - true_d2).mean().item())
    entropies, dists = _attention_entropy_and_dist(ws.layer_diagnostics, xb.shape[1], xb.device)
    return v_scale, d2_gap, entropies, dists, ws.layer_rel_displacements


def _collect_recursive_observables(
    model: AROLanguageModel,
    xb: Tensor,
    tokenizer: Tokenizer | None,
    answerable_prompts: Sequence[str],
) -> tuple[float, float, float, float, float, float]:
    if model.recursive_branch is None:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tr, _, _, eff_alpha, _, _ = model.trace_recursive_branch(xb[:4])
    prose_gate = float(eff_alpha.mean().item())
    rec_disp = rec_fwd = rec_inv = 0.0
    if tr.hop_traces:
        ht = tr.hop_traces[-1]
        rec_disp = float(ht.dispersion.mean().item())
        rec_fwd = float(ht.dir_weights[(..., 0)].mean().item())
        rec_inv = float(ht.dir_weights[(..., 1)].mean().item())
    ans_gate = 0.0
    unans_gate = 0.0
    if tokenizer is not None:
        if answerable_prompts:
            ans_gate = _mean_prompt_write_gate(model, tokenizer, answerable_prompts)
        unans_gate = _mean_prompt_write_gate(model, tokenizer, _DEFAULT_UNANSWERABLE_PROMPTS)
    return rec_disp, rec_fwd, rec_inv, prose_gate, ans_gate, unans_gate


@torch.no_grad()
def measure_geometric_observables(
    model: AROLanguageModel | StandardGPTBaseline,
    dev_xb: Tensor,
    dev_yb: Tensor,
    *,
    tokenizer: Tokenizer | None = None,
    answerable_prompts: Sequence[str] = (),
) -> GeometricObservables | None:
    """Measure all 13 scale-normalized geometric observables for an `AROLanguageModel`."""
    if not isinstance(model, AROLanguageModel):
        return None
    _ = model.eval()
    dev = model.token_emb.device
    xb = dev_xb.to(dev)
    ws_stats = _workspace_layer_stats(model, xb, dev_yb.to(dev))
    vg_stats = _vocab_geometry_stats(model.token_emb, ws_stats[0])
    rec_stats = _collect_recursive_observables(model, xb, tokenizer, answerable_prompts)
    return GeometricObservables(
        vocab_rms_scale=ws_stats[0],
        vocab_dist_cv=vg_stats[0],
        spatial_effective_dim=vg_stats[1],
        spatial_eigenvalues=vg_stats[2],
        vocab_nn_sep_ratio=vg_stats[3],
        correct_vs_foil_d2_gap=ws_stats[1],
        head_attn_entropy_per_layer=ws_stats[2],
        head_weighted_dist_per_layer=ws_stats[3],
        time_ruler_coeffs=_extract_time_ruler_coeffs(model),
        layer_rel_displacement=ws_stats[4],
        sim_invariance_error=measure_lm_sim_invariance(model, xb[:2, : min(16, xb.shape[1])]),
        recursive_endpoint_dispersion=rec_stats[0],
        recursive_dir_fwd=rec_stats[1],
        recursive_dir_inv=rec_stats[2],
        prose_write_gate=rec_stats[3],
        answerable_write_gate=rec_stats[4],
        unanswerable_write_gate=rec_stats[5],
    )


def _compute_spatial_bases(emb: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    wd = work_float_dtype(emb.dtype)
    n_dim = emb.shape[-1]
    mean_v = emb.to(wd).mean(dim=0, keepdim=True)
    centered = emb.to(wd) - mean_v
    pts_n = centered.reshape(-1, n_dim)
    cov_np = ((pts_n.transpose(0, 1) @ pts_n) / float(pts_n.shape[0])).cpu().numpy()
    _, evecs_np = np.linalg.eigh(cov_np)
    evecs_rows = cast("list[list[float]]", evecs_np.tolist())
    evecs = torch.tensor(evecs_rows, device=emb.device, dtype=wd)
    gen = torch.Generator(device="cpu").manual_seed(42)
    rand_q = random_orthogonal(n_dim, include_reflection=False, dtype=wd, generator=gen).transpose(
        0, 1
    )
    return mean_v, centered, evecs.flip(1), rand_q.to(device=emb.device, dtype=wd)


def _make_dev_window_batch(
    dev_data: Tensor, num_windows: int, seq_len: int, dev: torch.device
) -> tuple[Tensor, Tensor]:
    n_w = min(max(1, (int(dev_data.numel()) - 1) // seq_len), num_windows)
    xb = torch.stack([dev_data[i * seq_len : (i + 1) * seq_len] for i in range(n_w)], dim=0).to(
        device=dev, dtype=torch.long
    )
    yb = torch.stack(
        [dev_data[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_w)], dim=0
    ).to(device=dev, dtype=torch.long)
    return xb, yb


@torch.no_grad()
def evaluate_subspace_pruning(
    model: AROLanguageModel,
    dev_data: Tensor,
    keep_dims: Sequence[int],
    *,
    num_windows: int = 8,
    seq_len: int = 128,
) -> tuple[SubspacePruneResult, ...]:
    """Compare dev NLL when projecting `token_emb` onto top-k principal vs. random k-dim subspaces."""
    _ = model.eval()
    emb = model.token_emb.detach()
    n_dim = model.cfg.spatial_dim
    mean_v, centered, p_basis, r_basis = _compute_spatial_bases(emb)
    xb, yb = _make_dev_window_batch(dev_data, num_windows, seq_len, emb.device)

    def _nll(emb_ov: Tensor) -> float:
        lps = to_lm_log_probs(
            model.forward(xb, emb_override=emb_ov), already_log_probs=model.outputs_log_probs
        )
        return float(-lps.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1).mean().item())

    base_nll = _nll(emb)
    results: list[SubspacePruneResult] = []
    for k in keep_dims:
        if k <= 0 or k > n_dim:
            raise ValueError(f"keep_dim={k} must be in 1..{n_dim}")
        p_nll = _nll((mean_v + centered @ (p_basis[:, :k] @ p_basis[:, :k].transpose(0, 1))).to(emb.dtype))
        r_nll = _nll((mean_v + centered @ (r_basis[:, :k] @ r_basis[:, :k].transpose(0, 1))).to(emb.dtype))
        results.append(
            SubspacePruneResult(
                keep_dim=k,
                principal_nll=p_nll,
                random_nll=r_nll,
                principal_delta=p_nll - base_nll,
                random_delta=r_nll - base_nll,
            )
        )
    return tuple(results)


def _evaluate_optional_babi(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    cfg: TierBSnapshotConfig,
    checkpoint_label: str,
) -> dict[str, BabiEvalReport]:
    if cfg.babi_dir is None:
        return {}
    out: dict[str, BabiEvalReport] = {}
    for task_id, fname in (
        ("qa1", "qa1_single-supporting-fact_train.txt"),
        ("qa2", "qa2_two-supporting-facts_train.txt"),
        ("qa3", "qa3_three-supporting-facts_train.txt"),
    ):
        fpath = cfg.babi_dir / fname
        if fpath.exists():
            sub = sample_stratified_babi(
                load_babi_file(fpath, task_id, tokenizer),
                count=cfg.babi_sample_count,
                seed=cfg.seed,
            )
            out[task_id] = evaluate_babi_examples(
                model, tokenizer, sub, checkpoint_label=checkpoint_label
            )
    return out


def run_tier_b_snapshot(
    checkpoint_path: Path,
    cfg: TierBSnapshotConfig,
    *,
    device: str = "cpu",
    output_json: Path | None = None,
) -> TierBSnapshotReport:
    """Run the complete Tier B / Tier C scaling snapshot on one saved checkpoint."""
    t0 = time.perf_counter()
    model, model_kind, _ = load_scaling_checkpoint(checkpoint_path, device=device)
    tokenizer = Tokenizer.from_file(str(cfg.tokenizer_path))
    manifest = verify_corpus_manifest(cfg.corpus_dir, verify_train=False)
    dev_data = load_token_tensor(cfg.corpus_dir / manifest.dev.filename)

    lm_panel = evaluate_fast_lm_panel(
        model,
        dev_data,
        manifest,
        FastLMPanelConfig(cfg.num_lm_targets, cfg.lm_seq_len, cfg.lm_batch_size),
    )
    long_path = cfg.corpus_dir / "long_docs.json"
    long_ctx = (
        evaluate_doc_long_context(
            model,
            long_path,
            manifest,
            LongContextConfig(cfg.long_doc_lengths, cfg.long_doc_target_window, cfg.long_doc_max_docs),
        )
        if long_path.exists() and manifest.long_docs_count > 0
        else None
    )
    suites = build_tier_b_reasoning_suites(
        tokenizer, num_groups=cfg.reasoning_groups, seed=cfg.seed, pool_split=cfg.reasoning_pool_split
    )
    reasoning = {
        cell: evaluate_suite_batched_fast(model, tokenizer, suite, batch_size=cfg.reasoning_batch_size)
        for cell, suite in suites.items()
    }
    geo_xb, geo_yb = _make_dev_window_batch(dev_data, 4, cfg.lm_seq_len, torch.device("cpu"))
    report = TierBSnapshotReport(
        checkpoint_path=str(checkpoint_path),
        model_kind=model_kind,
        num_params=sum(p.numel() for p in model.parameters()),
        elapsed_seconds=time.perf_counter() - t0,
        lm_panel=lm_panel,
        long_context=long_ctx,
        reasoning=reasoning,
        babi=_evaluate_optional_babi(model, tokenizer, cfg, checkpoint_path.stem),
        geometric=measure_geometric_observables(
            model,
            geo_xb,
            geo_yb,
            tokenizer=tokenizer,
            answerable_prompts=tuple(ex.prompt for ex in suites["A_lex"].groups[0].examples[:4]),
        ),
    )
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        _ = output_json.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Tier B / Tier C scaling snapshot evaluation."""
    parser = argparse.ArgumentParser(description="Run fast Tier B/C ARO scaling snapshot evaluation.")
    _ = parser.add_argument("--checkpoint", type=Path, required=True)
    _ = parser.add_argument("--corpus-dir", type=Path, required=True)
    _ = parser.add_argument("--tokenizer", type=Path, required=True)
    _ = parser.add_argument("--output-json", type=Path, default=None)
    _ = parser.add_argument("--babi-dir", type=Path, default=None)
    _ = parser.add_argument("--device", type=str, default="cpu")
    _ = parser.add_argument("--reasoning-groups", type=int, default=8)
    _ = parser.add_argument("--long-docs", type=int, default=4)
    _ = parser.add_argument("--num-lm-targets", type=int, default=8192)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = run_tier_b_snapshot(
        cast("Path", args.checkpoint),
        TierBSnapshotConfig(
            corpus_dir=cast("Path", args.corpus_dir),
            tokenizer_path=cast("Path", args.tokenizer),
            num_lm_targets=int(cast("int", args.num_lm_targets)),
            long_doc_max_docs=int(cast("int", args.long_docs)),
            reasoning_groups=int(cast("int", args.reasoning_groups)),
            babi_dir=cast("Path | None", args.babi_dir),
        ),
        device=str(cast("str", args.device)),
        output_json=cast("Path | None", args.output_json),
    )
    print(
        f"[TierB] {rep.model_kind} ({rep.num_params:,} params) | "
        + f"NLL={rep.lm_panel.mean_nll:.4f} BPB={rep.lm_panel.bpb:.4f} "
        + f"PPL={rep.lm_panel.ppl:.2f} | {rep.elapsed_seconds:.1f}s"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
