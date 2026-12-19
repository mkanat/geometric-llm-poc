"""Fast Tier B / Tier C scaling evaluator, shared long-context scorer, and geometric observables.

Designed for cheap local CPU evaluation (`<= 30 s` for Tier B at `ARO-C S`) with exact numerical
agreement with `aro.train.eval_deep_reasoning`:
  - Fast fixed-target LM panel (`8,192` targets, NLL, PPL, BPB, frequent vs. rare token buckets),
    shared with the heavy `modal_eval` dev panel.
  - The one long-context scorer (`score_long_context`, `score_rolling_base`) used by this module,
    `modal_eval`, and `public_eval`: identical final targets across context lengths, a genuine
    rolling-`base_len` baseline, and oldest-half corruption from a distinct donor document,
    separating length tolerance, useful context extension (`G_context`), and causal distant-context
    use (`G_distant`).
  - Batched right-padded Deep Reasoning v1 evaluator reusing one flat backbone pass + single
    `sweep_depth_traces` pass across `(T, H, recursive_access)` conditions.
  - All 13 scale-normalized geometric observables (including spatial effective dimension `d_eff`
    and exact `Sim(N)` invariance error).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from itertools import pairwise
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
from aro.data.scaling_corpus import (
    load_long_documents,
    select_eval_split,
    verify_corpus_manifest,
)
from aro.geometry import alg_positive, work_float_dtype
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, lm_log_probs
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import module_device
from aro.qualify import measure_sim_invariance_breakdown
from aro.telemetry import build_bpb_accounting, exact_target_utf8_bytes
from aro.train.deep_reasoning_metrics import (
    aggregate_suite_metrics,
    score_rendered_example,
)
from aro.train.train_lm import load_token_tensor

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray
    from torch import Tensor

    from aro.data.babi_eval import BabiEvalReport
    from aro.data.deep_reasoning import DeepReasoningSuite
    from aro.data.deep_reasoning_oracle import RenderedExample
    from aro.data.deep_reasoning_templates import PoolSplit
    from aro.data.scaling_corpus import LongDocumentRecord, PackedCorpusManifest
    from aro.layers import AROLayer, AttentionDiagnostics
    from aro.models.baselines import StandardGPTBaseline
    from aro.recursive_mediator import RecursiveMediatorBranch
    from aro.telemetry import BpbAccountingKind
    from aro.train.deep_reasoning_metrics import ExampleScore, SuiteMetrics

# Facts are present but the question asks about an entity they never mention.
UNANSWERABLE_PROMPTS: tuple[str, ...] = (
    "The coat was red. The ring was blue. What color was the lamp? It was",
    "Lily carried the stone. Tom carried the shell. What did Ben carry? The",
    "The shoe was in the jar. The spoon was in the pan. Where was the clock? In the",
    "Anna was in the park. Max was in the garden. Where was Sam? In the",
    "The dog chased the cat. The bear helped the fox. The wolf saw who? The",
    "The plate was green. The bell was yellow. What color was the sock? It was",
    "Lucy carried the dress. Jack carried the shirt. Who carried the flower?",
    "The leaf was in the barn. The stick was in the tent. Where was the star? In the",
)


@dataclass(frozen=True, slots=True)
class FastLMPanelConfig:
    """Windowing configuration for `evaluate_fast_lm_panel`."""

    num_targets: int = 8192
    seq_len: int = 128
    batch_size: int = 32
    freq_token_ids: frozenset[int] | None = None
    token_byte_lengths: tuple[int, ...] | None = None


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
    bpb_kind: BpbAccountingKind = "split_ratio_estimate"
    frequency_bucket_def: str = "dynamic_top10_bot50"


@dataclass(frozen=True, slots=True)
class LongContextConfig:
    """Windowing configuration for `evaluate_doc_long_context`."""

    lengths: tuple[int, ...] = (128, 256, 512, 1024)
    target_window: int = 32
    max_docs: int = 4
    token_byte_lengths: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Reject windows whose targets or rolling baseline would not fit inside the documents."""
        lens = self.lengths
        if not lens or lens[0] <= 0 or any(b <= a for a, b in pairwise(lens)):
            raise ValueError(f"lengths must be positive and strictly increasing, got {lens}")
        # The first length is the rolling baseline; every target needs that much context in the doc.
        max_window = min(lens[0], lens[-1] + 1 - lens[0])
        if not 1 <= self.target_window <= max_window:
            raise ValueError(f"target_window must be in 1..{max_window} for lengths {lens}, got {self.target_window}")
        if self.max_docs <= 0:
            raise ValueError(f"max_docs must be positive, got {self.max_docs}")


@dataclass(frozen=True, slots=True)
class LongContextLengthResult:
    """Identical-target long-context evaluation at one context length `L`."""

    context_len: int
    intact_nll: float
    intact_bpb: float
    corrupted_nll: float
    g_context: float
    g_distant: float
    bpb_kind: BpbAccountingKind = "split_ratio_estimate"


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


def _compute_freq_masks(
    dev_data: Tensor,
    vocab_size: int,
    freq_token_ids: frozenset[int] | None = None,
) -> tuple[Tensor, Tensor, str]:
    if freq_token_ids is not None:
        freq_mask = torch.zeros(vocab_size, dtype=torch.bool)
        for tid in freq_token_ids:
            if 0 <= tid < vocab_size:
                freq_mask[tid] = True
        return freq_mask, ~freq_mask, f"frozen_{int(freq_mask.sum().item())}_vs_complement"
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
    return freq_mask, rare_mask, "dynamic_top10_bot50"


def dev_window_batch(
    dev_data: Tensor,
    start: int,
    stop: int,
    seq_len: int,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Stack contiguous next-token windows `start..stop-1` of `dev_data` into `(xb, yb)` long tensors."""
    xb = torch.stack([dev_data[i * seq_len : (i + 1) * seq_len] for i in range(start, stop)], dim=0)
    yb = torch.stack([dev_data[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(start, stop)], dim=0)
    return xb.to(device=device, dtype=torch.long), yb.to(device=device, dtype=torch.long)


def _iter_dev_batches(dev_data: Tensor, seq_len: int, batch_size: int) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield full windows in batches of `batch_size`, then one row holding the remaining target pairs."""
    n_pairs = max(0, int(dev_data.numel()) - 1)
    n_win = n_pairs // seq_len
    for w0 in range(0, n_win, batch_size):
        yield dev_window_batch(dev_data, w0, min(n_win, w0 + batch_size), seq_len)
    tail = n_win * seq_len
    if tail < n_pairs:
        yield dev_data[tail:n_pairs].unsqueeze(0), dev_data[tail + 1 : n_pairs + 1].unsqueeze(0)


@dataclass(frozen=True, slots=True)
class DevPanelTargets:
    """Per-target scores of the first scored dev targets, in corpus order (CPU tensors)."""

    targets: Tensor
    nll: Tensor
    correct: Tensor


@torch.no_grad()
def score_dev_panel_targets(
    model: AROLanguageModel | StandardGPTBaseline,
    dev_data: Tensor,
    cfg: FastLMPanelConfig,
) -> DevPanelTargets:
    """Score the first `cfg.num_targets` dev targets (only nonzero-byte ones when byte lengths are set)."""
    dev = module_device(model)
    text_mask = (
        None if cfg.token_byte_lengths is None else torch.tensor(cfg.token_byte_lengths, dtype=torch.long) > 0
    )
    parts: list[tuple[Tensor, Tensor, Tensor]] = []
    n_scored = 0
    for xb, yb in _iter_dev_batches(dev_data, cfg.seq_len, cfg.batch_size):
        if n_scored >= cfg.num_targets:
            break
        y_dev = yb.to(device=dev, dtype=torch.long)
        lps = lm_log_probs(model, xb.to(device=dev, dtype=torch.long))
        nll = (-lps.gather(dim=-1, index=y_dev.unsqueeze(-1)).squeeze(-1)).reshape(-1).to(torch.float64).cpu()
        correct = (lps.argmax(dim=-1) == y_dev).reshape(-1).cpu()
        y_flat = y_dev.reshape(-1).cpu()
        keep = torch.ones_like(y_flat, dtype=torch.bool) if text_mask is None else text_mask[y_flat]
        idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)[: cfg.num_targets - n_scored]
        parts.append((y_flat[idx], nll[idx], correct[idx]))
        n_scored += int(idx.numel())
    if cfg.token_byte_lengths is not None and n_scored < cfg.num_targets:
        raise ValueError(f"Exhausted dev_data after {n_scored} valid text targets; requested {cfg.num_targets}")
    if not parts:
        empty = torch.zeros(0, dtype=torch.long)
        return DevPanelTargets(empty, empty.to(torch.float64), empty.to(torch.bool))
    return DevPanelTargets(
        torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts])
    )


def summarize_dev_panel(
    scored: DevPanelTargets,
    dev_data: Tensor,
    vocab_size: int,
    split_ratio: tuple[int, int],
    cfg: FastLMPanelConfig,
) -> FastLMPanelReport:
    """Aggregate per-target dev scores into NLL, PPL, BPB, accuracy, and frequent/rare-token NLL."""
    freq_mask, rare_mask, bucket_def = _compute_freq_masks(dev_data, vocab_size, cfg.freq_token_ids)
    n_tok = int(scored.targets.numel())
    is_freq, is_rare = freq_mask[scored.targets], rare_mask[scored.targets]
    acct = build_bpb_accounting(
        float(scored.nll.sum().item()),
        max(1, n_tok),
        scored_utf8_bytes=(
            None
            if cfg.token_byte_lengths is None
            else exact_target_utf8_bytes(scored.targets, cfg.token_byte_lengths)
        ),
        split_ratio=split_ratio,
    )
    return FastLMPanelReport(
        num_targets=n_tok,
        mean_nll=acct.mean_nll,
        ppl=acct.ppl,
        bpb=0.0 if acct.bpb is None else acct.bpb,
        next_token_acc=float(scored.correct.sum().item()) / float(max(1, n_tok)),
        freq_token_nll=float(scored.nll[is_freq].sum().item()) / float(max(1, int(is_freq.sum().item()))),
        rare_token_nll=float(scored.nll[is_rare].sum().item()) / float(max(1, int(is_rare.sum().item()))),
        bpb_kind=acct.bpb_kind,
        frequency_bucket_def=bucket_def,
    )


def evaluate_fast_lm_panel(
    model: AROLanguageModel | StandardGPTBaseline,
    dev_data: Tensor,
    split_ratio: tuple[int, int],
    cfg: FastLMPanelConfig | None = None,
) -> FastLMPanelReport:
    """Score exact fixed `num_targets` dev tokens with frequent- vs. rare-token NLL breakdown.

    `split_ratio` is the split's `(num_tokens, num_utf8_bytes)`, used for the BPB estimate when no
    per-token byte lengths are given.
    """
    pcfg = FastLMPanelConfig() if cfg is None else cfg
    was_training = model.training
    _ = model.eval()
    try:
        scored = score_dev_panel_targets(model, dev_data, pcfg)
    finally:
        _ = model.train(was_training)
    return summarize_dev_panel(scored, dev_data, model.cfg.vocab_size, split_ratio, pcfg)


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


def select_long_docs(docs: Sequence[Sequence[int]], num_tokens: int, max_docs: int = 0) -> list[list[int]]:
    """Return the first `max_docs` (all when `<= 0`) docs with `>= num_tokens` tokens, cut to that length."""
    out: list[list[int]] = []
    for doc in docs:
        if len(doc) >= num_tokens:
            out.append(list(doc[:num_tokens]))
            if 0 < max_docs <= len(out):
                break
    return out


@dataclass(frozen=True, slots=True)
class LongContextScores:
    """Per-document sums of the final-window target NLL at one context length (float64 arrays)."""

    context_len: int
    intact: NDArray[np.float64]
    witness_off: NDArray[np.float64] | None
    corrupted: NDArray[np.float64] | None


def corrupt_oldest_half(docs: Sequence[Sequence[int]], context_len: int) -> list[list[int]]:
    """Replace the oldest `context_len // 2` tokens of each doc's final window with the next doc's.

    The donor tokens come from the same window positions of a different document, so the corrupted
    window keeps its length and its final targets. A document is never its own donor.
    """
    if len(docs) < 2:
        raise ValueError(f"Oldest-half corruption needs >= 2 documents (a distinct donor), got {len(docs)}")
    half = context_len // 2
    out: list[list[int]] = []
    for idx, doc in enumerate(docs):
        donor = docs[(idx + 1) % len(docs)][-(context_len + 1) :]
        out.append([*donor[:half], *doc[-(context_len + 1) :][half:]])
    return out


def _target_nll_sums(lp: Tensor, targets: Tensor, *, require_fp32: bool) -> NDArray[np.float64]:
    if require_fp32 and lp.dtype != torch.float32:
        raise ValueError(f"expected FP32 log-probs, got {lp.dtype}")
    nll = -lp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).to(torch.float64)
    return nll.sum(dim=-1).cpu().numpy()


@dataclass(frozen=True, slots=True)
class _WindowScorer:
    model: AROLanguageModel | StandardGPTBaseline
    session: StaticInferenceSession | None
    target_window: int
    require_fp32: bool
    batch_size: int

    def score(self, windows: Sequence[Sequence[int]], *, paired: bool) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Sum the NLL of each window's last `target_window` tokens given everything before them."""
        dev = module_device(self.model)
        on: list[NDArray[np.float64]] = []
        off: list[NDArray[np.float64]] = []
        for b0 in range(0, len(windows), self.batch_size):
            seqs = torch.tensor(windows[b0 : b0 + self.batch_size], dtype=torch.long, device=dev)
            inputs, targets = seqs[:, :-1], seqs[:, -self.target_window :]
            if paired and self.session is not None:
                lp_on, lp_off = self.session.forward_tail_log_probs_paired(inputs, n_tail=self.target_window)
                off.append(_target_nll_sums(lp_off, targets, require_fp32=self.require_fp32))
            elif self.session is not None:
                lp_on = self.session.forward_tail_log_probs(inputs, n_tail=self.target_window)
            else:
                lp_on = lm_log_probs(self.model, inputs)[:, -self.target_window :, :]
            on.append(_target_nll_sums(lp_on, targets, require_fp32=self.require_fp32))
        return np.concatenate(on), (np.concatenate(off) if off else None)


@torch.no_grad()
def score_long_context(  # noqa: PLR0913
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[Sequence[int]],
    context_lens: Sequence[int],
    target_window: int,
    *,
    session: StaticInferenceSession | None = None,
    corrupt: bool = False,
    witness_off: bool = False,
    require_fp32: bool = False,
    batch_size: int = 8,
) -> tuple[LongContextScores, ...]:
    """Score every doc's identical final `target_window` targets at each input length in `context_lens`.

    At input length `L` the window is the doc's last `L + 1` tokens: `L` inputs whose last
    `target_window` predictions are scored. `corrupt` also scores the window with its oldest half
    taken from a distinct donor document (`corrupt_oldest_half`). `witness_off` also scores witness
    OFF when `session` has a static witness; otherwise `witness_off` scores are None.
    """
    if not docs:
        raise ValueError("docs must be non-empty")
    if corrupt and len(docs) < 2:
        raise ValueError(f"Oldest-half corruption needs >= 2 documents (a distinct donor), got {len(docs)}")
    max_len = max(context_lens)
    if not 1 <= target_window <= min(context_lens):
        raise ValueError(f"target_window must be in 1..{min(context_lens)}, got {target_window}")
    if any(len(d) < max_len + 1 for d in docs):
        raise ValueError(f"Every document needs >= {max_len + 1} tokens for context length {max_len}")
    scorer = _WindowScorer(model, session, target_window, require_fp32, batch_size)
    paired = witness_off and session is not None and session.witness_static is not None
    out: list[LongContextScores] = []
    for ctx_len in context_lens:
        intact, off = scorer.score([d[-(ctx_len + 1) :] for d in docs], paired=paired)
        corrupted = scorer.score(corrupt_oldest_half(docs, ctx_len), paired=False)[0] if corrupt else None
        out.append(LongContextScores(ctx_len, intact, off, corrupted))
    return tuple(out)


@torch.no_grad()
def score_rolling_base(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[Sequence[int]],
    base_len: int,
    target_window: int,
    *,
    session: StaticInferenceSession | None = None,
) -> NDArray[np.float64]:
    """Sum each doc's final `target_window` target NLL, each predicted from only its `base_len` predecessors."""
    if any(len(d) - target_window < base_len for d in docs):
        raise ValueError(f"Every document needs >= {base_len + target_window} tokens for the rolling baseline")
    dev = module_device(model)
    sums: list[float] = []
    for doc in docs:
        end = len(doc)
        xb = torch.tensor([doc[t - base_len : t] for t in range(end - target_window, end)], dtype=torch.long, device=dev)
        yb = torch.tensor(doc[end - target_window :], dtype=torch.long, device=dev)
        lps = (
            session.forward_tail_log_probs(xb, n_tail=1)[:, 0, :]
            if session is not None
            else lm_log_probs(model, xb)[:, -1, :]
        )
        sums.append(float(-lps.gather(dim=-1, index=yb.unsqueeze(-1)).to(torch.float64).sum().item()))
    return np.asarray(sums, dtype=np.float64)


def evaluate_doc_long_context(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[Sequence[int]],
    split_ratio: tuple[int, int],
    cfg: LongContextConfig | None = None,
) -> LongContextReport:
    """Evaluate identical final `target_window` targets against a genuine rolling-base_len baseline.

    Uses the first `cfg.max_docs` docs long enough for the largest length. Corrupted-context scores at
    lengths above the baseline need a distinct donor, so those configurations require `>= 2` docs.
    """
    lcfg = LongContextConfig() if cfg is None else cfg
    base_len, window = lcfg.lengths[0], lcfg.target_window
    eligible = select_long_docs(docs, lcfg.lengths[-1] + 1, lcfg.max_docs)
    if not eligible:
        raise ValueError(f"No documents have >= {lcfg.lengths[-1] + 1} tokens")
    was_training = model.training
    _ = model.eval()
    try:
        session = build_eval_session(model, compile_backbone=False)
        base_sum = score_rolling_base(model, eligible, base_len, window, session=session)
        scored = score_long_context(model, eligible, lcfg.lengths[:1], window, session=session)
        if len(lcfg.lengths) > 1:
            scored += score_long_context(model, eligible, lcfg.lengths[1:], window, session=session, corrupt=True)
    finally:
        _ = model.train(was_training)
    total_targets = len(eligible) * window
    scored_bytes = (
        None
        if lcfg.token_byte_lengths is None
        else sum(exact_target_utf8_bytes(d[-window:], lcfg.token_byte_lengths) for d in eligible)
    )
    base_nll = float(base_sum.sum()) / float(total_targets)
    return LongContextReport(
        num_docs=len(eligible),
        target_window=window,
        total_targets=total_targets,
        base_len=base_len,
        base_nll=base_nll,
        results=_long_context_rows(scored, base_nll, (total_targets, scored_bytes), split_ratio),
    )


def _long_context_rows(
    scored: Sequence[LongContextScores],
    base_nll: float,
    targets_and_bytes: tuple[int, int | None],
    split_ratio: tuple[int, int],
) -> tuple[LongContextLengthResult, ...]:
    total_targets, scored_bytes = targets_and_bytes
    rows: list[LongContextLengthResult] = []
    for sc in scored:
        inll = float(sc.intact.sum()) / float(total_targets)
        cnll = inll if sc.corrupted is None else float(sc.corrupted.sum()) / float(total_targets)
        acct = build_bpb_accounting(
            inll * float(total_targets), total_targets, scored_utf8_bytes=scored_bytes, split_ratio=split_ratio
        )
        rows.append(
            LongContextLengthResult(
                context_len=sc.context_len,
                intact_nll=inll,
                intact_bpb=0.0 if acct.bpb is None else acct.bpb,
                corrupted_nll=cnll,
                g_context=base_nll - inll,
                g_distant=cnll - inll,
                bpb_kind=acct.bpb_kind,
            )
        )
    return tuple(rows)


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
            difficulty=1,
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
        sc = score_rendered_example(
            item.ex,
            item.group_id,
            lp_mat[row_idx],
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


def _encode_suite_items(tokenizer: Tokenizer, suite: DeepReasoningSuite) -> list[_EncodedItem]:
    items = [
        _EncodedItem(ex, grp.group_id, is_const, tuple(int(i) for i in tokenizer.encode(ex.prompt).ids))
        for grp in suite.groups
        for is_const, examples in ((False, grp.examples), (True, grp.constituent_examples))
        for ex in examples
    ]
    items.sort(key=lambda it: len(it.ids))
    return items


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
    dev = module_device(model)
    items = _encode_suite_items(tokenizer, suite)
    acc: dict[str, tuple[list[ExampleScore], list[ExampleScore]]] = {}
    rec_branch = (
        model.recursive_branch
        if isinstance(model, AROLanguageModel) and sweep_recursive
        else None
    )
    was_training = model.training
    _ = model.eval()
    try:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            padded, last_pos = _pad_batch_ids(chunk, dev)
            if rec_branch is not None and isinstance(model, AROLanguageModel):
                _score_recursive_batch(model, rec_branch, chunk, (padded, last_pos), acc)
            else:
                lp_last = _gather_last_positions(lm_log_probs(model, padded), last_pos)
                _append_condition_scores(chunk, "default", lp_last, None, acc)
    finally:
        _ = model.train(was_training)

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
        log_gamma_time = cast("Tensor", layer.attn.log_gamma_time)
        wd = work_float_dtype(log_gamma_time.dtype)
        raw = log_gamma_time.detach().to(wd)
        eff = (
            0.05 * alg_positive(raw)
            if layer.attn.cfg.attn_kernel == "algebraic"
            else torch.exp(raw.clamp(-4.0, 3.0))
        )
        coeffs.extend(float(eff[i].item()) for i in range(eff.numel()))
    return tuple(coeffs)


def mean_prompt_write_gate(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    prompts: Sequence[str],
) -> float:
    """Mean effective recursive write gate at the last position of each prompt."""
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
            ans_gate = mean_prompt_write_gate(model, tokenizer, answerable_prompts)
        unans_gate = mean_prompt_write_gate(model, tokenizer, UNANSWERABLE_PROMPTS)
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
    was_training = model.training
    _ = model.eval()
    try:
        dev = model.token_emb.device
        xb = dev_xb.to(dev)
        ws_stats = _workspace_layer_stats(model, xb, dev_yb.to(dev))
        vg_stats = _vocab_geometry_stats(model.token_emb, ws_stats[0])
        rec_stats = _collect_recursive_observables(model, xb, tokenizer, answerable_prompts)
        sim_err = measure_sim_invariance_breakdown(model, xb[:2, : min(16, xb.shape[1])]).max_error
    finally:
        _ = model.train(was_training)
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
        sim_invariance_error=sim_err,
        recursive_endpoint_dispersion=rec_stats[0],
        recursive_dir_fwd=rec_stats[1],
        recursive_dir_inv=rec_stats[2],
        prose_write_gate=rec_stats[3],
        answerable_write_gate=rec_stats[4],
        unanswerable_write_gate=rec_stats[5],
    )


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


def _tier_b_long_context(
    model: AROLanguageModel | StandardGPTBaseline,
    long_docs: Sequence[LongDocumentRecord],
    split_ratio: tuple[int, int],
    cfg: TierBSnapshotConfig,
) -> LongContextReport | None:
    lcfg = LongContextConfig(cfg.long_doc_lengths, cfg.long_doc_target_window, cfg.long_doc_max_docs)
    docs = select_long_docs([d.token_ids for d in long_docs], lcfg.lengths[-1] + 1, lcfg.max_docs)
    # Corrupted-context scores need a distinct donor document.
    if len(docs) < 2:
        return None
    return evaluate_doc_long_context(model, docs, split_ratio, lcfg)


def _load_dev_split(corpus_dir: Path, manifest: PackedCorpusManifest) -> tuple[Tensor, tuple[int, int]]:
    """Load the dev tokens and their `(num_tokens, num_utf8_bytes)` BPB ratio."""
    split = select_eval_split(manifest, "dev")
    return load_token_tensor(corpus_dir / split.filename, token_dtype=manifest.token_dtype), (
        split.num_tokens,
        split.num_utf8_bytes,
    )


def run_tier_b_snapshot(
    checkpoint_path: Path,
    cfg: TierBSnapshotConfig,
    *,
    device: str = "cpu",
    output_json: Path | None = None,
) -> TierBSnapshotReport:
    """Run the complete Tier B / Tier C scaling snapshot on one saved checkpoint.

    The long-context probe is skipped (`None`) when fewer than two long documents qualify.
    """
    t0 = time.perf_counter()
    loaded = load_checkpoint(checkpoint_path, device=device)
    model = loaded.model
    tokenizer = Tokenizer.from_file(str(cfg.tokenizer_path))
    manifest = verify_corpus_manifest(cfg.corpus_dir, verify_train=False)
    dev_data, split_ratio = _load_dev_split(cfg.corpus_dir, manifest)

    lm_panel = evaluate_fast_lm_panel(
        model,
        dev_data,
        split_ratio,
        FastLMPanelConfig(cfg.num_lm_targets, cfg.lm_seq_len, cfg.lm_batch_size),
    )
    long_ctx = _tier_b_long_context(model, load_long_documents(cfg.corpus_dir, manifest), split_ratio, cfg)
    suites = build_tier_b_reasoning_suites(
        tokenizer, num_groups=cfg.reasoning_groups, seed=cfg.seed, pool_split=cfg.reasoning_pool_split
    )
    reasoning = {
        cell: evaluate_suite_batched_fast(model, tokenizer, suite, batch_size=cfg.reasoning_batch_size)
        for cell, suite in suites.items()
    }
    geo_xb, geo_yb = dev_window_batch(
        dev_data, 0, min(4, max(1, (int(dev_data.numel()) - 1) // cfg.lm_seq_len)), cfg.lm_seq_len
    )
    report = TierBSnapshotReport(
        checkpoint_path=str(checkpoint_path),
        model_kind=loaded.kind,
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
