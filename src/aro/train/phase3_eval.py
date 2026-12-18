"""Phase 3 exact-byte LM evaluation, rolling-1024 context scoring, and causal copy controls.

Implements Gate 0A exact short-LM evaluation and Step 2 causal long-context controls per
`src/aro/PHASE3.md`:
  - Exact per-document short-LM scoring starting with context-only EOD, partitioning
    next-token pairs into successive `seq_len` windows with masked final partial windows,
    zero artificial targets, exact per-target UTF-8 byte sums, and ratio-of-sums NLL/BPB.
  - Exact rolling-1024 long-context scoring where EVERY target `t` receives `D` of exact
    length `long_len - base_len` (`896`) and `R` of exact length `base_len` (`128`).
  - Answer-blind successor edits, target-conditioned bigram removal (with exact unigram
    multiset preservation and zero-match verification), distance/frequency-matched shams,
    and an empirical distant-prefix unigram/bigram cache baseline.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from aro.data.phase3_corpus import ExactEvalDocument, decode_token_ids_to_bytes
from aro.geometry import work_float_dtype
from aro.models.aro_lm import AROLanguageModel, to_lm_log_probs
from aro.telemetry import uncapped_ppl
from aro.train.modal_eval import build_eval_session

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from aro.inference import StaticInferenceSession
    from aro.models.baselines import StandardGPTBaseline


@dataclass(frozen=True, slots=True)
class ExactDocScore:
    """Exact per-document short-LM score record (zero artificial targets)."""

    doc_id: str
    num_text_targets: int
    num_utf8_bytes: int
    sum_nll: float
    scored_bytes_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class ExactPanelEvalResult:
    """Ratio-of-sums short-LM panel summary with per-document exact accounting."""

    num_docs: int
    num_text_targets: int
    num_utf8_bytes: int
    sum_nll: float
    nll: float
    bpb: float
    ppl: float
    top1_acc: float
    freq_nll: float
    rare_nll: float
    docs: tuple[ExactDocScore, ...]


@dataclass(frozen=True, slots=True)
class ExactPanelEvalConfig:
    """Configuration for exact short-LM panel scoring."""

    eod_id: int
    seq_len: int = 128
    max_targets: int | None = None
    batch_windows: int = 32
    top256_mask: Tensor | None = None
    byte_table: Sequence[bytes] | None = None


@dataclass(slots=True)
class _PanelAccum:
    doc_sums: list[float]
    top1_correct: int = 0
    freq_sum: float = 0.0
    freq_cnt: int = 0
    rare_sum: float = 0.0
    rare_cnt: int = 0


def _model_log_probs(model: AROLanguageModel | StandardGPTBaseline, xb: Tensor) -> Tensor:
    if isinstance(model, AROLanguageModel):
        return to_lm_log_probs(model.forward(xb), already_log_probs=model.outputs_log_probs)
    logits = model.forward(xb)
    return torch.log_softmax(logits.to(work_float_dtype(logits.dtype)), dim=-1)


def _tail_log_probs(
    model: AROLanguageModel | StandardGPTBaseline,
    xb: Tensor,
    *,
    n_tail: int,
    session: StaticInferenceSession | None,
) -> Tensor:
    if session is not None:
        return session.forward_tail_log_probs(xb, n_tail=n_tail)
    return _model_log_probs(model, xb)[:, -n_tail:, :]


def _build_doc_windows(
    doc: ExactEvalDocument,
    *,
    eod_id: int,
    seq_len: int,
) -> list[tuple[list[int], list[int], int]]:
    seq = [int(eod_id), *doc.token_ids]
    n_tgt = len(doc.token_ids)
    windows: list[tuple[list[int], list[int], int]] = []
    for start in range(0, n_tgt, seq_len):
        end = min(n_tgt, start + seq_len)
        valid = end - start
        x_win = seq[start:end]
        y_win = seq[start + 1 : end + 1]
        if valid < seq_len:
            pad = seq_len - valid
            x_win = [*x_win, *([int(eod_id)] * pad)]
            y_win = [*y_win, *([0] * pad)]
        windows.append((x_win, y_win, valid))
    return windows


def _select_docs_for_eval(
    docs: Sequence[ExactEvalDocument],
    max_targets: int | None,
) -> list[ExactEvalDocument]:
    if max_targets is None:
        return list(docs)
    selected: list[ExactEvalDocument] = []
    rem = max_targets
    for doc in docs:
        if rem <= 0:
            break
        if doc.num_text_targets > rem:
            raise ValueError(
                "max_targets must fall on a document boundary or pass pre-sliced ExactEvalDocuments"
            )
        selected.append(doc)
        rem -= doc.num_text_targets
    return selected


def _scored_digest(doc: ExactEvalDocument, byte_table: Sequence[bytes] | None) -> str | None:
    """Hash the scored prefix, including partial UTF-8 characters, before normalization."""
    if doc.num_text_targets != len(doc.token_ids):
        raise ValueError(f"Wrong target count for {doc.doc_id}")
    if byte_table is None:
        return None
    if any(not 0 <= t < len(byte_table) or not byte_table[t] for t in doc.token_ids):
        raise ValueError(f"Invalid or special token in text targets for {doc.doc_id}")
    raw = decode_token_ids_to_bytes(doc.token_ids, byte_table)
    if len(raw) != doc.num_utf8_bytes:
        raise ValueError(f"Wrong byte count for {doc.doc_id}")
    return hashlib.sha256(raw).hexdigest()


def _finalize_panel_result(
    docs: Sequence[ExactEvalDocument],
    acc: _PanelAccum,
    byte_table: Sequence[bytes] | None = None,
) -> ExactPanelEvalResult:
    doc_scores = tuple(
        ExactDocScore(
            d.doc_id, d.num_text_targets, d.num_utf8_bytes, acc.doc_sums[i], _scored_digest(d, byte_table)
        )
        for i, d in enumerate(docs)
    )
    tot_tgt = sum(d.num_text_targets for d in doc_scores)
    tot_bytes = sum(d.num_utf8_bytes for d in doc_scores)
    tot_nll = sum(d.sum_nll for d in doc_scores)
    if tot_tgt <= 0 or tot_bytes <= 0:
        raise ValueError("Panel must contain at least one scored target and UTF-8 byte")
    mean_nll = tot_nll / float(tot_tgt)
    return ExactPanelEvalResult(
        num_docs=len(doc_scores),
        num_text_targets=tot_tgt,
        num_utf8_bytes=tot_bytes,
        sum_nll=tot_nll,
        nll=mean_nll,
        bpb=tot_nll / (math.log(2.0) * float(tot_bytes)),
        ppl=uncapped_ppl(mean_nll),
        top1_acc=float(acc.top1_correct) / float(tot_tgt),
        freq_nll=(acc.freq_sum / float(acc.freq_cnt)) if acc.freq_cnt > 0 else 0.0,
        rare_nll=(acc.rare_sum / float(acc.rare_cnt)) if acc.rare_cnt > 0 else 0.0,
        docs=doc_scores,
    )


def reduce_dev_windows(
    nll: Tensor,
    targets: Tensor,
    predictions: Tensor,
    valid_lengths: Sequence[int],
    top_mask: Tensor | None,
) -> Tensor:
    """Return FP64 rows of NLL, correct, frequent NLL/count and rare NLL/count.

    Keep rows separate until host accumulation to preserve document and window
    ordering. Mask before summation so padding contributes no targets or NaNs.
    """
    lengths = torch.tensor(valid_lengths, device=nll.device)
    valid = torch.arange(nll.shape[1], device=nll.device) < lengths[:, None]
    correct = ((targets == predictions) & valid).sum(dim=1)
    values = nll.to(torch.float64)
    if top_mask is None:
        frequent = rare = torch.zeros_like(valid)
    else:
        common = top_mask[targets]
        frequent, rare = valid & common, valid & ~common

    # A sum of L widened FP32 numbers needs 24 significand bits, their
    # exponent spread and up to ceil(log2 L) carry bits. Reordering the
    # reduction is exact only when those fit in FP64. Check once per batch.
    magnitudes = values.abs().masked_fill(~valid, 0.0)
    smallest = magnitudes.masked_fill(magnitudes == 0, math.inf).amin(dim=1)
    spread = 53 - 24 - (values.shape[1] - 1).bit_length()
    exact = nll.dtype != torch.float64 and bool(
        torch.all(torch.le(magnitudes.amax(dim=1), smallest * math.ldexp(1.0, spread)))
    )
    freq_counts, rare_counts = frequent.sum(1), rare.sum(1)

    def totals(mask: Tensor, counts: Tensor) -> Tensor:
        if top_mask is None:
            return values.new_zeros(values.shape[0])
        if exact:
            return values.masked_fill(~mask, 0.0).sum(dim=1)
        # Compact each row in token order. A per-row CUDA boolean index
        # would synchronize the device once for every dynamic output size.
        indices = (~mask).long().argsort(dim=1, stable=True)
        packed = values.gather(1, indices)
        sizes = cast("list[int]", counts.cpu().numpy().tolist())
        return torch.stack([v[:n].sum() for v, n in zip(packed, sizes, strict=True)])

    nll_sum = (
        values.masked_fill(~valid, 0.0).sum(dim=1)
        if exact else torch.stack([v[:n].sum() for v, n in zip(values, valid_lengths, strict=True)])
    )
    return torch.stack(
        (nll_sum, correct, totals(frequent, freq_counts), freq_counts, totals(rare, rare_counts), rare_counts),
        dim=1,
    )


@torch.no_grad()
def evaluate_exact_doc_panel(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[ExactEvalDocument],
    cfg: ExactPanelEvalConfig,
    *,
    device: torch.device,
) -> ExactPanelEvalResult:
    """Evaluate exact per-document short-LM NLL/BPB/PPL with zero artificial targets."""
    if cfg.seq_len <= 0 or cfg.batch_windows <= 0:
        raise ValueError("seq_len and batch_windows must be positive")
    _ = model.eval()
    selected = _select_docs_for_eval(docs, cfg.max_targets)
    flat_meta: list[tuple[int, int]] = []
    flat_x: list[list[int]] = []
    flat_y: list[list[int]] = []
    for doc_idx, doc in enumerate(selected):
        for x_w, y_w, valid in _build_doc_windows(doc, eod_id=cfg.eod_id, seq_len=cfg.seq_len):
            flat_meta.append((doc_idx, valid))
            flat_x.append(x_w)
            flat_y.append(y_w)

    acc = _PanelAccum(doc_sums=[0.0] * len(selected))
    top_mask = cfg.top256_mask.to(device=device) if cfg.top256_mask is not None else None
    for b0 in range(0, len(flat_x), cfg.batch_windows):
        b1 = min(len(flat_x), b0 + cfg.batch_windows)
        xb = torch.tensor(flat_x[b0:b1], dtype=torch.long, device=device)
        yb = torch.tensor(flat_y[b0:b1], dtype=torch.long, device=device)
        lps = _model_log_probs(model, xb)
        nll_tok = -lps.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1)
        meta = flat_meta[b0:b1]
        metrics = reduce_dev_windows(
            nll_tok, yb, lps.argmax(dim=-1), [valid for _, valid in meta], top_mask
        )
        rows = cast("list[list[float]]", metrics.cpu().numpy().tolist())
        for (doc_idx, _), row in zip(meta, rows, strict=True):
            acc.doc_sums[doc_idx] += row[0]
            acc.top1_correct += int(row[1])
            acc.freq_sum += row[2]
            acc.freq_cnt += int(row[3])
            acc.rare_sum += row[4]
            acc.rare_cnt += int(row[5])
    return _finalize_panel_result(selected, acc, cfg.byte_table)


@torch.no_grad()
def evaluate_exact_doc_panel_serial(
    model: AROLanguageModel | StandardGPTBaseline,
    docs: Sequence[ExactEvalDocument],
    *,
    eod_id: int,
    device: torch.device,
    seq_len: int = 128,
) -> ExactPanelEvalResult:
    """Evaluate exact per-document short-LM loss serially without padding as a reference."""
    _ = model.eval()
    acc = _PanelAccum(doc_sums=[0.0] * len(docs))
    for doc_idx, doc in enumerate(docs):
        seq = [int(eod_id), *doc.token_ids]
        n_tgt = len(doc.token_ids)
        for start in range(0, n_tgt, seq_len):
            end = min(n_tgt, start + seq_len)
            xb = torch.tensor([seq[start:end]], dtype=torch.long, device=device)
            yb = torch.tensor([seq[start + 1 : end + 1]], dtype=torch.long, device=device)
            lps = _model_log_probs(model, xb)
            nll_tok = -lps.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1).to(torch.float64)
            acc.doc_sums[doc_idx] += float(nll_tok.sum().item())
            acc.top1_correct += int((lps.argmax(dim=-1) == yb).sum().item())
    return _finalize_panel_result(docs, acc)


def slice_exact_panel_targets(
    docs: Sequence[ExactEvalDocument],
    byte_lengths: Sequence[int],
    *,
    max_targets: int,
) -> list[ExactEvalDocument]:
    """Slice an exact document panel to the first `max_targets` text targets with exact bytes."""
    if max_targets <= 0:
        raise ValueError("max_targets must be positive")
    out: list[ExactEvalDocument] = []
    rem = max_targets
    for doc in docs:
        if rem <= 0:
            break
        if doc.num_text_targets <= rem:
            out.append(doc)
            rem -= doc.num_text_targets
        else:
            ids = doc.token_ids[:rem]
            out.append(
                ExactEvalDocument(
                    doc_id=doc.doc_id,
                    source_id=doc.source_id,
                    normalized_sha256=doc.normalized_sha256,
                    token_ids=ids,
                    num_text_targets=len(ids),
                    num_utf8_bytes=sum(int(byte_lengths[tid]) for tid in ids),
                )
            )
            rem = 0
    return out


def paired_doc_ratio_bootstrap(
    docs_a: Sequence[ExactDocScore],
    docs_b: Sequence[ExactDocScore],
    *,
    num_resamples: int = 10_000,
    seed: int = 42,
    bpb_only: bool = False,
) -> dict[str, float]:
    """Compute paired whole-document ratio-of-sums intervals for A minus B.

    Use bpb_only across tokenizers. This requires byte_table at evaluation
    time and permits different token counts for byte-identical scored spans.
    The default assumes the same tokenizer and target sequence.
    """
    if len(docs_a) != len(docs_b) or not docs_a:
        raise ValueError("docs_a and docs_b must be non-empty and identically aligned")
    if num_resamples <= 0 or len({d.doc_id for d in docs_a}) != len(docs_a):
        raise ValueError("Expected positive resamples and unique document IDs")
    for da, db in zip(docs_a, docs_b, strict=True):
        if (da.doc_id, da.num_utf8_bytes, da.scored_bytes_sha256) != (
            db.doc_id, db.num_utf8_bytes, db.scored_bytes_sha256
        ):
            raise ValueError(f"Mismatched document alignment: {da.doc_id} vs {db.doc_id}")
        if bpb_only and not da.scored_bytes_sha256:
            raise ValueError("BPB-only pairing requires a scored byte digest for every document")
        if not bpb_only and da.num_text_targets != db.num_text_targets:
            raise ValueError(f"Mismatched target counts for {da.doc_id}")
        if min(da.num_text_targets, db.num_text_targets, da.num_utf8_bytes) <= 0 or not (
            math.isfinite(da.sum_nll) and math.isfinite(db.sum_nll)
        ):
            raise ValueError(f"Invalid counts or loss for {da.doc_id}")
    tgts = np.asarray([d.num_text_targets for d in docs_a], dtype=np.float64)
    nbytes = np.asarray([d.num_utf8_bytes for d in docs_a], dtype=np.float64)
    sa = np.asarray([d.sum_nll for d in docs_a], dtype=np.float64)
    sb = np.asarray([d.sum_nll for d in docs_b], dtype=np.float64)

    # Bound temporary memory for larger panels without changing the draw order.
    rng = np.random.default_rng(seed)
    batch = max(1, 1_000_000 // len(docs_a))
    diff_bpb = np.empty(num_resamples)
    diff_nll = np.empty(num_resamples)
    delta = sa - sb
    for start in range(0, num_resamples, batch):
        stop = min(start + batch, num_resamples)
        idx = rng.integers(0, len(docs_a), size=(stop - start, len(docs_a)))
        boot_d = delta[idx].sum(axis=1)
        diff_bpb[start:stop] = boot_d / (math.log(2.0) * nbytes[idx].sum(axis=1))
        if not bpb_only:
            diff_nll[start:stop] = boot_d / tgts[idx].sum(axis=1)
    tot_t = float(tgts.sum())
    tot_b = math.log(2.0) * float(nbytes.sum())
    result = {
        "n_docs": float(len(docs_a)),
        "bpb_a": float(sa.sum()) / tot_b,
        "bpb_b": float(sb.sum()) / tot_b,
        "diff_bpb": float(delta.sum()) / tot_b,
        "diff_bpb_ci95_lo": float(np.percentile(diff_bpb, 2.5)),
        "diff_bpb_ci95_hi": float(np.percentile(diff_bpb, 97.5)),
    }
    if bpb_only:
        return result
    return {
        **result,
        "nll_a": float(sa.sum()) / tot_t,
        "nll_b": float(sb.sum()) / tot_t,
        "diff_nll": float(delta.sum()) / tot_t,
        "diff_nll_ci95_lo": float(np.percentile(diff_nll, 2.5)),
        "diff_nll_ci95_hi": float(np.percentile(diff_nll, 97.5)),
    }


@dataclass(frozen=True, slots=True)
class LongTargetStratum:
    """Original-text transition membership for one Step 2 long-context target."""

    in_distant_bigram: bool
    in_recent_bigram: bool
    in_distant_unigram: bool
    in_seam_bigram: bool
    category: str


def classify_long_target_strata(
    span: Sequence[int],
    *,
    base_len: int = 128,
    long_len: int = 1024,
    n_targets: int = 32,
) -> list[LongTargetStratum]:
    """Freeze transition/unigram strata on original `span` (`len >= long_len + n_targets`)."""
    if len(span) < long_len + n_targets:
        raise ValueError(f"Span length {len(span)} < required {long_len + n_targets}")
    out: list[LongTargetStratum] = []
    for t in range(long_len, long_len + n_targets):
        d_slice = span[t - long_len : t - base_len]
        r_slice = span[t - base_len : t]
        prev_tok = int(span[t - 1])
        tgt = int(span[t])
        d_bi = _count_internal_bigrams(d_slice, prev_tok, tgt) > 0
        r_bi = _count_internal_bigrams(r_slice, prev_tok, tgt) > 0
        seam = int(d_slice[-1]) == prev_tok and int(r_slice[0]) == tgt
        d_uni = any(int(tok) == tgt for tok in d_slice)
        if d_bi and r_bi:
            cat = "both_bigram"
        elif d_bi:
            cat = "distant_bigram_only"
        elif r_bi:
            cat = "recent_bigram_only"
        else:
            cat = "neither_bigram"
        out.append(LongTargetStratum(d_bi, r_bi, d_uni, seam, cat))
    return out


@dataclass(frozen=True, slots=True)
class RollingScoreOptions:
    """Execution options for `score_exact_rolling_windows`."""

    batch_size: int = 16
    return_probs: bool = False
    session: StaticInferenceSession | None = None


@torch.no_grad()
def score_exact_rolling_windows(
    model: AROLanguageModel | StandardGPTBaseline,
    contexts: Sequence[Sequence[int]],
    targets: Sequence[int],
    *,
    device: torch.device,
    options: RollingScoreOptions | None = None,
) -> tuple[np.ndarray, Tensor | None]:
    """Score exact equal-length contexts `(N, L)` -> target NLLs `(N,)` and optional probs."""
    if len(contexts) != len(targets) or not contexts:
        raise ValueError("contexts and targets must be non-empty and equal length")
    opts = RollingScoreOptions() if options is None else options
    _ = model.eval()
    sess = (
        build_eval_session(model, compile_backbone=device.type == "cuda")
        if opts.session is None
        else opts.session
    )
    nlls: list[Tensor] = []
    prob_chunks: list[Tensor] = []
    for b0 in range(0, len(contexts), opts.batch_size):
        b1 = min(len(contexts), b0 + opts.batch_size)
        xb = torch.tensor(contexts[b0:b1], dtype=torch.long, device=device)
        yb = torch.tensor(targets[b0:b1], dtype=torch.long, device=device)
        lp = _tail_log_probs(model, xb, n_tail=1, session=sess)[:, 0, :]
        nlls.append(-lp.gather(dim=-1, index=yb.unsqueeze(-1)).squeeze(-1).to(torch.float64))
        if opts.return_probs:
            prob_chunks.append(torch.exp(lp.to(torch.float64)).cpu())
    all_nll = torch.cat(nlls, dim=0).cpu().numpy()
    all_probs = torch.cat(prob_chunks, dim=0) if opts.return_probs else None
    return all_nll, all_probs


def _pos_quartile(pos: int, length: int) -> int:
    return min(3, (pos * 4) // max(1, length))


def _freq_bucket(count: int) -> int:
    if count <= 1:
        return 0
    if count <= 4:
        return 1
    return 2


def _count_internal_bigrams(seq: Sequence[int], prev_tok: int, target_tok: int) -> int:
    return sum(
        1
        for k in range(len(seq) - 1)
        if int(seq[k]) == prev_tok and int(seq[k + 1]) == target_tok
    )


def _token_counts(seq: Sequence[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for tok in seq:
        counts[int(tok)] = counts.get(int(tok), 0) + 1
    return counts


def _changed_bin_histogram(
    orig: Sequence[int],
    modified: Sequence[int],
    counts: dict[int, int],
) -> dict[tuple[int, int], int]:
    """Return exact `(pos_quartile, freq_bucket)` multiset over positions where `modified[i] != orig[i]`."""
    n = len(orig)
    hist: dict[tuple[int, int], int] = {}
    for i, (old_tok, new_tok) in enumerate(zip(orig, modified, strict=True)):
        if old_tok != new_tok:
            key = (_pos_quartile(i, n), _freq_bucket(counts[old_tok]))
            hist[key] = hist.get(key, 0) + 1
    return hist


def _idx_ok_non_adjacent(idx: int, used: set[int], *, avoid_pos: int | None = None) -> bool:
    if idx in used or (idx - 1) in used or (idx + 1) in used:
        return False
    return avoid_pos is None or abs(idx - avoid_pos) >= 2


def _pick_exact_matched_sham_pair(
    pool: Sequence[int],
    used: set[int],
    bin_a: tuple[int, int],
    bin_b: tuple[int, int],
    ctx: tuple[Sequence[int], dict[int, int], int],
) -> tuple[int, int] | None:
    """Pick disjoint non-adjacent `(ca, cb)` in `pool` matching exact `(bin_a, bin_b)` with `orig[ca] != orig[cb]`."""
    orig, counts, n = ctx
    cand_a = [
        i
        for i in pool
        if _idx_ok_non_adjacent(i, used)
        and (_pos_quartile(i, n), _freq_bucket(counts[orig[i]])) == bin_a
    ]
    if not cand_a:
        return None
    cand_b = [
        j
        for j in pool
        if _idx_ok_non_adjacent(j, used)
        and (_pos_quartile(j, n), _freq_bucket(counts[orig[j]])) == bin_b
    ]
    if not cand_b:
        return None
    for ca in cand_a:
        tok_a = orig[ca]
        for cb in cand_b:
            if abs(cb - ca) >= 2 and orig[cb] != tok_a:
                return ca, cb
    return None


def _apply_exact_matched_sham_swaps(
    orig: Sequence[int],
    edit_bins_pairs: Sequence[tuple[tuple[int, int], tuple[int, int]]],
    safe_pool: Sequence[int],
    *,
    seed: int,
) -> tuple[list[int], int]:
    """Apply strictly bin-matched, non-identical-token sham swaps without unmatched fallback."""
    sham = list(orig)
    counts = _token_counts(orig)
    ctx = (orig, counts, len(orig))
    pool = list(safe_pool)
    random.Random(seed).shuffle(pool)  # noqa: S311
    used: set[int] = set()
    done = 0
    for bin_a, bin_b in edit_bins_pairs:
        pair = _pick_exact_matched_sham_pair(pool, used, bin_a, bin_b, ctx)
        if pair is None:
            break
        ca, cb = pair
        sham[ca], sham[cb] = sham[cb], sham[ca]
        used.add(ca)
        used.add(cb)
        done += 1
    return sham, done


@dataclass(frozen=True, slots=True)
class EditControlPair:
    """Matched edited distant prefix and distance/frequency-matched sham prefix."""

    edited_d: tuple[int, ...]
    sham_d: tuple[int, ...]
    num_swaps: int
    feasible: bool
    original_matches: int
    edited_matches: int
    sham_matches: int


def _find_matched_edit_and_sham(
    s_pos: int,
    pools: tuple[Sequence[int], Sequence[int]],
    used: tuple[set[int], set[int]],
    edited: Sequence[int],
    ctx: tuple[Sequence[int], dict[int, int], int],
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Find a non-adjacent edit partner for `s_pos` together with an exact bin-matched sham pair."""
    non_succ, sham_pool = pools
    used_edit, used_sham = used
    orig, counts, n = ctx
    bin_s = (_pos_quartile(s_pos, n), _freq_bucket(counts[orig[s_pos]]))
    for partner in non_succ:
        if not _idx_ok_non_adjacent(partner, used_edit, avoid_pos=s_pos):
            continue
        if edited[partner] == edited[s_pos]:
            continue
        bin_p = (_pos_quartile(partner, n), _freq_bucket(counts[orig[partner]]))
        sham_pair = _pick_exact_matched_sham_pair(sham_pool, used_sham, bin_s, bin_p, ctx)
        if sham_pair is not None:
            return (s_pos, partner), sham_pair
    return None


def _run_answer_blind_loop(
    orig: list[int],
    succ_pos: list[int],
    non_succ: list[int],
    *,
    seed: int,
    max_swaps: int,
) -> tuple[list[int], list[int], int]:
    counts = _token_counts(orig)
    ctx = (orig, counts, len(orig))
    sham_pool = list(non_succ)
    random.Random(seed + 17).shuffle(sham_pool)  # noqa: S311
    edited, sham = list(orig), list(orig)
    used_edit: set[int] = set()
    used_sham: set[int] = set()
    num_swaps = 0
    remaining_succ = set(succ_pos)
    for s_pos in succ_pos:
        remaining_succ.discard(s_pos)
        if num_swaps >= max_swaps or not _idx_ok_non_adjacent(s_pos, used_edit):
            continue
        safe_partners = [
            p for p in non_succ if (p - 1) not in remaining_succ and (p + 1) not in remaining_succ
        ]
        matched = _find_matched_edit_and_sham(
            s_pos, (safe_partners, sham_pool), (used_edit, used_sham), edited, ctx
        )
        if matched is None:
            matched = _find_matched_edit_and_sham(
                s_pos, (non_succ, sham_pool), (used_edit, used_sham), edited, ctx
            )
        if matched is None:
            continue
        (ep_a, ep_b), (sp_a, sp_b) = matched
        edited[ep_a], edited[ep_b] = edited[ep_b], edited[ep_a]
        sham[sp_a], sham[sp_b] = sham[sp_b], sham[sp_a]
        used_edit.update((ep_a, ep_b))
        used_sham.update((sp_a, sp_b))
        num_swaps += 1
    return edited, sham, num_swaps


def answer_blind_successor_edit(
    d_prefix: Sequence[int],
    prev_tok: int,
    *,
    seed: int,
    max_swaps: int = 32,
) -> EditControlPair:
    """Swap interior successors of `prev_tok` in `D` answer-blindly, with an exact matched sham."""
    orig = [int(x) for x in d_prefix]
    n = len(orig)
    if n < 6:
        return EditControlPair(tuple(orig), tuple(orig), 0, feasible=False, original_matches=0, edited_matches=0, sham_matches=0)
    rng = random.Random(seed)  # noqa: S311
    succ_pos = [i for i in range(1, n - 1) if orig[i - 1] == prev_tok and orig[i] != prev_tok]
    non_succ = [i for i in range(1, n - 1) if orig[i - 1] != prev_tok and orig[i] != prev_tok]
    rng.shuffle(succ_pos)
    rng.shuffle(non_succ)

    edited, sham, num_swaps = _run_answer_blind_loop(
        orig, succ_pos, non_succ, seed=seed, max_swaps=max_swaps
    )
    counts = _token_counts(orig)
    ed_hist = _changed_bin_histogram(orig, edited, counts)
    feasible = (
        ed_hist == _changed_bin_histogram(orig, sham, counts)
        and sum(ed_hist.values()) == 2 * num_swaps
        and (len(succ_pos) == 0 or num_swaps > 0)
    )
    if not feasible:
        return EditControlPair(
            tuple(orig), tuple(orig), 0, feasible=False,
            original_matches=len(succ_pos), edited_matches=len(succ_pos), sham_matches=len(succ_pos),
        )
    return EditControlPair(
        edited_d=tuple(edited),
        sham_d=tuple(sham),
        num_swaps=num_swaps,
        feasible=True,
        original_matches=len(succ_pos),
        edited_matches=sum(1 for i in succ_pos if edited[i] == orig[i]),
        sham_matches=sum(1 for i in succ_pos if sham[i] == orig[i]),
    )


def _find_one_zero_bigram_edit_disjoint(
    orig: Sequence[int],
    prev_tok: int,
    target_tok: int,
    *,
    rng: random.Random,
    interior: list[int],
) -> tuple[list[int], list[tuple[int, int]]] | None:
    """Attempt one deterministic disjoint-position swap sequence removing all `(prev_tok, target_tok)`."""
    n = len(orig)
    work = list(orig)
    swaps: list[tuple[int, int]] = []
    swapped_pos: set[int] = set()
    while True:
        match_pos = [
            k + 1
            for k in range(n - 2)
            if work[k] == prev_tok and work[k + 1] == target_tok
        ]
        if not match_pos:
            break
        pos = match_pos[0]
        if pos in swapped_pos:
            return None
        rng.shuffle(interior)
        swapped = False
        for j in interior:
            if j == pos or j in swapped_pos or work[j] == target_tok or work[j] == work[pos]:
                continue
            work[pos], work[j] = work[j], work[pos]
            if _count_internal_bigrams(work, prev_tok, target_tok) < len(match_pos):
                swaps.append((pos, j))
                swapped_pos.add(pos)
                swapped_pos.add(j)
                swapped = True
                break
            work[pos], work[j] = work[j], work[pos]
        if not swapped:
            return None
    if _count_internal_bigrams(work, prev_tok, target_tok) != 0:
        return None
    return work, swaps


def target_conditioned_bigram_removal(
    d_prefix: Sequence[int],
    prev_tok: int,
    target_tok: int,
    *,
    seed: int,
    max_attempts: int = 256,
) -> EditControlPair:
    """Eliminate every internal `(prev_tok, target_tok)` in `D` with exact multiset and exact matched sham."""
    orig = [int(x) for x in d_prefix]
    n = len(orig)
    orig_m = _count_internal_bigrams(orig, prev_tok, target_tok)
    if orig_m == 0:
        return EditControlPair(tuple(orig), tuple(orig), 0, feasible=True, original_matches=0, edited_matches=0, sham_matches=0)
    if n < 5:
        return EditControlPair(tuple(orig), tuple(orig), 0, feasible=False, original_matches=orig_m, edited_matches=orig_m, sham_matches=orig_m)

    counts = _token_counts(orig)
    rng = random.Random(seed)  # noqa: S311
    interior = list(range(1, n - 1))
    safe_pool = [
        i
        for i in range(1, n - 1)
        if orig[i] != prev_tok and orig[i] != target_tok and orig[i - 1] != prev_tok
    ]
    for attempt in range(max_attempts):
        found = _find_one_zero_bigram_edit_disjoint(
            orig, prev_tok, target_tok, rng=rng, interior=interior
        )
        if found is None:
            continue
        edited, swaps = found
        edit_bins_pairs = [
            (
                (_pos_quartile(a, n), _freq_bucket(counts[orig[a]])),
                (_pos_quartile(b, n), _freq_bucket(counts[orig[b]])),
            )
            for a, b in swaps
        ]
        sham, sham_done = _apply_exact_matched_sham_swaps(
            orig, edit_bins_pairs, safe_pool, seed=seed + 31 + attempt
        )
        if sham_done != len(swaps):
            continue
        if _count_internal_bigrams(sham, prev_tok, target_tok) != orig_m:
            continue
        n_chg_ed = sum(1 for a, b in zip(orig, edited, strict=True) if a != b)
        n_chg_sh = sum(1 for a, b in zip(orig, sham, strict=True) if a != b)
        if n_chg_ed != n_chg_sh or n_chg_ed != 2 * len(swaps):
            continue
        if _changed_bin_histogram(orig, edited, counts) != _changed_bin_histogram(orig, sham, counts):
            continue
        return EditControlPair(
            edited_d=tuple(edited),
            sham_d=tuple(sham),
            num_swaps=len(swaps),
            feasible=True,
            original_matches=orig_m,
            edited_matches=0,
            sham_matches=orig_m,
        )

    return EditControlPair(
        edited_d=tuple(orig),
        sham_d=tuple(orig),
        num_swaps=0,
        feasible=False,
        original_matches=orig_m,
        edited_matches=orig_m,
        sham_matches=orig_m,
    )


def empirical_distant_cache_probs(
    d_prefix: Sequence[int],
    prev_tok: int,
    target_tok: int,
) -> tuple[float, float, bool]:
    """Return `(p_uni(y|D), p_bi(y|p,D), has_outgoing_p)` on exact distant prefix `D`."""
    n = len(d_prefix)
    if n == 0:
        return 0.0, 0.0, False
    p_uni = float(sum(1 for tok in d_prefix if int(tok) == target_tok)) / float(n)
    out_total = 0
    out_match = 0
    for k in range(n - 1):
        if int(d_prefix[k]) == prev_tok:
            out_total += 1
            if int(d_prefix[k + 1]) == target_tok:
                out_match += 1
    if out_total == 0:
        return p_uni, 0.0, False
    return p_uni, float(out_match) / float(out_total), True


@dataclass(frozen=True, slots=True)
class CacheScoreInputs:
    """Aligned per-target rolling and empirical distant-prefix cache probabilities."""

    roll_target_probs: np.ndarray
    d_uni_probs: np.ndarray
    d_bi_probs: np.ndarray
    has_outgoing: np.ndarray


def score_ngram_cache_nll(
    inputs: CacheScoreInputs,
    *,
    weight_uni: float,
    weight_bi: float,
) -> np.ndarray:
    """Compute mixed per-target NLL; unused bigram mass returns to rolling when `p` has no successor."""
    eff_bi = np.where(inputs.has_outgoing, weight_bi, 0.0)
    eff_roll = 1.0 - weight_uni - eff_bi
    mixed = eff_roll * inputs.roll_target_probs + weight_uni * inputs.d_uni_probs + eff_bi * inputs.d_bi_probs
    return -np.log(np.clip(mixed, 1e-30, 1.0))


def fit_ngram_cache_weights(
    inputs: CacheScoreInputs,
    *,
    unigram_only: bool = False,
) -> tuple[float, float, float]:
    """Grid-search `(a=weight_uni, b=weight_bi)` on `0.05` step grid (`a+b <= 0.95`)."""
    best_loss = float("inf")
    best_a = 0.0
    best_b = 0.0
    steps = [round(0.05 * i, 2) for i in range(20)]
    for a in steps:
        b_grid = [0.0] if unigram_only else steps
        for b in b_grid:
            if a + b > 0.95 + 1e-9:
                continue
            nll_vals = cast(
                "list[float]",
                score_ngram_cache_nll(inputs, weight_uni=a, weight_bi=b).tolist(),
            )
            loss = math.fsum(nll_vals)
            better = loss < best_loss - 1e-12
            tie_better = abs(loss - best_loss) <= 1e-12 and (
                (a + b) < (best_a + best_b) - 1e-12
                or (abs((a + b) - (best_a + best_b)) <= 1e-12 and b < best_b)
            )
            if better or tie_better:
                best_loss = loss
                best_a = a
                best_b = b
    return best_a, best_b, best_loss
