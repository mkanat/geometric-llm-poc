"""Standard public benchmark evaluator for ARO checkpoints (strict FP32).

Scores any ARO master checkpoint on the standard small-LLM public eval suite:
  - LAMBADA (OpenAI test): exact greedy final-word accuracy, NLL, PPL, UTF-8 BPB
  - HellaSwag (val), PIQA (val), ARC-Easy (test), ARC-Challenge (test),
    SciQ (test), WinoGrande (val): acc, byte-normalized acc_norm, gold UTF-8 BPB
  - WikiText-103 (raw test): matched-target zero-shot UTF-8 BPB, NLL, and PPL across L
  - Optional task `pg19`: reads `scaling_v1/pg19_eval/long_docs.json` with `tokenizer_sha256`
    in each book or adjacent `manifest.json` (`L` counts tokens before the first tail target).

Usage:
  uv run modal run src/aro/train/public_eval.py \
    --checkpoint <run_rel_path>/checkpoint.pt \
    --tokenizer scaling_v4/sota_v4_21b/tokenizer.json \
    --run-id aro-arm-c-eval
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import modal
import numpy as np
import torch

from aro.data.benchmark_registry import (
    BENCHMARK_SPECS_BY_TASK,
    benchmark_registry_sha256,
    clean_hellaswag_text,
    format_arc_prompt,
    format_boolq_prompt,
    format_hellaswag_prompt,
    format_piqa_prompt,
    format_sciq_prompt,
    validate_benchmark_rows,
)
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    token_utf8_byte_lengths,
)
from aro.inference import StaticInferenceSession
from aro.kernels import aro_runtime_mode
from aro.models.aro_lm import AROLanguageModel, lm_log_probs
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import highest_precision_scope, module_device, uncapped_ppl
from aro.train import modal_train as mt
from aro.train.train_lm import FINEWEB_BLOCK_ZERO

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import NDArray
    from tokenizers import Tokenizer
    from torch import Tensor

type JsonObject = dict[str, object]


@dataclass(frozen=True, slots=True)
class LongContextScores:
    """Per-document sums of the final-window target NLL at one context length (float64 arrays)."""

    context_len: int
    intact: NDArray[np.float64]
    corrupted: NDArray[np.float64] | None


def build_eval_session(
    model: object,
    *,
    compile_backbone: bool = False,
) -> StaticInferenceSession | None:
    """Create a `StaticInferenceSession` for `AROLanguageModel`, optionally compiled."""
    if not isinstance(model, AROLanguageModel):
        return None
    session = StaticInferenceSession(model)
    if compile_backbone:
        session.compile_backbone_for_eval()
    return session


def select_long_docs(
    docs: Sequence[Sequence[int]], num_tokens: int, max_docs: int = 0
) -> list[list[int]]:
    """Return the first `max_docs` (all when `<= 0`) docs with `>= num_tokens` tokens."""
    out: list[list[int]] = []
    for doc in docs:
        if len(doc) >= num_tokens:
            out.append(list(doc[:num_tokens]))
            if 0 < max_docs <= len(out):
                break
    return out


def corrupt_oldest_half(docs: Sequence[Sequence[int]], context_len: int) -> list[list[int]]:
    """Replace the oldest `context_len // 2` tokens of each doc's final window with the next doc's."""
    if len(docs) < 2:
        raise ValueError(
            f"Oldest-half corruption needs >= 2 documents (a distinct donor), got {len(docs)}"
        )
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


@torch.no_grad()
def score_long_context(  # noqa: PLR0913
    model: AROLanguageModel,
    docs: Sequence[Sequence[int]],
    context_lens: Sequence[int],
    target_window: int,
    *,
    session: StaticInferenceSession | None = None,
    corrupt: bool = False,
    require_fp32: bool = False,
    batch_size: int = 8,
) -> tuple[LongContextScores, ...]:
    """Score every doc's identical final `target_window` targets at each length in `context_lens`."""
    if not docs:
        raise ValueError("docs must be non-empty")
    if corrupt and len(docs) < 2:
        raise ValueError(
            f"Oldest-half corruption needs >= 2 documents (a distinct donor), got {len(docs)}"
        )
    max_len = max(context_lens)
    if not 1 <= target_window <= min(context_lens):
        raise ValueError(f"target_window must be in 1..{min(context_lens)}, got {target_window}")
    if any(len(d) < max_len + 1 for d in docs):
        raise ValueError(
            f"Every document needs >= {max_len + 1} tokens for context length {max_len}"
        )
    dev = module_device(model)

    def _score_windows(windows: Sequence[Sequence[int]]) -> NDArray[np.float64]:
        chunks: list[NDArray[np.float64]] = []
        for b0 in range(0, len(windows), batch_size):
            seqs = torch.tensor(windows[b0 : b0 + batch_size], dtype=torch.long, device=dev)
            inputs, targets = seqs[:, :-1], seqs[:, -target_window:]
            lp = (
                session.forward_tail_log_probs(inputs, n_tail=target_window)
                if session is not None
                else lm_log_probs(model, inputs)[:, -target_window:, :]
            )
            chunks.append(_target_nll_sums(lp, targets, require_fp32=require_fp32))
        return np.concatenate(chunks)

    out: list[LongContextScores] = []
    for ctx_len in context_lens:
        intact = _score_windows([d[-(ctx_len + 1) :] for d in docs])
        corrupted = _score_windows(corrupt_oldest_half(docs, ctx_len)) if corrupt else None
        out.append(LongContextScores(ctx_len, intact, corrupted))
    return tuple(out)


DEFAULT_TOKENIZER_REL = "scaling_v5/sota_v5_21b/b01/tokenizer.json"
DEFAULT_TASKS: tuple[str, ...] = (
    "lambada_openai",
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "sciq",
    "winogrande",
    "wikitext103",
)
CACHE_DIR = Path(mt.REMOTE_RUNS_MOUNT) / f"public_eval_cache/v3_{benchmark_registry_sha256()[:12]}"
_FILE_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _FILE_PARENTS[3] if len(_FILE_PARENTS) > 3 else Path.cwd()
RESULTS_DIR = REPO_ROOT / "results/public_evals"

app = modal.App("aro-public-benchmarks")
image = mt.build_modal_image(extra_pip=("datasets",))
runs_vol = modal.Volume.from_name(
    mt.RUNS_VOLUME_NAME, create_if_missing=False, version=2
)
data_vol = modal.Volume.from_name(
    mt.DATA_VOLUME_NAME, create_if_missing=False, version=2
)


@dataclass(frozen=True, slots=True)
class ChoiceExample:
    """One multiple-choice log-likelihood benchmark item."""

    prompt: str
    choices: tuple[str, ...]
    answer: int
    # WinoGrande conditions on each filled blank and predicts a shared suffix.
    suffix: str | None = None

    def pairs(self) -> list[tuple[str, str]]:
        """Return the context and scored continuation for each candidate."""
        if len(self.choices) < 2 or not 0 <= self.answer < len(self.choices):
            msg = "invalid choice set or answer"
            raise ValueError(msg)
        if self.suffix is not None:
            return [(self.prompt + option, self.suffix) for option in self.choices]
        return [(self.prompt, choice) for choice in self.choices]


@dataclass(frozen=True, slots=True)
class LambadaExample:
    """One LAMBADA last-word prediction benchmark item."""

    prompt: str
    target: str


@dataclass(frozen=True, slots=True)
class _PreparedSpan:
    orig_idx: int
    full_ids: list[int]
    start: int


def stable_digest(obj: object) -> str:
    """Compute a deterministic SHA-256 digest of a JSON-serializable payload."""
    encoded = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def encode_continuation_span(
    tok: Tokenizer, prompt: str, continuation: str
) -> tuple[list[int], int]:
    """Tokenize prompt + continuation across arbitrary BPE merge boundaries.

    Score a crossing token once, but never score prompt-only tokens that
    changed segmentation. A merged first token has no causal predictor.
    """
    if not continuation:
        msg = "empty continuation"
        raise ValueError(msg)
    encoded = tok.encode(prompt + continuation, add_special_tokens=False)
    for start, (_, end) in enumerate(encoded.offsets):
        if end > len(prompt):
            if start == 0:
                msg = "continuation has no preceding context token"
                raise ValueError(msg)
            return encoded.ids, start
    msg = "continuation produced no tokens"
    raise ValueError(msg)


def continuation_utf8_bytes(continuation: str) -> int:
    """Return the strictly positive UTF-8 byte count of a continuation string."""
    n_bytes = len(continuation.encode("utf-8"))
    if n_bytes <= 0:
        msg = "empty continuation bytes"
        raise ValueError(msg)
    return n_bytes


def load_strict_fp32_master(
    checkpoint_path: Path,
    expected_sha256: str | None,
    device: torch.device,
) -> tuple[AROLanguageModel, JsonObject]:
    """Load an ARO checkpoint whose stored weights are all finite FP32.

    Always hashes the file and records the actual SHA-256 in the returned metadata. When
    `expected_sha256` is non-empty, raises `ValueError` on mismatch and records the check as
    verified; otherwise the SHA is recorded unverified.
    """
    with checkpoint_path.open("rb") as stream:
        actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        verified = bool(expected_sha256)
        if expected_sha256 and actual_sha != expected_sha256.lower():
            msg = f"checkpoint SHA mismatch: {actual_sha} != {expected_sha256}"
            raise ValueError(msg)
        _ = stream.seek(0)
        ckpt = load_checkpoint(stream, kind="aro")
        model = ckpt.model
        summary_raw = ckpt.payload.get("summary")
        summary = cast("dict[str, object]", summary_raw) if isinstance(summary_raw, dict) else None
        tok_hash_val = summary.get("tokenizer_hash") if summary is not None else None
        ckpt_tok_sha = str(tok_hash_val) if tok_hash_val else None
        corpus_hash_val = summary.get("corpus_manifest_hash") if summary is not None else None
        ckpt_corpus_sha = str(corpus_hash_val) if corpus_hash_val else None
    for name, tensor in cast("dict[str, torch.Tensor]", model.state_dict()).items():
        if tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
            msg = f"non-FP32 or nonfinite weight in {name}"
            raise ValueError(msg)
    frame = model.frame_contrasts
    model = model.to(device)
    cfg = model.cfg
    meta: JsonObject = {
        "checkpoint_sha256": actual_sha,
        "checkpoint_sha256_verified": verified,
        "checkpoint_tokenizer_sha256": ckpt_tok_sha,
        "checkpoint_corpus_manifest_hash": ckpt_corpus_sha,
        "frame_contrasts_sha256": hashlib.sha256(frame.numpy().tobytes()).hexdigest(),
        "vocab_size": cfg.vocab_size,
        "n_layers": cfg.n_layers,
        "scalar_dim": cfg.scalar_dim,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def _model_log_probs(model: AROLanguageModel, x: torch.Tensor) -> torch.Tensor:
    lp = lm_log_probs(model, x)
    if lp.dtype != torch.float32:
        msg = f"expected FP32 log-probs, got {lp.dtype}"
        raise ValueError(msg)
    return lp


def _prepare_spans(
    spans: Sequence[tuple[list[int], int]],
    max_context_tokens: int,
) -> list[_PreparedSpan]:
    prepared: list[_PreparedSpan] = []
    for idx, (full_ids, start) in enumerate(spans):
        if not 1 <= start < len(full_ids) or len(full_ids) - start > max_context_tokens:
            msg = f"invalid or oversized target span at item {idx}"
            raise ValueError(msg)
        # The last target is never an input.
        trim = max(0, len(full_ids) - 1 - max_context_tokens)
        prepared.append(_PreparedSpan(idx, full_ids[trim:], start - trim))
    prepared.sort(key=lambda item: len(item.full_ids))
    return prepared


@dataclass(frozen=True, slots=True)
class _SpanDetail:
    pred_ids: list[int]
    top_k: list[tuple[int, float]]


def encode_predictions_jsonl_gz(rows: Sequence[JsonObject]) -> bytes:
    """Serialize per-example prediction records as compact UTF-8 gzipped JSONL."""
    lines = "\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
    payload = f"{lines}\n".encode() if lines else b""
    return gzip.compress(payload, compresslevel=6)


def _score_batch(  # noqa: PLR0914
    model: AROLanguageModel,
    batch: Sequence[_PreparedSpan],
    device: torch.device,
    *,
    capture_details: bool = False,
) -> list[tuple[int, float, bool, _SpanDetail | None]]:
    xs = [torch.tensor(item.full_ids[:-1], dtype=torch.long) for item in batch]
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=0).to(
        device
    )
    lp = _model_log_probs(model, x)
    rows: list[tuple[int, float, bool, _SpanDetail | None]] = []
    for row_i, item in enumerate(batch):
        targets = item.full_ids[item.start :]
        pos_start = item.start - 1
        slice_lp = lp[row_i, pos_start : pos_start + len(targets)]
        tgt = torch.tensor(targets, dtype=torch.long, device=device)
        total_lp = float(
            slice_lp.gather(1, tgt[:, None]).squeeze(1).double().sum().item()
        )
        if not math.isfinite(total_lp):
            msg = f"nonfinite log-prob at item {item.orig_idx}"
            raise ValueError(msg)
        argmax_ids = slice_lp.argmax(dim=-1)
        detail: _SpanDetail | None = None
        if capture_details:
            k = min(5, int(slice_lp.shape[-1]))
            top_lp, top_idx = slice_lp[0].topk(k)
            top_k = [
                (int(top_idx[j].item()), math.exp(float(top_lp[j].item())))
                for j in range(k)
            ]
            detail = _SpanDetail(
                pred_ids=[int(argmax_ids[j].item()) for j in range(len(targets))],
                top_k=top_k,
            )
        rows.append(
            (item.orig_idx, total_lp, bool(torch.equal(argmax_ids, tgt)), detail)
        )
    return rows


@torch.no_grad()
def score_token_spans(  # noqa: PLR0913
    model: AROLanguageModel,
    spans: Sequence[tuple[list[int], int]],
    *,
    max_batch_tokens: int = 16_384,
    max_batch_size: int = 64,
    max_context_tokens: int = 1024,
    details_out: list[_SpanDetail | None] | None = None,
) -> tuple[list[float], list[bool]]:
    """Score log-prob sum and greedy exact-match over each ``(full_ids, start)`` span."""
    if min(max_batch_tokens, max_batch_size, max_context_tokens) <= 0:
        msg = "batch and context limits must be positive"
        raise ValueError(msg)
    if not spans:
        return [], []
    device = next(model.parameters()).device
    prepared = _prepare_spans(spans, max_context_tokens)
    sums_out = [0.0] * len(spans)
    exact_out = [False] * len(spans)
    capture_details = details_out is not None
    if details_out is not None:
        details_out.clear()
        details_out.extend([None] * len(spans))

    cursor = 0
    while cursor < len(prepared):
        batch: list[_PreparedSpan] = []
        max_inp = 0
        while cursor < len(prepared) and len(batch) < max_batch_size:
            next_max = max(max_inp, len(prepared[cursor].full_ids) - 1)
            if batch and next_max * (len(batch) + 1) > max_batch_tokens:
                break
            batch.append(prepared[cursor])
            max_inp = next_max
            cursor += 1
        for orig_idx, total_lp, matched, detail in _score_batch(
            model, batch, device, capture_details=capture_details
        ):
            sums_out[orig_idx] = total_lp
            exact_out[orig_idx] = matched
            if details_out is not None:
                details_out[orig_idx] = detail

    return sums_out, exact_out


@torch.no_grad()
def evaluate_choice_task(  # noqa: PLR0913, PLR0914
    model: AROLanguageModel,
    tok: Tokenizer,
    examples: Sequence[ChoiceExample],
    *,
    max_batch_tokens: int = 16_384,
    task: str = "",
    predictions_out: list[JsonObject] | None = None,
) -> JsonObject:
    """Evaluate a multiple-choice task on acc, byte-normalized acc_norm, and gold BPB."""
    if not examples:
        msg = "empty choice dataset"
        raise ValueError(msg)
    pairs = [pair for ex in examples for pair in ex.pairs()]
    flat_spans = [encode_continuation_span(tok, *pair) for pair in pairs]
    flat_bytes = [continuation_utf8_bytes(target) for _, target in pairs]
    log_probs, _ = score_token_spans(
        model, flat_spans, max_batch_tokens=max_batch_tokens
    )

    correct_raw = correct_norm = gold_tok = gold_bytes = cursor = 0
    gold_nll_sum = 0.0
    for idx, ex in enumerate(examples):
        k = len(ex.choices)
        cand_lp = log_probs[cursor : cursor + k]
        cand_bytes = flat_bytes[cursor : cursor + k]
        cand_norm = [lp / b for lp, b in zip(cand_lp, cand_bytes, strict=True)]

        pred_raw = max(range(k), key=lambda i: cand_lp[i])
        pred_norm = max(range(k), key=lambda i: cand_norm[i])
        correct_raw += int(pred_raw == ex.answer)
        correct_norm += int(pred_norm == ex.answer)
        g_idx = cursor + ex.answer
        gold_nll_sum += -log_probs[g_idx]
        gold_tok += len(flat_spans[g_idx][0]) - flat_spans[g_idx][1]
        gold_bytes += flat_bytes[g_idx]
        if predictions_out is not None:
            sorted_raw = sorted(cand_lp, reverse=True)
            sorted_norm = sorted(cand_norm, reverse=True)
            other_raw = sorted_raw[1] if pred_raw == ex.answer and k > 1 else sorted_raw[0]
            other_norm = sorted_norm[1] if pred_norm == ex.answer and k > 1 else sorted_norm[0]
            predictions_out.append(
                {
                    "task": task,
                    "kind": "choice",
                    "index": idx,
                    "prompt": ex.prompt,
                    "suffix": ex.suffix,
                    "choices": list(ex.choices),
                    "answer": ex.answer,
                    "log_probs": [round(v, 6) for v in cand_lp],
                    "bytes": list(cand_bytes),
                    "norm_scores": [round(v, 6) for v in cand_norm],
                    "pred_raw": pred_raw,
                    "pred_norm": pred_norm,
                    "correct_raw": pred_raw == ex.answer,
                    "correct_norm": pred_norm == ex.answer,
                    "gold_bpb": round(
                        -cand_lp[ex.answer] / (math.log(2.0) * cand_bytes[ex.answer]), 6
                    ),
                    "margin_raw": round(cand_lp[ex.answer] - other_raw, 6),
                    "margin_norm": round(cand_norm[ex.answer] - other_norm, 6),
                }
            )
        cursor += k

    return {
        "n_examples": len(examples),
        "acc": correct_raw / len(examples),
        "acc_norm": correct_norm / len(examples),
        "gold_nll": gold_nll_sum / gold_tok,
        "gold_ppl": uncapped_ppl(gold_nll_sum / gold_tok),
        "gold_bpb": gold_nll_sum / (math.log(2.0) * gold_bytes),
        "gold_tokens": gold_tok,
        "gold_utf8_bytes": gold_bytes,
    }


@torch.no_grad()
def evaluate_lambada(
    model: AROLanguageModel,
    tok: Tokenizer,
    examples: Sequence[LambadaExample],
    *,
    max_batch_tokens: int = 16_384,
    predictions_out: list[JsonObject] | None = None,
) -> JsonObject:
    """Evaluate LAMBADA exact greedy last-word accuracy, NLL, PPL, and UTF-8 BPB."""
    if not examples:
        msg = "empty LAMBADA dataset"
        raise ValueError(msg)
    spans = [encode_continuation_span(tok, ex.prompt, ex.target) for ex in examples]
    n_bytes = [continuation_utf8_bytes(ex.target) for ex in examples]
    details: list[_SpanDetail | None] | None = [] if predictions_out is not None else None
    log_probs, exact_matches = score_token_spans(
        model, spans, max_batch_tokens=max_batch_tokens, details_out=details
    )
    if predictions_out is not None and details is not None:
        for idx, ex in enumerate(examples):
            det = details[idx]
            if det is None:  # pragma: no cover - every scored span fills its detail
                raise RuntimeError(f"missing span detail at index {idx}")
            predictions_out.append(
                {
                    "task": "lambada_openai",
                    "kind": "lambada",
                    "index": idx,
                    "prompt": ex.prompt,
                    "target": ex.target,
                    "pred_text": tok.decode(det.pred_ids),
                    "correct": exact_matches[idx],
                    "log_prob": round(log_probs[idx], 6),
                    "bpb": round(
                        -log_probs[idx] / (math.log(2.0) * n_bytes[idx]), 6
                    ),
                    "target_tokens": len(spans[idx][0]) - spans[idx][1],
                    "target_bytes": n_bytes[idx],
                    "top5": [
                        {"token": tok.decode([tid]), "prob": round(prob, 5)}
                        for tid, prob in det.top_k
                    ],
                }
            )

    total_nll = -sum(log_probs)
    total_tokens = sum(len(full) - start for full, start in spans)
    total_bytes = sum(n_bytes)
    mean_word_nll = total_nll / len(examples)
    token_nll = total_nll / total_tokens
    return {
        "n_examples": len(examples),
        "acc": sum(exact_matches) / len(examples),
        "word_nll": mean_word_nll,
        "word_ppl": uncapped_ppl(mean_word_nll),
        "token_nll": token_nll,
        "token_ppl": uncapped_ppl(token_nll),
        "bpb": total_nll / (math.log(2.0) * total_bytes),
        "target_tokens": total_tokens,
        "target_utf8_bytes": total_bytes,
    }


def _long_length_metrics(
    scores: LongContextScores,
    total_targets: int,
    total_bytes: int,
) -> JsonObject:
    nll_on_sum = float(scores.intact.sum())
    if not math.isfinite(nll_on_sum):
        msg = f"nonfinite long-context NLL at input length {scores.context_len}"
        raise ValueError(msg)
    nll_on = nll_on_sum / total_targets
    return {
        "nll_on": nll_on,
        "ppl_on": uncapped_ppl(nll_on),
        "bpb_on": nll_on_sum / (math.log(2.0) * total_bytes),
    }


@torch.no_grad()
def evaluate_long_lm_texts(  # noqa: PLR0913
    model: AROLanguageModel,
    tok: Tokenizer,
    texts: Sequence[str],
    *,
    lengths: tuple[int, ...] = (128, 256, 512, 1024),
    tail_tokens: int = 32,
    task: str = "wikitext103",
    predictions_out: list[JsonObject] | None = None,
) -> JsonObject:
    """Matched-target zero-shot long-context BPB/NLL/PPL across `lengths`."""
    return _evaluate_long_ids(
        model,
        tok,
        (tok.encode(text, add_special_tokens=False).ids for text in texts),
        lengths,
        tail_tokens,
        task=task,
        predictions_out=predictions_out,
    )


def _evaluate_long_ids(  # noqa: PLR0913
    model: AROLanguageModel,
    tok: Tokenizer,
    documents: Iterable[list[int]],
    lengths: tuple[int, ...],
    tail_tokens: int,
    *,
    task: str = "wikitext103",
    predictions_out: list[JsonObject] | None = None,
) -> JsonObject:
    if not lengths or min(lengths) <= 0 or tail_tokens <= 0:
        msg = "context and tail lengths must be positive"
        raise ValueError(msg)
    byte_lengths = token_utf8_byte_lengths(tok)
    # L counts the tokens before the first tail target, so the model input is L + tail - 1 tokens.
    input_lens = tuple(length + tail_tokens - 1 for length in lengths)
    eligible = select_long_docs(list(documents), max(input_lens) + 1)
    if not eligible:
        msg = "no eligible long documents"
        raise ValueError(msg)
    for span in eligible:
        if any(i < 0 or i >= len(byte_lengths) or not byte_lengths[i] for i in span):
            msg = "invalid or special token in long document"
            raise ValueError(msg)
    total_targets = len(eligible) * tail_tokens
    total_bytes = sum(byte_lengths[i] for span in eligible for i in span[-tail_tokens:])
    scored = score_long_context(
        model,
        eligible,
        input_lens,
        tail_tokens,
        session=build_eval_session(model, compile_backbone=False),
        require_fp32=True,
    )
    if predictions_out is not None:
        max_ctx = max(lengths)
        for doc_idx, span in enumerate(eligible):
            doc_bytes = sum(byte_lengths[i] for i in span[-tail_tokens:])
            per_len: dict[str, dict[str, float]] = {}
            for length, sc in zip(lengths, scored, strict=True):
                nll_sum = float(sc.intact.item(doc_idx))
                nll = nll_sum / tail_tokens
                per_len[str(length)] = {
                    "nll": round(nll, 6),
                    "ppl": round(uncapped_ppl(nll), 4),
                    "bpb": round(nll_sum / (math.log(2.0) * doc_bytes), 6),
                }
            ctx_ids = span[-min(len(span), max_ctx + tail_tokens) : -tail_tokens]
            predictions_out.append(
                {
                    "task": task,
                    "kind": "long_lm",
                    "index": doc_idx,
                    "context_preview": tok.decode(ctx_ids),
                    "tail_text": tok.decode(span[-tail_tokens:]),
                    "tail_tokens": tail_tokens,
                    "tail_bytes": doc_bytes,
                    "lengths": per_len,
                }
            )
    return {
        "n_docs": len(eligible),
        "tail_tokens_per_doc": tail_tokens,
        "total_targets": total_targets,
        "total_utf8_bytes": total_bytes,
        "lengths": {
            str(length): _long_length_metrics(sc, total_targets, total_bytes)
            for length, sc in zip(lengths, scored, strict=True)
        },
    }


def _clean_hellaswag_text(text: str) -> str:
    return clean_hellaswag_text(text)


def _hf_load_dataset(
    path: str, name: str | None = None, *, split: str, revision: str | None = None
) -> Sequence[dict[str, object]]:
    datasets_mod = importlib.import_module("datasets")
    loader = cast(
        "Callable[..., Sequence[dict[str, object]]]", datasets_mod.load_dataset
    )
    if revision is not None:
        return (
            loader(path, split=split, revision=revision)
            if name is None
            else loader(path, name, split=split, revision=revision)
        )
    return (
        loader(path, split=split) if name is None else loader(path, name, split=split)
    )


def _load_pinned_task_rows(task: str) -> Sequence[dict[str, object]]:
    spec = BENCHMARK_SPECS_BY_TASK[task]
    rows = _hf_load_dataset(
        spec.hf_repo, spec.hf_config, split=spec.hf_split, revision=spec.hf_revision
    )
    validate_benchmark_rows(spec, rows)
    return rows


def _fetch_lambada() -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _load_pinned_task_rows("lambada_openai"):
        text = str(row["text"]).rstrip()
        cut = text.rfind(" ")
        if cut <= 0:
            msg = "invalid LAMBADA last-word split"
            raise ValueError(msg)
        items.append({"prompt": text[:cut], "target": text[cut:]})
    return items


def _fetch_hellaswag() -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _load_pinned_task_rows("hellaswag"):
        ctx = format_hellaswag_prompt(row)
        endings = cast("Sequence[object]", row["endings"])
        choices = [" " + _clean_hellaswag_text(str(e)) for e in endings]
        items.append(
            {"prompt": ctx, "choices": choices, "answer": int(str(row["label"]))}
        )
    return items


def _fetch_piqa() -> list[JsonObject]:
    return [
        {
            "prompt": format_piqa_prompt(str(row["goal"])),
            "choices": [" " + str(row["sol1"]), " " + str(row["sol2"])],
            "answer": int(str(row["label"])),
        }
        for row in _load_pinned_task_rows("piqa")
    ]


def _fetch_arc(subset: str) -> list[JsonObject]:
    task = "arc_easy" if subset == "ARC-Easy" else "arc_challenge"
    items: list[JsonObject] = []
    for row in _load_pinned_task_rows(task):
        choice_map = cast("dict[str, Sequence[object]]", row["choices"])
        labels = [str(x) for x in choice_map["label"]]
        texts = [str(x) for x in choice_map["text"]]
        ans_key = str(row["answerKey"])
        items.append(
            {
                "prompt": format_arc_prompt(str(row["question"])),
                "choices": [" " + t for t in texts],
                "answer": labels.index(ans_key),
            }
        )
    return items


def _fetch_sciq() -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _load_pinned_task_rows("sciq"):
        support = str(row["support"]).lstrip()
        q = str(row["question"])
        prompt = format_sciq_prompt(support, q)
        choices = [
            " " + str(row["distractor1"]),
            " " + str(row["distractor2"]),
            " " + str(row["distractor3"]),
            " " + str(row["correct_answer"]),
        ]
        items.append({"prompt": prompt, "choices": choices, "answer": 3})
    return items


def _fetch_winogrande() -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _load_pinned_task_rows("winogrande"):
        sent = str(row["sentence"])
        prefix, suffix = sent.split("_", 1)
        opt1 = str(row["option1"])
        opt2 = str(row["option2"])
        items.append(
            {
                "prompt": prefix,
                "choices": [opt1, opt2],
                "suffix": " " + suffix.strip(),
                "answer": int(str(row["answer"])) - 1,
            }
        )
    return items


def _fetch_wikitext103() -> list[JsonObject]:
    articles: list[str] = []
    buf: list[str] = []
    for row in _load_pinned_task_rows("wikitext103"):
        line = str(row["text"])
        if line.startswith(" = ") and not line.startswith(" = = ") and buf:
            text = "".join(buf).strip()
            if text:
                articles.append(text)
            buf = [line]
        else:
            buf.append(line)
    if buf:
        text = "".join(buf).strip()
        if text:
            articles.append(text)
    return [{"text": a} for a in articles]


def _fetch_boolq() -> list[JsonObject]:
    return [
        {
            "prompt": format_boolq_prompt(str(row["passage"]), str(row["question"])),
            "choices": [" no", " yes"],
            "answer": 1 if bool(row["answer"]) else 0,
        }
        for row in _load_pinned_task_rows("boolq")
    ]


@torch.no_grad()
def evaluate_capability_panel(  # noqa: PLR0912, PLR0914, PLR0915
    model: AROLanguageModel,
    records: Sequence[JsonObject],
    *,
    eod_id: int = 0,
    required_kinds: Sequence[str] | None = None,
) -> JsonObject:
    """Score a v5 `eval/{dev,final}_capability.jsonl` panel in strict FP32 with exact masks.

    Computes separate exact FP64 NLL over `control_mask`, `assistant_payload_mask`, and `middle_mask`
    (validated for agreement on `fim_psm`), rejecting empty/unscorable panels cleanly.
    """
    if not records:
        raise ValueError("Capability panel records must be non-empty")
    was_training = model.training
    _ = model.eval()
    dev = module_device(model)
    max_len = model.cfg.max_seq_len
    by_kind: dict[str, dict[str, float]] = {}
    tot_ctrl_nll = 0.0
    tot_ctrl_cnt = 0
    tot_pay_nll = 0.0
    tot_pay_cnt = 0
    scored_records = 0
    skipped_overlength = 0
    try:
        with model.eager_mode():
            for row in records:
                kind = str(row["kind"])
                body = [int(str(x)) for x in cast("Sequence[object]", row["body_ids"])]
                ctrl = [bool(x) for x in cast("Sequence[object]", row["control_mask"])]
                pay = [bool(x) for x in cast("Sequence[object]", row["assistant_payload_mask"])]
                if len(body) + 1 > max_len:
                    skipped_overlength += 1
                    continue
                if len(ctrl) != len(body) or len(pay) != len(body):
                    raise ValueError(f"Capability panel mask length mismatch for kind={kind!r}")
                if kind == "fim_psm":
                    if "middle_mask" not in row:
                        raise ValueError("Capability panel fim_psm record missing mandatory middle_mask")
                    mid = [bool(x) for x in cast("Sequence[object]", row["middle_mask"])]
                    if len(mid) != len(body):
                        raise ValueError("Capability panel fim_psm middle_mask length mismatch")
                    if mid != pay:
                        raise ValueError(
                            "Capability panel fim_psm middle_mask disagrees with assistant_payload_mask"
                        )
                    pay = mid
                # Prefix with EOD seed `0` and close with EOD `0`, matching exact v5 atomic window!
                seq = torch.tensor([[eod_id, *body, eod_id]], dtype=torch.long, device=dev)
                inputs, targets = seq[:, :-1], seq[:, 1:]
                lp = lm_log_probs(model, inputs)
                tok_nll = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).squeeze(0).to(torch.float64)
                c_mask = torch.tensor([*ctrl, True], dtype=torch.bool, device=dev)
                p_mask = torch.tensor([*pay, False], dtype=torch.bool, device=dev)
                packed_cpu = torch.stack(
                    (
                        torch.where(c_mask, tok_nll, 0.0).sum(),
                        c_mask.sum().to(torch.float64),
                        torch.where(p_mask, tok_nll, 0.0).sum(),
                        p_mask.sum().to(torch.float64),
                    )
                ).cpu()
                c_nll = float(packed_cpu[0].item())
                c_cnt = round(float(packed_cpu[1].item()))
                p_nll = float(packed_cpu[2].item())
                p_cnt = round(float(packed_cpu[3].item()))
                if not (math.isfinite(c_nll) and math.isfinite(p_nll)):
                    raise RuntimeError(f"Non-finite capability panel NLL on kind={kind!r}")
                scored_records += 1
                tot_ctrl_nll += c_nll
                tot_ctrl_cnt += c_cnt
                tot_pay_nll += p_nll
                tot_pay_cnt += p_cnt
                acc = by_kind.setdefault(
                    kind, {"count": 0.0, "ctrl_nll": 0.0, "ctrl_cnt": 0.0, "pay_nll": 0.0, "pay_cnt": 0.0}
                )
                acc["count"] += 1.0
                acc["ctrl_nll"] += c_nll
                acc["ctrl_cnt"] += float(c_cnt)
                acc["pay_nll"] += p_nll
                acc["pay_cnt"] += float(p_cnt)
    finally:
        _ = model.train(was_training)

    if scored_records == 0 or tot_ctrl_cnt == 0 or tot_pay_cnt == 0:
        raise ValueError(
            f"Capability panel had zero scorable tokens (scored={scored_records}/{len(records)}, "
            + f"skipped_overlength={skipped_overlength}, max_len={max_len}, "
            + f"ctrl={tot_ctrl_cnt}, payload={tot_pay_cnt})"
        )
    if required_kinds is not None:
        missing_k = [k for k in required_kinds if k not in by_kind or by_kind[k]["pay_cnt"] <= 0]
        if missing_k:
            raise ValueError(f"Capability panel missing scorable required kinds: {missing_k}")

    per_kind_out: dict[str, JsonObject] = {}
    for kind, acc in sorted(by_kind.items()):
        c_mean = acc["ctrl_nll"] / max(1.0, acc["ctrl_cnt"])
        p_mean = acc["pay_nll"] / max(1.0, acc["pay_cnt"])
        per_kind_out[kind] = {
            "count": int(acc["count"]),
            "control_nll": round(c_mean, 6),
            "control_tokens": int(acc["ctrl_cnt"]),
            "payload_nll": round(p_mean, 6),
            "payload_tokens": int(acc["pay_cnt"]),
        }
    return {
        "count": len(records),
        "scored_count": scored_records,
        "skipped_overlength": skipped_overlength,
        "control_nll": round(tot_ctrl_nll / float(tot_ctrl_cnt), 6),
        "control_tokens": tot_ctrl_cnt,
        "payload_nll": round(tot_pay_nll / float(tot_pay_cnt), 6),
        "payload_tokens": tot_pay_cnt,
        "by_kind": per_kind_out,
    }


_TASK_FETCHERS: dict[str, Callable[[], list[JsonObject]]] = {
    "lambada_openai": _fetch_lambada,
    "hellaswag": _fetch_hellaswag,
    "piqa": _fetch_piqa,
    "arc_easy": lambda: _fetch_arc("ARC-Easy"),
    "arc_challenge": lambda: _fetch_arc("ARC-Challenge"),
    "sciq": _fetch_sciq,
    "winogrande": _fetch_winogrande,
    "wikitext103": _fetch_wikitext103,
    "boolq": _fetch_boolq,
}


def _load_or_cache_task(task: str, cache_dir: Path) -> tuple[list[JsonObject], str]:
    """Download once from Hugging Face and cache immutably on the Modal volume."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{task}.json"
    if path.exists():
        payload = cast(
            "dict[str, object]", json.loads(path.read_text(encoding="utf-8"))
        )
        cached_items = cast("list[JsonObject]", payload["items"])
        sha = stable_digest(cached_items)
        if payload["task"] != task or not cached_items or sha != str(payload["sha256"]):
            msg = f"corrupt cached benchmark {task}"
            raise ValueError(msg)
        return cached_items, sha

    fetcher = _TASK_FETCHERS.get(task)
    if fetcher is None:
        msg = f"unsupported task: {task}"
        raise ValueError(msg)
    items = fetcher()
    if not items:
        msg = f"empty dataset for {task}"
        raise ValueError(msg)
    sha = stable_digest(items)
    _ = atomic_write_json(path, {"task": task, "sha256": sha, "items": items})
    runs_vol.commit()
    return items, sha


def load_pg19_eval(path: Path, tokenizer_sha: str) -> tuple[list[JsonObject], str]:
    """Load pretokenized PG-19 books and verify matching `tokenizer_sha256`."""
    raw_obj = cast("object", json.loads(path.read_bytes()))
    if isinstance(raw_obj, dict):
        d = cast("dict[str, object]", raw_obj)
        if str(d.get("tokenizer_sha256", "")) != tokenizer_sha:
            raise ValueError("v5 PG-19 eval artifact tokenizer_sha256 mismatch")
        items = cast("list[JsonObject]", d.get("docs", []))
        if not items:
            raise ValueError("v5 PG-19 eval artifact contains no documents")
        return items, hashlib.sha256(path.read_bytes()).hexdigest()
    items = cast("list[JsonObject]", raw_obj)
    manifest = path.with_name("manifest.json")
    metadata = (
        cast("JsonObject", json.loads(manifest.read_bytes()))
        if manifest.exists()
        else {}
    )
    if not items or any(
        row.get("tokenizer_sha256", metadata.get("tokenizer_sha256")) != tokenizer_sha
        for row in items
    ):
        msg = "PG-19 requires matching tokenizer_sha256 in manifest.json or each book"
        raise ValueError(msg)
    return items, stable_digest(items)


_load_pg19 = load_pg19_eval


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        msg = "CUDA GPU required for public benchmark evaluation"
        raise RuntimeError(msg)
    return torch.device("cuda")


def _score_single_task(
    model: AROLanguageModel,
    tok: Tokenizer,
    task: str,
    items: Sequence[JsonObject],
    *,
    predictions_out: list[JsonObject] | None = None,
) -> JsonObject:
    if task == "lambada_openai":
        lambada_exs = [
            LambadaExample(str(r["prompt"]), str(r["target"])) for r in items
        ]
        return evaluate_lambada(
            model, tok, lambada_exs, predictions_out=predictions_out
        )
    if task == "pg19":
        docs = (cast("list[int]", r["token_ids"]) for r in items)
        return _evaluate_long_ids(
            model, tok, docs, (128, 256, 512, 1024), 32, task="pg19", predictions_out=predictions_out
        )
    if task == "wikitext103":
        texts = [str(r["text"]) for r in items]
        return evaluate_long_lm_texts(
            model,
            tok,
            texts,
            lengths=(128, 256, 512, 1024),
            tail_tokens=32,
            task="wikitext103",
            predictions_out=predictions_out,
        )
    choice_exs = [
        ChoiceExample(
            str(r["prompt"]),
            tuple(str(c) for c in cast("Sequence[object]", r["choices"])),
            int(str(r["answer"])),
            str(r["suffix"]) if task == "winogrande" else None,
        )
        for r in items
    ]
    return evaluate_choice_task(
        model, tok, choice_exs, task=task, predictions_out=predictions_out
    )


def _load_verified_tokenizer(
    tokenizer_rel: str,
    expected_vocab: int,
    *,
    expected_eod_id: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[Tokenizer, str]:
    tok_path = Path(mt.REMOTE_DATA_MOUNT) / tokenizer_rel
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    pinned_sha = expected_sha256
    if tokenizer_rel == "scaling_v3/tokenizer_p3_fineweb_4096.json":
        pinned_sha = pinned_sha or FINEWEB_BLOCK_ZERO.tokenizer_sha256
    tok = load_verified_tokenizer(
        tok_path,
        expected_sha256=pinned_sha,
        expected_vocab_size=expected_vocab,
        expected_eod_id=expected_eod_id,
    )
    return tok, tok_sha


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=1800,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    single_use_containers=True,
    volumes={
        mt.REMOTE_DATA_MOUNT: data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: runs_vol,
    },
)
def run_public_eval_remote(request: JsonObject) -> JsonObject:  # noqa: PLR0914 # pragma: no cover
    """Execute the public benchmark suite on an ephemeral GPU in strict FP32."""
    t0 = time.monotonic()
    runs_vol.reload()
    dev = _require_cuda()

    checkpoint_rel = str(request["checkpoint"])
    tokenizer_rel = str(request["tokenizer"])
    model, model_meta = load_strict_fp32_master(
        Path(mt.REMOTE_RUNS_MOUNT) / checkpoint_rel,
        str(request["checkpoint_sha256"]),
        dev,
    )
    ckpt_tok_sha_raw = model_meta.get("checkpoint_tokenizer_sha256")
    ckpt_tok_sha = str(ckpt_tok_sha_raw) if ckpt_tok_sha_raw else None
    tok, tok_sha = _load_verified_tokenizer(
        tokenizer_rel,
        model.cfg.vocab_size,
        expected_eod_id=model.cfg.eod_token_id,
        expected_sha256=ckpt_tok_sha,
    )

    results: dict[str, JsonObject] = {}
    task_shas: dict[str, str] = {}
    max_examples = int(str(request.get("max_examples", 0)))
    save_predictions = bool(request.get("save_predictions", False))
    all_preds: list[JsonObject] | None = [] if save_predictions else None

    with (
        highest_precision_scope(),
        aro_runtime_mode("reference"),
        torch.autocast("cuda", enabled=False),
    ):
        tok_path_abs = Path(mt.REMOTE_DATA_MOUNT) / tokenizer_rel
        man_path_abs = tok_path_abs.parent / "manifest.json"
        is_v5_release = False
        if man_path_abs.is_file():
            man_raw = cast("dict[str, object]", json.loads(man_path_abs.read_text(encoding="utf-8")))
            is_v5_release = man_raw.get("schema") == "sota_v5"
        for task in cast("list[str]", request["tasks"]):
            t_task = time.monotonic()
            if task == "pg19":
                pg19_rel = str(
                    request.get(
                        "pg19_path",
                        str(Path(tokenizer_rel).parent / "eval/pg19_eval.json")
                        if is_v5_release
                        else "scaling_v1/pg19_eval/long_docs.json",
                    )
                )
                items, sha = _load_pg19(Path(mt.REMOTE_DATA_MOUNT) / pg19_rel, tok_sha)
            elif task in {"dev_capability", "final_capability"}:
                cap_path = tok_path_abs.parent / "eval" / f"{task}.jsonl"
                raw_lines = [ln for ln in cap_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                cap_rows = [cast("JsonObject", json.loads(ln)) for ln in raw_lines]
                task_shas[task] = hashlib.sha256(cap_path.read_bytes()).hexdigest()
                subset = cap_rows[:max_examples] if max_examples > 0 else cap_rows
                results[task] = evaluate_capability_panel(
                    model, subset, eod_id=model.cfg.eod_token_id or 0
                )
                results[task]["elapsed_s"] = round(time.monotonic() - t_task, 2)
                continue
            else:
                items, sha = _load_or_cache_task(task, CACHE_DIR)
            task_shas[task] = sha
            subset = items[:max_examples] if max_examples > 0 else items
            results[task] = _score_single_task(
                model, tok, task, subset, predictions_out=all_preds
            )
            results[task]["elapsed_s"] = round(time.monotonic() - t_task, 2)

    report: JsonObject = {
        "ok": True,
        "run_id": str(request["run_id"]),
        "device": torch.cuda.get_device_name(dev),
        "checkpoint": checkpoint_rel,
        "model": model_meta,
        "tokenizer": tokenizer_rel,
        "tokenizer_sha256": tok_sha,
        "protocol": "zero-shot-v2; acc_norm uses UTF-8 bytes including delimiter",
        "task_shas": task_shas,
        "max_examples": max_examples,
        "results": results,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if all_preds is not None:
        report["predictions_jsonl_gz"] = encode_predictions_jsonl_gz(all_preds)
    return report


DEFAULT_TASKS_CSV = ",".join(DEFAULT_TASKS)


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0917 # pragma: no cover
    checkpoint: str,
    checkpoint_sha256: str = "",
    run_id: str = "public-eval",
    tokenizer: str = DEFAULT_TOKENIZER_REL,
    tasks: str = DEFAULT_TASKS_CSV,
    max_examples: int = 0,
    *,
    save_predictions: bool = False,
) -> None:
    """Modal local entrypoint saving the public benchmark report under results/public_evals/."""
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    req: JsonObject = {
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "run_id": run_id,
        "tokenizer": tokenizer,
        "tasks": task_list,
        "max_examples": max_examples,
        "save_predictions": save_predictions,
    }
    report = run_public_eval_remote.remote(req)
    out_dir = RESULTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_gz = report.pop("predictions_jsonl_gz", None)
    if isinstance(preds_gz, bytes):
        _ = (out_dir / "predictions.jsonl.gz").write_bytes(preds_gz)
    _ = atomic_write_json(out_dir / "report.json", report)
