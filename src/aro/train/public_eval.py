"""Standard public benchmark evaluator for ARO-WF checkpoints (strict FP32).

Scores any ARO-WF master checkpoint on the standard small-LLM public eval suite:
  - LAMBADA (OpenAI test): exact greedy final-word accuracy, NLL, PPL, UTF-8 BPB
  - HellaSwag (val), PIQA (val), ARC-Easy (test), ARC-Challenge (test),
    SciQ (test), WinoGrande (val): acc, byte-normalized acc_norm, gold UTF-8 BPB
  - WikiText-103 (raw test): matched-target zero-shot UTF-8 BPB, NLL, and PPL
    Optional task pg19 reads scaling_v1/pg19_eval/long_docs.json with tokenizer_sha256
    in each book or adjacent manifest.json. L counts tokens before the first tail target.
    across L in {128, 256, 512, 1024} (Witness ON & OFF when the static session supports it)

Usage:
  uv run modal run src/aro/train/public_eval.py \
    --checkpoint phase3/stage7_150m/rf-s42-v5/bf16_b/artifacts/1d43cf911beb4b08b7b690ef5a7aac07/43950/master.pt \
    --checkpoint-sha256 ffd4e0c866f614a8d41e1a1c24614e36e5e0f99a3b3a766c358e88bb207ec278 \
    --run-id rf-s42-v5-180m
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import modal
import torch

from aro.data.phase3_corpus import load_phase3_tokenizer, token_utf8_byte_lengths
from aro.data.scaling_corpus import atomic_write_json
from aro.inference import StaticInferenceSession
from aro.kernels import aro_runtime_mode
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import configure_highest_precision
from aro.telemetry import uncapped_ppl
from aro.train import modal_train as mt
from aro.train.train_lm import FINEWEB_BLOCK_ZERO

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from tokenizers import Tokenizer

type JsonObject = dict[str, object]

DEFAULT_TOKENIZER_REL = "scaling_v3/tokenizer_p3_fineweb_4096.json"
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
CACHE_DIR = Path(mt.REMOTE_RUNS_MOUNT) / "public_eval_cache/v2"
_FILE_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _FILE_PARENTS[3] if len(_FILE_PARENTS) > 3 else Path.cwd()
RESULTS_DIR = REPO_ROOT / "results/public_evals"

app = modal.App("aro-public-benchmarks")
image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install("torch==2.16.0", "numpy", "tokenizers>=0.23.3,<1.0", "tqdm", "datasets")
    .env({"TRITON_DEFAULT_FP_FUSION": "0", "TORCHINDUCTOR_NUMERICS": "strict"})
    .add_local_python_source("aro")
)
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
    """Load an ARO-WF master checkpoint in strict FP32.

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
        raw = cast(
            "dict[str, object]",
            torch.load(stream, map_location="cpu", weights_only=True),
        )

    cfg_raw = dict(cast("dict[str, object]", raw["model_cfg"]))
    cfg_raw["projection_precision"] = "fp32"
    cfg = AROLMConfig.from_dict(cfg_raw, profile="checkpoint")
    state_dict = cast("dict[str, torch.Tensor]", raw["state_dict"])
    model = AROLanguageModel(cfg)
    # This buffer is normally regenerated from the checkpoint recipe.
    saved_frame = state_dict.pop("frame_contrasts", None)
    frame = model.frame_contrasts
    if (
        frame.dtype != torch.float32
        or not bool(torch.isfinite(frame).all())
        or (
            saved_frame is not None
            and (
                saved_frame.dtype != torch.float32
                or not torch.equal(saved_frame, frame)
            )
        )
    ):
        msg = "invalid or mismatched frame_contrasts"
        raise ValueError(msg)
    for name, tensor in state_dict.items():
        if tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
            msg = f"non-FP32 or nonfinite weight in {name}"
            raise ValueError(msg)

    _ = model.load_state_dict(state_dict, strict=True)
    model = model.float().to(device).eval()
    meta: JsonObject = {
        "checkpoint_sha256": actual_sha,
        "checkpoint_sha256_verified": verified,
        "legacy_frame_sqrt": cfg.legacy_frame_sqrt,
        "frame_contrasts_sha256": hashlib.sha256(frame.numpy().tobytes()).hexdigest(),
        "vocab_size": cfg.vocab_size,
        "n_layers": cfg.n_layers,
        "scalar_dim": cfg.scalar_dim,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def _model_log_probs(model: AROLanguageModel, x: torch.Tensor) -> torch.Tensor:
    lp = cast("torch.Tensor", model(x))
    if model.cfg.readout_mode != "alg_gap":
        lp = lp.log_softmax(dim=-1)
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


def _score_batch(
    model: AROLanguageModel,
    batch: Sequence[_PreparedSpan],
    device: torch.device,
) -> list[tuple[int, float, bool]]:
    xs = [torch.tensor(item.full_ids[:-1], dtype=torch.long) for item in batch]
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=0).to(
        device
    )
    lp = _model_log_probs(model, x)
    rows: list[tuple[int, float, bool]] = []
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
        rows.append(
            (item.orig_idx, total_lp, bool(torch.equal(slice_lp.argmax(dim=-1), tgt)))
        )
    return rows


@torch.no_grad()
def score_token_spans(
    model: AROLanguageModel,
    spans: Sequence[tuple[list[int], int]],
    *,
    max_batch_tokens: int = 16_384,
    max_batch_size: int = 64,
    max_context_tokens: int = 1024,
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
        for orig_idx, total_lp, matched in _score_batch(model, batch, device):
            sums_out[orig_idx] = total_lp
            exact_out[orig_idx] = matched

    return sums_out, exact_out


@torch.no_grad()
def evaluate_choice_task(
    model: AROLanguageModel,
    tok: Tokenizer,
    examples: Sequence[ChoiceExample],
    *,
    max_batch_tokens: int = 16_384,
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
    for ex in examples:
        k = len(ex.choices)
        cand_lp = log_probs[cursor : cursor + k]

        correct_raw += int(max(range(k), key=lambda i: cand_lp[i]) == ex.answer)
        correct_norm += int(
            max(range(k), key=lambda i: cand_lp[i] / flat_bytes[cursor + i])
            == ex.answer
        )
        g_idx = cursor + ex.answer
        gold_nll_sum += -log_probs[g_idx]
        gold_tok += len(flat_spans[g_idx][0]) - flat_spans[g_idx][1]
        gold_bytes += flat_bytes[g_idx]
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
) -> JsonObject:
    """Evaluate LAMBADA exact greedy last-word accuracy, NLL, PPL, and UTF-8 BPB."""
    if not examples:
        msg = "empty LAMBADA dataset"
        raise ValueError(msg)
    spans = [encode_continuation_span(tok, ex.prompt, ex.target) for ex in examples]
    n_bytes = [continuation_utf8_bytes(ex.target) for ex in examples]
    log_probs, exact_matches = score_token_spans(
        model, spans, max_batch_tokens=max_batch_tokens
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


def _tail_log_probs(
    model: AROLanguageModel,
    session: StaticInferenceSession | None,
    inputs: torch.Tensor,
    tail_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return tail `(witness ON, witness OFF)` log-probs.

    OFF needs a witness-enabled `StaticInferenceSession`; it is None otherwise, and unsupported
    architectures fall back to the eager forward.
    """
    if session is None:
        return _model_log_probs(model, inputs)[:, -tail_tokens:], None
    if session.witness_static is None:
        return session.forward_tail_log_probs(inputs, n_tail=tail_tokens), None
    return session.forward_tail_log_probs_paired(inputs, n_tail=tail_tokens)


def _target_nll_sum(lp: torch.Tensor, targets: torch.Tensor) -> float:
    if lp.dtype != torch.float32:
        msg = f"expected FP32 log-probs, got {lp.dtype}"
        raise ValueError(msg)
    return float((-lp.gather(2, targets[:, :, None]).squeeze(2).double()).sum().item())


def _score_long_length(  # noqa: PLR0913, PLR0917
    model: AROLanguageModel,
    session: StaticInferenceSession | None,
    eligible: Sequence[tuple[list[int], int]],
    length: int,
    tail_tokens: int,
    device: torch.device,
) -> JsonObject:
    total_targets = len(eligible) * tail_tokens
    total_bytes = sum(b for _, b in eligible)
    nll_on_sum = 0.0
    nll_off_sum = 0.0
    for start_i in range(0, len(eligible), 8):
        chunk = eligible[start_i : start_i + 8]
        inputs = torch.tensor(
            [span[-(length + tail_tokens) : -1] for span, _ in chunk],
            dtype=torch.long,
            device=device,
        )
        targets = torch.tensor(
            [span[-tail_tokens:] for span, _ in chunk],
            dtype=torch.long,
            device=device,
        )
        lp_on, lp_off = _tail_log_probs(model, session, inputs, tail_tokens)
        val_on = _target_nll_sum(lp_on, targets)
        val_off = 0.0 if lp_off is None else _target_nll_sum(lp_off, targets)
        if not (math.isfinite(val_on) and math.isfinite(val_off)):
            msg = f"nonfinite long-context NLL at L={length}"
            raise ValueError(msg)
        nll_on_sum += val_on
        nll_off_sum += val_off

    nll_on = nll_on_sum / total_targets
    on: JsonObject = {
        "nll_on": nll_on,
        "ppl_on": uncapped_ppl(nll_on),
        "bpb_on": nll_on_sum / (math.log(2.0) * total_bytes),
    }
    if session is None or session.witness_static is None:
        return on | {
            "nll_off": None,
            "ppl_off": None,
            "bpb_off": None,
            "delta_witness_nll": None,
        }
    nll_off = nll_off_sum / total_targets
    return on | {
        "nll_off": nll_off,
        "ppl_off": uncapped_ppl(nll_off),
        "bpb_off": nll_off_sum / (math.log(2.0) * total_bytes),
        "delta_witness_nll": nll_off - nll_on,
    }


@torch.no_grad()
def evaluate_long_lm_texts(
    model: AROLanguageModel,
    tok: Tokenizer,
    texts: Sequence[str],
    *,
    lengths: tuple[int, ...] = (128, 256, 512, 1024),
    tail_tokens: int = 32,
) -> JsonObject:
    """Matched-target zero-shot long-context BPB/NLL/PPL.

    Witness OFF metrics are reported for witness models with a static session and are None
    otherwise.
    """
    return _evaluate_long_ids(
        model,
        tok,
        (tok.encode(text, add_special_tokens=False).ids for text in texts),
        lengths,
        tail_tokens,
    )


def _evaluate_long_ids(
    model: AROLanguageModel,
    tok: Tokenizer,
    documents: Iterable[list[int]],
    lengths: tuple[int, ...],
    tail_tokens: int,
) -> JsonObject:
    if not lengths or min(lengths) <= 0 or tail_tokens <= 0:
        msg = "context and tail lengths must be positive"
        raise ValueError(msg)
    byte_lengths = token_utf8_byte_lengths(tok)
    max_len = max(lengths)
    eligible: list[tuple[list[int], int]] = []
    for ids in documents:
        if len(ids) < max_len + tail_tokens:
            continue
        span = ids[: max_len + tail_tokens]
        if any(i < 0 or i >= len(byte_lengths) or not byte_lengths[i] for i in span):
            msg = "invalid or special token in long document"
            raise ValueError(msg)
        eligible.append((span, sum(byte_lengths[i] for i in span[-tail_tokens:])))

    if not eligible:
        msg = "no eligible long documents"
        raise ValueError(msg)

    session = StaticInferenceSession(model) if model.supports_static_session else None
    device = next(model.parameters()).device
    by_len = {
        str(length): _score_long_length(
            model, session, eligible, length, tail_tokens, device
        )
        for length in lengths
    }
    return {
        "n_docs": len(eligible),
        "tail_tokens_per_doc": tail_tokens,
        "total_targets": len(eligible) * tail_tokens,
        "total_utf8_bytes": sum(b for _, b in eligible),
        "lengths": by_len,
    }


def _clean_hellaswag_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", cleaned).replace("  ", " ")


def _hf_load_dataset(
    path: str, name: str | None = None, *, split: str
) -> Sequence[dict[str, object]]:
    datasets_mod = importlib.import_module("datasets")
    loader = cast(
        "Callable[..., Sequence[dict[str, object]]]", datasets_mod.load_dataset
    )
    return (
        loader(path, split=split) if name is None else loader(path, name, split=split)
    )


def _fetch_lambada() -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _hf_load_dataset("EleutherAI/lambada_openai", "default", split="test"):
        text = str(row["text"]).rstrip()
        cut = text.rfind(" ")
        if cut <= 0:
            msg = "invalid LAMBADA last-word split"
            raise ValueError(msg)
        items.append({"prompt": text[:cut], "target": text[cut:]})
    return items


def _fetch_hellaswag() -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _hf_load_dataset("Rowan/hellaswag", split="validation"):
        ctx = _clean_hellaswag_text(
            f"{row['activity_label']}: {row['ctx_a']} {str(row['ctx_b']).capitalize()}"
        )
        endings = cast("Sequence[object]", row["endings"])
        choices = [" " + _clean_hellaswag_text(str(e)) for e in endings]
        items.append(
            {"prompt": ctx, "choices": choices, "answer": int(str(row["label"]))}
        )
    return items


def _fetch_piqa() -> list[JsonObject]:
    return [
        {
            "prompt": f"Question: {row['goal']!s}\nAnswer:",
            "choices": [" " + str(row["sol1"]), " " + str(row["sol2"])],
            "answer": int(str(row["label"])),
        }
        for row in _hf_load_dataset("baber/piqa", split="validation")
    ]


def _fetch_arc(subset: str) -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _hf_load_dataset("allenai/ai2_arc", subset, split="test"):
        choice_map = cast("dict[str, Sequence[object]]", row["choices"])
        labels = [str(x) for x in choice_map["label"]]
        texts = [str(x) for x in choice_map["text"]]
        ans_key = str(row["answerKey"])
        items.append(
            {
                "prompt": f"Question: {row['question']!s}\nAnswer:",
                "choices": [" " + t for t in texts],
                "answer": labels.index(ans_key),
            }
        )
    return items


def _fetch_sciq() -> list[JsonObject]:
    items: list[JsonObject] = []
    for row in _hf_load_dataset("allenai/sciq", split="test"):
        support = str(row["support"]).lstrip()
        q = str(row["question"])
        prompt = f"{support}\nQuestion: {q}\nAnswer:"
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
    for row in _hf_load_dataset(
        "allenai/winogrande", "winogrande_xl", split="validation"
    ):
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
    for row in _hf_load_dataset(
        "Salesforce/wikitext", "wikitext-103-raw-v1", split="test"
    ):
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


_TASK_FETCHERS: dict[str, Callable[[], list[JsonObject]]] = {
    "lambada_openai": _fetch_lambada,
    "hellaswag": _fetch_hellaswag,
    "piqa": _fetch_piqa,
    "arc_easy": lambda: _fetch_arc("ARC-Easy"),
    "arc_challenge": lambda: _fetch_arc("ARC-Challenge"),
    "sciq": _fetch_sciq,
    "winogrande": _fetch_winogrande,
    "wikitext103": _fetch_wikitext103,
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


def _load_pg19(path: Path, tokenizer_sha: str) -> tuple[list[JsonObject], str]:
    """Require tokenizer provenance for pretokenized books, even at equal vocab size."""
    items = cast("list[JsonObject]", json.loads(path.read_bytes()))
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


def _assert_strict_fp32_cuda() -> torch.device:
    if not torch.cuda.is_available():
        msg = "CUDA GPU required for public benchmark evaluation"
        raise RuntimeError(msg)
    configure_highest_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


def _score_single_task(
    model: AROLanguageModel,
    tok: Tokenizer,
    task: str,
    items: Sequence[JsonObject],
) -> JsonObject:
    if task == "lambada_openai":
        lambada_exs = [
            LambadaExample(str(r["prompt"]), str(r["target"])) for r in items
        ]
        return evaluate_lambada(model, tok, lambada_exs)
    if task == "pg19":
        docs = (cast("list[int]", r["token_ids"]) for r in items)
        return _evaluate_long_ids(model, tok, docs, (128, 256, 512, 1024), 32)
    if task == "wikitext103":
        texts = [str(r["text"]) for r in items]
        return evaluate_long_lm_texts(
            model, tok, texts, lengths=(128, 256, 512, 1024), tail_tokens=32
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
    return evaluate_choice_task(model, tok, choice_exs)


def _load_verified_tokenizer(
    tokenizer_rel: str, expected_vocab: int
) -> tuple[Tokenizer, str]:
    tok_path = Path(mt.REMOTE_DATA_MOUNT) / tokenizer_rel
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    if (
        tokenizer_rel == DEFAULT_TOKENIZER_REL
        and tok_sha != FINEWEB_BLOCK_ZERO.tokenizer_sha256
    ):
        msg = "unexpected pinned FineWeb tokenizer SHA"
        raise ValueError(msg)
    tok = load_phase3_tokenizer(tok_path)
    if tok.get_vocab_size() != expected_vocab:
        msg = f"tokenizer vocab {tok.get_vocab_size()} != model vocab {expected_vocab}"
        raise ValueError(msg)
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
def run_public_eval_remote(request: JsonObject) -> JsonObject:
    """Execute the public benchmark suite on an ephemeral GPU in strict FP32."""
    t0 = time.monotonic()
    runs_vol.reload()
    dev = _assert_strict_fp32_cuda()

    checkpoint_rel = str(request["checkpoint"])
    tokenizer_rel = str(request["tokenizer"])
    model, model_meta = load_strict_fp32_master(
        Path(mt.REMOTE_RUNS_MOUNT) / checkpoint_rel,
        str(request["checkpoint_sha256"]),
        dev,
    )
    tok, tok_sha = _load_verified_tokenizer(tokenizer_rel, model.cfg.vocab_size)

    results: dict[str, JsonObject] = {}
    task_shas: dict[str, str] = {}
    max_examples = int(str(request.get("max_examples", 0)))

    with aro_runtime_mode("reference"), torch.autocast("cuda", enabled=False):
        for task in cast("list[str]", request["tasks"]):
            t_task = time.monotonic()
            if task == "pg19":
                items, sha = _load_pg19(
                    Path(mt.REMOTE_DATA_MOUNT) / "scaling_v1/pg19_eval/long_docs.json",
                    tok_sha,
                )
            else:
                items, sha = _load_or_cache_task(task, CACHE_DIR)
            task_shas[task] = sha
            subset = items[:max_examples] if max_examples > 0 else items
            results[task] = _score_single_task(model, tok, task, subset)
            results[task]["elapsed_s"] = round(time.monotonic() - t_task, 2)

    return {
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


DEFAULT_TASKS_CSV = ",".join(DEFAULT_TASKS)


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0917
    checkpoint: str,
    checkpoint_sha256: str = "",
    run_id: str = "public-eval",
    tokenizer: str = DEFAULT_TOKENIZER_REL,
    tasks: str = DEFAULT_TASKS_CSV,
    max_examples: int = 0,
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
    }
    report = run_public_eval_remote.remote(req)
    out_dir = RESULTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    _ = atomic_write_json(out_dir / "report.json", report)
