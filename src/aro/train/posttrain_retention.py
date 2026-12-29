"""Frozen B01 retention inputs and replayable per-document evidence for CD2 comparisons."""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aro.data.benchmark_registry import benchmark_registry_sha256, stable_json_sha256
from aro.data.chat_format import EOD_ID
from aro.data.posttrain_eval_tasks import PANEL_SOURCES
from aro.data.scaling_corpus import (
    atomic_write_json,
    sha256_file,
    token_utf8_byte_lengths,
)
from aro.train.public_eval import encode_continuation_span

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tokenizers import Tokenizer

    from aro.train.posttrain_eval import EvalPanel, StageEvalReport

_B01 = {
    "tokenizer.json": "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849",
    "token_byte_lengths.bin": "28e7c0a3599ae02dd893aba02af64c5bbbd38a954a591a54a63f6666d3b0f04d",
    "eval/dev.bin": "d636bf1e2429250497aff9c368563ead23929ecd770682fd9eccd1a6574768d1",
    "eval/final.bin": "7106ffc19888b0a6855d8ee0e1bf906baaf3084882e7a3611a056fbeb7333fee",
    "eval/long_docs.json": "de0b2d27c4b67796765ad0a865e1d673a4d029f1e1614152db7c87c4a5b15710",
}
# Hash the ordered records, independent of the cache writer's own integrity field.
_PUBLIC = {
    "arc_challenge": (1172, "a6facffa4fa4829a4e9c54cf3fc8090f376eb8df7e0beaa54f64800b1602a71d"),
    "arc_easy": (2376, "9e213bbd7544386374cc84b42b54a244fbdd3c41e35ee068b1574cf987d835e6"),
    "boolq": (3270, "2045f4ca51b8337c4d11b0ded7e7eec8ad4f81a8e265f898ed31b6f4493a5e44"),
    "hellaswag": (10042, "1eca377447851ea3bf4507f5e6100c99fc79c0cef4b8fe999b9477d2c2befdb1"),
    "lambada_openai": (5153, "78215eebe32725f4a619d61b3b64fc6e54006466ebd0db58af5b17c7dc951062"),
    "piqa": (1838, "803ef27acf95462021a3c3ddb3274fead46e4911f5b146b929cc86043f258f62"),
    "sciq": (1000, "c7f45902471407544fc08585af49c7b2ea5d8b5c4aa43b2a27fe4d9bae20d099"),
    "wikitext103": (64, "3140725be7ebf7d59ad88769b64dff0482948b42123a8b8dbaf103419e3dc557"),
    "winogrande": (1267, "c9b86b32cd60bc9df9764f110e27f4f1b06af07760db06b57697fe62ccae7de5"),
}
_WIKI_LENGTHS = (128, 256, 512, 1024)
_EVAL_SOURCES = (
    *PANEL_SOURCES,
    "train/posttrain_worker.py", "train/posttrain_eval.py", "train/posttrain_retention.py",
    "train/posttrain_rollouts.py", "train/posttrain_sandbox.py", "train/posttrain_rewards.py",
    "train/public_eval.py", "data/chat_format.py", "data/posttrain_tasks.py", "data/scaling_corpus.py",
    "models/aro_lm.py", "geometry.py", "kernels.py", "inference.py", "layers.py", "nn_utils.py",
)


@dataclass(frozen=True, slots=True)
class RetentionInputs:
    """Shared, content-addressed LM evidence. Document order also indexes each NLL vector."""

    manifest: dict[str, object]
    sha256: str
    # Number of targets and exact target bytes, per document in each LM cell.
    sizes: dict[str, tuple[tuple[int, int], ...]]
    public_sizes: dict[str, int]


def public_case_counts() -> dict[str, int]:
    """Report pinned public corpus sizes, before dev truncation and document filtering."""
    return {key: size for key, (size, _) in _PUBLIC.items()}


def pinned_public_items(path: Path, task: str) -> list[dict[str, object]]:
    """Require the complete pinned split even when evaluating only the dev prefix."""
    if not path.is_file() or task not in _PUBLIC:
        raise ValueError(f"Missing pinned public benchmark {task}")
    raw = cast("dict[str, object]", json.loads(path.read_bytes()))
    items = cast("list[dict[str, object]]", raw.get("items", []))
    digest = stable_json_sha256(items)
    if raw.get("task") != task or raw.get("sha256") != digest or (len(items), digest) != _PUBLIC[task]:
        raise ValueError(f"Wrong public benchmark split, order or bytes for {task}")
    return items


def _check_b01(tok: Tokenizer, tok_path: Path | None, panel: EvalPanel) -> tuple[int, ...]:
    if tok_path is None:
        raise ValueError("Retention requires B01 tokenizer_path")
    raw_name = "eval/final.bin" if panel.panel_kind == "locked" else "eval/dev.bin"
    for name in ("tokenizer.json", "token_byte_lengths.bin", raw_name, "eval/long_docs.json"):
        path = tok_path if name == "tokenizer.json" else tok_path.parent / name
        if not path.is_file() or sha256_file(path) != _B01[name]:
            raise ValueError(f"Missing or mismatched B01 retention asset {name}")
    lengths = token_utf8_byte_lengths(tok)
    if struct.pack(f"<{len(lengths)}H", *lengths) != (tok_path.parent / "token_byte_lengths.bin").read_bytes():
        raise ValueError("B01 tokenizer byte table mismatch")
    with (tok_path.parent / raw_name).open("rb") as stream:
        expected = tuple(tuple(row) for row in struct.iter_unpack("<2049H", stream.read(2 * 128 * 2049)))
    if len(expected) != 128 or panel.raw_windows != expected:
        raise ValueError("Expected 128 complete B01 retention windows in canonical order")
    if tuple(sum(lengths[i] for i in row[1:]) for row in panel.raw_windows) != panel.raw_window_utf8_bytes:
        raise ValueError("B01 raw target byte counts changed")
    docs = cast("list[dict[str, object]]", json.loads((tok_path.parent / "eval/long_docs.json").read_bytes()))
    indices = range(32, 96) if panel.panel_kind == "locked" else range(32)
    if (
        panel.long_context_lens != (1024, 2048) or panel.long_target_window != 32
        or any(docs[i]["doc_id"] != i for i in indices)
        or tuple(tuple(cast("list[int]", docs[i]["token_ids"])[:2049]) for i in indices) != panel.long_docs
    ):
        raise ValueError("Incorrect B01 long document selection, order or target mask")
    return lengths


def _span(
    doc_id: int, ids: Sequence[int], lengths: tuple[int, ...], start: int
) -> dict[str, object]:
    if not 1 <= start < len(ids) or any(not 0 <= t < len(lengths) for t in ids):
        raise ValueError("Invalid retention token IDs or target mask")
    token_bytes = tuple(lengths[i] for i in ids)
    n_bytes = sum(token_bytes[start:])
    if n_bytes <= 0:
        raise ValueError("Missing positive target byte count")
    return {
        "doc_id": doc_id, "token_ids": ids, "utf8_byte_lengths": token_bytes,
        "target_range": (start, len(ids)), "targets": len(ids) - start, "bytes": n_bytes,
    }


def _lm_spans(
    panel: EvalPanel, lengths: tuple[int, ...], tok: Tokenizer, public: dict[str, list[dict[str, object]]]
) -> dict[str, list[dict[str, object]]]:
    raw: list[dict[str, object]] = []
    doc_id = 0
    for j, row in enumerate(panel.raw_windows):
        span = _span(doc_id, row, lengths, 1)
        span["stream_offset"] = j * 2049
        # EOD belongs to the document that ends there. A following token starts the next document.
        boundaries = [i + 1 for i, t in enumerate(row) if t == EOD_ID]
        span["next_document_offsets"] = boundaries
        doc_id += len(boundaries)
        raw.append(span)
    doc_offset = 32 if panel.panel_kind == "locked" else 0
    long: list[dict[str, object]] = []
    for j, row in enumerate(panel.long_docs):
        span = _span(j + doc_offset, row, lengths, len(row) - panel.long_target_window)
        span["donor_doc_id"] = (j + 1) % len(panel.long_docs) + doc_offset
        long.append(span)
    lambada: list[dict[str, object]] = []
    for idx, item in enumerate(public["lambada_openai"]):
        continuation = str(item["target"])
        ids, start = encode_continuation_span(tok, str(item["prompt"]), continuation)
        trim = max(0, len(ids) - 1 - 1024)
        span = _span(idx, ids[trim:], lengths, start - trim)
        if span["bytes"] != len(continuation.encode("utf-8")):
            raise ValueError("LAMBADA token span crosses the continuation byte boundary")
        lambada.append(span)
    wiki: list[dict[str, object]] = []
    for idx, item in enumerate(public["wikitext103"]):
        ids = tok.encode(str(item["text"]), add_special_tokens=False).ids
        n = max(_WIKI_LENGTHS) + 32
        if len(ids) >= n:
            wiki.append(_span(idx, ids[:n], lengths, n - 32))
    if not wiki:
        raise ValueError("No eligible WikiText-103 documents")
    return {"raw": raw, "long": long, "lambada_openai": lambada, "wikitext103": wiki}


def freeze_retention_inputs(  # noqa: PLR0913
    panel: EvalPanel, tok: Tokenizer, tok_path: Path | None, cache_dir: Path, *,
    max_examples: int, sandbox: str, runtime: str,
) -> RetentionInputs:
    """Check actual inputs before any cache lookup. No predictions or labels enter the identity."""
    if max_examples < 0 or (panel.panel_kind == "locked" and max_examples):
        raise ValueError("Invalid public retention limit")
    lengths = _check_b01(tok, tok_path, panel)
    public: dict[str, list[dict[str, object]]] = {}
    for name in _PUBLIC:
        items = pinned_public_items(cache_dir / f"{name}.json", name)
        public[name] = items[:max_examples] if max_examples else items
    spans = _lm_spans(panel, lengths, tok, public)
    base = Path(__file__).parent.parent
    manifest: dict[str, object] = {
        "version": "cd2-retention-1", "panel": panel.panel_kind, "assets": _B01,
        "public": {k: (len(v), stable_json_sha256(v)) for k, v in public.items()},
        "registry": benchmark_registry_sha256(), "sources": {k: sha256_file(base / k) for k in _EVAL_SOURCES},
        "readout_gap_version": 2, "precision": "strict_fp32", "runtime": runtime, "sandbox": sandbox,
        "documents": spans, "target_mask": "half-open range in token_ids, all other positions excluded",
        "attention": "causal, reset at EOD and the following position", "raw_stream": "final" if panel.panel_kind == "locked" else "dev",
        "long_input_lengths": panel.long_context_lens, "wiki_prefix_lengths": _WIKI_LENGTHS,
        "long_rule": "Last L+1 tokens. For corruption replace the first L//2 from the donor's same slice.",
        "wiki_rule": "Last L+32 tokens. Predict the last 32.",
    }
    return RetentionInputs(
        manifest, stable_json_sha256(manifest),
        {k: tuple((int(str(d["targets"])), int(str(d["bytes"]))) for d in ds) for k, ds in spans.items()},
        {k: len(v) for k, v in public.items()},
    )


def _cell(sizes: tuple[tuple[int, int], ...], sums: Sequence[float]) -> dict[str, object]:
    if not sizes or len(sizes) != len(sums) or any(not math.isfinite(x) or x < 0 for x in sums):
        raise ValueError("Invalid per-document NLLs or document count")
    targets = sum(s[0] for s in sizes)
    n_bytes = sum(s[1] for s in sizes)
    nll = math.fsum(sums)
    if min(targets, n_bytes, nll) <= 0:
        raise ValueError("Invalid retention totals")
    return {
        "nll_sums": sums, "nll_sum": nll, "targets": targets, "bytes": n_bytes,
        "nll": nll / targets, "bpb": nll / (math.log(2.0) * n_bytes),
    }


def _check(actual: object, expected: object, label: str) -> None:
    if not math.isclose(float(str(actual)), float(str(expected)), rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"Retention evidence disagrees with {label}")


def _check_public(
    inputs: RetentionInputs, report: StageEvalReport, details: dict[str, object]
) -> dict[str, dict[str, object]]:
    results = cast("dict[str, dict[str, object]]", details["metrics"])
    if (
        set(results) != set(inputs.public_sizes)
        or details.get("truncated_by_deadline") is not False
        or sorted(cast("list[str]", details["scored_tasks"])) != sorted(results)
    ):
        raise ValueError("Incomplete retention suite")
    accs: list[float] = []
    for task, expected in inputs.public_sizes.items():
        if task != "wikitext103":
            result = results[task]
            acc = float(str(result.get("acc_norm", result["acc"])))
            if result["n_examples"] != expected or not 0 <= acc <= 1:
                raise ValueError(f"Invalid retention count or accuracy for {task}")
            accs.append(acc)
    _check(report.public_macro, math.fsum(accs) / len(accs), "public_macro")
    la = _cell(inputs.sizes["lambada_openai"], cast("list[float]", details["lambada_nll_sums"]))
    for key, dest in (("targets", "target_tokens"), ("bytes", "target_utf8_bytes"), ("nll_sum", "nll_sum"), ("bpb", "bpb")):
        _check(la[key], results["lambada_openai"][dest], dest)
    wiki = results["wikitext103"]
    wiki_sums = cast("dict[str, list[float]]", details["wiki_nll_sums"])
    metrics = cast("dict[str, dict[str, object]]", wiki["lengths"])
    if (
        set(wiki_sums) != {str(i) for i in _WIKI_LENGTHS} or set(metrics) != set(wiki_sums)
        or len(inputs.sizes["wikitext103"]) != wiki["n_docs"] or wiki["tail_tokens_per_doc"] != 32
    ):
        raise ValueError("Incomplete WikiText-103 retention evidence")
    cells = {"lambada_openai": la}
    for length, sums in wiki_sums.items():
        cell = _cell(inputs.sizes["wikitext103"], sums)
        _check(cell["targets"], wiki["total_targets"], "wiki targets")
        _check(cell["bytes"], wiki["total_utf8_bytes"], "wiki bytes")
        _check(cell["nll_sum"], metrics[length]["nll_on_sum"], "wiki NLL")
        _check(cell["bpb"], metrics[length]["bpb_on"], "wiki BPB")
        cells[f"wikitext103_{length}"] = cell
    _check(details["wikitext103_bpb"], metrics[str(max(_WIKI_LENGTHS))]["bpb_on"], "wiki longest BPB")
    return cells


def retention_receipt(
    inputs: RetentionInputs, report: StageEvalReport, details: dict[str, object]
) -> dict[str, object]:
    """Recompute all aggregates using the actual masked denominators and bind them to one model."""
    if report.truncated_by_deadline or report.panel_kind != inputs.manifest["panel"]:
        raise ValueError("Truncated or mismatched retention panel")
    raw = _cell(inputs.sizes["raw"], report.raw_window_nll_sums)
    if raw["bytes"] != report.raw_scored_utf8_bytes or raw["targets"] != report.raw_scored_targets:
        raise ValueError("Raw retention denominators changed")
    _check(raw["nll_sum"], report.raw_nll_sum, "raw NLL")
    _check(raw["bpb"], report.raw_bpb, "raw BPB")
    cells = {"raw": raw}
    lengths = cast("tuple[int, ...]", inputs.manifest["long_input_lengths"])
    per_doc = report.long_window_nll_sums or {}
    if set(per_doc) != {f"{kind}_{length}" for length in lengths for kind in ("intact", "corrupted")}:
        raise ValueError("Missing matched long-context evidence")
    for kind, means in (("intact", report.long_context_intact_nll), ("corrupted", report.long_context_corrupted_nll)):
        if means is None or set(means) != set(lengths) or report.long_context_doc_count != len(inputs.sizes["long"]):
            raise ValueError("Incorrect long-context cells or document count")
        for length, mean in means.items():
            key = f"{kind}_{length}"
            cell = _cell(inputs.sizes["long"], per_doc[key])
            _check(cell["nll"], mean, key)
            cells[key] = cell
    cells.update(_check_public(inputs, report, details))
    return {
        "inputs_sha256": inputs.sha256, "checkpoint_sha256": report.checkpoint_sha256,
        "panel_sha256": report.panel_sha256, "public": details, "cells": cells,
    }


def _verify_file(path: Path, digest: str) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"Missing retention artifact {path.name}")
    obj = cast("dict[str, object]", json.loads(path.read_bytes()))
    if stable_json_sha256(obj) != digest:
        raise ValueError(f"Retention artifact changed at {path.name}")
    return obj


def _persist(path: Path, obj: dict[str, object], digest: str) -> None:
    if not path.exists():
        _ = atomic_write_json(path, obj, indent=0)
    _ = _verify_file(path, digest)


def persist_retention(
    root: Path, inputs: RetentionInputs, report: StageEvalReport, details: dict[str, object]
) -> StageEvalReport:
    """Share the exact token and byte manifests between checkpoints without sending them over RPC."""
    receipt = retention_receipt(inputs, report, details)
    digest = stable_json_sha256(receipt)
    _persist(root / f"{inputs.sha256}.json", inputs.manifest, inputs.sha256)
    _persist(root / f"{digest}.json", receipt, digest)
    return replace(report, retention_sha256=digest)


def validate_retention(root: Path, inputs: RetentionInputs, report: StageEvalReport) -> None:
    """Replay persisted evidence for cache hits and externally supplied comparisons."""
    if not re.fullmatch(r"[0-9a-f]{64}", report.retention_sha256):
        raise ValueError("Missing or invalid retention receipt")
    _ = _verify_file(root / f"{inputs.sha256}.json", inputs.sha256)
    receipt = _verify_file(root / f"{report.retention_sha256}.json", report.retention_sha256)
    expected = retention_receipt(inputs, report, cast("dict[str, object]", receipt["public"]))
    if stable_json_sha256(expected) != report.retention_sha256:
        raise ValueError("Retention evidence belongs to another panel or checkpoint")
