"""Pair zero-shot predictions from two base checkpoints with a shared tokenizer."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

type Record = dict[str, object]
type Results = dict[str, Record]
type Predictions = dict[str, dict[int, Record]]
TASKS = ("arc_challenge", "arc_easy", "boolq", "hellaswag", "lambada_openai", "piqa", "sciq", "winogrande")
WIKI = "wikitext103"
FIELDS = {
    "lambada": ("prompt", "target", "target_tokens", "target_bytes"),
    "choice": ("prompt", "choices", "answer", "suffix", "bytes"),
    "long_lm": ("context_preview", "tail_text", "tail_tokens", "tail_bytes"),
}


def _load(path: Path) -> tuple[Record, Results, Predictions]:
    report = cast("Record", json.loads((path / "report.json").read_bytes()))
    if report["ok"] is not True or report["max_examples"] != 0:
        raise ValueError("Expected complete base evaluation")
    tasks = (*TASKS, WIKI)
    results = cast("Results", report["results"])
    predictions: Predictions = {key: {} for key in tasks}
    file = path / "predictions.jsonl.gz"
    with gzip.open(file, "rb") as f:
        for line in f:
            row = cast("Record", json.loads(line))
            key, i = str(row["task"]), int(str(row["index"]))
            if key not in predictions:
                continue
            if i in predictions[key]:
                raise ValueError(f"Duplicate {key} prediction {i}")
            predictions[key][i] = row
    for key, rows in predictions.items():
        count = int(str(results[key]["n_docs" if key == WIKI else "n_examples"]))
        if not rows or rows.keys() != set(range(count)):
            raise ValueError(f"Missing {key} predictions")
    metadata: Record = {
        "checkpoint": report["checkpoint"],
        "checkpoint_sha256": cast("Record", report["model"])["checkpoint_sha256"],
        "predictions_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "tokenizer_sha256": report["tokenizer_sha256"],
        "protocol": report["protocol"],
        "task_shas": {key: cast("Record", report["task_shas"])[key] for key in tasks},
    }
    return metadata, results, predictions


def verify_pairs(first: Predictions, second: Predictions) -> None:
    """Reject mismatched prompts, choices, gold labels, text spans or byte counts."""
    if first.keys() != second.keys():
        raise ValueError("Different task lists")
    for task, rows in first.items():
        if rows.keys() != second[task].keys():
            raise ValueError(f"Different indices on {task}")
        for idx, left in rows.items():
            right = second[task][idx]
            fields = FIELDS[str(left["kind"])]
            if left["kind"] != right["kind"] or any(left[k] != right[k] for k in fields):
                raise ValueError(f"Mismatched inputs for {task} item {idx}")


def _interval(draws: NDArray[np.float64]) -> list[float]:
    return cast("list[float]", np.percentile(draws, [2.5, 97.5]).tolist())


def _correct(row: Record, metric: str) -> int:
    value = row["correct" if row["kind"] == "lambada" else f"correct_{metric}"]
    if not isinstance(value, bool):
        raise TypeError("Expected binary outcome")
    return int(value)


def _accuracy(
    models: list[tuple[Record, Results, Predictions]],
    metric: str,
    rng: np.random.Generator,
) -> Record:
    tasks: Results = {}
    samples: list[NDArray[np.float64]] = []
    means: list[list[float]] = []
    for task in TASKS:
        scores: list[list[int]] = []
        for _, results, predictions in models:
            rows = predictions[task]
            values = [_correct(rows[j], metric) for j in range(len(rows))]
            field = "acc_norm" if metric == "norm" and task != "lambada_openai" else "acc"
            if not math.isclose(float(str(results[task][field])), sum(values) / len(values)):
                raise ValueError(f"Accuracy mismatch on {task}")
            scores.append(values)
        differences = [b - a for a, b in zip(scores[0], scores[1], strict=True)]
        n = len(differences)
        counts = [differences.count(v) for v in (-1, 0, 1)]
        resampled = rng.multinomial(n, [c / n for c in counts], size=50000)
        delta = np.asarray((resampled[:, 2] - resampled[:, 0]) * (100 / n), dtype=np.float64)
        samples.append(delta)
        pct = [100 * sum(x) / n for x in scores]
        means.append(pct)
        tasks[task] = {
            "n": n,
            "accuracy_pct": pct,
            "left_only": counts[0],
            "right_only": counts[2],
            "delta_pp": pct[1] - pct[0],
            "ci95_pp": _interval(delta),
        }
    macro = [fmean(pair[j] for pair in means) for j in (0, 1)]
    return {
        "by_task": tasks,
        "macro_pct": macro,
        "delta_pp": macro[1] - macro[0],
        "ci95_pp": _interval(np.asarray(samples).mean(axis=0)),
    }


def _wiki(models: list[tuple[Record, Results, Predictions]], rng: np.random.Generator) -> Record:
    n = len(models[0][2][WIKI])
    counts = rng.multinomial(n, np.full(n, 1 / n), size=50000)
    result: Record = {"documents": n}
    gaps: dict[str, NDArray[np.float64]] = {}
    for length in ("128", "256", "512", "1024"):
        values: list[list[float]] = []
        for _, results, predictions in models:
            rows = predictions[WIKI]
            if any(row["tail_tokens"] != 32 for row in rows.values()):
                raise ValueError("Expected 32-token WikiText targets")
            loss = [float(str(cast("Results", rows[j]["lengths"])[length]["nll"])) for j in range(n)]
            mean = float(str(cast("Results", results[WIKI]["lengths"])[length]["nll_on"]))
            if not math.isclose(sum(loss) / n, mean, abs_tol=1e-6):
                raise ValueError("WikiText losses disagree with report")
            values.append(loss)
        diff = np.asarray(values[1], dtype=np.float64) - np.asarray(values[0], dtype=np.float64)
        gaps[length] = diff
        result[length] = {
            "ppl": [math.exp(fmean(xs)) for xs in values],
            "delta_nll": fmean(values[1]) - fmean(values[0]),
            "ci95_nll": _interval(np.asarray((counts @ diff) / n, dtype=np.float64)),
        }
    # Pair both models and both lengths on the same sampled documents.
    gain = gaps["1024"] - gaps["128"]
    result["gain_128_to_1024_left_minus_right"] = {
        "nll": fmean(cast("list[float]", gain.tolist())),
        "ci95_nll": _interval(np.asarray((counts @ gain) / n, dtype=np.float64)),
    }
    return result


def compare(left: Path, right: Path) -> Record:
    """Right minus left, pairing examples within task and documents across lengths."""
    models = [_load(path) for path in (left, right)]
    a, b = (model[0] for model in models)
    for key in ("tokenizer_sha256", "protocol", "task_shas"):
        if a[key] != b[key]:
            raise ValueError(f"Different {key}")
    for task in (*TASKS, WIKI):
        left_result, right_result = (model[1][task] for model in models)
        if task == WIKI:
            fields = ("total_targets", "total_utf8_bytes")
        elif task == "lambada_openai":
            fields = ("target_tokens", "target_utf8_bytes")
        else:
            fields = ("gold_tokens", "gold_utf8_bytes")
        if any(left_result[k] != right_result[k] for k in fields):
            raise ValueError(f"Scored exposure differs for {task}")
    verify_pairs(models[0][2], models[1][2])
    rng = np.random.default_rng(42)
    return {
        "models": [a, b],
        "delta": "right minus left",
        "bootstrap": {"resamples": 50000, "seed": 42, "units": "items within each task, documents for WikiText"},

        "raw": _accuracy(models, "raw", rng),
        "norm": _accuracy(models, "norm", rng),
        WIKI: _wiki(models, rng),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("left", type=Path)
    _ = parser.add_argument("right", type=Path)
    args = cast("dict[str, Path]", vars(parser.parse_args()))
    print(json.dumps(compare(args["left"], args["right"]), indent=2, allow_nan=False))  # noqa: T201
