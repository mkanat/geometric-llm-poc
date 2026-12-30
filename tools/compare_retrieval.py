"""Summarize exact recall and matched interventions on the frozen B01 models."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from tools.build_context_panel import TOKENIZERS
from tools.build_retrieval_panel import SHA, WINDOW, prepare, prepare_depths
from tools.modal_context_eval import DIGESTS, MATCHED, MODELS, WEIGHTS, pg19_windows
from tools.modal_retrieval_eval import depth_parts, panel_digest, read_results

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tools.build_retrieval_panel import Panel
    from tools.modal_retrieval_eval import Output, Record


@dataclass(frozen=True)
class Recall:
    """Complete greedy matches and first-token diagnostics for a pair."""

    original: bool
    edited: bool
    choice: bool
    formatted: bool
    formatted_edit: bool
    causal: float
    rolling_top: bool | None
    rolling_choice: bool | None
    benefit: float | None

    @property
    def both_formatted(self) -> bool:
        """Whether both answers match with only the first token restricted."""
        return self.formatted and self.formatted_edit


def greedy_match(tokens: list[int], target: list[int], digits: tuple[int, ...]) -> bool:
    """All argmaxes must match, including a boundary after a number.

    The first prediction is unconditioned on any target token. Until the first
    mismatch, causal teacher forcing has the exact prefix of greedy decoding.
    """
    if not digits:
        return tokens == target
    return len(tokens) == len(target) + 1 and tokens[:-1] == target and tokens[-1] not in digits


def _formatted(panel: Panel, output: Output, answer: list[int]) -> bool:
    # Restrict only the first word/digit. The model must still choose it.
    prediction, lp = output
    first = panel.options[lp.index(max(lp))]
    return greedy_match([first, *prediction[1:]], answer, panel.digits)


def measure(panel: Panel, outputs: list[Output]) -> list[Recall]:
    """Compare both edits against one another and their shared short-context distribution."""
    rows: list[Recall] = []
    it = iter(outputs)
    for probe in panel.probes:
        pred, base = next(it)
        changed, edit = next(it)
        i = panel.options.index(probe.answer[0])
        j = panel.options.index(probe.other[0])
        formatted = _formatted(panel, (pred, base), probe.answer)
        correct = (base[i] + edit[j]) / 2
        rolling_top = rolling_choice = benefit = None
        if probe.distance > WINDOW:
            first, rolling = next(it)
            rolling_top = first[0] == probe.answer[0]
            rolling_choice = rolling.index(max(rolling)) == i
            benefit = correct - (rolling[i] + rolling[j]) / 2
        rows.append(Recall(
            greedy_match(pred, probe.answer, panel.digits),
            greedy_match(changed, probe.other, panel.digits),
            base.index(max(base)) == i, formatted,
            _formatted(panel, (changed, edit), probe.other),
            correct - (edit[i] + base[j]) / 2, rolling_top, rolling_choice, benefit,
        ))
    if next(it, None) is not None:
        raise ValueError("Extra retrieval result")
    return rows


def _counts(rows: list[Recall]) -> Record:
    result: Record = {
        "exact": sum(r.original for r in rows),
        "edited": sum(r.edited for r in rows),
        "both": sum(r.original and r.edited for r in rows),
        "first_choice": sum(r.choice for r in rows),
        "formatted": sum(r.formatted for r in rows),
        "both_formatted": sum(r.both_formatted for r in rows),
    }
    if all(r.benefit is not None for r in rows):
        result.update(
            rolling_top=sum(r.rolling_top is True for r in rows),
            rolling_choice=sum(r.rolling_choice is True for r in rows),
        )
    return result


def paired_interval(values: list[float], groups: list[str]) -> list[float]:
    """Mean and paired percentile interval, keeping related questions together."""
    unique = sorted(set(groups))
    indices = {g: i for i, g in enumerate(unique)}
    stats = np.zeros((len(unique), 2))
    for value, group in zip(values, groups, strict=True):
        stats[indices[group]] += (value, 1.0)
    rng = np.random.default_rng(717)
    samples: list[NDArray[np.float64]] = []
    for _ in range(50):
        draw = stats[rng.integers(len(unique), size=(1000, len(unique)))].sum(axis=1)
        samples.append(draw[:, 0] / draw[:, 1])
    ci = cast("list[float]", np.percentile(np.concatenate(samples), [2.5, 97.5]).tolist())
    return [round(x, 6) for x in (sum(values) / len(values), *ci)]


def _summary(groups: list[str], models: list[list[Recall]]) -> Record:
    result: Record = {"n": len(groups), "groups": len(set(groups))}
    for name, rows in zip(MATCHED, models, strict=True):
        stats = _counts(rows)
        stats["causal_nats"] = paired_interval([r.causal for r in rows], groups)
        stats["rolling_gain_nats"] = paired_interval([r.benefit for r in rows if r.benefit is not None], groups)
        result[name] = stats
    result["both_aro_minus_olmo"] = paired_interval([
        float(a.original and a.edited) - float(b.original and b.edited)
        for a, b in zip(models[0], models[1], strict=True)
    ], groups)
    return result


def _split_info(panel: Panel, distant: list[int]) -> Record:
    stats: Record = {
        "n": len(panel.probes), "panel": panel_digest(panel),
        "length": [min(len(p.prompt) for p in panel.probes), max(len(p.prompt) for p in panel.probes)],
        "distance": [min(p.distance for p in panel.probes), max(p.distance for p in panel.probes)],
        "distant": len(distant),
    }
    if distant:
        lengths = [len(panel.probes[i].prompt) for i in distant]
        distances = [panel.probes[i].distance for i in distant]
        stats["distant_length"] = [min(lengths), max(lengths)]
        stats["distant_distance"] = [min(distances), max(distances)]
    if not panel.digits:
        stats["last_room_baseline"] = sum(p.answer[0] == p.last_room for p in panel.probes)
    return stats


def compare(root: Path, panels: dict[str, Panel]) -> Record:
    """Preserve every split. Pool distant cases by actual distance, independent of passage length."""
    by_split: Record = {}
    pools: dict[str, list[tuple[str, list[Recall]]]] = {}
    for split, panel in panels.items():
        distant = [i for i, p in enumerate(panel.probes) if p.distance > WINDOW]
        stats = _split_info(panel, distant)
        rows: list[list[Recall]] = []
        for name in MATCHED:
            file = root / f"{name}-{split}.json"
            scores = read_results(file, name, split, panel)
            values = measure(panel, scores)
            rows.append(values)
            full = _counts(values)
            full["max_both_distance"] = max(
                (p.distance for p, r in zip(panel.probes, values, strict=True) if r.original and r.edited), default=None,
            )
            if distant:
                full["distant"] = _counts([values[i] for i in distant])
            full["scores_sha256"] = hashlib.sha256(json.dumps(scores).encode()).hexdigest()
            stats[name] = full
        by_split[split] = stats
        for i in distant:
            probe = panel.probes[i]
            key = f"{split}-{i}" if probe.edit == "key" else str(probe.group)
            suite = split.partition("-")[0]
            subsets = [suite, suite + ("-2049-4096" if probe.distance <= 4096 else "-4097+")]
            if probe.edit == "swap":
                subsets.append(suite + "-swaps")
            for subset in subsets:
                pools.setdefault(subset, []).append((key, [model[i] for model in rows]))
    pooled = {
        subset: _summary([key for key, _ in pairs], [[pair[j] for _, pair in pairs] for j in range(len(MATCHED))])
        for subset, pairs in pools.items()
    }
    return {
        "tokenizer": TOKENIZERS["aro"], "sources": {**SHA, "pg19": DIGESTS[0]}, "weights": {n: WEIGHTS[MODELS.index(n)] for n in MATCHED},
        "splits": by_split, "beyond_2048": pooled,
    }


def depth_report(root: Path, panels: dict[str, Panel]) -> Record:
    """Collect all exact five-digit answers, counting each history separately and as pairs."""
    name = MATCHED[0]
    splits: Record = {}
    for split, panel in panels.items():
        outputs: list[Output] = []
        for key, part in depth_parts(split, panel).items():
            outputs.extend(read_results(root / f"{name}-{key}.json", name, key, part))
        rows = measure(panel, outputs)
        (distance,) = {p.distance for p in panel.probes}
        (length,) = {len(p.prompt) for p in panel.probes}
        entry: Record = {
            "distance": distance, "input_tokens": length, "attempts": 2 * len(rows),
            "correct": sum(r.original + r.edited for r in rows),
            "pairs": len(rows), "both": sum(r.original and r.edited for r in rows),
            "formatted": sum(r.formatted + r.formatted_edit for r in rows),
            "both_formatted": sum(r.both_formatted for r in rows),
            "panel": panel_digest(panel),
            "scores_sha256": hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
        }
        if distance > WINDOW:
            groups = [str(p.group) for p in panel.probes]
            entry["causal_nats"] = paired_interval([r.causal for r in rows], groups)
            entry["rolling_gain_nats"] = paired_interval([r.benefit for r in rows if r.benefit is not None], groups)
        splits[split] = entry
    return {
        "weights": WEIGHTS[MODELS.index(name)], "tokenizer": TOKENIZERS["aro"],
        "sources": {"landmark": SHA["landmark.txt"], "pg19": DIGESTS[0]}, "splits": splits,
    }


def render_report(summary: Record) -> str:
    """Embed the text-free archive in a standalone, offline comparison."""
    template = Path(__file__).with_name("retrieval_report.html").read_text(encoding="utf-8")
    payload = json.dumps(summary, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__ARCHIVE__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--root", type=Path, required=True)
    _ = parser.add_argument("--depth-max", type=int, default=0)
    inputs = parser.add_mutually_exclusive_group(required=True)
    _ = inputs.add_argument("--tokenizer", type=Path, help="Recompute from the saved split results")
    _ = inputs.add_argument("--archive", type=Path, help="Render the published summary offline")
    args = parser.parse_args()
    directory = cast("Path", args.root)
    archive = cast("Path | None", args.archive)
    maximum = cast("int", args.depth_max)
    if maximum:
        if archive is not None:
            parser.error("--depth-max requires --tokenizer")
        panels = prepare_depths(directory, cast("Path", args.tokenizer), pg19_windows(directory), maximum)
        data = depth_report(directory, panels)
        _ = (directory / "depths.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(0)
    if archive is None:
        summary = compare(directory, prepare(directory, cast("Path", args.tokenizer), pg19_windows(directory)))
        _ = (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        summary = cast("Record", json.loads(archive.read_bytes()))
        directory.mkdir(parents=True, exist_ok=True)
    _ = (directory / "recall.html").write_text(render_report(summary), encoding="utf-8")
