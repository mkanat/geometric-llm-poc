"""Frozen, paired public retrieval tests. See the ARO ledger for commands and scoring."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

import modal
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from aro.nn_utils import configure_highest_precision
from aro.train.modal_train import DEFAULT_MODAL_GPU
from tools.build_retrieval_panel import WINDOW, prepare
from tools.modal_context_eval import (
    MATCHED,
    MODELS,
    WEIGHTS,
    image,
    load_context_model,
    pg19_windows,
    score_continuations,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from aro.inference import StaticInferenceSession
    from tools.build_retrieval_panel import Panel
    from tools.modal_context_eval import Forward, Row

app = modal.App("aro-b01-retrieval")
type Record = dict[str, object]
type Output = tuple[list[int], list[float]]


def requests(panel: Panel) -> list[Row]:
    """Request both completions and the common rolling first-token distribution for distant pairs."""
    rows: list[Row] = []
    for p in panel.probes:
        for prompt, answer in ((p.prompt, p.answer), (p.changed, p.other)):
            # After all correct digits, check that the next greedy token ends the number.
            labels = [*answer, 32] if panel.digits else answer
            rows.append((len(rows), prompt + labels, len(labels)))
        if p.distance > WINDOW:
            rows.append((len(rows), [*p.prompt[-WINDOW:], p.answer[0]], 1))
    return rows


def panel_digest(panel: Panel) -> str:
    """Bind a result to the exact prompts, labels, grouping and controls."""
    return hashlib.sha256(json.dumps(asdict(panel), sort_keys=True).encode()).hexdigest()


def _infer(forward: Forward | StaticInferenceSession, panel: Panel) -> list[Output]:
    rows = requests(panel)
    buckets: dict[int, list[Row]] = {}
    for row in rows:
        buckets.setdefault((len(row[1]) - 1) // 256, []).append(row)
    result: dict[int, Output] = {}
    for batch in buckets.values():
        scores = score_continuations(forward, batch, panel.options)
        for j, (index, ids, k) in enumerate(batch):
            choices = scores[j, 3:, 0]
            if not torch.equal(choices[panel.options.index(ids[-k])], -scores[(j, 0, 0)]):
                raise ValueError("Mismatched candidate likelihood")
            result[index] = ([int(v) for v in scores[j, 2, :k]], [float(v) for v in choices])
    return [result[i] for i in range(len(rows))]


# Modal disables retries for generators. Resume only the missing splits locally.
@app.function(
    image=image, gpu=DEFAULT_MODAL_GPU, timeout=1500, min_containers=0, max_containers=4,
    scaledown_window=2, cpu=4, memory=16384,
    volumes={"/runs": modal.Volume.from_name("aro-runs", version=2).with_mount_options(read_only=True)},
)
def worker(name: str, panels: dict[str, Panel]) -> Iterator[Record]:
    """Stream one result per completed split for recovery. No data or weights are saved remotely."""
    start = time.monotonic()
    configure_highest_precision()
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    if "H100" not in gpu or name not in MATCHED:
        raise ValueError((gpu, name))
    index = MODELS.index(name)
    model = load_context_model(index)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for split, panel in panels.items():
        t = time.monotonic()
        with torch.inference_mode(), torch.cuda.stream(stream), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            results = _infer(model, panel)
        yield {
            "name": name, "split": split, "panel": panel_digest(panel), "weights": WEIGHTS[index],
            "gpu": gpu, "torch": str(torch.__version__), "elapsed": time.monotonic() - start,
            "seconds": time.monotonic() - t, "peak_bytes": torch.cuda.max_memory_allocated(),
            "results": results,
        }
        _ = gc.collect()
        torch.cuda.empty_cache()


def read_results(path: Path, name: str, split: str, panel: Panel) -> list[Output]:
    """Reject stale, truncated or misaligned results when resuming."""
    report = cast("Record", json.loads(path.read_bytes()))
    if (
        report["name"] != name or report["split"] != split or report["panel"] != panel_digest(panel)
        or report["weights"] != WEIGHTS[MODELS.index(name)]
    ):
        raise ValueError(f"Stale result {path}")
    outputs = cast("list[Output]", report["results"])
    for (predicted, scores), (_, _, k) in zip(outputs, requests(panel), strict=True):
        if len(predicted) != k or any(not 0 <= v < 49152 for v in predicted):
            raise ValueError(f"Invalid prediction {path}")
        if len(scores) != len(panel.options) or not all(-1e5 < x <= 0 for x in scores):
            raise ValueError(f"Invalid result {path}")
    if name == MATCHED[0] and split == "qa1-0k" and abs(outputs[0][1][0] + 0.620582) > 0.005:
        raise ValueError("CPU anchor mismatch")
    return outputs


def _launch(root: Path, name: str, panels: dict[str, Panel]) -> None:
    pending: dict[str, Panel] = {}
    for split, panel in panels.items():
        dest = root / f"{name}-{split}.json"
        if dest.exists():
            _ = read_results(dest, name, split, panel)
        else:
            pending[split] = panel
    if not pending:
        return
    for result in cast("Iterator[Record]", worker.remote_gen(name, pending)):
        split = str(result["split"])
        dest = root / f"{name}-{split}.json"
        tmp = dest.with_suffix(".partial")
        _ = tmp.write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
        _ = read_results(tmp, name, split, pending.pop(split))
        _ = tmp.replace(dest)
        print(name, split, result["seconds"], result["peak_bytes"], flush=True)  # noqa: T201
    if pending:
        raise ValueError(f"Missing results for {name}: {sorted(pending)}")


@app.local_entrypoint()
def main(root: str, tokenizer: str, *, books_only: bool = False) -> None:
    """Run the paired evaluation. Reuse any complete splits in this directory."""
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    panels = prepare(path, Path(tokenizer), pg19_windows(path))
    tasks = ("book",) if books_only else ("qa1", "passkey", "book")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(_launch, path, name, {s: p for s, p in panels.items() if s.startswith(task)})
            for task in tasks for name in MATCHED
        ]
        for job in jobs:
            _ = job.result()
