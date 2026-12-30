"""Score the cooled 7B OLMo base model on the same cached zero-shot tasks as ARO."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import modal
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from aro.data.scaling_corpus import atomic_write_json, load_verified_tokenizer
from aro.nn_utils import highest_precision_scope
from aro.train import public_eval as pe
from tools import modal_olmo_pilot as pilot
from tools import olmo_observe

if TYPE_CHECKING:
    from torch import Tensor, nn

RUN = "olmo3_718m_b01_7b_cooled"
TASKS = (*pe.DEFAULT_TASKS, "boolq")
app = modal.App("olmo3-b01-public")


class _Replay:
    """One reusable graph for adjacent length-sorted batches."""

    def __init__(self, net: nn.Module, ids: Tensor, width: int) -> None:
        self.ids: Tensor = ids
        self.width: int = width
        reference = olmo_observe.contiguous_log_probs(net, ids, width)
        self.graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.values: Tensor = olmo_observe.contiguous_log_probs(net, ids, width)
        self.graph.replay()
        if not torch.equal(reference, self.values):
            raise ValueError("OLMo public CUDA replay differs from eager")

    def replay(self, ids: Tensor) -> None:
        _ = self.ids.copy_(ids)
        self.graph.replay()


class OlmoPredictor:
    """Expose log probabilities on the exact positions requested by the shared scorer."""

    def __init__(self, net: nn.Module) -> None:
        """Use the tied embedding on the model device."""
        self.graph: _Replay | None = None
        self.net: nn.Module = net
        self.emb: Tensor = net.get_parameter("model.embed_tokens.weight")

    def forward_tail_log_probs(self, token_ids: Tensor, *, n_tail: int) -> Tensor:
        """Evaluate one text per row. Token zero is only allowed in trailing padding."""
        if ((token_ids[:, :-1] == 0) & (token_ids[:, 1:] != 0)).any():
            raise ValueError("Unexpected document boundary in public benchmark")
        # Group nearby lengths without changing any causal prefix. The caller consumes
        # the view before requesting the next batch. Never retain more than one graph.
        pad = -token_ids.size(1) % 16
        ids = torch.nn.functional.pad(token_ids, (0, pad))
        need = n_tail + pad
        if self.graph is None or self.graph.ids.shape != ids.shape or self.graph.width < need:
            self.graph = None
            self.graph = _Replay(self.net, ids, min(ids.size(1), max(64, need)))
        else:
            self.graph.replay(ids)
        start = self.graph.width - need
        return self.graph.values[:, start : start + n_tail]


@app.function(
    image=pilot.image,
    gpu="H100!",
    cpu=4,
    memory=16384,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    retries=0,
    timeout=900,
    volumes={
        "/data": modal.Volume.from_name("aro-data", version=2).with_mount_options(read_only=True),
        "/runs": modal.Volume.from_name("aro-runs", version=2).with_mount_options(read_only=True),
    },
)
def worker() -> tuple[pe.JsonObject, bytes]:
    """Run a frozen single-checkpoint comparison with no dataset downloads or writes."""
    start = time.monotonic()
    torch.set_num_threads(2)
    path = pilot.ROOT / "b01/tokenizer.json"
    tok = load_verified_tokenizer(path, expected_sha256=pilot.TOKENIZER, expected_vocab_size=49152, expected_eod_id=0)
    model = OlmoPredictor(olmo_observe.load_cooled())
    results: dict[str, pe.JsonObject] = {}
    digests: dict[str, str] = {}
    predictions: list[pe.JsonObject] = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.inference_mode(),
        highest_precision_scope(),
        torch.cuda.stream(stream),
        sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION),
    ):
        for task in TASKS:
            t = time.monotonic()
            items, digests[task] = pe.cached_task(task)
            summary = pe.score_public_task(model, tok, task, items, predictions_out=predictions)
            summary["elapsed_s"] = round(time.monotonic() - t, 2)
            results[task] = summary
            print(task, summary, flush=True)  # noqa: T201
    report: pe.JsonObject = {
        "ok": True,
        "run_id": RUN,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "checkpoint": olmo_observe.COOLED,
        "model": {
            "checkpoint_sha256": olmo_observe.COOLED_SHA,
            "checkpoint_sha256_verified": True,
            "checkpoint_tokenizer_sha256": pilot.TOKENIZER,
            "checkpoint_corpus_manifest_hash": pilot.RELEASES["main"][1],
            "parameters": pilot.PARAMS,
        },
        "tokenizer": str(path.relative_to("/data")),
        "tokenizer_sha256": pilot.TOKENIZER,
        "protocol": pe.BASE_PROTOCOL,
        "task_shas": digests,
        "max_examples": 0,
        "results": results,
        "elapsed_s": round(time.monotonic() - start, 2),
    }
    return report, pe.encode_predictions_jsonl_gz(predictions)


@app.local_entrypoint()
def main() -> None:
    """Write the same per-item and aggregate files as the ARO base evaluator."""
    dest = pe.RESULTS_DIR / RUN
    report, predictions = worker.remote()
    dest.mkdir(parents=True, exist_ok=True)
    _ = (dest / "predictions.jsonl.gz").write_bytes(predictions)
    _ = atomic_write_json(dest / "report.json", report)
