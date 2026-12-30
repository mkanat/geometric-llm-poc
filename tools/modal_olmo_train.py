"""Run upstream OLMo 3 on the exact first 48,000 updates of the ARO B01 main phase."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, cast

import modal
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel

from aro.data.scaling_corpus import (
    atomic_write_json,
    sha256_file,
    verify_corpus_manifest,
)
from aro.nn_utils import highest_precision_scope
from aro.train import modal_train as mt
from aro.train.train_lm import (
    StridedBlockReader,
    load_block_manifest,
    load_token_tensor,
)
from tools import modal_olmo_pilot as pilot
from tools import olmo_observe

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from torch import Tensor

type Record = dict[str, object]
RUN = "olmo3_718m_b01_main_48k_v1"
OUT = Path("/runs") / RUN
DATA = pilot.ROOT / "b01"
DEV = "d636bf1e2429250497aff9c368563ead23929ecd770682fd9eccd1a6574768d1"
BYTES = "28e7c0a3599ae02dd893aba02af64c5bbbd38a954a591a54a63f6666d3b0f04d"
RATES = (0.0003, 0.0006, 0.0012)
SLOTS = 224  # Exact 24-shard scan, max 220 document segments per 32K microbatch.
TRIAL = 750
GOALS = (TRIAL, 12000, 24000, 36000, 48000)
app = modal.App("olmo3-718m-main")
runs = modal.Volume.from_name("aro-runs", version=2)


def _data() -> StridedBlockReader:
    manifest = verify_corpus_manifest(DATA, phase="main", expected_tokenizer_sha256=pilot.TOKENIZER, verify_train=False)
    blocks = DATA / manifest.train.filename
    if (manifest.train.sha256, sha256_file(blocks)) != pilot.RELEASES["main"][1:] or manifest.eod_token_id != 0:
        raise ValueError("Wrong main stream")
    reader = StridedBlockReader(DATA, load_block_manifest(blocks))
    if any((b.streams, b.seq_len, b.usable_updates) != (128, 512, 4000) for b in reader.manifest.blocks[:24]):
        raise ValueError("Bad B01 geometry")
    return reader


def dev_panel(data: Path) -> tuple[Tensor, Tensor, Tensor]:
    """Pin the contiguous prefix and exclusion rule used by ARO exact_masked_text_bpb."""
    path, table = data / "eval/dev.bin", data / "token_byte_lengths.bin"
    if sha256_file(path) != DEV or sha256_file(table) != BYTES:
        raise ValueError("Unexpected evaluation artifacts")
    ids = load_token_tensor(path)[:524289].long()
    lut = load_token_tensor(table).long()
    lut[0] = 0
    x, y = ids[:-1].view(-1, 512), ids[1:].view(-1, 512)
    lengths = lut[y]
    if (int((lengths > 0).sum()), int(lengths.sum())) != (523769, 2407955):
        raise ValueError("Dev accounting mismatch")
    return x, y, lengths


def metrics(total: float, count: int, size: int) -> Record:
    """Compute all three metrics from a common FP64 loss sum."""
    if (count, size) != (523769, 2407955) or not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid dev panel or loss sum")
    return {
        "nll": total / count,
        "ppl": math.exp(total / count),
        "bpb": total / (size * math.log(2)),
        "nll_sum": total,
        "targets": count,
        "bytes": size,
    }


class _Evaluation:
    """An independent FP32 upstream SDPA model sharing the training parameter storage."""

    def __init__(self, net: nn.Module) -> None:
        self.model: nn.Module = olmo_observe.reference(net, "sdpa")
        ids, targets, sizes = dev_panel(DATA)
        self.frequency: Tensor = torch.bincount(ids.flatten(), minlength=49152).cuda()
        self.rows: list[tuple[Tensor, ...]] = []
        for i in range(16 * dist.get_rank(), 1024, 64):
            x = ids[i : i + 16]
            pos, _ = pilot.packed_positions(x, 8192)
            starts = torch.arange(512) - pos
            mask = (starts[:, :, None] == starts[:, None, :]).tril().unsqueeze(1)
            self.rows.append(tuple(t.cuda() for t in (x, targets[i : i + 16], sizes[i : i + 16], pos, mask)))
        self.static: tuple[Tensor, ...] = tuple(t.clone() for t in self.rows[0])
        with torch.no_grad(), highest_precision_scope(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            reference = self._losses()
            self.graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.values: Tensor = self._losses()
            self.graph.replay()
            if not torch.equal(reference, self.values):
                raise ValueError("Strict evaluation replay changed token losses")

    def _losses(self) -> Tensor:
        x, y, sizes, pos, mask = self.static
        logits = pilot.logits_for(self.model, x, pos, mask)
        losses = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        return losses.masked_fill(sizes.flatten() == 0, 0)

    def score(self) -> Record:
        """Use updated master weights, keeping the training model and RNG untouched."""
        totals = torch.zeros(3, device="cuda", dtype=torch.float64)
        for row in self.rows:
            for buf, src in zip(self.static, row, strict=True):
                _ = buf.copy_(src)
            self.graph.replay()
            sizes = row[2]
            totals += torch.stack((self.values.double().sum(), (sizes > 0).sum(), sizes.sum()))
        _ = dist.all_reduce(totals)
        return metrics(float(totals[0]), int(totals[1]), int(totals[2]))


def validate_history(history: list[Record], step: int) -> None:
    """Reject missing intervals, mismatched exposures and inconsistent derived metrics."""
    expected = [1, 100, 250, 500, TRIAL, *range(1000, step + 1, 250)]
    if step not in {TRIAL, *range(4000, 48001, 4000)} or [r["step"] for r in history] != expected:
        raise ValueError("Invalid evaluation cadence")
    prev = 0
    for item, current in zip(history, expected, strict=True):
        if item["tokens"] != current * pilot.BATCH or item["interval"] != current - prev:
            raise ValueError("Exposure mismatch")
        if item["peak"] != history[0]["peak"] or item["peak"] not in RATES:
            raise ValueError("Unexpected change in learning rate")
        if current in {1, TRIAL} or current % 500 == 0:
            values = metrics(float(str(item["nll_sum"])), int(str(item["targets"])), int(str(item["bytes"])))
            if any(not math.isclose(float(str(item[k])), float(str(v)), rel_tol=1e-10) for k, v in values.items()):
                raise ValueError("Inconsistent metrics")
        prev = current


def _committed() -> int:
    """Verify the parent chain before allocating training state."""
    prev = "init-717"
    last = 0
    for step in (TRIAL, *range(4000, 48001, 4000)):
        path = OUT / f"step_{step:06d}.json"
        if not path.exists():
            continue
        r = cast("Record", json.loads(path.read_bytes()))
        if r["step"] != step or r["parent"] != prev or path.with_suffix(".pt").stat().st_size != r["bytes"]:
            raise ValueError(f"Broken checkpoint chain at {step}")
        if r["name"] != RUN or r["dev"] != DEV or r["byte_table"] != BYTES or r["tokenizer"] != pilot.TOKENIZER:
            raise ValueError("Wrong run or panel")
        validate_history(cast("list[Record]", r["history"]), step)
        prev, last = str(r["sha256"]), step
    return last


def _log(record: Record) -> None:
    if dist.get_rank() == 0:
        print("OLMO", json.dumps(record, allow_nan=False), flush=True)  # noqa: T201


def _optimizer(net: nn.Module) -> torch.optim.AdamW:
    decay: list[nn.Parameter] = []
    other: list[nn.Parameter] = []
    for name, param in net.named_parameters():
        if param.ndim == 2 and "embed_tokens" not in name:
            decay.append(param)
        else:
            other.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
        lr=0.0001,
        betas=(0.9, 0.95),
        fused=True,
    )


class _Trainer:
    """No dropout or stochastic reader. Cursor is two immutable reader updates per step."""

    def __init__(self) -> None:
        self.reader: StridedBlockReader = _data()
        pilot.check_attention()
        self.net: nn.Module = pilot.build_model().cuda()
        self.dev: _Evaluation = _Evaluation(self.net)
        for layer in self.net.get_submodule("model.layers").children():
            layer.compile(dynamic=False, fullgraph=True)  # pyright: ignore[reportUnknownMemberType]
        self.ddp: DistributedDataParallel = DistributedDataParallel(
            self.net, device_ids=[dist.get_rank()], gradient_as_bucket_view=True, bucket_cap_mb=64
        )
        self.opt: torch.optim.AdamW = _optimizer(self.net)
        self.ce: Callable[[Tensor, Tensor], Tensor] = torch.compile(pilot.train_ce, dynamic=False, fullgraph=True)
        self.history: list[Record] = []
        self.peak: float = 0.0
        self.step: int = 0

    def advance(self, end: int) -> None:
        start = time.monotonic()
        previous = self.step
        rows: list[Tensor] = []
        before: list[Tensor] = []
        measure = end % 4000 == 0 and dist.get_rank() == 0
        while self.step < end:
            lr = self.peak * min(1.0, (self.step + 1) / 500)
            for group in self.opt.param_groups:
                group["lr"] = lr
            if measure and self.step + 1 == end:
                before = [p.detach().clone() for p in self.net.parameters()]
            rows.append(pilot.train_step(self.ddp, self.opt, self.reader, self.ce, self.step, 1, SLOTS))
            self.step += 1
            if (self.step == 1 or self.step % 50 == 0) and not torch.isfinite(torch.stack(rows[-50:])).all():
                raise FloatingPointError(f"Nonfinite at {self.step}")
        stats = torch.stack(rows)
        _ = dist.all_reduce(stats)
        stats /= 4
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        record: Record = {
            "step": end,
            "tokens": end * pilot.BATCH,
            "peak": self.peak,
            "interval": end - previous,
            "tok_s": round((end - previous) * pilot.BATCH / elapsed),
            "train": float(stats[:, 0].mean()),
            "max_grad": float(stats[:, 1].max()),
            "clipped": int((stats[:, 1] > 1).sum()),
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        if end == 1 or end % 500 == 0 or end == TRIAL:
            record.update(self.dev.score())
        if measure:
            t = time.monotonic()
            diagnostics = olmo_observe.probe(self.dev.model, self.dev.rows[0], self.dev.frequency)
            diagnostics["sampled_step"] = end
            diagnostics["conditioning"] = olmo_observe.conditioning(
                self.net, before, float(stats[(-1, 1)]), self.peak, end
            )
            diagnostics["elapsed_s"] = time.monotonic() - t
            record["diagnostic_sha256"] = atomic_write_json(OUT / f"probe_{end:06d}.json", diagnostics)
            record["parity_max"] = diagnostics["parity_max"]
        self.history.append(record)
        _log(record)

    def save(self, path: Path) -> None:
        if dist.get_rank() == 0:
            tmp = path.with_suffix(".partial")
            torch.save(
                {
                    "name": RUN,
                    "step": self.step,
                    "peak": self.peak,
                    "history": self.history,
                    "model": self.net.state_dict(),
                    "optimizer": self.opt.state_dict(),
                    "manifest": pilot.RELEASES["main"],
                    "tokenizer": pilot.TOKENIZER,
                    "architecture": "Olmo3ForCausalLM",
                    "params": pilot.PARAMS,
                },
                tmp,
            )
            _ = tmp.replace(path)
        _ = dist.barrier()

    def restore(self, path: Path) -> None:
        raw = cast("Record", torch.load(path, weights_only=True, map_location="cpu", mmap=True))
        if raw["name"] != RUN or raw["manifest"] != pilot.RELEASES["main"] or raw["tokenizer"] != pilot.TOKENIZER:
            raise ValueError("Wrong checkpoint lineage")
        _ = self.net.load_state_dict(cast("dict[str, Tensor]", raw["model"]), strict=True)
        self.opt.load_state_dict(cast("Record", raw["optimizer"]))
        self.step, self.peak, self.history = (
            int(str(raw["step"])),
            float(str(raw["peak"])),
            cast("list[Record]", raw["history"]),
        )
        score = self.dev.score()
        if (
            self.step != self.history[-1]["step"]
            or abs(float(str(score["nll"])) - float(str(self.history[-1]["nll"]))) > 0.00001
        ):
            raise ValueError("Restored validation differs")
        _log({"restored": self.step, **score})


def _sweep(trainer: _Trainer) -> list[Record]:
    initial = {k: v.detach().cpu() for k, v in cast("dict[str, Tensor]", trainer.net.state_dict()).items()}
    best = Path(tempfile.gettempdir()) / "olmo_best.pt"
    trials: list[Record] = []
    lowest = math.inf
    for peak in RATES:
        _ = trainer.net.load_state_dict(initial)
        trainer.opt = _optimizer(trainer.net)
        trainer.step, trainer.peak, trainer.history = 0, peak, []
        for end in (1, 100, 250, 500, TRIAL):
            trainer.advance(end)
        last = trainer.history[-1]
        trials.append(last)
        score = float(str(last["nll"]))
        if score < lowest:
            lowest = score
            trainer.save(best)
    trainer.restore(best)
    _log({"selected": trainer.peak, "step": trainer.step})
    return trials


def _persist(trainer: _Trainer, parent: str, trials: list[Record]) -> str:
    step = trainer.step
    name = f"step_{step:06d}"
    file = OUT / f"{name}.pt"
    validate_history(trainer.history, step)
    trainer.save(file)
    if dist.get_rank() == 0:
        digest = sha256_file(file)
        receipt: Record = {
            "name": RUN,
            "step": step,
            "sha256": digest,
            "parent": parent,
            "bytes": file.stat().st_size,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "attempt": os.environ["ATTEMPT"],
            "schema": 1,
            "train_slots": SLOTS,
            "eod": 0,
            "warmup": 500,
            "seed": 717,
            "optimizer": "fused AdamW betas=(0.9,0.95), decay 0.1 on non-embedding matrices, clip 1",
            "validation": "FP32 contiguous dev[:524289] excluding EOD and zero-byte targets",
            "inapplicable": ["witness", "recursive", "Euclidean frame"],
            "probe_interval": 4000,
            "history": trainer.history,
            "trials": trials,
            "dev": DEV,
            "byte_table": BYTES,
            "manifest": pilot.RELEASES["main"],
            "tokenizer": pilot.TOKENIZER,
            "world": 4,
            "batch": pilot.BATCH,
            "seq_len": 512,
        }
        _ = atomic_write_json(OUT / f"{name}.json", receipt)
        _log({"saved": step, "sha256": digest})
    _ = dist.barrier()
    return str(cast("Record", json.loads((OUT / f"{name}.json").read_bytes()))["sha256"])


def _run() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    _ = torch.manual_seed(717)  # pyright: ignore[reportUnknownMemberType]
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        if dist.get_world_size() != 4 or pilot.MICRO != 32768 or "H100" not in torch.cuda.get_device_name():
            raise ValueError("Wrong worker")
        torch.cuda.set_stream(torch.cuda.Stream())
        goal = int(os.environ["GOAL"])
        start = int(os.environ["START"])
        trainer = _Trainer()
        if start == 0:
            trials = _sweep(trainer)
            _ = _persist(trainer, "init-717", trials)
            return
        file = OUT / f"step_{start:06d}.pt"
        receipt = cast("Record", json.loads(file.with_suffix(".json").read_bytes()))
        parent = str(receipt["sha256"])
        if rank == 0 and sha256_file(file) != parent:
            raise ValueError("Corrupt checkpoint")
        _ = dist.barrier()
        trainer.restore(file)
        if trainer.step != start:
            raise ValueError("Resume cursor mismatch")
        while trainer.step < goal:
            end = min(goal, (trainer.step // 250 + 1) * 250)
            trainer.advance(end)
            if end % 4000 == 0:
                parent = _persist(trainer, parent, [])
    finally:
        dist.destroy_process_group()


@app.function(
    image=pilot.image,
    gpu="H100!:4",
    timeout=7200,
    retries=0,
    max_containers=1,
    min_containers=0,
    scaledown_window=2,
    cpu=12,
    memory=65536,
    volumes={
        "/data": modal.Volume.from_name(mt.DATA_VOLUME_NAME, version=2).with_mount_options(read_only=True),
        "/runs": runs,
    },
)
def worker(goal: int) -> str:
    """Resume from the last verified receipt and commit each recovery point."""
    if goal not in GOALS:
        raise ValueError(goal)
    runs.reload()
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT / f"step_{goal:06d}.json"
    start = _committed()
    if target.exists():
        return target.read_text(encoding="utf-8")
    if start > goal or (start == 0) != (goal == TRIAL):
        raise ValueError((start, goal))
    _ = mt.configure_triton_libdevice()
    attempt = uuid.uuid4().hex
    env = dict(
        os.environ,
        ATTEMPT=attempt,
        START=str(start),
        GOAL=str(goal),
        OLMO_PILOT_MICRO="32768",
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        TORCHINDUCTOR_CACHE_DIR=str(OUT / "inductor"),
        TRITON_CACHE_DIR=str(OUT / "triton"),
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=4",
        "--max-restarts=0",
        "-m",
        "tools.modal_olmo_train",
    ]
    print("START", attempt, start, goal, flush=True)  # noqa: T201
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as proc:  # noqa: S603
        if proc.stdout is None:
            raise RuntimeError("Missing stdout pipe")
        for line in cast("Iterable[str]", proc.stdout):
            print(line, end="", flush=True)  # noqa: T201
            if line.startswith('OLMO {"saved":'):
                runs.commit()
                print("COMMITTED", line.strip(), flush=True)  # noqa: T201
        if proc.wait() != 0:
            raise RuntimeError(f"Training failed, attempt {attempt}")
    runs.commit()
    return target.read_text(encoding="utf-8")


@app.local_entrypoint()
def main(goal: int = TRIAL, output: str = "tmp/olmotrain") -> None:
    """Run through the requested milestone, retaining a local copy of every receipt."""
    if goal not in GOALS:
        raise ValueError(GOALS)
    folder = Path(output)
    folder.mkdir(exist_ok=True, parents=True)
    for end in GOALS:
        if end > goal:
            break
        dest = folder / f"step_{end:06d}.json"
        if not dest.exists():
            result = worker.remote(end)
            _ = atomic_write_json(dest, cast("Record", json.loads(result)))
        report = cast("Record", json.loads(dest.read_bytes()))
        if report["name"] != RUN or report["step"] != end:
            raise ValueError("Stale local output")
        validate_history(cast("list[Record]", report["history"]), end)
        print("MILESTONE", cast("list[Record]", report["history"])[-1], flush=True)  # noqa: T201


if __name__ == "__main__":
    _run()
