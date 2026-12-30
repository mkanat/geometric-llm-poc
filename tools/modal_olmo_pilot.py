"""Bounded throughput pilot for upstream OLMo 3 on ARO CD2's B01 and cooldown-v2 batches."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import modal
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.attention.varlen import varlen_attn
from torch.nn.parallel import DistributedDataParallel

from aro.data.scaling_corpus import verify_corpus_manifest
from aro.geometry import document_starts
from aro.train import modal_train as mt
from aro.train.train_lm import StridedBlockReader, load_block_manifest

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

ROOT = Path("/data/scaling_v5/sota_v5_21b")
RELEASES = {
    "main": (
        "b01",
        "8b8671d7fd5beb4611ca4384c1e6a2f34e0884fc59525ddc8f58bbc04d9d38ac",
        "0617eac603cbfb238e887d19dae838b2ed564051bb47fef3b69cd0f68a67295a",
    ),
    "extension": (
        "cd2_01",
        "c313e31bd6e6c913ecfb23d397fb5bb9f103dbcaa7f36cd25c12a1e575986b7d",
        "a8f7e61e0ceacdb210ecace1250a2f048945c922a5911095210f7321c6d5d4e3",
    ),
}
TOKENIZER = "0201d164423dff8948a319242d84011791257e485091bdeeca1e4b0d31889849"
PARAMS = 717_758_720
BATCH = 131072
MICRO = int(os.environ.get("OLMO_PILOT_MICRO", "16384"))
PHASES = (("main", 512, 144000), ("extension", 2048, 16000))
app = modal.App("olmo3-cd2-pilot")
image = mt.build_modal_image(("transformers==5.27.1", "tokenizers==0.23.3")).add_local_python_source("tools")


class _Registration(Protocol):
    def register(self, name: str, function: object) -> None: ...


class _Output(Protocol):
    logits: Tensor


def project(phase_reports: list[dict[str, object]], world: int, micro: int) -> dict[str, float]:
    """Project CD2 compute at list prices, excluding launches and checkpoint I/O."""
    if (world, micro) not in {(4, 16384), (4, 32768), (8, 16384)}:
        raise ValueError("Unsupported topology")
    train_s = eval_s = 0.0
    for row, (phase, length, updates) in zip(phase_reports, PHASES, strict=True):
        if (row["phase"], row["length"], row["manifest"], row["blocks"]) != (phase, length, *RELEASES[phase][1:]):
            raise ValueError("Wrong phase")
        rate = float(str(row["tok_s"]))
        latency = float(str(row["eval_micro_s"]))
        if not all(math.isfinite(x) and x > 0 for x in (rate, latency)):
            raise ValueError("Missing or invalid timing")
        train_s += BATCH * updates / rate
        eval_s += latency * (524288 // (world * micro)) * (updates // 500)
    per_second = world * (0.001192 + 3 * 0.0000131 + 16 * 0.00000222)
    return {
        "train_h": train_s / 3600,
        "train_usd": train_s * per_second,
        "eval_s": eval_s,
        "eval_usd": eval_s * per_second,
    }


def forecast(receipt: dict[str, object], upload_s: float = 30.0) -> dict[str, float]:
    """Allow one synchronous checkpoint per block and one minute per three-hour launch."""
    world, micro = (int(str(receipt[key])) for key in ("world", "micro"))
    rows = cast("list[dict[str, object]]", receipt["phases"])
    metrics = project(rows, world, micro)
    if receipt["params"] != PARAMS or "H100" not in str(receipt["gpu"]):
        raise ValueError("Incompatible pilot")
    save = float(str(receipt["local_save_s"]))
    load = max(float(str(r["load_s"])) for r in rows)
    if not all(math.isfinite(t) and t >= 0 for t in (load, save, upload_s)):
        raise ValueError("Invalid overhead estimate")
    base = metrics["train_h"] * 3600 + metrics["eval_s"]
    seconds = base + 80 * (load + save + upload_s) + 60 * math.ceil(base / 10800)
    metrics["total_h"] = seconds / 3600
    metrics["total_usd"] = metrics["train_usd"] * metrics["total_h"] / metrics["train_h"]
    return metrics


def _flash(
    _module: nn.Module,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attention_mask: Tensor,
    *,
    scaling: float,
    **_kwargs: object,
) -> tuple[Tensor, None]:
    """Adapt HF attention layout to stock PyTorch packed causal FlashAttention."""
    batch, _, length, _ = q.shape
    result = varlen_attn(
        q.transpose(1, 2).flatten(0, 1),
        k.transpose(1, 2).flatten(0, 1),
        v.transpose(1, 2).flatten(0, 1),
        attention_mask,
        attention_mask,
        length,
        length,
        scale=scaling,
        window_size=(-1, 0),
    )
    return cast("Tensor", result).reshape(batch, length, q.size(1), q.size(3)), None


def build_model(backend: str = "b01_packed") -> nn.Module:
    """Construct the upstream tied OLMo model with the specified attention backend."""
    hf = importlib.import_module("transformers")
    cast("_Registration", hf.AttentionInterface).register("b01_packed", _flash)
    config = cast("Callable[..., object]", hf.Olmo3Config)(
        vocab_size=49152,
        hidden_size=1280,
        intermediate_size=4608,
        num_hidden_layers=27,
        num_attention_heads=10,
        num_key_value_heads=10,
        max_position_embeddings=2048,
        layer_types=["full_attention"] * 27,
        tie_word_embeddings=True,
        pad_token_id=None,
        eos_token_id=None,
        use_cache=False,
        attn_implementation=backend,
    )
    model = cast("Callable[[object], nn.Module]", hf.Olmo3ForCausalLM)(config)
    if sum(p.numel() for p in model.parameters()) != PARAMS:
        raise ValueError("Unexpected OLMo 3 parameter count")
    return model


def packed_positions(x: Tensor, slots: int = 128) -> tuple[Tensor, Tensor]:
    """Start a new causal sequence at each row, EOD and first token following EOD."""
    pos = torch.arange(x.size(1)) - document_starts(x, 0)
    starts = torch.nonzero(pos.flatten() == 0).flatten().to(torch.int32)
    # cuDNN backward visits empty segments as well. Bucket just the offsets,
    # never pad or discard actual tokens. Grow for unusually dense batches.
    if len(starts) > slots:
        raise ValueError("Document-start table too short")
    return pos, nn.functional.pad(starts, (0, slots + 1 - len(starts)), value=x.numel())


def logits_for(model: nn.Module, x: Tensor, pos: Tensor, offsets: Tensor) -> Tensor:
    """Pass an explicit mask or packed offsets to the upstream model."""
    return cast("_Output", model(input_ids=x, position_ids=pos, attention_mask={"full_attention": offsets})).logits


def pilot_batch(reader: StridedBlockReader, index: int, micro: int = MICRO) -> tuple[Tensor, Tensor]:
    """Slice microbatches in the same order as the B01 strided pretraining reader."""
    block = reader.manifest.blocks[0]
    if micro not in {16384, 32768} or block.streams * block.seq_len != 65536:
        raise ValueError("Unexpected microbatch or stream geometry")
    rows = micro // block.seq_len
    update, offset = divmod(index * rows, block.streams)
    return reader.batch_slice(update, offset, rows)


def _capacity(reader: StridedBlockReader, updates: int) -> int:
    """Choose one shape before compiling. Each EOD adds at most two boundaries."""
    peak = 0
    for index in range(updates * (BATCH // MICRO)):
        x, _ = pilot_batch(reader, index)
        peak = max(peak, x.size(0) + 2 * int((x == 0).sum()))
    return 32 * math.ceil(peak / 32)


def train_ce(logits: Tensor, targets: Tensor) -> Tensor:
    """Return the full shifted-token training loss."""
    return nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())


class _Timer:
    """Time one rank's CUDA stream without synchronizing between operations."""

    def __init__(self) -> None:
        self.events: list[tuple[str, torch.cuda.Event]] = []

    def mark(self, label: str) -> None:
        point = torch.cuda.Event(enable_timing=True)
        point.record()
        self.events.append((label, point))

    def elapsed(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for (_, prev), (label, event) in zip(self.events[:-1], self.events[1:], strict=True):
            result[label] = result.get(label, 0.0) + prev.elapsed_time(event)
        return result


def train_step(  # noqa: PLR0913, PLR0917
    model: DistributedDataParallel,
    opt: torch.optim.Optimizer,
    reader: StridedBlockReader,
    ce: Callable[[Tensor, Tensor], Tensor],
    step: int,
    accum: int,
    slots: int,
    timer: _Timer | None = None,
) -> Tensor:
    """Take one globally normalized update with gradient clipping."""
    if timer:
        timer.mark("start")
    opt.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device="cuda")
    for i in range(accum):
        index = step * (BATCH // MICRO) + dist.get_rank() * accum + i
        x, y = pilot_batch(reader, index)
        pos, offsets = packed_positions(x, slots)
        with model.no_sync() if i + 1 < accum else nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x, y, pos, offsets = x.cuda(), y.cuda(), pos.cuda(), offsets.cuda()
                if timer:
                    timer.mark("input")
                logits = logits_for(model, x, pos, offsets)
                if timer:
                    timer.mark("forward")
                loss = ce(logits, y) / accum
                if timer:
                    timer.mark("cross_entropy")
            _ = loss.backward()  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            loss_sum += loss.detach()
            del logits
            if timer:
                timer.mark("backward_and_sync")
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    if timer:
        timer.mark("clip")
    opt.step()
    if timer:
        timer.mark("optimizer")
    return torch.stack((loss_sum, norm))


def _sync() -> float:
    _ = dist.barrier()
    torch.cuda.synchronize()
    return time.perf_counter()


def _phase(  # noqa: PLR0913, PLR0914, PLR0917
    model: DistributedDataParallel,
    opt: torch.optim.Optimizer,
    ce: Callable[[Tensor, Tensor], Tensor],
    phase: str,
    length: int,
    steps: int,
) -> dict[str, object]:
    start = _sync()
    directory, digest_root, digest_blocks = RELEASES[phase]
    path = ROOT / directory
    manifest = verify_corpus_manifest(
        path,
        phase="main" if length == 512 else "extension",
        expected_tokenizer_sha256=TOKENIZER,
        verify_train=False,
    )
    blocks = path / manifest.train.filename
    if manifest.train.sha256 != digest_root or hashlib.sha256(blocks.read_bytes()).hexdigest() != digest_blocks:
        raise ValueError("Wrong ARO CD2 training release")
    if phase == "extension" and manifest.parent_manifest_root_sha256 != RELEASES["main"][1]:
        raise ValueError("Wrong cooldown parent")
    reader = StridedBlockReader(path, load_block_manifest(blocks))
    block = reader.manifest.blocks[0]
    if (block.seq_len, block.streams, manifest.eod_token_id) != (length, 65536 // length, 0):
        raise ValueError("Wrong B01 stream geometry")
    x, _ = pilot_batch(reader, 0)
    digest = hashlib.sha256(x[: 16384 // length].contiguous().numpy().tobytes()).hexdigest()
    slots = _capacity(reader, 6 + 3 * steps)
    loaded = _sync()
    accum = BATCH // MICRO // dist.get_world_size()
    stats: list[Tensor] = []
    torch.cuda.reset_peak_memory_stats()
    timer = _Timer()
    for i in range(6):
        stats.append(train_step(model, opt, reader, ce, i, accum, slots, timer if i == 5 else None))
    warm = _sync()
    if dist.get_rank() == 0:
        print(phase, "warm", warm - loaded, stats[-1], flush=True)  # noqa: T201
    windows: list[float] = []
    for j in range(3):
        t = _sync()
        for i in range(6 + j * steps, 6 + (j + 1) * steps):
            stats.append(train_step(model, opt, reader, ce, i, accum, slots))
        windows.append(_sync() - t)
    summary = torch.stack(stats)
    _ = dist.all_reduce(summary)
    summary /= dist.get_world_size()
    if not torch.isfinite(summary).all():
        raise ValueError("Nonfinite pilot")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pos, offsets = packed_positions(x, slots)
        tokens, pos, offsets = x.cuda(), pos.cuda(), offsets.cuda()
        for _ in range(2):
            _ = ce(logits_for(model.get_submodule("module"), tokens, pos, offsets), tokens)
        t = _sync()
        for _ in range(8):
            _ = ce(logits_for(model.get_submodule("module"), tokens, pos, offsets), tokens)
        eval_s = (_sync() - t) / 8
    result: dict[str, object] = {
        "offset_slots": slots,
        "manifest": digest_root,
        "blocks": digest_blocks,
        "rank0_warm_step_ms": timer.elapsed(),
        "phase": phase,
        "length": length,
        "first_x": digest,
        "block": block.binary_sha256,
        "load_s": loaded - start,
        "warm_s": warm - loaded,
        "window_s": windows,
        "steps_per_window": steps,
        "tok_s": BATCH * steps * len(windows) / sum(windows),
        "eval_micro_s": eval_s,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "first_loss": summary[(0, 0)].item(),
        "last_loss": summary[(-1, 0)].item(),
        "max_norm": summary[:, 1].max().item(),
    }
    if dist.get_rank() == 0:
        print(json.dumps(result), flush=True)  # noqa: T201
    return result


def check_attention() -> None:
    """Qualify the packing adapter and its gradient against explicit causal masks."""
    for length in (512, 2048):
        x = torch.ones((2, length), dtype=torch.long)
        x[0, 17:19] = 0
        x[(1, -6)] = 0
        pos, edges = packed_positions(x)
        starts = torch.arange(length) - pos
        mask = (starts[:, :, None] == starts[:, None, :]).tril().unsqueeze(1).cuda()
        args = [
            torch.randn(2, 2, length, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)
        ]
        packed, _ = _flash(nn.Identity(), *args, attention_mask=edges.cuda(), scaling=1 / math.sqrt(128))
        q, k, v = args
        ref = nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask).transpose(
            1, 2
        )
        grad = torch.randn_like(packed)
        for a, b in zip(
            [packed, *torch.autograd.grad(packed, args, grad)],
            [ref, *torch.autograd.grad(ref, args, grad.float())],
            strict=True,
        ):
            err = ((a.float() - b).square().sum() / b.square().sum()).sqrt()
            if not float(err.detach()) < 0.02:
                raise ValueError(f"Packed attention relative error {err}")


def _run() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    _ = torch.manual_seed(717)  # pyright: ignore[reportUnknownMemberType]
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        world = dist.get_world_size()
        gpu = torch.cuda.get_device_name()
        if world not in {4, 8} or "H100" not in gpu:
            raise ValueError((world, gpu))
        check_attention()
        model = build_model().cuda()
        for layer in model.get_submodule("model.layers").children():
            layer.compile(dynamic=False, fullgraph=True)  # pyright: ignore[reportUnknownMemberType]
        ce = torch.compile(train_ce, dynamic=False, fullgraph=True)
        ddp = DistributedDataParallel(model, device_ids=[rank], gradient_as_bucket_view=True, bucket_cap_mb=64)
        opt = torch.optim.AdamW(ddp.parameters(), lr=0.0001, betas=(0.9, 0.95), fused=True)
        results = [_phase(ddp, opt, ce, name, length, 16) for name, length, _ in PHASES]
        if rank == 0:
            start = time.perf_counter()
            file = Path(tempfile.gettempdir() + "/pilot.pt")
            torch.save((model.state_dict(), opt.state_dict()), file)
            seconds = time.perf_counter() - start
            report = {
                "params": PARAMS,
                "micro": MICRO,
                "world": world,
                "gpu": gpu,
                "torch": str(torch.__version__),
                "phases": results,
                "checkpoint_bytes": file.stat().st_size,
                "local_save_s": seconds,
            }
            _ = Path(tempfile.gettempdir() + "/result.json").write_text(json.dumps(report), encoding="utf-8")
            file.unlink()
        _ = dist.barrier()
    finally:
        dist.destroy_process_group()


@app.function(
    image=image,
    gpu="H100!:4",
    timeout=360,
    retries=0,
    max_containers=1,
    min_containers=0,
    scaledown_window=2,
    cpu=12,
    memory=65536,
    volumes={"/data": modal.Volume.from_name(mt.DATA_VOLUME_NAME, version=2).with_mount_options(read_only=True)},
)
def worker(world: int, micro: int) -> str:
    """Bound the run to a single host. All weights are disposable."""
    if (world, micro) not in {(4, 16384), (4, 32768), (8, 16384)}:
        raise ValueError(world)
    start = time.perf_counter()
    _ = mt.configure_triton_libdevice()
    env = dict(
        os.environ,
        OLMO_PILOT_MICRO=str(micro),
        OMP_NUM_THREADS="2",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        TORCHINDUCTOR_CACHE_DIR=tempfile.gettempdir() + "/inductor",
        TRITON_CACHE_DIR=tempfile.gettempdir() + "/triton",
        HF_HUB_OFFLINE="1",
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={world}",
        "--max-restarts=0",
        "-m",
        "tools.modal_olmo_pilot",
    ]
    _ = subprocess.run(cmd, env=env, check=True)  # noqa: S603
    result = cast("dict[str, object]", json.loads(Path(tempfile.gettempdir() + "/result.json").read_bytes()))
    result["worker_s"] = time.perf_counter() - start
    return json.dumps(result)


@app.local_entrypoint()
def main(world: int, output: str, micro: int = 16384) -> None:
    """Run one topology. Never launch the full pretrain."""
    if (world, micro) not in {(4, 16384), (4, 32768), (8, 16384)} or Path(output).exists():
        raise ValueError("Choose four or eight GPUs and an unused receipt path")
    runner = worker.with_options(gpu=f"H100!:{world}", cpu=3 * world, memory=16384 * world)
    result = runner.remote(world, micro)
    _ = Path(output).write_text(result, encoding="utf-8")
    print(result)  # noqa: T201
    receipt = cast("dict[str, object]", json.loads(result))
    for seconds in (10.0, 30.0, 60.0):
        print(f"Assumed upload {seconds}s", forecast(receipt, seconds))  # noqa: T201


if __name__ == "__main__":
    _run()
