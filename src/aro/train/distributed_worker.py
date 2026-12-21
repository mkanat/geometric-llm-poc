"""`torchrun` worker entry point for single-container multi-GPU ARO scaling segments.

Launched by `tools/modal_train_sota.py` via:
    torchrun --standalone --nnodes=1 --nproc-per-node=<N> --max-restarts=0 \
        -m aro.train.distributed_worker --spec /tmp/spec.json --data-root /data \
        --output-root /runs --result-out /tmp/result.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Generator

import torch
import torch.distributed as dist

from aro.data.scaling_corpus import atomic_write_json
from aro.train.distributed import DistributedContext
from aro.train.modal_train import portable_compile_cache_scope
from aro.train.scaling_runner import ScalingJobSpec, run_scaling_segment


@dataclass(frozen=True, slots=True)
class _WorkerArgs:
    spec: Path
    data_root: Path
    output_root: Path
    result_out: Path
    device_type: str


def _parse_args() -> _WorkerArgs:
    parser = argparse.ArgumentParser(description="Multi-GPU torchrun worker for ARO scaling segments")
    _ = parser.add_argument("--spec", type=Path, required=True)
    _ = parser.add_argument("--data-root", type=Path, required=True)
    _ = parser.add_argument("--output-root", type=Path, required=True)
    _ = parser.add_argument("--result-out", type=Path, required=True)
    _ = parser.add_argument("--device-type", choices=("auto", "cuda", "cpu"), default="auto")
    ns = cast("dict[str, object]", vars(parser.parse_args()))
    return _WorkerArgs(
        spec=cast("Path", ns["spec"]),
        data_root=cast("Path", ns["data_root"]),
        output_root=cast("Path", ns["output_root"]),
        result_out=cast("Path", ns["result_out"]),
        device_type=str(ns["device_type"]),
    )


@contextmanager
def torchrun_process_group(
    device_type: str = "auto",
    *,
    timeout_minutes: int = 30,
) -> Generator[tuple[DistributedContext, str]]:
    """Initialize and cleanly tear down a single-node `torchrun` process group."""
    ctx = DistributedContext(
        rank=int(os.environ["RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
        local_rank=int(os.environ["LOCAL_RANK"]),
    )
    use_cuda = device_type == "cuda" or (device_type == "auto" and torch.cuda.is_available())
    if use_cuda:
        torch.cuda.set_device(ctx.local_rank)
        dev_str = f"cuda:{ctx.local_rank}"
        backend = "nccl"
    else:
        dev_str = "cpu"
        backend = "gloo"

    dist.init_process_group(backend=backend, timeout=dt.timedelta(minutes=timeout_minutes))
    try:
        yield ctx, dev_str
    finally:
        dist.destroy_process_group()


def main() -> None:
    """Initialize process group, run one distributed scaling segment, and write rank-0 result."""
    args = _parse_args()
    with torchrun_process_group(args.device_type) as (ctx, dev_str):
        spec = ScalingJobSpec.from_payload(
            cast("dict[str, object]", json.loads(args.spec.read_text(encoding="utf-8")))
        )
        with portable_compile_cache_scope(
            spec, args.output_root, torch.device(dev_str), save_on_miss=ctx.is_primary
        ):
            result = run_scaling_segment(
                spec,
                data_root=args.data_root,
                output_root=args.output_root,
                device=dev_str,
                dist_ctx=ctx,
            )
        if ctx.is_primary:
            _ = atomic_write_json(args.result_out, asdict(result))


if __name__ == "__main__":
    main()
