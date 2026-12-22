"""Cost-guarded Modal GPU training harness for resumable ARO scaling segments.

Provides:
  - Shared Modal image (`build_modal_image`) and volume constants (`aro-data`, `aro-runs`)
    used by `tools/modal_train_sota.py`, `tools/modal_benchmark.py`, and
    `src/aro/train/public_eval.py`.
  - Portable Inductor/Triton compile cache & `libdevice.10.bc` pinning helpers.
  - `run_modal_scaling_segment` for executing one resumable WSD training segment.
"""

from __future__ import annotations

import functools
import gc
import hashlib
import json
import os
import subprocess
import sysconfig
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

import modal
import torch

from aro.data.scaling_corpus import sha256_file
from aro.nn_utils import resolve_device
from aro.train.scaling_runner import ScalingJobSpec, run_scaling_segment

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

DATA_VOLUME_NAME = "aro-data"
RUNS_VOLUME_NAME = "aro-runs"
REMOTE_DATA_MOUNT = "/data"
REMOTE_RUNS_MOUNT = "/runs"
DEFAULT_MODAL_GPU = "H100!"
DEFAULT_CPU_CORES = 4.0
DEFAULT_MEMORY_GIB = 16.0
DEFAULT_MAX_CONTAINERS = 5
COMPILE_CACHE_DIR = "/tmp/aro-compile"  # noqa: S108


def configure_triton_libdevice(
    candidate_paths: Sequence[Path] | None = None,
) -> tuple[str, str]:
    """Pin `TRITON_LIBDEVICE_PATH` to a verified `libdevice.10.bc` and return `(path, sha16)`."""
    env_p = os.environ.get("TRITON_LIBDEVICE_PATH", "")
    if env_p and Path(env_p).is_file():
        return env_p, sha256_file(Path(env_p))[:16]
    if candidate_paths is None:
        purelib = Path(sysconfig.get_paths().get("purelib", "/usr/local/lib"))
        search = (
            Path("/usr/local/cuda/nvvm/libdevice/libdevice.10.bc"),
            purelib / "nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc",
            purelib / "triton/backends/nvidia/lib/libdevice.10.bc",
        )
    else:
        search = tuple(candidate_paths)
    for cand in search:
        if cand.is_file():
            os.environ["TRITON_LIBDEVICE_PATH"] = str(cand)
            return str(cand), sha256_file(cand)[:16]
    return "", "none"


def portable_compile_cache_key(
    workload_tag: str,
    dev: torch.device,
    *,
    libdevice_sha: str = "none",
) -> str:
    """Compute a deterministic cache key across PyTorch/CUDA/GPU/strict-numerics/libdevice/workload."""
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    payload = "|".join(
        [
            f"torch={torch.__version__}",
            f"cuda={torch.version.cuda}",
            f"gpu={gpu_name}",
            f"fp_fusion={os.environ.get('TRITON_DEFAULT_FP_FUSION', 'unset')}",
            f"num={os.environ.get('TORCHINDUCTOR_NUMERICS', 'unset')}",
            f"libdev={libdevice_sha}",
            f"workload={workload_tag}",
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    safe_tag = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in workload_tag)[:40]
    return f"{safe_tag}_{digest}"


_COMPILED_SOURCE_RELPATHS: tuple[str, ...] = (
    "_hopper_fp8.py",
    "_triton_attn.py",
    "_triton_geom.py",
    "_triton_ops.py",
    "geometry.py",
    "inference.py",
    "kernels.py",
    "layers.py",
    "models/aro_lm.py",
    "nn_utils.py",
    "train/posttrain_losses.py",
    "train/posttrain_runner.py",
    "train/posttrain_worker.py",
    "train/train_lm.py",
)

ALLOWED_TORCHRUN_WORKERS: frozenset[str] = frozenset(
    {
        "aro.train.distributed_worker",
        "aro.train.posttrain_worker",
    }
)


@functools.lru_cache(maxsize=1)
def _compiled_code_fingerprint() -> str:
    """Hash ARO model, kernel, and step-graph sources so code edits never reuse stale compile caches."""
    aro_root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel in _COMPILED_SOURCE_RELPATHS:
        p = aro_root / rel
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _spec_compile_workload_tag(spec: ScalingJobSpec) -> str:
    local_accum = spec.grad_accum_steps // max(1, spec.world_size)
    cfg_sig = hashlib.sha256(
        json.dumps(
            {
                "kind": spec.model_kind,
                "cfg": spec.model_cfg,
                "mb": spec.microbatch_size,
                "accum": local_accum,
                "seq": spec.seq_len,
                "prec": spec.precision,
                "fast_hopper": spec.fast_hopper,
                "fp8_mode": spec.fp8_mode,
                "code_sha": _compiled_code_fingerprint(),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    return f"seg_{cfg_sig}"


def compile_cache_key_for_spec(
    spec: ScalingJobSpec,
    dev: torch.device,
    *,
    libdevice_sha: str = "none",
) -> str:
    """Compute the portable compile-cache key for `spec` (including code fingerprint, `fp8_mode`, and local GA)."""
    return portable_compile_cache_key(_spec_compile_workload_tag(spec), dev, libdevice_sha=libdevice_sha)


def save_portable_compile_cache(artifact_dir: Path, cache_key: str) -> dict[str, object]:
    """Export container-local Inductor/Triton cache artifacts atomically to `artifact_dir`."""
    t0 = time.perf_counter()
    saved = torch.compiler.save_cache_artifacts()
    if saved is None:
        return {"saved": False, "key": cache_key, "bytes": 0, "elapsed_ms": 0.0}
    blob, info = saved
    artifact_dir.mkdir(parents=True, exist_ok=True)
    target = artifact_dir / f"{cache_key}.bin"
    tmp_path = artifact_dir / f".{cache_key}.{os.getpid()}.tmp"
    _ = tmp_path.write_bytes(blob)
    _ = tmp_path.replace(target)
    return {
        "saved": True,
        "key": cache_key,
        "path": str(target),
        "bytes": len(blob),
        "inductor_artifacts": len(info.inductor_artifacts),
        "autotune_artifacts": len(info.autotune_artifacts),
        "aot_autograd_artifacts": len(info.aot_autograd_artifacts),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def load_portable_compile_cache(artifact_dir: Path, cache_key: str) -> dict[str, object]:
    """Restore an immutable portable compiler cache artifact into container-local cache once."""
    target = artifact_dir / f"{cache_key}.bin"
    if not target.is_file():
        return {"loaded": False, "key": cache_key, "bytes": 0, "elapsed_ms": 0.0}
    t0 = time.perf_counter()
    blob = target.read_bytes()
    info = torch.compiler.load_cache_artifacts(blob)
    return {
        "loaded": info is not None,
        "key": cache_key,
        "bytes": len(blob),
        "inductor_artifacts": 0 if info is None else len(info.inductor_artifacts),
        "aot_autograd_artifacts": 0 if info is None else len(info.aot_autograd_artifacts),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def posttrain_compile_workload_tag(  # noqa: PLR0913
    stage: str,
    model_cfg: dict[str, object],
    *,
    dtype: str,
    fp8: bool,
    bucket_lens: Sequence[int],
    microbatch_tokens: int,
) -> str:
    """Build a deterministic portable compile-cache workload tag for compiled post-training stages."""
    cfg_sig = hashlib.sha256(
        json.dumps(
            {
                "stage": stage,
                "cfg": model_cfg,
                "dtype": dtype,
                "fp8": fp8,
                "bucket_lens": sorted(set(bucket_lens)),
                "microbatch_tokens": microbatch_tokens,
                "code_sha": _compiled_code_fingerprint(),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    return f"pt_{stage}_{cfg_sig}"


@contextmanager
def portable_compile_cache_scope_for_tag(
    workload_tag: str,
    *,
    use_compile: bool,
    output_root: Path,
    dev: torch.device,
    save_on_miss: bool = True,
) -> Generator[None]:
    """Configure Triton libdevice, restore a tagged portable compile cache if present, and export on miss."""
    _, lib_sha = configure_triton_libdevice()
    artifact_dir = output_root / ".compile_artifacts_strict"
    cache_key: str | None = None
    cache_loaded = False
    if use_compile:
        cache_key = portable_compile_cache_key(workload_tag, dev, libdevice_sha=lib_sha)
        cache_loaded = bool(load_portable_compile_cache(artifact_dir, cache_key)["loaded"])
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        if succeeded and save_on_miss and cache_key is not None and not cache_loaded:
            _ = save_portable_compile_cache(artifact_dir, cache_key)


@contextmanager
def portable_compile_cache_scope(
    spec: ScalingJobSpec,
    output_root: Path,
    device: str,
    *,
    save_on_miss: bool = True,
) -> Generator[None]:
    """Configure Triton libdevice, restore portable compile cache if present, and export on miss."""
    dev = resolve_device(device) if spec.use_compile else torch.device("cpu")
    with portable_compile_cache_scope_for_tag(
        _spec_compile_workload_tag(spec),
        use_compile=spec.use_compile,
        output_root=output_root,
        dev=dev,
        save_on_miss=save_on_miss,
    ):
        yield


def build_modal_image(extra_pip: Sequence[str] = ()) -> modal.Image:
    """Build the Python 3.15 CUDA image with container-local strict IEEE Inductor/Triton caches."""
    return (
        modal.Image.debian_slim(python_version="3.15")
        .uv_pip_install("torch==2.16.0", "numpy", "tokenizers>=0.23.3,<1.0", "tqdm", *extra_pip)
        .env(
            {
                "TRITON_DEFAULT_FP_FUSION": "0",
                "TORCHINDUCTOR_NUMERICS": "strict",
                "TORCHINDUCTOR_CACHE_DIR": f"{COMPILE_CACHE_DIR}/inductor",
                "TRITON_CACHE_DIR": f"{COMPILE_CACHE_DIR}/triton",
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
            }
        )
        .add_local_python_source("aro")
    )


app = modal.App("aro-train")
_image = build_modal_image()
_data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True, version=2)
_runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True, version=2)


def launch_torchrun_worker(  # noqa: PLR0913
    worker_module: str,
    spec_payload: dict[str, object],
    *,
    world_size: int,
    data_root: str,
    output_root: str,
    device_type: str = "cuda",
) -> dict[str, object]:
    """Run an allowlisted internal ARO `torchrun` worker module without touching CUDA in parent."""
    if worker_module not in ALLOWED_TORCHRUN_WORKERS:
        raise ValueError(
            f"Unsupported torchrun worker {worker_module!r}; allowed={sorted(ALLOWED_TORCHRUN_WORKERS)}"
        )
    with tempfile.TemporaryDirectory(prefix="aro_dist_") as tmp_dir:
        tmp = Path(tmp_dir)
        spec_path = tmp / "spec.json"
        res_path = tmp / "result.json"
        _ = spec_path.write_text(json.dumps(spec_payload), encoding="utf-8")
        cmd = [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={world_size}",
            "--max-restarts=0",
        ]
        if device_type == "cuda":
            cmd.append("--virtual-local-rank")
        cmd.extend(
            [
                "-m",
                worker_module,
                "--spec",
                str(spec_path),
                "--data-root",
                data_root,
                "--output-root",
                output_root,
                "--result-out",
                str(res_path),
                "--device-type",
                device_type,
            ]
        )
        env = {
            **os.environ,
            "TORCHINDUCTOR_COMPILE_THREADS": "4",
            "OMP_NUM_THREADS": "4",
        }
        _ = subprocess.run(cmd, env=env, check=True)  # noqa: S603
        return cast("dict[str, object]", json.loads(res_path.read_text(encoding="utf-8")))


@app.function(
    image=_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=2100,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=DEFAULT_MAX_CONTAINERS,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_scaling_segment(
    spec_payload: dict[str, object],
    *,
    data_root: str = REMOTE_DATA_MOUNT,
    output_root: str = REMOTE_RUNS_MOUNT,
    device: str = "auto",
    commit_volume: bool = True,
) -> dict[str, object]:
    """Execute one resumable WSD scaling segment on Modal and commit checkpoints to `aro-runs`."""
    spec = ScalingJobSpec.from_payload(spec_payload)
    prev_libdevice = os.environ.get("TRITON_LIBDEVICE_PATH")
    try:
        if (
            commit_volume
            and spec.resume_from is not None
            and not (Path(output_root) / spec.resume_from).exists()
        ):
            _ = gc.collect()
            _runs_vol.reload()
        if spec.world_size > 1:
            dev_type = (
                "cuda"
                if (device.startswith("cuda") or (device == "auto" and torch.cuda.is_available()))
                else "cpu"
            )
            out = launch_torchrun_worker(
                "aro.train.distributed_worker",
                spec_payload,
                world_size=spec.world_size,
                data_root=data_root,
                output_root=output_root,
                device_type=dev_type,
            )
            if commit_volume:
                _runs_vol.commit()
            return out
        with portable_compile_cache_scope(spec, Path(output_root), device):
            result = run_scaling_segment(
                spec, data_root=Path(data_root), output_root=Path(output_root), device=device
            )
        if commit_volume:
            _runs_vol.commit()
        return asdict(result)
    finally:
        if prev_libdevice is None:
            _ = os.environ.pop("TRITON_LIBDEVICE_PATH", None)
        else:
            os.environ["TRITON_LIBDEVICE_PATH"] = prev_libdevice
        if spec.world_size == 1 and torch.cuda.is_available():  # pragma: no cover - GPU container cleanup
            if spec.use_compile:
                torch.compiler.reset()
            _ = gc.collect()
            torch.cuda.empty_cache()
