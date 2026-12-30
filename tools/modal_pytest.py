"""On-demand Modal GPU pytest runner for CUDA/Triton tests skipped on CPU-only dev boxes.

Usage:
  uv run modal run tools/modal_pytest.py
  uv run modal run tools/modal_pytest.py --paths tests/test_hopper_kernels.py
  uv run modal run tools/modal_pytest.py --gpu L4 --k "cuda or triton"
  uv run modal run tools/modal_pytest.py --cov
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import modal

_REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("aro-gpu-pytest")

_image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install(
        "torch==2.16.0",
        "numpy",
        "tokenizers>=0.23.3,<1.0",
        "modal>=1.7.0",
        "pytest",
        "pytest-cov",
        "pytest-xdist",
    )
    .add_local_dir(
        str(_REPO_ROOT / "src"),
        remote_path="/repo/src",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(_REPO_ROOT / "tests"),
        remote_path="/repo/tests",
        ignore=["**/__pycache__", "**/*.pyc", "**/.pytest_cache"],
    )
    .add_local_dir(
        str(_REPO_ROOT / "tools"),
        remote_path="/repo/tools",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(str(_REPO_ROOT / "configs"), remote_path="/repo/configs")
    .add_local_file(
        str(_REPO_ROOT / "pyproject.toml"), remote_path="/repo/pyproject.toml"
    )
)


@app.function(
    image=_image,
    gpu="H100",
    cpu=4.0,
    memory=16384,
    timeout=600,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=1,
)
def run_gpu_pytest(pytest_args: list[str]) -> int:
    """Execute `pytest` inside `/repo` on a Modal GPU and return its exit code."""
    import torch  # noqa: PLC0415

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    _ = sys.stdout.write(f"[modal_pytest] device={gpu_name} torch={torch.__version__}\n")
    cmd = [sys.executable, "-m", "pytest", *pytest_args]
    _ = sys.stdout.write(
        f"[modal_pytest] running: {' '.join(shlex.quote(c) for c in cmd)}\n"
    )
    proc = subprocess.run(cmd, cwd="/repo", check=False)  # noqa: S603
    return int(proc.returncode)


@app.local_entrypoint()
def main(
    *,
    paths: str = "tests",
    k: str = "",
    gpu: str = "H100",
    workers: str = "auto",
    cov: bool = False,
) -> None:
    """Launch on-demand pytest on a single ephemeral Modal GPU container."""
    args = [*shlex.split(paths), "-o", "cache_dir=/tmp/pytest_cache"]
    if workers:
        args.extend(["-n", workers])
    if k:
        args.extend(["-k", k])
    if cov:
        args.extend(["--cov=src/aro", "--cov-report=term-missing:skip-covered"])
    fn = run_gpu_pytest.with_options(gpu=gpu)
    exit_code = int(fn.remote(args))
    if exit_code != 0:
        raise SystemExit(exit_code)
