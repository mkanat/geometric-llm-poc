"""Reusable Modal campaign guardrails, pinned image builder, atomic JSON I/O, and hashing.

Consolidates the operational discipline used across ARO Modal campaigns (`src/aro/AGENTS.md`
and `src/aro/SCALING.md` §5):
  - Pinned Python 3.15 CUDA image (`torch==2.15.0`, `tokenizers==0.23.3`) with a mandatory
    build-time import smoke test before `.add_local_python_source("aro")`.
  - Fail-closed 120% budget admission enforcing per-wave, per-track, and combined spend caps.
  - Deterministic canonical JSON hashing, file hashing, model tensor hashing, and atomic JSON
    writes so crashed waves never corrupt campaign state.
  - Live `modal container list --json` shutdown verification helper.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

import modal
import torch

from aro.train.modal_train import COMPILE_CACHE_DIR

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

PINNED_PYTHON_VERSION = "3.15"
PINNED_TORCH_SPEC = "torch==2.15.0"
PINNED_TOKENIZERS_SPEC = "tokenizers==0.23.3"
DEFAULT_MAX_CONTAINERS = 50
DEFAULT_SCALEDOWN_WINDOW_S = 2
L40S_USD_PER_HOUR = 1.95
L40S_USD_PER_SEC = L40S_USD_PER_HOUR / 3600.0
DEFAULT_ADMISSION_RESERVE_MULT = 1.20
_BUDGET_EPS = 1e-9
_SHA_CHUNK_BYTES = 1024 * 1024
_MODAL_SHUTDOWN_TIMEOUT_S = 30.0


def build_pinned_modal_image(
    *,
    extra_packages: Sequence[str] = (),
    smoke_imports: Sequence[str] = (
        "torch",
        "numpy",
        "tokenizers",
    ),
) -> modal.Image:
    """Build a pinned Python 3.15 Modal image with a build-time import smoke test."""
    base_pkgs = [PINNED_TORCH_SPEC, "numpy", PINNED_TOKENIZERS_SPEC, "tqdm", *extra_packages]
    smoke_stmts = [f"import {mod}" for mod in smoke_imports]
    smoke_stmts.append("from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers")
    smoke_cmd = "python -c " + json.dumps("; ".join(smoke_stmts) + '; print("aro_image_ok", Tokenizer)')
    return (
        modal.Image.debian_slim(python_version=PINNED_PYTHON_VERSION)
        .uv_pip_install(*base_pkgs)
        .run_commands(smoke_cmd)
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


def canonical_json_sha256(payload: object) -> str:
    """Return SHA-256 hex digest of canonical sort-keyed compact JSON."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    """Return streaming SHA-256 hex digest of file `path`."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_SHA_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def hash_model_tensors_sha256(state_dict: Mapping[str, object]) -> str:
    """Return deterministic SHA-256 over sorted `(key, shape, dtype, raw_bytes)` of tensor entries."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        val = state_dict[key]
        if not isinstance(val, torch.Tensor):
            continue
        t_cpu = val.detach().to(device="cpu").contiguous()
        header = f"{key}|{tuple(t_cpu.shape)}|{t_cpu.dtype!s}\n".encode()
        h.update(header)
        h.update(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def atomic_write_json(path: Path, payload: object, *, indent: int = 2) -> str:
    """Write JSON atomically via temp file + `os.replace`, returning the file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    raw = json.dumps(payload, indent=indent, sort_keys=True).encode("utf-8")
    try:
        _ = tmp_path.write_bytes(raw)
        _ = tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class BudgetAdmissionRequest:
    """Inputs for fail-closed 120%-reserved Modal wave budget admission."""

    paid_track_usd: float
    outstanding_track_usd: float
    proposed_raw_usd: float
    track_cap_usd: float
    combined_paid_usd: float
    combined_outstanding_usd: float
    combined_cap_usd: float
    wave_cap_usd: float = 10.00
    reserve_mult: float = DEFAULT_ADMISSION_RESERVE_MULT


@dataclass(frozen=True, slots=True)
class BudgetAdmissionDecision:
    """Audit record returned when a wave passes fail-closed budget admission."""

    proposed_raw_usd: float
    wave_reserved_usd: float
    track_projected_usd: float
    combined_projected_usd: float

    def to_dict(self) -> dict[str, float]:
        """Serialize admission accounting to a plain dict."""
        return cast("dict[str, float]", asdict(self))


def verify_budget_admission(req: BudgetAdmissionRequest) -> BudgetAdmissionDecision:
    """Enforce wave, track, and combined caps with multiplicative reserve; raise on overflow."""
    if req.proposed_raw_usd < 0.0 or req.reserve_mult < 1.0:
        raise ValueError("proposed_raw_usd must be non-negative and reserve_mult >= 1.0")
    wave_reserved = req.proposed_raw_usd * req.reserve_mult
    if wave_reserved > req.wave_cap_usd + _BUDGET_EPS:
        raise RuntimeError(
            f"Wave reservation ${wave_reserved:.4f} exceeds wave cap ${req.wave_cap_usd:.2f}"
        )
    track_projected = req.paid_track_usd + req.outstanding_track_usd + wave_reserved
    if track_projected > req.track_cap_usd + _BUDGET_EPS:
        raise RuntimeError(
            f"Track projected spend ${track_projected:.4f} exceeds track cap ${req.track_cap_usd:.2f}"
        )
    combined_projected = req.combined_paid_usd + req.combined_outstanding_usd + wave_reserved
    if combined_projected > req.combined_cap_usd + _BUDGET_EPS:
        raise RuntimeError(
            f"Combined projected spend ${combined_projected:.4f} exceeds combined cap ${req.combined_cap_usd:.2f}"
        )
    return BudgetAdmissionDecision(
        proposed_raw_usd=req.proposed_raw_usd,
        wave_reserved_usd=wave_reserved,
        track_projected_usd=track_projected,
        combined_projected_usd=combined_projected,
    )


def verify_zero_modal_containers(
    *,
    cmd: Sequence[str] = ("modal", "container", "list", "--json"),
    timeout_s: float = _MODAL_SHUTDOWN_TIMEOUT_S,
) -> tuple[list[dict[str, object]], str | None]:
    """Query active Modal containers and return `(lingering_containers, error_message)`."""
    try:
        proc = subprocess.run(  # noqa: S603
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [], f"modal container list failed: {exc}"
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        return [], f"modal container list returned {proc.returncode}: {detail}"
    try:
        parsed = cast("object", json.loads(proc.stdout))
    except json.JSONDecodeError as exc:
        return [], f"modal container list invalid JSON: {exc}"
    if not isinstance(parsed, list):
        return [], f"modal container list expected list, got {type(parsed).__name__}"
    items = cast("list[dict[str, object]]", parsed)
    if items:
        return items, f"Lingering Modal containers detected ({len(items)})"
    return [], None
