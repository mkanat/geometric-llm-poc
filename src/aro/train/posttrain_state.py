"""Atomic boundary checkpoints, per-rank RNG persistence, and authoritative rollback pointers (`POST_TRAINING.md` §5.5-§5.6, §7)."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

import torch

from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train.train_lm import (
    cpu_state_dict,
    write_checkpoint,
)

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel


@dataclass(frozen=True, slots=True)
class BoundarySnapshot:
    """Immutable metadata stored at every committed post-training update boundary."""

    stage: str
    step: int
    policy_version: int
    data_cursor: int
    consumed_tokens: int
    scored_tokens: int
    spend_usd: float
    parent_sha256: str
    input_sha256: str
    lineage_sha256: str
    reference_sha256: str = ""
    sampled_tokens: int = 0
    bad_second_mb_streak: int = 0
    tokenizer_sha256: str = ""
    corpus_sha256: str = ""
    last_good_boundary_path: str = ""
    last_good_boundary_sha256: str = ""
    scheduled_steps: int = 0
    executed_steps: int = 0
    recent_group_mixed: tuple[bool, ...] = ()
    lr_scale: float = 1.0


def capture_local_rng_state(dev: torch.device) -> dict[str, object]:
    """Capture this rank's Python, CPU, and optional CUDA RNG states."""
    return {
        "python_rng_state": random.getstate(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state(dev).cpu() if dev.type == "cuda" else None,
    }


def _resolvable_pointer(target_path: Path, attempt_dir: Path, runs_root: Path | None) -> str:
    resolved_t = target_path.resolve()
    if runs_root is not None:
        resolved_r = runs_root.resolve()
        if resolved_t.is_relative_to(resolved_r):
            return resolved_t.relative_to(resolved_r).as_posix()
        return str(resolved_t)
    return os.path.relpath(resolved_t, attempt_dir.resolve())


def publish_authoritative_boundary(  # noqa: PLR0913
    attempt_dir: Path,
    resume_path: Path,
    infer_path: Path,
    snapshot: BoundarySnapshot,
    *,
    runs_root: Path | None = None,
    resume_sha256: str | None = None,
    infer_sha256: str | None = None,
) -> Path:
    """Atomically publish `latest_boundary.json` pointing to the authoritative clean boundary."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    target = attempt_dir / "latest_boundary.json"
    payload: dict[str, object] = {
        "resume_path": _resolvable_pointer(resume_path, attempt_dir, runs_root),
        "infer_path": _resolvable_pointer(infer_path, attempt_dir, runs_root),
        "path_base": "runs_root" if runs_root is not None else "attempt_dir",
        "snapshot": asdict(snapshot),
    }
    if resume_sha256 is not None:
        payload["resume_sha256"] = resume_sha256
    if infer_sha256 is not None:
        payload["infer_sha256"] = infer_sha256
    _ = atomic_write_json(target, payload)
    return target


def save_recovery_fork_record(  # noqa: PLR0913
    attempt_dir: Path,
    *,
    clean_boundary_path: Path,
    failed_step: int,
    recommended_lr: float,
    reason: str,
    lr_scale_applied: float = 0.5,
    runs_root: Path | None = None,
) -> Path:
    """Persist the prescribed half-LR recovery fork metadata after an RL divergence rollback."""
    out_path = attempt_dir / "recovery_fork.json"
    _ = atomic_write_json(
        out_path,
        {
            "clean_boundary_path": _resolvable_pointer(clean_boundary_path, attempt_dir, runs_root),
            "path_base": "runs_root" if runs_root is not None else "attempt_dir",
            "failed_step": failed_step,
            "recommended_lr": recommended_lr,
            "lr_scale_applied": lr_scale_applied,
            "reason": reason,
        },
    )
    return out_path


@dataclass(frozen=True, slots=True)
class SavedBoundary:
    """Paths and SHA-256 digests returned by `save_boundary`."""

    resume_path: Path
    infer_path: Path
    resume_sha256: str
    infer_sha256: str


def write_boundary_meta_sidecar(
    resume_path: Path,
    infer_path: Path,
    snapshot: BoundarySnapshot,
) -> tuple[str, str]:
    """Compute boundary SHAs, write `<resume_stem>.meta.json` atomically, and return `(resume_sha, infer_sha)`."""
    resume_sha = sha256_file(resume_path)
    infer_sha = sha256_file(infer_path)
    _ = atomic_write_json(
        resume_path.with_suffix(".meta.json"),
        {
            "resume_filename": resume_path.name,
            "resume_sha256": resume_sha,
            "infer_checkpoint": infer_path.name,
            "infer_sha256": infer_sha,
            "snapshot": asdict(snapshot),
        },
    )
    return resume_sha, infer_sha


def write_infer_checkpoint(
    infer_path: Path,
    model_cpu: dict[str, torch.Tensor],
    model: AROLanguageModel,
    snapshot: BoundarySnapshot,
) -> None:
    """Atomically write an inference-only checkpoint paired with a resumable boundary."""
    write_checkpoint(
        infer_path,
        {
            "model_kind": "aro",
            "model_cfg": asdict(model.cfg),
            "state_dict": model_cpu,
            "precision": "fp32",
            "training_seq_len": model.cfg.max_seq_len,
            "summary": {
                "stage": snapshot.stage,
                "step": snapshot.step,
                "policy_version": snapshot.policy_version,
                "tokens_seen": max(1, snapshot.consumed_tokens),
                "parent_sha256": snapshot.parent_sha256,
                "input_sha256": snapshot.input_sha256,
                "lineage_sha256": snapshot.lineage_sha256,
                "tokenizer_hash": snapshot.tokenizer_sha256,
                "corpus_manifest_hash": snapshot.corpus_sha256,
                "spend_usd": snapshot.spend_usd,
            },
        },
    )


def save_boundary(  # noqa: PLR0913
    attempt_dir: Path,
    model: AROLanguageModel,
    opt: torch.optim.Optimizer,
    snapshot: BoundarySnapshot,
    *,
    dev: torch.device,
    per_rank_rng_states: dict[str, dict[str, object]] | None = None,
    runs_root: Path | None = None,
) -> SavedBoundary:
    """Atomically write both a full resumable boundary checkpoint (with per-rank RNG) and an inference checkpoint."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    resume_path = attempt_dir / f"resume_step_{snapshot.step:06d}.pt"
    infer_path = attempt_dir / f"checkpoint_step_{snapshot.step:06d}.pt"
    rng_states = (
        per_rank_rng_states
        if per_rank_rng_states is not None
        else {"0": capture_local_rng_state(dev)}
    )
    model_cpu = cpu_state_dict(model)
    payload: dict[str, object] = {
        "snapshot": asdict(snapshot),
        "model_state": model_cpu,
        "optimizer_state": opt.state_dict(),
        "per_rank_rng_states": rng_states,
    }
    write_checkpoint(resume_path, payload)
    write_infer_checkpoint(infer_path, model_cpu, model, snapshot)
    resume_sha, infer_sha = write_boundary_meta_sidecar(resume_path, infer_path, snapshot)
    _ = publish_authoritative_boundary(
        attempt_dir,
        resume_path,
        infer_path,
        snapshot,
        runs_root=runs_root,
        resume_sha256=resume_sha,
        infer_sha256=infer_sha,
    )
    return SavedBoundary(
        resume_path=resume_path,
        infer_path=infer_path,
        resume_sha256=resume_sha,
        infer_sha256=infer_sha,
    )


def resume_boundary(  # noqa: PLR0913
    ckpt_path: Path,
    model: AROLanguageModel,
    opt: torch.optim.Optimizer,
    *,
    dev: torch.device,
    expected_stage: str,
    expected_lineage_sha256: str | None = None,
    expected_parent_sha256: str | None = None,
    expected_input_sha256: str | None = None,
    expected_reference_sha256: str | None = None,
    rank: int = 0,
) -> BoundarySnapshot:
    """Restore model, optimizer, per-rank RNG state, and cursor from a committed boundary checkpoint."""
    raw = cast(
        "dict[str, object]",
        torch.load(ckpt_path, map_location="cpu", weights_only=True),
    )
    snap_raw = cast("dict[str, object]", raw["snapshot"])
    snap = BoundarySnapshot(
        stage=str(snap_raw["stage"]),
        step=int(str(snap_raw["step"])),
        policy_version=int(str(snap_raw["policy_version"])),
        data_cursor=int(str(snap_raw["data_cursor"])),
        consumed_tokens=int(str(snap_raw["consumed_tokens"])),
        scored_tokens=int(str(snap_raw["scored_tokens"])),
        spend_usd=float(str(snap_raw["spend_usd"])),
        parent_sha256=str(snap_raw["parent_sha256"]),
        input_sha256=str(snap_raw["input_sha256"]),
        lineage_sha256=str(snap_raw["lineage_sha256"]),
        reference_sha256=str(snap_raw["reference_sha256"]),
        sampled_tokens=int(str(snap_raw["sampled_tokens"])),
        bad_second_mb_streak=int(str(snap_raw["bad_second_mb_streak"])),
        tokenizer_sha256=str(snap_raw["tokenizer_sha256"]),
        corpus_sha256=str(snap_raw["corpus_sha256"]),
        last_good_boundary_path=str(snap_raw["last_good_boundary_path"]),
        last_good_boundary_sha256=str(snap_raw["last_good_boundary_sha256"]),
        scheduled_steps=int(str(snap_raw["scheduled_steps"])),
        executed_steps=int(str(snap_raw["executed_steps"])),
        recent_group_mixed=tuple(
            bool(x) for x in cast("list[object]", snap_raw["recent_group_mixed"])
        ),
        lr_scale=float(str(snap_raw["lr_scale"])),
    )
    if snap.stage != expected_stage:
        raise ValueError(f"Resume checkpoint stage {snap.stage!r} != expected {expected_stage!r}")
    for label, got, want in (
        ("lineage", snap.lineage_sha256, expected_lineage_sha256),
        ("parent_sha256", snap.parent_sha256, expected_parent_sha256),
        ("input_sha256", snap.input_sha256, expected_input_sha256),
        ("reference_sha256", snap.reference_sha256, expected_reference_sha256),
    ):
        if want is not None and got != want:
            raise ValueError(f"Resume checkpoint {label} {got[:12]} != expected {want[:12]}")
    _ = model.load_state_dict(cast("dict[str, Tensor]", raw["model_state"]))
    opt.load_state_dict(cast("dict[str, object]", raw["optimizer_state"]))
    per_rank = cast("dict[str, dict[str, object]]", raw["per_rank_rng_states"])
    rank_rng = per_rank[str(rank)]
    random.setstate(cast("tuple[object, ...]", rank_rng["python_rng_state"]))
    torch.set_rng_state(cast("Tensor", rank_rng["torch_cpu_rng_state"]))
    cuda_rng = rank_rng["torch_cuda_rng_state"]
    if dev.type == "cuda" and isinstance(cuda_rng, torch.Tensor):  # pragma: no cover
        torch.cuda.set_rng_state(cuda_rng, device=dev)
    return snap


def record_interval(log_path: Path, entry: dict[str, object]) -> None:
    """Append one compact JSONL telemetry record atomically per line."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    with log_path.open("a", encoding="utf-8") as fh:
        _ = fh.write(line)
