"""Atomic boundary checkpoints, per-rank RNG persistence, and authoritative rollback pointers (`POST_TRAINING.md` §5.5-§5.6, §7)."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass, field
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
    sft_counters: dict[str, float] = field(default_factory=dict)
    sft_probe_sha256: str = ""
    sft_execution: str = ""
    sft_segment_id: str = ""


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


def _publish_authoritative_boundary(  # noqa: PLR0913
    attempt_dir: Path,
    resume_path: Path,
    infer_path: Path,
    snapshot: BoundarySnapshot,
    *,
    runs_root: Path | None,
    resume_sha256: str,
    infer_sha256: str,
) -> None:
    """Atomically publish `latest_boundary.json` pointing to the authoritative clean boundary."""
    _ = atomic_write_json(
        attempt_dir / "latest_boundary.json",
        {
            "resume_path": _resolvable_pointer(resume_path, attempt_dir, runs_root),
            "infer_path": _resolvable_pointer(infer_path, attempt_dir, runs_root),
            "path_base": "runs_root" if runs_root is not None else "attempt_dir",
            "snapshot": asdict(snapshot),
            "resume_sha256": resume_sha256,
            "infer_sha256": infer_sha256,
        },
    )


@dataclass(frozen=True, slots=True)
class SavedBoundary:
    """Paths and SHA-256 digests returned by `save_boundary`."""

    resume_path: Path
    infer_path: Path
    resume_sha256: str
    infer_sha256: str


def _write_boundary_meta_sidecar(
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


def _write_infer_checkpoint(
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
    per_rank_rng_states: dict[str, dict[str, object]],
    runs_root: Path | None,
    resume_filename: str | None = None,
) -> SavedBoundary:
    """Atomically write both a full resumable boundary checkpoint (with per-rank RNG) and an inference checkpoint."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    resume_path = attempt_dir / (resume_filename or f"resume_step_{snapshot.step:06d}.pt")
    infer_path = attempt_dir / f"checkpoint_step_{snapshot.step:06d}.pt"
    model_cpu = cpu_state_dict(model)
    payload: dict[str, object] = {
        "snapshot": asdict(snapshot),
        "model_state": model_cpu,
        "optimizer_state": opt.state_dict(),
        "per_rank_rng_states": per_rank_rng_states,
    }
    write_checkpoint(resume_path, payload)
    _write_infer_checkpoint(infer_path, model_cpu, model, snapshot)
    resume_sha, infer_sha = _write_boundary_meta_sidecar(resume_path, infer_path, snapshot)
    _publish_authoritative_boundary(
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


def _read_resume(ckpt_path: Path, expected_pointer_sha256: str | None) -> dict[str, object]:
    """Bind the bytes opened on each rank to the checkpoint and cursor in the paid request."""
    if expected_pointer_sha256 is None:
        return cast("dict[str, object]", torch.load(ckpt_path, map_location="cpu", weights_only=True))
    pointer_bytes = ckpt_path.with_name("latest_boundary.json").read_bytes()
    if hashlib.sha256(pointer_bytes).hexdigest() != expected_pointer_sha256:
        raise ValueError("Settled SFT pointer changed before restore")
    pointer = cast("dict[str, object]", json.loads(pointer_bytes))
    meta = cast("dict[str, object]", json.loads(ckpt_path.with_suffix(".meta.json").read_bytes()))
    if (
        pointer["path_base"] != "runs_root" or not str(pointer["resume_path"]).endswith("/" + ckpt_path.name)
        or any(meta[k] != pointer[k] for k in ("resume_sha256", "infer_sha256", "snapshot"))
    ):
        raise ValueError("SFT checkpoint pair differs from settled pointer")
    with ckpt_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pointer["resume_sha256"]:
            raise ValueError("SFT resume bytes differ from settled checkpoint")
        _ = stream.seek(0)
        raw = cast("dict[str, object]", torch.load(stream, map_location="cpu", weights_only=True))
    # The checkpoint stores tuples, while the published JSON pointer stores arrays.
    if json.dumps(raw["snapshot"], sort_keys=True) != json.dumps(pointer["snapshot"], sort_keys=True):
        raise ValueError("SFT resume snapshot differs from settled checkpoint")
    return raw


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
    expected_pointer_sha256: str | None = None,
    rank: int = 0,
) -> BoundarySnapshot:
    """Restore model, optimizer, per-rank RNG state, and cursor from a committed boundary checkpoint."""
    raw = _read_resume(ckpt_path, expected_pointer_sha256)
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
        sft_counters=cast("dict[str, float]", snap_raw.get("sft_counters", {})),
        sft_probe_sha256=str(snap_raw.get("sft_probe_sha256", "")),
        sft_execution=str(snap_raw.get("sft_execution", "")),
        sft_segment_id=str(snap_raw.get("sft_segment_id", "")),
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
