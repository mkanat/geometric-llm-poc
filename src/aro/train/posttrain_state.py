"""Atomic boundary checkpoints, per-rank RNG persistence, authoritative rollback pointers, and ARO probes (`POST_TRAINING.md` §5.5-§5.6, §7)."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

import torch

from aro.data.scaling_corpus import atomic_write_json
from aro.geometry import alg_positive, measure_embedding_geometry, time_ruler_dist_sq
from aro.nn_utils import highest_precision_scope
from aro.train.train_lm import (
    cpu_state_dict,
    measure_sim_invariance_breakdown,
    save_model_checkpoint,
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


def publish_authoritative_boundary(
    attempt_dir: Path,
    resume_path: Path,
    infer_path: Path,
    snapshot: BoundarySnapshot,
    *,
    runs_root: Path | None = None,
) -> Path:
    """Atomically publish `latest_boundary.json` pointing to the authoritative clean boundary."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    target = attempt_dir / "latest_boundary.json"
    _ = atomic_write_json(
        target,
        {
            "resume_path": _resolvable_pointer(resume_path, attempt_dir, runs_root),
            "infer_path": _resolvable_pointer(infer_path, attempt_dir, runs_root),
            "path_base": "runs_root" if runs_root is not None else "attempt_dir",
            "snapshot": asdict(snapshot),
        },
    )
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


def save_boundary(  # noqa: PLR0913
    attempt_dir: Path,
    model: AROLanguageModel,
    opt: torch.optim.Optimizer,
    snapshot: BoundarySnapshot,
    *,
    dev: torch.device,
    per_rank_rng_states: dict[str, dict[str, object]] | None = None,
    runs_root: Path | None = None,
) -> tuple[Path, Path]:
    """Atomically write both a full resumable boundary checkpoint (with per-rank RNG) and an inference checkpoint."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    resume_path = attempt_dir / f"resume_step_{snapshot.step:06d}.pt"
    infer_path = attempt_dir / f"checkpoint_step_{snapshot.step:06d}.pt"
    rng_states = (
        per_rank_rng_states
        if per_rank_rng_states is not None
        else {"0": capture_local_rng_state(dev)}
    )
    payload: dict[str, object] = {
        "snapshot": asdict(snapshot),
        "model_state": cpu_state_dict(model),
        "optimizer_state": opt.state_dict(),
        "per_rank_rng_states": rng_states,
    }
    write_checkpoint(resume_path, payload)
    save_model_checkpoint(
        infer_path,
        model,
        model_kind="aro",
        precision="fp32",
        training_seq_len=model.cfg.max_seq_len,
        summary={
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
    )
    _ = publish_authoritative_boundary(
        attempt_dir, resume_path, infer_path, snapshot, runs_root=runs_root
    )
    return resume_path, infer_path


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


@torch.no_grad()
def _radial_time_retention(
    model: AROLanguageModel, lags: tuple[int, ...]
) -> dict[str, object]:
    """Measure per-head time-only algebraic weight `(1 + beta * cost / 2^p)^(-2^p)` at each lag."""
    summary: dict[str, object] = {}
    for lag in lags:
        d_val = torch.tensor([float(lag)], dtype=torch.float64)
        unit_scale = torch.ones((1,), dtype=torch.float64)
        above_0p1 = 0
        best_weight = 0.0
        best_loc = (-1, -1)
        total_heads = 0
        for l_idx, layer in enumerate(model.aro_layers):
            beta_1d, gamma_1d, tau_1d, _ = layer.attn.head_params(torch.float64)
            power = float(1 << layer.attn.radial_kernel.log2_power)
            cost = time_ruler_dist_sq(gamma_1d.cpu(), unit_scale, d_val, tau_1d.cpu())
            weights = torch.pow(1.0 + (beta_1d.cpu() * cost) / power, -power)
            for h_idx in range(weights.shape[0]):
                total_heads += 1
                w_val = float(weights[h_idx].item())
                if w_val > 0.1:
                    above_0p1 += 1
                if w_val > best_weight:
                    best_weight = w_val
                    best_loc = (l_idx, h_idx)
        summary[f"lag_{lag}"] = {
            "heads_above_0p1": above_0p1,
            "total_heads": total_heads,
            "max_weight": best_weight,
            "best_layer_head": list(best_loc),
        }
    return summary


@torch.no_grad()
def measure_probes(
    model: AROLanguageModel,
    *,
    sample_ids: Tensor,
    reference_emb: Tensor | None = None,
    lags: tuple[int, ...] = (2048, 8192),
) -> dict[str, object]:
    """Measure ARO embedding geometry, Sim(N) invariance, readout sharpness, and radial retention.

    Saves and restores RNG state and train/eval mode so probes never perturb training trajectories.
    """
    py_rng = random.getstate()
    cpu_rng = torch.get_rng_state()
    was_training = model.training
    try:
        _ = model.eval()
        with highest_precision_scope(enabled=True):
            emb_geom = measure_embedding_geometry(model.token_emb)
            sim_err = measure_sim_invariance_breakdown(model, sample_ids)
            radial = _radial_time_retention(model, lags)
            emb_drift = 0.0
            if reference_emb is not None:
                diff = (model.token_emb.detach().float() - reference_emb.detach().float()).square().sum().sqrt()
                denom = reference_emb.detach().float().square().sum().sqrt().clamp_min(1e-12)
                emb_drift = float((diff / denom).item())
            return {
                "embedding_geometry": emb_geom,
                "sim_invariance": sim_err,
                "radial_time_retention": radial,
                "scaled_embedding_drift": emb_drift,
                "readout_sharpness": float(
                    alg_positive(model.log_gamma.detach().to(torch.float64)).item()
                ),
            }
    finally:
        if was_training:
            _ = model.train()
        random.setstate(py_rng)
        torch.set_rng_state(cpu_rng)
