"""Local CLI and Modal orchestrator for ARO 717M c8 post-training (`POST_TRAINING.md` §1, §7).

Supports both `modal run tools/modal_posttrain.py ...` (via typed `@app.local_entrypoint()`) and
direct Python CLI invocation (`--dry-run` preview with zero GPU allocation), preset tiers
(`lite`/`standard`/`max`), per-phase budgets and independent stage execution, dynamic Modal
GPU/CPU/RAM sizing via `.with_options(...)`, single-GPU evaluation dispatch, durable campaign
manifests + authoritative volume ledgers, automatic build-receipt folding, worst-case
authorized-liability budget reservation, absolute worker stop deadlines with orderly segment
continuation, phase-scoped checkpoint lineage hashes, and durable dev-screen + final-locked
promotion gates.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import modal

from aro.data.posttrain_data import (
    BucketStats,
    PostTrainManifest,
    plan_bucket_schedule,
    resolve_steps_for_scored_target,
    verify_build_with_sha,
    verify_exclusion_payload,
)
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train import modal_train as mt
from aro.train.distributed import parse_modal_gpu_count
from aro.train.posttrain_config import (
    DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES,
    DEFAULT_SHUTDOWN_MARGIN_SECONDS,
    DEV_EVAL_SANDBOX_USD,
    LOCKED_EVAL_CASES_PER_DOMAIN,
    LOCKED_EVAL_SANDBOX_USD,
    LOCKED_GROUNDED_EVAL_CASES,
    BudgetLedger,
    PostTrainOverrides,
    ScheduledJob,
    ThroughputRates,
    admit,
    affordable_timeout_seconds,
    calibration_probes_for_mode,
    default_rates_for_tier,
    estimate,
    eval_baseline_cache_index_relpath,
    gpu_hourly_rate_usd,
    normalize_budget_phase,
    planned_jobs,
    resolve_long_extension_spec,
    resolve_plan,
    segment_authorized_liability_usd,
    single_gpu_spec,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aro.train.posttrain_config import (
        BudgetPhase,
        CalibrateForMode,
        EvalAfterMode,
        EvalPanelKind,
        LongExtensionMode,
        PostTrainSpec,
        PostTrainStage,
        PostTrainTier,
        PrefMethod,
        ScalingJobSpec,
        ScheduledJobKind,
        SftFp8Mode,
    )

SEGMENT_TIMEOUT_SECONDS = 3_600
MIN_SEGMENT_TIMEOUT_SECONDS = 60
WORKER_STOP_HEADROOM_SECONDS = 90
CHECKPOINT_INTERVAL_SECONDS = 600
MAX_SFT_STEPS_PER_SEGMENT = 512
MAX_PREF_STEPS_PER_SEGMENT = 128
MAX_RL_BATCHES_PER_SEGMENT = 64

app = modal.App("aro-posttrain")
_gpu_image = mt.build_modal_image()
_cpu_probe_image = mt.build_modal_image()
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=True, version=2)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)


class StageExecutor(Protocol):
    """Pluggable remote/local stage executor executing ONE bounded segment or eval at a time."""

    def run_long_extension_segment(
        self,
        spec_payload: dict[str, object],
        plan: PostTrainSpec,
        *,
        timeout_s: int = SEGMENT_TIMEOUT_SECONDS,
    ) -> dict[str, object]:
        """Run ONE bounded segment of the protected 717M c8 `long_extension` branch."""
        ...

    def run_posttrain_segment(  # noqa: PLR0913
        self,
        stage: str,
        plan: PostTrainSpec,
        *,
        parent_path: str,
        parent_sha256: str | None,
        attempt_dir: str,
        segment_end: int | None = None,
        resume_from: str | None = None,
        eval_stage: str | None = None,
        eval_panel_override: str | None = None,
        baseline_path: str | None = None,
        baseline_sha256: str | None = None,
        timeout_s: int = SEGMENT_TIMEOUT_SECONDS,
        stop_deadline_s: int | None = None,
        checkpoint_interval_s: int = CHECKPOINT_INTERVAL_SECONDS,
    ) -> dict[str, object]:
        """Run ONE bounded post-training segment (`calibrate`, `sft`, `pref`, `rl`, or `eval`)."""
        ...


@dataclass(frozen=True, slots=True)
class ReleaseInspection:
    """Verified build manifest, its SHA-256, and optional exact SFT step resolution."""

    manifest: PostTrainManifest
    manifest_sha256: str
    resolved_sft_steps: int | None = None
    sft_resolve_error: str | None = None


class VolumeProbe(Protocol):
    """Volume-aware metadata reader for `/runs/...` checkpoints, campaign manifests, and build receipts."""

    def read_json(self, rel_or_abs_path: str) -> dict[str, object] | None:
        """Read a JSON file from the mounted runs volume (or local filesystem), returning None if absent."""
        ...

    def write_json(self, rel_or_abs_path: str, payload: dict[str, object]) -> None:
        """Atomically persist a JSON file to the runs volume (or local filesystem)."""
        ...

    def read_checkpoint_meta(self, rel_or_abs_path: str) -> dict[str, object] | None:
        """Load non-tensor checkpoint metadata (`snapshot`, `training_config`, `step`, `sha256`)."""
        ...

    def file_sha256(self, rel_or_abs_path: str) -> str | None:
        """Compute streaming SHA-256 of a file on the volume without loading tensors into RAM."""
        ...

    def inspect_release(  # noqa: PLR0913
        self,
        build_relpath: str,
        *,
        target_scored_tokens: int | None = None,
        batch_positions: int | None = None,
        world_size: int | None = None,
        max_seq_len: int | None = None,
        long_fraction: float | None = None,
    ) -> ReleaseInspection | None:
        """Verify `COMPLETE.json` + digests, optionally resolve SFT steps, and return manifest + SHA-256."""
        ...


class LocalVolumeProbe:
    """Local-filesystem `VolumeProbe` used for CPU tests and local dry runs."""

    def __init__(self, root: Path | None = None) -> None:
        """Optionally resolve relative paths beneath `root`."""
        self._root: Path = Path.cwd() if root is None else root

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else self._root / path

    def read_json(self, rel_or_abs_path: str) -> dict[str, object] | None:
        """Read JSON from local disk if present."""
        path = self._resolve(rel_or_abs_path)
        if not path.is_file():
            return None
        return cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))

    def write_json(self, rel_or_abs_path: str, payload: dict[str, object]) -> None:
        """Atomically write JSON to local disk."""
        _ = atomic_write_json(self._resolve(rel_or_abs_path), payload)

    def read_checkpoint_meta(self, rel_or_abs_path: str) -> dict[str, object] | None:
        """Read boundary snapshot / extension training_config from a local checkpoint."""
        path = self._resolve(rel_or_abs_path)
        if not path.is_file():
            return None
        return _extract_checkpoint_meta_file(path)

    def file_sha256(self, rel_or_abs_path: str) -> str | None:
        """Compute streaming SHA-256 of a local file if present."""
        path = self._resolve(rel_or_abs_path)
        if not path.is_file():
            return None
        return sha256_file(path)

    def inspect_release(  # noqa: PLR0913
        self,
        build_relpath: str,
        *,
        target_scored_tokens: int | None = None,
        batch_positions: int | None = None,
        world_size: int | None = None,
        max_seq_len: int | None = None,
        long_fraction: float | None = None,
    ) -> ReleaseInspection | None:
        """Verify local release `COMPLETE.json` + digests and optionally resolve exact SFT steps."""
        return _inspect_release_local(
            self._resolve(build_relpath),
            target_scored_tokens=target_scored_tokens,
            batch_positions=batch_positions,
            world_size=world_size,
            max_seq_len=max_seq_len,
            long_fraction=long_fraction,
        )


def _inspect_release_local(  # noqa: PLR0913
    build_dir: Path,
    *,
    target_scored_tokens: int | None = None,
    batch_positions: int | None = None,
    world_size: int | None = None,
    max_seq_len: int | None = None,
    long_fraction: float | None = None,
) -> ReleaseInspection | None:
    """Verify a local release directory and optionally resolve exact SFT steps for a scored-token target."""
    if not (build_dir / "manifest.json").is_file():
        return None
    manifest, manifest_sha = verify_build_with_sha(build_dir, require_complete=True, verify_masks=False)
    resolved_steps: int | None = None
    resolve_err: str | None = None
    if target_scored_tokens is not None:
        if (
            batch_positions is None
            or world_size is None
            or max_seq_len is None
            or long_fraction is None
        ):
            raise ValueError("SFT step resolution requires batch_positions, world_size, max_seq_len, long_fraction")
        try:
            resolved_steps = resolve_steps_for_scored_target(
                manifest,
                build_dir,
                target_scored_tokens=target_scored_tokens,
                batch_positions=batch_positions,
                world_size=world_size,
                max_seq_len=max_seq_len,
                long_fraction=long_fraction,
            )
        except ValueError as exc:
            resolve_err = str(exc)
    return ReleaseInspection(
        manifest=manifest,
        manifest_sha256=manifest_sha,
        resolved_sft_steps=resolved_steps,
        sft_resolve_error=resolve_err,
    )


class ModalVolumeProbe:  # pragma: no cover - live Modal CPU volume probe
    """Modal CPU-function `VolumeProbe` inspecting `aro-runs` before GPU admission."""

    @staticmethod
    def read_json(rel_or_abs_path: str) -> dict[str, object] | None:
        """Read a JSON artifact from `/runs` via lightweight CPU function."""
        return modal_probe_runs_volume.remote("read_json", rel_or_abs_path, None)

    @staticmethod
    def write_json(rel_or_abs_path: str, payload: dict[str, object]) -> None:
        """Write a JSON artifact to `/runs` via lightweight CPU function."""
        _ = modal_probe_runs_volume.remote("write_json", rel_or_abs_path, payload)

    @staticmethod
    def read_checkpoint_meta(rel_or_abs_path: str) -> dict[str, object] | None:
        """Inspect a `/runs/...` checkpoint's metadata via lightweight CPU function."""
        return modal_probe_runs_volume.remote("read_ckpt_meta", rel_or_abs_path, None)

    @staticmethod
    def file_sha256(rel_or_abs_path: str) -> str | None:
        """Compute streaming SHA-256 of a `/runs/...` file via lightweight CPU function."""
        res = modal_probe_runs_volume.remote("file_sha256", rel_or_abs_path, None)
        if res is None or not res.get("sha256"):
            return None
        return str(res["sha256"])

    @staticmethod
    def inspect_release(  # noqa: PLR0913
        build_relpath: str,
        *,
        target_scored_tokens: int | None = None,
        batch_positions: int | None = None,
        world_size: int | None = None,
        max_seq_len: int | None = None,
        long_fraction: float | None = None,
    ) -> ReleaseInspection | None:
        """Verify `/runs/posttrain/data/{build_id}` and optionally resolve SFT steps in one RPC."""
        req_payload: dict[str, object] | None = (
            {
                "target_scored_tokens": target_scored_tokens,
                "batch_positions": batch_positions,
                "world_size": world_size,
                "max_seq_len": max_seq_len,
                "long_fraction": long_fraction,
            }
            if target_scored_tokens is not None
            else None
        )
        res = modal_probe_runs_volume.remote("inspect_release", build_relpath, req_payload)
        if res is None:
            return None
        raw_buckets = cast("dict[str, dict[str, object]]", res["buckets"])
        buckets = {
            int(b_key): BucketStats(
                bucket_len=int(str(st["bucket_len"])),
                num_windows=int(str(st["num_windows"])),
                used_positions=int(str(st["used_positions"])),
                total_positions=int(str(st["total_positions"])),
                utilization=float(str(st["utilization"])),
                scored_tokens=int(str(st["scored_tokens"])),
                ids_sha256="",
                mask_sha256="",
                meta_sha256="",
            )
            for b_key, st in raw_buckets.items()
        }
        excl_cases_raw = res["exclusion_cases_per_domain"]
        manifest = PostTrainManifest(
            build_id=str(res["build_id"]),
            tokenizer_sha256=str(res["tokenizer_sha256"]),
            buckets=buckets,
            domain_scored_tokens={},
            unique_groups=0,
            dropped_duplicates=0,
            dropped_firewall=0,
            dropped_overlength=0,
            pref_pairs=int(str(res["pref_pairs"])),
            pref_slot_len=int(str(res["pref_slot_len"])),
            pref_ids_sha256="",
            pref_chosen_mask_sha256="",
            pref_rejected_mask_sha256="",
            is_fixture=bool(res["is_fixture"]),
            tier=str(res["tier"]),
            seed=int(str(res["seed"])),
            exclusion_sha256=str(res["exclusion_sha256"]),
            exclusion_cases_per_domain=None if excl_cases_raw is None else int(str(excl_cases_raw)),
        )
        resolved_raw = res["resolved_sft_steps"]
        err_raw = res["sft_resolve_error"]
        return ReleaseInspection(
            manifest=manifest,
            manifest_sha256=str(res["manifest_sha256"]),
            resolved_sft_steps=None if resolved_raw is None else int(str(resolved_raw)),
            sft_resolve_error=None if err_raw is None else str(err_raw),
        )


def _build_verified_boundary_meta(
    raw: dict[str, object],
    actual_sha: str,
    *,
    infer_sha256: str = "",
) -> dict[str, object]:
    snap = cast("dict[str, object]", raw["snapshot"])
    out: dict[str, object] = {
        "sha256": actual_sha,
        "resume_sha256": actual_sha,
        "snapshot": snap,
    }
    infer_name = str(raw.get("infer_checkpoint") or "")
    if not infer_name and raw.get("infer_path"):
        infer_name = Path(str(raw["infer_path"])).name
    if infer_name:
        out["infer_checkpoint"] = infer_name
    eff_infer_sha = infer_sha256 or str(raw.get("infer_sha256") or "")
    if eff_infer_sha:
        out["infer_sha256"] = eff_infer_sha
    return out


def _extract_checkpoint_meta_file(path: Path) -> dict[str, object]:
    actual_sha = sha256_file(path)
    sidecar = path.with_suffix(".meta.json")
    if sidecar.is_file():
        raw_sc = cast("dict[str, object]", json.loads(sidecar.read_text(encoding="utf-8")))
        sc_sha = str(raw_sc.get("resume_sha256") or "")
        if not sc_sha or sc_sha != actual_sha:
            raise ValueError(
                f"Resume metadata sidecar SHA-256 mismatch for {path}: sidecar={sc_sha[:12]!r} != file={actual_sha[:12]!r}"
            )
        if isinstance(raw_sc.get("snapshot"), dict):
            return _build_verified_boundary_meta(raw_sc, actual_sha)
    latest = path.parent / "latest_boundary.json"
    if latest.is_file():
        raw_lb = cast("dict[str, object]", json.loads(latest.read_text(encoding="utf-8")))
        lb_sha = str(raw_lb.get("resume_sha256") or "")
        lb_infer_sha = str(raw_lb.get("infer_sha256") or "")
        if (
            isinstance(raw_lb.get("snapshot"), dict)
            and Path(str(raw_lb.get("resume_path", ""))).name == path.name
            and lb_sha == actual_sha
            and lb_infer_sha
        ):
            return _build_verified_boundary_meta(raw_lb, actual_sha, infer_sha256=lb_infer_sha)
    import torch  # noqa: PLC0415

    raw = cast("dict[str, object]", torch.load(path, map_location="cpu", weights_only=True))
    out: dict[str, object] = {"sha256": actual_sha}
    for key in ("snapshot", "training_config", "summary"):
        if isinstance(raw.get(key), dict):
            out[key] = cast("dict[str, object]", raw[key])
    step_raw = raw.get("step") if raw.get("step") is not None else raw.get("global_step")
    if step_raw is not None:
        out["step"] = int(str(step_raw))
    return out


def build_stage_worker_payload(  # noqa: PLR0913
    stage: str,
    plan: PostTrainSpec,
    *,
    parent_path: str,
    parent_sha256: str | None,
    attempt_dir: str,
    segment_end: int | None = None,
    resume_from: str | None = None,
    eval_stage: str | None = None,
    eval_panel_override: str | None = None,
    baseline_path: str | None = None,
    baseline_sha256: str | None = None,
    stop_deadline_s: int | None = None,
    checkpoint_interval_s: int = CHECKPOINT_INTERVAL_SECONDS,
    tokenizer_relpath: str = "scaling_v5/sota_v5_21b/b01/tokenizer.json",
    expected_corpus_manifest_hash: str | None = None,
    required_milestone: str | None = None,
    calibration_receipt_relpath: str | None = None,
) -> dict[str, object]:
    """Translate a resolved `PostTrainSpec` + stage name into a `posttrain_worker` payload."""
    if stage not in {"sft", "calibrate", "pref", "rl", "eval"}:
        raise ValueError(f"Unsupported post-training stage {stage!r}")
    eval_gpu = single_gpu_spec(plan.gpu) if stage == "eval" else plan.gpu
    eff_deadline_unix = time.time() + float(stop_deadline_s) if stop_deadline_s is not None else None
    eff_milestone = (
        required_milestone
        if required_milestone is not None
        else ("long_extension" if plan.long_extension == "reuse" else "21b")
    )
    base: dict[str, object] = {
        "stage": stage,
        "tier": plan.tier,
        "gpu": eval_gpu,
        "parent_checkpoint": parent_path,
        "parent_sha256": parent_sha256,
        "attempt_relpath": attempt_dir,
        "build_relpath": f"posttrain/data/{plan.build_id}",
        "tokenizer_path": f"{mt.REMOTE_DATA_MOUNT}/{tokenizer_relpath}",
        "expected_max_seq_len": plan.max_seq_len,
        "expected_corpus_manifest_hash": expected_corpus_manifest_hash,
        "required_milestone": eff_milestone,
        "lineage_sha256": plan.phase_canonical_sha256(stage, effective_parent_sha=parent_sha256),
        "seed": plan.seed,
        "resume_from": resume_from,
        "stop_deadline_s": stop_deadline_s,
        "stop_deadline_unix": eff_deadline_unix,
        "checkpoint_interval_s": checkpoint_interval_s,
        "long_extension_mode": plan.long_extension,
    }
    if stage == "sft":
        base.update(
            {
                "total_steps": plan.sft_steps,
                "segment_end_step": plan.sft_steps if segment_end is None else segment_end,
                "batch_positions": plan.sft_batch_positions,
                "sft_scored_tokens": plan.sft_scored_tokens,
                "sft_fp8": plan.sft_fp8,
                "long_sft_fraction": plan.long_sft_fraction,
                "peak_lr": plan.sft_lr,
                "emb_lr_scale": plan.emb_lr_scale,
                "radial_lr_scale": plan.radial_lr_scale,
                "res_alpha_lr_scale": plan.res_alpha_lr_scale,
                "role_pairs_lr_scale": plan.role_pairs_lr_scale,
                "save_every": 256 if plan.sft_steps >= 256 else min(64, max(1, plan.sft_steps)),
            }
        )
    elif stage == "calibrate":
        base.update(
            {
                "calibrate_for": plan.calibrate_for,
                "total_steps": plan.sft_steps,
                "segment_end_step": plan.sft_steps if segment_end is None else segment_end,
                "batch_positions": plan.sft_batch_positions,
                "sft_scored_tokens": plan.sft_scored_tokens,
                "sft_fp8": plan.sft_fp8,
                "long_sft_fraction": plan.long_sft_fraction,
                "peak_lr": plan.sft_lr,
                "emb_lr_scale": plan.emb_lr_scale,
                "radial_lr_scale": plan.radial_lr_scale,
                "res_alpha_lr_scale": plan.res_alpha_lr_scale,
                "role_pairs_lr_scale": plan.role_pairs_lr_scale,
                "rl_max_new_tokens": plan.rl_max_new_tokens,
                "rl_rollouts": plan.rl_rollouts,
                "prompts_per_batch": plan.rl_prompts_per_batch,
                "group_size": plan.group_size,
                "pref_mode": plan.pref_method,
                "pref_pairs": plan.pref_pairs,
                "batch_pairs": plan.pref_batch_pairs,
                "eval_max_new_tokens": plan.eval_max_new_tokens,
                "eval_cases_per_domain": min(8, plan.dev_eval_cases_per_domain),
                "sandbox_backend": "modal",
                "calibration_receipt_relpath": calibration_receipt_relpath,
            }
        )
    elif stage == "pref":
        base.update(
            {
                "total_steps": plan.pref_steps,
                "segment_end_step": plan.pref_steps if segment_end is None else segment_end,
                "batch_pairs": plan.pref_batch_pairs,
                "pref_mode": plan.pref_method,
                "peak_lr": plan.pref_lr,
                "emb_lr_scale": plan.emb_lr_scale,
                "radial_lr_scale": plan.radial_lr_scale,
                "res_alpha_lr_scale": plan.res_alpha_lr_scale,
                "role_pairs_lr_scale": plan.role_pairs_lr_scale,
                "save_every": min(64, max(1, plan.pref_steps)),
            }
        )
    elif stage == "rl":
        base.update(
            {
                "num_rollout_batches": plan.rl_rollout_batches,
                "segment_end_batch": plan.rl_rollout_batches if segment_end is None else segment_end,
                "prompts_per_batch": plan.rl_prompts_per_batch,
                "group_size": plan.group_size,
                "max_new_tokens": plan.rl_max_new_tokens,
                "kl_coeff": plan.rl_kl_coeff,
                "peak_lr": plan.rl_lr,
                "sandbox_backend": "modal",
            }
        )
    else:
        eff_panel = eval_panel_override or plan.eval_panel
        is_locked = eff_panel == "locked"
        eval_cases = LOCKED_EVAL_CASES_PER_DOMAIN if is_locked else plan.dev_eval_cases_per_domain
        pub_examples = (
            (0 if is_locked else DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES)
            if plan.eval_public_examples is None
            else plan.eval_public_examples
        )
        base.update(
            {
                "eval_stage": eval_stage or "sft",
                "eval_panel": eff_panel,
                "eval_cases_per_domain": eval_cases,
                "eval_grounded_cases": LOCKED_GROUNDED_EVAL_CASES if is_locked else eval_cases,
                "eval_max_new_tokens": plan.eval_max_new_tokens,
                "public_eval_max_examples": pub_examples,
                "rl_rollout_batches": plan.rl_rollout_batches,
                "rl_prompts_per_batch": plan.rl_prompts_per_batch,
                "baseline_checkpoint": baseline_path,
                "baseline_sha256": baseline_sha256,
                "sandbox_backend": "modal",
            }
        )
    return base


class ModalStageExecutor:
    """Real Modal remote executor executing one dynamically-sized bounded segment per call."""

    def __init__(
        self,
        *,
        tokenizer_relpath: str = "scaling_v5/sota_v5_21b/b01/tokenizer.json",
        segment_timeout_s: int = SEGMENT_TIMEOUT_SECONDS,
        run_name: str = "aro717_pt",
        expected_corpus_manifest_hash: str | None = None,
        required_milestone: str | None = None,
    ) -> None:
        """Bind tokenizer path, corpus/milestone contract, and per-segment wall timeout."""
        self._tokenizer_relpath: str = tokenizer_relpath
        self._segment_timeout_s: int = segment_timeout_s
        self._run_name: str = run_name
        self._expected_corpus_manifest_hash: str | None = expected_corpus_manifest_hash
        self._required_milestone: str | None = required_milestone

    def run_long_extension_segment(
        self,
        spec_payload: dict[str, object],
        plan: PostTrainSpec,
        *,
        timeout_s: int = SEGMENT_TIMEOUT_SECONDS,
    ) -> dict[str, object]:
        """Launch ONE protected `717M c8` `long_extension` segment registered on this Modal app."""
        eff_timeout = min(self._segment_timeout_s, timeout_s)
        fn = run_modal_long_extension_segment.with_options(
            gpu=plan.gpu,
            cpu=4.0 * plan.world_size,
            memory=int(16_384 * plan.world_size),
            timeout=eff_timeout,
        )
        return fn.remote(spec_payload)

    def run_posttrain_segment(  # noqa: PLR0913
        self,
        stage: str,
        plan: PostTrainSpec,
        *,
        parent_path: str,
        parent_sha256: str | None,
        attempt_dir: str,
        segment_end: int | None = None,
        resume_from: str | None = None,
        eval_stage: str | None = None,
        eval_panel_override: str | None = None,
        baseline_path: str | None = None,
        baseline_sha256: str | None = None,
        timeout_s: int = SEGMENT_TIMEOUT_SECONDS,
        stop_deadline_s: int | None = None,
        checkpoint_interval_s: int = CHECKPOINT_INTERVAL_SECONDS,
    ) -> dict[str, object]:
        """Launch ONE dynamically-sized bounded post-training segment (1 GPU for eval, `plan.gpu` for train)."""
        eff_timeout = min(self._segment_timeout_s, timeout_s)
        use_world = 1 if stage == "eval" else plan.world_size
        use_gpu = single_gpu_spec(plan.gpu) if stage == "eval" else plan.gpu
        worker_fn = run_modal_posttrain_worker.with_options(
            gpu=use_gpu,
            cpu=4.0 * use_world,
            memory=int(16_384 * use_world),
            timeout=eff_timeout,
        )
        cal_rel = f"posttrain/{self._run_name}/calibration_receipt.json" if stage == "calibrate" else None
        payload = build_stage_worker_payload(
            stage,
            plan,
            parent_path=parent_path,
            parent_sha256=parent_sha256,
            attempt_dir=attempt_dir,
            segment_end=segment_end,
            resume_from=resume_from,
            eval_stage=eval_stage,
            eval_panel_override=eval_panel_override,
            baseline_path=baseline_path,
            baseline_sha256=baseline_sha256,
            stop_deadline_s=stop_deadline_s,
            checkpoint_interval_s=checkpoint_interval_s,
            tokenizer_relpath=self._tokenizer_relpath,
            expected_corpus_manifest_hash=self._expected_corpus_manifest_hash,
            required_milestone=self._required_milestone,
            calibration_receipt_relpath=cal_rel,
        )
        return worker_fn.remote(payload, world_size=use_world)


def build_arg_parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    """Build the full post-training CLI parser."""
    p = argparse.ArgumentParser(description="ARO 717M c8 post-training orchestrator")
    _ = p.add_argument("--tier", choices=("lite", "standard", "max"), default="standard")
    _ = p.add_argument("--build-id", default="pt01")
    _ = p.add_argument("--parent", default=None)
    _ = p.add_argument("--parent-sha256", default=None)
    _ = p.add_argument("--baseline", default=None)
    _ = p.add_argument("--baseline-sha256", default=None)
    _ = p.add_argument(
        "--stage",
        choices=("calibrate", "long_extension", "sft", "pref", "rl", "eval", "all"),
        default=None,
    )
    _ = p.add_argument("--gpu", default=None)
    _ = p.add_argument("--long-extension", choices=("off", "run", "reuse"), default=None)
    _ = p.add_argument("--extension-resume", default=None)
    _ = p.add_argument("--long-extension-tokens", type=int, default=None)
    _ = p.add_argument("--long-extension-steps", type=int, default=None)
    _ = p.add_argument("--sft-tokens", type=int, default=None)
    _ = p.add_argument("--sft-scored-tokens", type=int, default=None)
    _ = p.add_argument("--sft-steps", type=int, default=None)
    _ = p.add_argument("--sft-batch-positions", type=int, default=None)
    _ = p.add_argument("--sft-fp8", choices=("safe", "off"), default=None)
    _ = p.add_argument("--pref", choices=("simpo", "dpo", "dpo-mean", "off"), default=None)
    _ = p.add_argument("--pref-pairs", type=int, default=None)
    _ = p.add_argument("--pref-steps", type=int, default=None)
    _ = p.add_argument("--pref-batch-pairs", type=int, default=None)
    _ = p.add_argument("--rl-prompts", type=int, default=None)
    _ = p.add_argument("--rl-steps", type=int, default=None)
    _ = p.add_argument("--rl-prompts-per-batch", type=int, default=None)
    _ = p.add_argument("--group-size", type=int, default=None)
    _ = p.add_argument("--rollouts", type=int, default=None)
    _ = p.add_argument("--max-new-tokens", type=int, default=None)
    _ = p.add_argument("--kl", type=float, default=None)
    _ = p.add_argument("--sft-lr", type=float, default=None)
    _ = p.add_argument("--pref-lr", type=float, default=None)
    _ = p.add_argument("--rl-lr", type=float, default=None)
    _ = p.add_argument("--emb-lr-scale", type=float, default=None)
    _ = p.add_argument("--radial-lr-scale", type=float, default=None)
    _ = p.add_argument("--res-alpha-lr-scale", type=float, default=None)
    _ = p.add_argument("--role-pairs-lr-scale", type=float, default=None)
    _ = p.add_argument("--seed", type=int, default=None)
    _ = p.add_argument("--resume", default=None)
    _ = p.add_argument("--eval-panel", choices=("dev", "locked"), default=None)
    _ = p.add_argument("--eval-after", choices=("off", "dev", "locked"), default=None)
    _ = p.add_argument("--eval-max-new-tokens", type=int, default=None)
    _ = p.add_argument("--eval-cases-per-domain", type=int, default=None)
    _ = p.add_argument("--eval-public-examples", type=int, default=None)
    _ = p.add_argument("--eval-stage", choices=("long_extension", "sft", "pref", "rl"), default=None)
    _ = p.add_argument("--calibrate-for", choices=("all", "sft", "pref", "rl", "eval"), default=None)
    _ = p.add_argument("--budget-usd", type=float, default=None)
    _ = p.add_argument("--sft-budget-usd", type=float, default=None)
    _ = p.add_argument("--pref-budget-usd", type=float, default=None)
    _ = p.add_argument("--rl-budget-usd", type=float, default=None)
    _ = p.add_argument("--long-extension-budget-usd", type=float, default=None)
    _ = p.add_argument("--eval-budget-usd", type=float, default=None)
    _ = p.add_argument("--calibration-budget-usd", type=float, default=None)
    _ = p.add_argument("--expected-corpus-hash", default=None)
    _ = p.add_argument("--milestone", choices=("21b", "7b_qual", "long_extension"), default=None)
    _ = p.add_argument("--dry-run", action="store_true")
    _ = p.add_argument("--ledger-path", type=Path, default=None)
    _ = p.add_argument("--build-receipt-path", type=Path, default=None)
    _ = p.add_argument("--run-name", default="aro717_pt")
    return p


def plan_from_cli_args(ns: argparse.Namespace) -> PostTrainSpec:
    """Resolve CLI namespace into a validated `PostTrainSpec`."""
    d = cast("dict[str, object]", vars(ns))
    ov = PostTrainOverrides(
        stage=cast("PostTrainStage | None", d["stage"]),
        gpu=cast("str | None", d["gpu"]),
        long_extension=cast("LongExtensionMode | None", d["long_extension"]),
        extension_resume=cast("str | None", d["extension_resume"]),
        long_extension_tokens=cast("int | None", d["long_extension_tokens"]),
        long_extension_steps=cast("int | None", d["long_extension_steps"]),
        sft_tokens=cast("int | None", d["sft_tokens"]),
        sft_scored_tokens=cast("int | None", d["sft_scored_tokens"]),
        sft_steps=cast("int | None", d["sft_steps"]),
        sft_batch_positions=cast("int | None", d["sft_batch_positions"]),
        sft_fp8=cast("SftFp8Mode | None", d["sft_fp8"]),
        pref=cast("PrefMethod | None", d["pref"]),
        pref_pairs=cast("int | None", d["pref_pairs"]),
        pref_steps=cast("int | None", d["pref_steps"]),
        pref_batch_pairs=cast("int | None", d["pref_batch_pairs"]),
        rl_prompts=cast("int | None", d["rl_prompts"]),
        rl_steps=cast("int | None", d["rl_steps"]),
        rl_prompts_per_batch=cast("int | None", d["rl_prompts_per_batch"]),
        group_size=cast("int | None", d["group_size"]),
        rollouts=cast("int | None", d["rollouts"]),
        max_new_tokens=cast("int | None", d["max_new_tokens"]),
        kl=cast("float | None", d["kl"]),
        sft_lr=cast("float | None", d["sft_lr"]),
        pref_lr=cast("float | None", d["pref_lr"]),
        rl_lr=cast("float | None", d["rl_lr"]),
        emb_lr_scale=cast("float | None", d["emb_lr_scale"]),
        radial_lr_scale=cast("float | None", d["radial_lr_scale"]),
        res_alpha_lr_scale=cast("float | None", d["res_alpha_lr_scale"]),
        role_pairs_lr_scale=cast("float | None", d["role_pairs_lr_scale"]),
        seed=cast("int | None", d["seed"]),
        resume=cast("str | None", d["resume"]),
        eval_panel=cast("EvalPanelKind | None", d["eval_panel"]),
        eval_after=cast("EvalAfterMode | None", d["eval_after"]),
        eval_max_new_tokens=cast("int | None", d["eval_max_new_tokens"]),
        eval_cases_per_domain=cast("int | None", d["eval_cases_per_domain"]),
        eval_public_examples=cast("int | None", d["eval_public_examples"]),
        calibrate_for=cast("CalibrateForMode | None", d["calibrate_for"]),
        budget_usd=cast("float | None", d["budget_usd"]),
        sft_budget_usd=cast("float | None", d["sft_budget_usd"]),
        pref_budget_usd=cast("float | None", d["pref_budget_usd"]),
        rl_budget_usd=cast("float | None", d["rl_budget_usd"]),
        long_extension_budget_usd=cast("float | None", d["long_extension_budget_usd"]),
        eval_budget_usd=cast("float | None", d["eval_budget_usd"]),
        calibration_budget_usd=cast("float | None", d["calibration_budget_usd"]),
        build_id=cast("str | None", d["build_id"]),
        parent=cast("str | None", d["parent"]),
        parent_sha256=cast("str | None", d["parent_sha256"]),
    )
    return resolve_plan(cast("PostTrainTier", str(d["tier"])), ov)


def _parse_phase_map(raw: object) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    return {str(k): float(str(v)) for k, v in cast("dict[object, object]", raw).items()}


def _ledger_from_raw(raw: dict[str, object]) -> BudgetLedger:
    return BudgetLedger(
        spent_usd=float(str(raw.get("spent_usd", 0.0))),
        running_usd=float(str(raw.get("running_usd", 0.0))),
        build_receipt_usd=float(str(raw.get("build_receipt_usd", 0.0))),
        spent_by_phase=_parse_phase_map(raw.get("spent_by_phase")),
        running_by_phase=_parse_phase_map(raw.get("running_by_phase")),
    )


def load_ledger(
    path: Path | None,
    *,
    build_receipt_path: Path | None = None,
    probe: VolumeProbe | None = None,
    build_id: str | None = None,
    volume_ledger_relpath: str | None = None,
) -> BudgetLedger:
    """Load persistent budget ledger preferring authoritative volume ledger so stale local files never understate spend."""
    vol_raw = (
        probe.read_json(volume_ledger_relpath)
        if (probe is not None and volume_ledger_relpath)
        else None
    )
    local_raw = (
        cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
        if (path is not None and path.is_file())
        else None
    )
    if vol_raw is not None and local_raw is not None:
        v_led = _ledger_from_raw(vol_raw)
        l_led = _ledger_from_raw(local_raw)
        base_led = (
            v_led
            if (v_led.total_committed_usd + v_led.running_usd) >= (l_led.total_committed_usd + l_led.running_usd)
            else l_led
        )
    elif vol_raw is not None:
        base_led = _ledger_from_raw(vol_raw)
    elif local_raw is not None:
        base_led = _ledger_from_raw(local_raw)
    else:
        base_led = BudgetLedger()

    build_usd = base_led.build_receipt_usd
    rec: dict[str, object] | None = None
    if build_receipt_path is not None and build_receipt_path.is_file():
        rec = cast("dict[str, object]", json.loads(build_receipt_path.read_text(encoding="utf-8")))
    elif probe is not None and build_id:
        rec = probe.read_json(f"posttrain/data/{build_id}/build_receipt.json")
    if rec is not None:
        build_usd = max(build_usd, float(str(rec.get("cost_usd", 0.0))))
    return base_led.with_build_receipt(build_usd)


def save_ledger(
    path: Path | None,
    ledger: BudgetLedger,
    *,
    probe: VolumeProbe | None = None,
    volume_ledger_relpath: str | None = None,
) -> None:
    """Persist updated budget ledger atomically to disk and/or mounted runs volume."""
    data = asdict(ledger)
    if path is not None:
        _ = atomic_write_json(path, data)
    if probe is not None and volume_ledger_relpath:
        probe.write_json(volume_ledger_relpath, data)


def _stage_target_and_cap(stage: str, plan: PostTrainSpec) -> tuple[int, int]:
    if stage == "sft":
        return plan.sft_steps, MAX_SFT_STEPS_PER_SEGMENT
    if stage == "pref":
        return plan.pref_steps, MAX_PREF_STEPS_PER_SEGMENT
    if stage == "rl":
        return plan.rl_rollout_batches, MAX_RL_BATCHES_PER_SEGMENT
    return 1, 1


def _result_spend_usd(
    res: dict[str, object],
    plan: PostTrainSpec,
    *,
    stage: str,
    wall_elapsed_s: float = 0.0,
) -> float:
    """Compute actual spend conservatively: `max(reported_gpu, wall_elapsed_s * rate) + sandbox_spend_usd`."""
    eff_world = 1 if stage == "eval" else plan.world_size
    eff_gpu = single_gpu_spec(plan.gpu) if stage == "eval" else plan.gpu
    rate_per_s = (gpu_hourly_rate_usd(eff_gpu) * eff_world) / 3600.0
    reported_gpu = 0.0
    if res.get("spend_usd") is not None:
        reported_gpu = float(str(res["spend_usd"]))
    elif res.get("elapsed_seconds") is not None:
        reported_gpu = float(str(res["elapsed_seconds"])) * rate_per_s
    wall_gpu = max(0.0, wall_elapsed_s) * rate_per_s
    sandbox_usd = max(0.0, float(str(res.get("sandbox_spend_usd", 0.0))))
    return max(reported_gpu, wall_gpu) + sandbox_usd


def _load_calibration_rates(  # noqa: PLR0911, PLR0912, PLR0914
    plan: PostTrainSpec,
    probe: VolumeProbe,
    run_name: str,
    *,
    effective_parent_sha: str | None = None,
) -> ThroughputRates | None:
    rec = probe.read_json(f"posttrain/{run_name}/calibration_receipt.json")
    if (
        rec is None
        or bool(rec.get("truncated_by_deadline"))
        or bool(rec.get("stopped_early_reason"))
        or bool(rec.get("calibration_failed"))
    ):
        return None
    rec_gpu = rec.get("gpu")
    if rec_gpu is None or str(rec_gpu) != plan.gpu:
        return None
    rec_fp8 = rec.get("sft_fp8")
    if rec_fp8 is None or str(rec_fp8) != plan.sft_fp8:
        return None
    rec_seq = rec.get("max_seq_len")
    if rec_seq is None or int(str(rec_seq)) != plan.max_seq_len:
        return None
    eff_parent_sha = plan.parent_sha256 if effective_parent_sha is None else effective_parent_sha
    rec_parent = str(rec.get("parent_sha256") or "")
    if not rec_parent or (eff_parent_sha and rec_parent != eff_parent_sha):
        return None
    rec_build = rec.get("build_id")
    if rec_build is None or str(rec_build) != plan.build_id:
        return None
    rec_ws = rec.get("world_size")
    if rec_ws is None or int(str(rec_ws)) != plan.world_size:
        return None
    rec_batch = rec.get("batch_positions")
    if rec_batch is None or int(str(rec_batch)) != plan.sft_batch_positions:
        return None
    expected_lineage = plan.phase_canonical_sha256("calibrate", effective_parent_sha=eff_parent_sha)
    rec_lineage = str(rec.get("lineage_sha256") or "")
    if not rec_lineage or rec_lineage != expected_lineage:
        return None
    raw_probes = rec.get("probes_executed")
    if not isinstance(raw_probes, list):
        return None
    probes_exec = {str(p) for p in cast("list[object]", raw_probes)}
    if not probes_exec:
        return None
    if "sft" in probes_exec:
        sft_loss = float(str(rec.get("final_loss", 0.0)))
        if not math.isfinite(sft_loss) or sft_loss <= 0.0:
            return None
    base = default_rates_for_tier(plan.tier, gpu=plan.gpu)
    long_ext = (
        float(str(rec["long_ext_pos_per_s"]))
        if rec.get("long_ext_pos_per_s") is not None
        else base.long_ext_pos_per_s
    )
    short_sft = (
        float(str(rec["short_sft_pos_per_s"]))
        if ("sft" in probes_exec and rec.get("short_sft_pos_per_s") is not None)
        else base.short_sft_pos_per_s
    )
    long_sft = (
        float(str(rec["long_sft_pos_per_s"]))
        if ("sft" in probes_exec and rec.get("long_sft_pos_per_s") is not None)
        else base.long_sft_pos_per_s
    )
    pref_rate = (
        float(str(rec["pref_pos_per_s"]))
        if ("pref" in probes_exec and rec.get("pref_pos_per_s") is not None)
        else base.pref_pos_per_s
    )
    rl_rate = (
        float(str(rec["rl_action_tok_per_s"]))
        if ("rl" in probes_exec and rec.get("rl_action_tok_per_s") is not None)
        else base.rl_action_tok_per_s
    )
    eval_rate = (
        float(str(rec["eval_tok_per_s"]))
        if ("eval" in probes_exec and rec.get("eval_tok_per_s") is not None)
        else base.eval_tok_per_s
    )
    obs_gen_raw = rec.get("observed_mean_gen_tokens") if "rl" in probes_exec else None
    obs_gen = float(str(obs_gen_raw)) if obs_gen_raw is not None else None
    rl_mean_gen = obs_gen if (obs_gen is not None and obs_gen > 0.0) else None
    if min(long_ext, short_sft, long_sft, pref_rate, rl_rate, eval_rate) > 0.0:
        return ThroughputRates(
            long_ext_pos_per_s=long_ext,
            short_sft_pos_per_s=short_sft,
            long_sft_pos_per_s=long_sft,
            pref_pos_per_s=pref_rate,
            rl_action_tok_per_s=rl_rate,
            eval_tok_per_s=eval_rate,
            gpu_usd_per_hour=base.gpu_usd_per_hour,
            rl_mean_gen_tokens=rl_mean_gen,
        )
    return None


def _is_eval_baseline_cached(  # noqa: PLR0913
    plan: PostTrainSpec,
    probe: VolumeProbe,
    *,
    baseline_sha256: str | None,
    eval_panel: EvalPanelKind,
    eval_stage: str,
    cache: dict[tuple[str | None, EvalPanelKind, str], bool] | None = None,
) -> bool:
    key = (baseline_sha256, eval_panel, eval_stage)
    if cache is not None and key in cache:
        return cache[key]
    cached = False
    if baseline_sha256:
        is_locked = eval_panel == "locked"
        cases_per_domain = LOCKED_EVAL_CASES_PER_DOMAIN if is_locked else plan.dev_eval_cases_per_domain
        grounded_cases = LOCKED_GROUNDED_EVAL_CASES if is_locked else cases_per_domain
        pub_examples = (
            (0 if is_locked else DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES)
            if plan.eval_public_examples is None
            else plan.eval_public_examples
        )
        idx_rel = eval_baseline_cache_index_relpath(
            baseline_sha256=baseline_sha256,
            eval_panel=eval_panel,
            eval_stage=eval_stage,
            cases_per_domain=cases_per_domain,
            grounded_cases=grounded_cases,
            eval_max_new_tokens=plan.eval_max_new_tokens,
            max_seq_len=plan.max_seq_len,
            seed=plan.seed,
            public_eval_max_examples=pub_examples,
        )
        idx_raw = probe.read_json(idx_rel)
        if (
            isinstance(idx_raw, dict)
            and not bool(idx_raw.get("truncated_by_deadline"))
            and str(idx_raw.get("baseline_sha256") or "") == baseline_sha256
        ):
            cache_key = str(idx_raw.get("cache_key") or "")
            if cache_key:
                cached = probe.read_json(f"posttrain/eval_cache/{cache_key}.json") is not None
    if cache is not None:
        cache[key] = cached
    return cached


def _expected_stage_input_sha(
    stage: str,
    plan: PostTrainSpec,
    *,
    release_manifest_sha256: str | None = None,
) -> str | None:
    if stage in {"sft", "pref"}:
        return release_manifest_sha256 or None
    if stage == "rl":
        from aro.train.posttrain_worker import RL_RECIPE_VERSION  # noqa: PLC0415

        return f"rl_{RL_RECIPE_VERSION}_seed:{plan.seed}:H:{plan.rl_max_new_tokens}"
    return None


def _extract_resume_snapshot_cursor(
    meta: dict[str, object] | None,
) -> tuple[str | None, int, int]:
    """Extract `(stage, step, data_cursor)` from already-loaded checkpoint metadata."""
    if not meta or not isinstance(meta.get("snapshot"), dict):
        return None, 0, 0
    snap = cast("dict[str, object]", meta["snapshot"])
    return (
        str(snap.get("stage") or ""),
        int(str(snap.get("step", 0))),
        int(str(snap.get("data_cursor", snap.get("step", 0)))),
    )


def _load_extension_resume_meta(
    extension_resume: str | None,
    probe: VolumeProbe,
) -> tuple[dict[str, object] | None, int | None]:
    if not extension_resume:
        return None, None
    meta = probe.read_checkpoint_meta(extension_resume)
    if not meta:
        return None, None
    tc = cast("dict[str, object] | None", meta.get("training_config"))
    step = None if meta.get("step") is None else int(str(meta["step"]))
    return (tc if isinstance(tc, dict) else None), step


def _recover_completed_boundary_checkpoint(  # noqa: PLR0912, PLR0913, PLR0914
    stage: str,
    resume_cursor: str,
    *,
    expected_lineage_sha: str,
    expected_parent_sha: str | None,
    expected_input_sha: str | None,
    expected_steps: int | None = None,
    min_scored_tokens: int | None = None,
    probe: VolumeProbe,
    initial_resume_meta: dict[str, object] | None = None,
) -> tuple[str, str]:
    """Recover and validate the committed inference checkpoint at a completed stage boundary."""
    meta = initial_resume_meta if initial_resume_meta is not None else probe.read_checkpoint_meta(resume_cursor)
    if not meta or not isinstance(meta.get("snapshot"), dict):
        raise ValueError(f"Completed boundary resume missing readable snapshot metadata at {resume_cursor}")
    actual_resume_sha = str(meta.get("sha256") or "") or (probe.file_sha256(resume_cursor) or "")
    meta_resume_sha = str(meta.get("resume_sha256") or "")
    if not meta_resume_sha or not actual_resume_sha or meta_resume_sha != actual_resume_sha:
        raise ValueError(
            f"Completed boundary recovery requires verified resume_sha256 at {resume_cursor}"
        )
    snap = cast("dict[str, object]", meta["snapshot"])
    snap_stage = str(snap.get("stage") or "")
    if snap_stage != stage:
        raise ValueError(f"Completed boundary stage {snap_stage!r} != expected {stage!r}")
    snap_lin = str(snap.get("lineage_sha256") or "")
    if not snap_lin or snap_lin != expected_lineage_sha:
        raise ValueError(f"Completed boundary lineage {snap_lin[:12]!r} != phase {expected_lineage_sha[:12]!r}")
    snap_parent = str(snap.get("parent_sha256") or "")
    if expected_parent_sha is not None and snap_parent != expected_parent_sha:
        raise ValueError(
            f"Completed boundary parent_sha256 {snap_parent[:12]!r} != expected {expected_parent_sha[:12]!r}"
        )
    snap_input = str(snap.get("input_sha256") or "")
    if expected_input_sha is not None and snap_input != expected_input_sha:
        raise ValueError(
            f"Completed boundary input_sha256 {snap_input[:12]!r} != expected {expected_input_sha[:12]!r}"
        )
    snap_step = int(str(snap.get("step", 0)))
    if expected_steps is not None:
        done_units = int(str(snap.get("data_cursor", snap_step))) if stage == "rl" else snap_step
        if done_units != expected_steps:
            raise ValueError(
                f"Completed boundary {stage} progress {done_units} != expected {expected_steps}"
            )
    if min_scored_tokens is not None:
        snap_scored = snap.get("scored_tokens")
        if snap_scored is None:
            raise ValueError(
                f"Completed boundary missing realized scored_tokens at {resume_cursor} (required >= {min_scored_tokens})"
            )
        realized_scored = int(str(snap_scored))
        if realized_scored < min_scored_tokens:
            raise ValueError(
                f"Completed boundary undertrained scored-token target: realized={realized_scored} < requested={min_scored_tokens}"
            )
    expected_infer_name = f"checkpoint_step_{snap_step:06d}.pt"
    meta_infer_name = str(meta.get("infer_checkpoint") or "")
    if meta_infer_name and Path(meta_infer_name).name != expected_infer_name:
        raise ValueError(
            f"Completed boundary infer_checkpoint {meta_infer_name!r} != expected {expected_infer_name!r}"
        )
    infer_path = str(Path(resume_cursor).with_name(expected_infer_name))
    infer_sha = probe.file_sha256(infer_path)
    if not infer_sha:
        raise ValueError(f"Completed boundary inference checkpoint missing at {infer_path}")
    expected_infer_sha = str(meta.get("infer_sha256") or "")
    if not expected_infer_sha:
        raise ValueError(f"Completed boundary recovery requires verified infer_sha256 at {resume_cursor}")
    if infer_sha != expected_infer_sha:
        raise ValueError(
            f"Completed boundary inference SHA {infer_sha[:12]} != sidecar {expected_infer_sha[:12]}"
        )
    return infer_path, infer_sha


def _compute_segment_timeout_and_liability(  # noqa: PLR0913
    *,
    seg_est_usd: float,
    avail_usd: float,
    downstream_reserved_usd: float,
    gpu: str,
    world_size: int,
    sandbox_allowance_usd: float = 0.0,
    seg_multiplier: float = 2.00,
) -> tuple[int, float]:
    """Derive a segment-scoped timeout and exact maximum authorized liability strictly <= avail_usd - downstream_reserved_usd."""
    headroom_after_downstream = max(0.0, avail_usd - downstream_reserved_usd)
    rate_per_s = (gpu_hourly_rate_usd(gpu) * world_size) / 3600.0
    preferred_floor_usd = (300 + DEFAULT_SHUTDOWN_MARGIN_SECONDS) * rate_per_s + sandbox_allowance_usd
    target_alloc = max(
        preferred_floor_usd,
        seg_est_usd * seg_multiplier + DEFAULT_SHUTDOWN_MARGIN_SECONDS * rate_per_s + sandbox_allowance_usd,
    )
    seg_alloc = min(headroom_after_downstream, target_alloc)
    timeout_s = affordable_timeout_seconds(
        seg_alloc,
        gpu,
        world_size,
        shutdown_margin_s=DEFAULT_SHUTDOWN_MARGIN_SECONDS,
        max_timeout_s=SEGMENT_TIMEOUT_SECONDS,
        sandbox_allowance_usd=sandbox_allowance_usd,
    )
    if timeout_s < MIN_SEGMENT_TIMEOUT_SECONDS:
        return 0, 0.0
    liability = segment_authorized_liability_usd(
        timeout_s,
        gpu,
        world_size,
        shutdown_margin_s=DEFAULT_SHUTDOWN_MARGIN_SECONDS,
        sandbox_allowance_usd=sandbox_allowance_usd,
    )
    if liability > headroom_after_downstream + 1e-6:
        return 0, 0.0
    return timeout_s, liability


def _downstream_costs(  # noqa: PLR0913
    plan: PostTrainSpec,
    rates: ThroughputRates | None,
    downstream_jobs: Sequence[ScheduledJob],
    phase: BudgetPhase,
    *,
    eval_baseline_cached: bool = False,
    stage_remaining_fractions: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Return `(total_downstream_usd, same_phase_downstream_usd)` for remaining scheduled jobs."""
    if not downstream_jobs:
        return 0.0, 0.0
    est = estimate(
        plan,
        rates,
        jobs=downstream_jobs,
        include_cpu_build=False,
        stage_remaining_fractions=stage_remaining_fractions,
        eval_baseline_cached=eval_baseline_cached,
    )
    return est.expected_compute_usd, est.phase_usd.get(phase, 0.0)


def _bound_segment_budget(  # noqa: PLR0913
    stage: str,
    plan: PostTrainSpec,
    ledger: BudgetLedger,
    *,
    seg_est_usd: float,
    rem_stage_est_usd: float,
    rem_after_seg_stage_usd: float,
    downstream_all_usd: float,
    downstream_same_phase_usd: float,
    gpu: str,
    world_size: int,
    sandbox_allowance_usd: float = 0.0,
    label: str | None = None,
) -> tuple[int, float, str | None]:
    """Check both phase and campaign ceilings and bound segment timeout & liability by the tighter limit."""
    phase = normalize_budget_phase(stage)
    halt_tag = stage if label is None else label
    phase_cap = plan.phase_budgets.for_phase(phase)
    avail_phase: float | None = None
    if phase_cap is not None:
        p_used = ledger.phase_spent(phase) + ledger.phase_running(phase)
        if p_used + 1.20 * (rem_stage_est_usd + downstream_same_phase_usd) > phase_cap:
            return 0, 0.0, f"phase_budget_exhausted_before_{halt_tag}"
        avail_phase = phase_cap - p_used

    c_used = ledger.total_committed_usd + ledger.running_usd
    if c_used + 1.20 * (rem_stage_est_usd + downstream_all_usd) > plan.budget_ceiling_usd:
        return 0, 0.0, f"budget_exhausted_before_{halt_tag}"
    avail_camp = plan.budget_ceiling_usd - c_used

    seg_mult = 3.50 if stage == "eval" else 2.00
    t_camp, liab_camp = _compute_segment_timeout_and_liability(
        seg_est_usd=seg_est_usd,
        avail_usd=avail_camp,
        downstream_reserved_usd=1.20 * (rem_after_seg_stage_usd + downstream_all_usd),
        gpu=gpu,
        world_size=world_size,
        sandbox_allowance_usd=sandbox_allowance_usd,
        seg_multiplier=seg_mult,
    )
    if avail_phase is not None:
        t_phase, liab_phase = _compute_segment_timeout_and_liability(
            seg_est_usd=seg_est_usd,
            avail_usd=avail_phase,
            downstream_reserved_usd=1.20 * (rem_after_seg_stage_usd + downstream_same_phase_usd),
            gpu=gpu,
            world_size=world_size,
            sandbox_allowance_usd=sandbox_allowance_usd,
            seg_multiplier=seg_mult,
        )
        timeout_s, liability = (t_phase, liab_phase) if t_phase < t_camp else (t_camp, liab_camp)
    else:
        timeout_s, liability = t_camp, liab_camp

    if timeout_s < MIN_SEGMENT_TIMEOUT_SECONDS:
        return 0, 0.0, f"budget_insufficient_for_{stage}_timeout"
    return timeout_s, liability, None


def _run_bounded_stage(  # noqa: PLR0911, PLR0913, PLR0914, PLR0915
    stage: str,
    plan: PostTrainSpec,
    *,
    exec_impl: StageExecutor,
    parent_path: str,
    parent_sha256: str | None,
    attempt_dir: str,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    initial_resume: str | None,
    probe: VolumeProbe,
    initial_done: int = 0,
    downstream_jobs: Sequence[ScheduledJob] = (),
    rates: ThroughputRates | None = None,
    eval_stage: str | None = None,
    eval_panel_override: str | None = None,
    baseline_path: str | None = None,
    baseline_sha256: str | None = None,
    volume_ledger_relpath: str | None = None,
    downstream_eval_cached: bool = False,
    downstream_remaining_fracs: dict[str, float] | None = None,
    initial_resume_meta: dict[str, object] | None = None,
    release_manifest_sha256: str | None = None,
    eval_cache_memo: dict[tuple[str | None, EvalPanelKind, str], bool] | None = None,
) -> tuple[dict[str, object], BudgetLedger, str | None]:
    """Execute a stage in bounded segments, enforcing both per-phase and campaign ceilings."""
    phase = normalize_budget_phase(stage)
    target, seg_cap = _stage_target_and_cap(stage, plan)
    if stage == "eval":
        eff_eval_panel: EvalPanelKind | None = cast("EvalPanelKind", eval_panel_override or plan.eval_panel)
        eval_cached = _is_eval_baseline_cached(
            plan,
            probe,
            baseline_sha256=baseline_sha256,
            eval_panel=eff_eval_panel,
            eval_stage=eval_stage or "sft",
            cache=eval_cache_memo,
        )
    else:
        eff_eval_panel = None
        eval_cached = False
    est_job_kind = cast(
        "ScheduledJobKind",
        "eval_locked" if (stage == "eval" and eff_eval_panel == "locked") else stage,
    )
    stage_est = estimate(
        plan,
        rates,
        jobs=(ScheduledJob(est_job_kind, phase),),
        include_cpu_build=False,
        eval_baseline_cached=eval_cached,
    )
    stage_est_usd = stage_est.expected_compute_usd
    downstream_all_usd, downstream_phase_usd = _downstream_costs(
        plan,
        rates,
        downstream_jobs,
        phase,
        eval_baseline_cached=downstream_eval_cached,
        stage_remaining_fractions=downstream_remaining_fracs,
    )
    done = initial_done
    resume_cursor = initial_resume
    total_spend = 0.0
    last_res: dict[str, object] = {}

    eff_gpu = single_gpu_spec(plan.gpu) if stage == "eval" else plan.gpu
    eff_world = 1 if stage == "eval" else plan.world_size

    if stage in {"calibrate", "eval"}:
        eval_sandbox = (
            (LOCKED_EVAL_SANDBOX_USD if eff_eval_panel == "locked" else DEV_EVAL_SANDBOX_USD)
            if stage == "eval"
            else stage_est.cpu_sandbox.usd
        )
        timeout_s, liability, halt_reason = _bound_segment_budget(
            stage,
            plan,
            ledger,
            seg_est_usd=stage_est_usd,
            rem_stage_est_usd=stage_est_usd,
            rem_after_seg_stage_usd=0.0,
            downstream_all_usd=downstream_all_usd,
            downstream_same_phase_usd=downstream_phase_usd,
            gpu=eff_gpu,
            world_size=eff_world,
            sandbox_allowance_usd=eval_sandbox,
        )
        if halt_reason is not None:
            return last_res, ledger, halt_reason
        stop_dl = max(30, timeout_s - WORKER_STOP_HEADROOM_SECONDS)
        ledger = ledger.add_running(phase, liability)
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=volume_ledger_relpath)
        t_call = time.monotonic()
        last_res = exec_impl.run_posttrain_segment(
            stage,
            plan,
            parent_path=parent_path,
            parent_sha256=parent_sha256,
            attempt_dir=attempt_dir,
            eval_stage=eval_stage,
            eval_panel_override=eval_panel_override,
            baseline_path=baseline_path,
            baseline_sha256=baseline_sha256,
            timeout_s=timeout_s,
            stop_deadline_s=stop_dl,
            checkpoint_interval_s=CHECKPOINT_INTERVAL_SECONDS,
        )
        wall_s = time.monotonic() - t_call
        seg_spend = _result_spend_usd(last_res, plan, stage=stage, wall_elapsed_s=wall_s)
        ledger = ledger.commit_spend(phase, seg_spend, release_running=liability)
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=volume_ledger_relpath)
        if last_res.get("stopped_early_reason") is not None:
            return last_res, ledger, str(last_res["stopped_early_reason"])
        return last_res, ledger, None

    if done >= target and resume_cursor is not None:
        min_scored = plan.sft_scored_tokens if stage == "sft" else None
        rec_ckpt, rec_sha = _recover_completed_boundary_checkpoint(
            stage,
            resume_cursor,
            expected_lineage_sha=plan.phase_canonical_sha256(stage, effective_parent_sha=parent_sha256),
            expected_parent_sha=parent_sha256,
            expected_input_sha=_expected_stage_input_sha(
                stage, plan, release_manifest_sha256=release_manifest_sha256
            ),
            expected_steps=target,
            min_scored_tokens=min_scored,
            probe=probe,
            initial_resume_meta=initial_resume_meta,
        )
        return (
            {
                "stage": stage,
                "checkpoint": rec_ckpt,
                "checkpoint_sha256": rec_sha,
                "last_boundary_path": resume_cursor,
                "recovered_completed_boundary": True,
                "spend_usd": 0.0,
            },
            ledger,
            None,
        )

    observed_usd_per_unit = stage_est_usd / float(max(1, target))
    rl_sandbox_total = stage_est.cpu_sandbox.usd if stage == "rl" else 0.0
    while done < target:
        seg_end = min(target, done + seg_cap)
        seg_units = max(1, seg_end - done)
        rem_units = max(1, target - done)
        seg_est = observed_usd_per_unit * float(seg_units)
        seg_sandbox = rl_sandbox_total * (float(seg_units) / float(max(1, target)))
        rem_stage_est = observed_usd_per_unit * float(rem_units)
        rem_after_seg = observed_usd_per_unit * float(max(0, rem_units - seg_units))
        timeout_s, liability, halt_reason = _bound_segment_budget(
            stage,
            plan,
            ledger,
            seg_est_usd=seg_est,
            rem_stage_est_usd=rem_stage_est,
            rem_after_seg_stage_usd=rem_after_seg,
            downstream_all_usd=downstream_all_usd,
            downstream_same_phase_usd=downstream_phase_usd,
            gpu=eff_gpu,
            world_size=eff_world,
            sandbox_allowance_usd=seg_sandbox,
            label=f"{stage}_seg_{seg_end}",
        )
        if halt_reason is not None:
            last_res["spend_usd"] = round(total_spend, 4)
            return last_res, ledger, halt_reason
        stop_dl = max(30, timeout_s - WORKER_STOP_HEADROOM_SECONDS)
        ledger = ledger.add_running(phase, liability)
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=volume_ledger_relpath)
        t_call = time.monotonic()
        last_res = exec_impl.run_posttrain_segment(
            stage,
            plan,
            parent_path=parent_path,
            parent_sha256=parent_sha256,
            attempt_dir=attempt_dir,
            segment_end=seg_end,
            resume_from=resume_cursor,
            timeout_s=timeout_s,
            stop_deadline_s=stop_dl,
            checkpoint_interval_s=CHECKPOINT_INTERVAL_SECONDS,
        )
        wall_s = time.monotonic() - t_call
        seg_spend = _result_spend_usd(last_res, plan, stage=stage, wall_elapsed_s=wall_s)
        total_spend += seg_spend
        ledger = ledger.commit_spend(phase, seg_spend, release_running=liability)
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=volume_ledger_relpath)

        default_steps = seg_end * 2 if stage == "rl" else seg_end
        steps_now = int(str(last_res.get("steps_completed", default_steps)))
        new_done = steps_now // 2 if stage == "rl" else steps_now
        actual_units = max(1, new_done - done)
        observed_usd_per_unit = max(observed_usd_per_unit, seg_spend / float(actual_units))

        stopped_early = last_res.get("stopped_early_reason")
        if stopped_early is not None:
            if (
                str(stopped_early) == "wall_clock_deadline_reached"
                and last_res.get("last_boundary_path") is not None
                and new_done > done
            ):
                done = new_done
                resume_cursor = str(last_res["last_boundary_path"])
                continue
            last_res["spend_usd"] = round(total_spend, 4)
            return last_res, ledger, str(stopped_early)
        if new_done <= done:
            last_res["spend_usd"] = round(total_spend, 4)
            return last_res, ledger, f"no_progress_in_{stage}_seg_{seg_end}"
        done = new_done
        if last_res.get("last_boundary_path") is not None:
            resume_cursor = str(last_res["last_boundary_path"])
    last_res["spend_usd"] = round(total_spend, 4)
    return last_res, ledger, None


@dataclass(slots=True)
class _CampaignPointers:
    active_parent: str
    active_parent_sha: str | None
    candidate_checkpoint: str | None = None
    candidate_checkpoint_sha256: str | None = None
    locked_baseline: str | None = None
    locked_baseline_sha: str | None = None
    pending_locked_eval: dict[str, object] | None = None
    locked_verdict: str | None = None


def _run_long_extension_branch(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    plan: PostTrainSpec,
    *,
    ext_spec: ScalingJobSpec,
    ext_step: int | None,
    attempt_id: str,
    downstream_after_train: Sequence[ScheduledJob],
    exec_impl: StageExecutor,
    probe: VolumeProbe,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    vol_ledger_rel: str | None,
    cal_rates: ThroughputRates | None,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    stage_verdicts: dict[str, str],
    campaign_state: dict[str, object],
    stage_outputs: dict[str, object],
    persist_campaign: bool,
    manifest_rel: str,
    run_eval_panel: EvalPanelKind | None,
    baseline_path: str | None = None,
    baseline_sha256: str | None = None,
    downstream_eval_cached: bool = False,
    downstream_remaining_fracs: dict[str, float] | None = None,
    eval_cache_memo: dict[tuple[str | None, EvalPanelKind, str], bool] | None = None,
) -> tuple[BudgetLedger, str | None]:
    """Execute dynamic multi-segment `long_extension` and optional promotion gate."""
    ext_payload = ext_spec.to_payload()
    ext_segments: list[dict[str, object]] = []
    ext_ckpt: str | None = None
    ext_ckpt_sha: str | None = None

    ext_start_step = ext_spec.expected_parent_step or 0
    ext_total_steps = max(1, ext_spec.target_steps - ext_start_step)
    ext_seg_steps = max(1, min(ext_spec.segment_steps, ext_total_steps))
    ext_done_steps = (
        min(ext_total_steps, ext_step - ext_start_step)
        if (ext_step is not None and ext_step > ext_start_step)
        else 0
    )

    ext_est_total = estimate(
        plan,
        cal_rates,
        jobs=(ScheduledJob("long_extension", "long_extension"),),
        include_cpu_build=False,
    ).expected_compute_usd
    observed_usd_per_step = ext_est_total / float(ext_total_steps)
    ds_all_usd, ds_phase_usd = _downstream_costs(
        plan,
        cal_rates,
        downstream_after_train,
        "long_extension",
        eval_baseline_cached=downstream_eval_cached,
        stage_remaining_fractions=downstream_remaining_fracs,
    )

    seg_idx = 0
    while ext_done_steps < ext_total_steps:
        rem_steps = max(1, ext_total_steps - ext_done_steps)
        seg_steps = min(ext_seg_steps, rem_steps)
        seg_est = observed_usd_per_step * float(seg_steps)
        rem_ext_est = observed_usd_per_step * float(rem_steps)
        rem_after_seg = observed_usd_per_step * float(max(0, rem_steps - seg_steps))
        timeout_s, liability, halt_reason = _bound_segment_budget(
            "long_extension",
            plan,
            ledger,
            seg_est_usd=seg_est,
            rem_stage_est_usd=rem_ext_est,
            rem_after_seg_stage_usd=rem_after_seg,
            downstream_all_usd=ds_all_usd,
            downstream_same_phase_usd=ds_phase_usd,
            gpu=plan.gpu,
            world_size=plan.world_size,
            label=f"long_extension_seg_{seg_idx}",
        )
        if halt_reason is not None:
            return ledger, halt_reason
        if seg_idx > 0:
            ext_payload["reset_data_cursor"] = False
        ledger = ledger.add_running("long_extension", liability)
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=vol_ledger_rel)
        t_ext = time.monotonic()
        ext_res = exec_impl.run_long_extension_segment(ext_payload, plan, timeout_s=timeout_s)
        ext_segments.append(ext_res)
        ext_spend = _result_spend_usd(
            ext_res, plan, stage="long_extension", wall_elapsed_s=time.monotonic() - t_ext
        )
        ledger = ledger.commit_spend("long_extension", ext_spend, release_running=liability)
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=vol_ledger_rel)
        if bool(ext_res.get("completed", False)):
            milestones = cast("list[object]", ext_res.get("saved_milestones") or [])
            ext_ckpt = (
                str(ext_res["final_checkpoint_path"])
                if ext_res.get("final_checkpoint_path")
                else (str(milestones[-1]) if milestones else None)
            )
            raw_sha = ext_res.get("final_checkpoint_sha256")
            ext_ckpt_sha = None if not raw_sha else str(raw_sha)
            break
        next_resume = ext_res.get("resume_checkpoint_path")
        if not next_resume:
            break
        raw_end = ext_res.get("end_step")
        if raw_end is not None:
            end_step_val = int(str(raw_end))
            if end_step_val >= ext_start_step:
                new_done = end_step_val - ext_start_step
                if new_done <= ext_done_steps:
                    break
                observed_usd_per_step = max(
                    observed_usd_per_step, ext_spend / float(max(1, new_done - ext_done_steps))
                )
                ext_done_steps = new_done
            else:
                if end_step_val <= ext_done_steps:
                    break
                ext_done_steps = end_step_val
        else:
            ext_done_steps = min(ext_total_steps, ext_done_steps + seg_steps)
        ext_payload["resume_from"] = str(next_resume)
        seg_idx += 1

    stage_outputs["long_extension"] = ext_segments[-1] if ext_segments else {}
    if not ext_ckpt:
        return ledger, "long_extension_not_completed"
    ptrs.candidate_checkpoint = ext_ckpt
    ptrs.candidate_checkpoint_sha256 = ext_ckpt_sha
    campaign_state["candidate_checkpoint"] = ext_ckpt
    campaign_state["candidate_checkpoint_sha256"] = ext_ckpt_sha
    if run_eval_panel is None:
        if persist_campaign:
            probe.write_json(manifest_rel, campaign_state)
        return ledger, None

    ext_eval_base = baseline_path if (plan.stage != "all" and baseline_path is not None) else ptrs.active_parent
    ext_eval_base_sha = (
        baseline_sha256 if (plan.stage != "all" and baseline_path is not None) else ptrs.active_parent_sha
    )
    return _run_stage_promotion_eval(
        "long_extension",
        ext_ckpt,
        ext_ckpt_sha,
        eval_panel=run_eval_panel,
        eval_base=ext_eval_base,
        eval_base_sha=ext_eval_base_sha,
        plan=plan,
        attempt_id=attempt_id,
        downstream_jobs=downstream_after_train[1:] if downstream_after_train else (),
        exec_impl=exec_impl,
        probe=probe,
        ledger=ledger,
        ledger_path=ledger_path,
        vol_ledger_rel=vol_ledger_rel,
        cal_rates=cal_rates,
        ptrs=ptrs,
        completed_stages=completed_stages,
        stage_verdicts=stage_verdicts,
        campaign_state=campaign_state,
        stage_outputs=stage_outputs,
        persist_campaign=persist_campaign,
        manifest_rel=manifest_rel,
        persist_pending=True,
        downstream_eval_cached=downstream_eval_cached,
        downstream_remaining_fracs=downstream_remaining_fracs,
        eval_cache_memo=eval_cache_memo,
    )


def _record_dev_eval_verdict(  # noqa: PLR0913
    stage: str,
    cand_ckpt: str,
    cand_sha: str | None,
    *,
    promoted: bool,
    plan: PostTrainSpec,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    stage_verdicts: dict[str, str],
    campaign_state: dict[str, object],
) -> None:
    """Apply a dev promotion verdict and update campaign pointers/state without promoting unverified locked releases."""
    stage_verdicts[stage] = "promoted" if promoted else "rejected"
    if promoted:
        prev_parent = ptrs.active_parent
        prev_parent_sha = ptrs.active_parent_sha
        ptrs.active_parent = cand_ckpt
        ptrs.active_parent_sha = cand_sha or ptrs.active_parent_sha
        if plan.stage == "all" and plan.eval_panel == "locked" and stage in {"sft", "pref", "rl"}:
            ptrs.locked_baseline = prev_parent
            ptrs.locked_baseline_sha = prev_parent_sha
            ptrs.pending_locked_eval = {
                "stage": stage,
                "candidate": ptrs.active_parent,
                "candidate_sha256": ptrs.active_parent_sha,
                "baseline": prev_parent,
                "baseline_sha256": prev_parent_sha,
            }
            ptrs.locked_verdict = None
    if promoted or stage not in {"long_extension", "sft"}:
        completed_stages.add(stage)
    hold_for_locked = plan.stage == "all" and plan.eval_panel == "locked" and ptrs.pending_locked_eval is not None
    campaign_state["accepted_parent"] = ptrs.locked_baseline if hold_for_locked else ptrs.active_parent
    campaign_state["accepted_parent_sha256"] = ptrs.locked_baseline_sha if hold_for_locked else ptrs.active_parent_sha
    campaign_state["dev_parent"] = ptrs.active_parent
    campaign_state["dev_parent_sha256"] = ptrs.active_parent_sha
    campaign_state["candidate_checkpoint"] = ptrs.candidate_checkpoint
    campaign_state["candidate_checkpoint_sha256"] = ptrs.candidate_checkpoint_sha256
    campaign_state["completed_stages"] = sorted(completed_stages)
    campaign_state["stage_verdicts"] = dict(stage_verdicts)
    campaign_state["pending_eval"] = None
    campaign_state["pending_locked_eval"] = ptrs.pending_locked_eval
    campaign_state["locked_baseline"] = ptrs.locked_baseline
    campaign_state["locked_baseline_sha256"] = ptrs.locked_baseline_sha
    campaign_state["locked_verdict"] = ptrs.locked_verdict


def _run_stage_promotion_eval(  # noqa: PLR0913
    stage: str,
    cand_ckpt: str,
    cand_sha: str | None,
    *,
    eval_panel: str,
    eval_base: str | None,
    eval_base_sha: str | None,
    plan: PostTrainSpec,
    attempt_id: str,
    downstream_jobs: Sequence[ScheduledJob],
    exec_impl: StageExecutor,
    probe: VolumeProbe,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    vol_ledger_rel: str | None,
    cal_rates: ThroughputRates | None,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    stage_verdicts: dict[str, str],
    campaign_state: dict[str, object],
    stage_outputs: dict[str, object],
    persist_campaign: bool,
    manifest_rel: str,
    persist_pending: bool = True,
    downstream_eval_cached: bool = False,
    downstream_remaining_fracs: dict[str, float] | None = None,
    eval_cache_memo: dict[tuple[str | None, EvalPanelKind, str], bool] | None = None,
) -> tuple[BudgetLedger, str | None]:
    """Run a stage promotion eval, record its verdict, persist campaign state, and enforce promotion gates."""
    if persist_pending:
        campaign_state["pending_eval"] = {
            "stage": stage,
            "candidate": cand_ckpt,
            "candidate_sha256": cand_sha,
            "baseline": eval_base,
            "baseline_sha256": eval_base_sha,
            "eval_panel": eval_panel,
        }
        if persist_campaign:
            probe.write_json(manifest_rel, campaign_state)
    eval_out, ledger, eval_halt = _run_bounded_stage(
        "eval",
        plan,
        exec_impl=exec_impl,
        parent_path=cand_ckpt,
        parent_sha256=cand_sha,
        attempt_dir=f"posttrain/{attempt_id}/eval_{stage}",
        ledger=ledger,
        ledger_path=ledger_path,
        initial_resume=None,
        probe=probe,
        downstream_jobs=downstream_jobs,
        rates=cal_rates,
        eval_stage=stage,
        eval_panel_override=eval_panel,
        baseline_path=eval_base,
        baseline_sha256=eval_base_sha,
        volume_ledger_relpath=vol_ledger_rel,
        downstream_eval_cached=downstream_eval_cached,
        downstream_remaining_fracs=downstream_remaining_fracs,
        eval_cache_memo=eval_cache_memo,
    )
    stage_outputs[f"eval_{stage}"] = eval_out
    if eval_halt is not None:
        return ledger, eval_halt
    promoted = bool(eval_out.get("promoted", False))
    eff_sha = str(eval_out["checkpoint_sha256"]) if eval_out.get("checkpoint_sha256") else cand_sha
    _record_dev_eval_verdict(
        stage,
        cand_ckpt,
        eff_sha,
        promoted=promoted,
        plan=plan,
        ptrs=ptrs,
        completed_stages=completed_stages,
        stage_verdicts=stage_verdicts,
        campaign_state=campaign_state,
    )
    if persist_campaign:
        probe.write_json(manifest_rel, campaign_state)
    if stage in {"long_extension", "sft"} and not promoted and plan.stage == "all":
        return ledger, f"{stage}_not_promoted"
    return ledger, None


def _run_pending_dev_eval(  # noqa: PLR0913
    pending_eval_info: dict[str, object],
    plan: PostTrainSpec,
    *,
    attempt_id: str,
    downstream_jobs: Sequence[ScheduledJob],
    exec_impl: StageExecutor,
    probe: VolumeProbe,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    vol_ledger_rel: str | None,
    cal_rates: ThroughputRates | None,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    stage_verdicts: dict[str, str],
    campaign_state: dict[str, object],
    stage_outputs: dict[str, object],
    persist_campaign: bool,
    manifest_rel: str,
    baseline_path: str | None = None,
    baseline_sha256: str | None = None,
    downstream_eval_cached: bool = False,
    downstream_remaining_fracs: dict[str, float] | None = None,
    eval_cache_memo: dict[tuple[str | None, EvalPanelKind, str], bool] | None = None,
) -> tuple[BudgetLedger, str | None]:
    """Resume an interrupted pending promotion evaluation before starting new training."""
    p_stage = str(pending_eval_info["stage"])
    p_cand = str(pending_eval_info["candidate"])
    p_sha = None if not pending_eval_info.get("candidate_sha256") else str(pending_eval_info["candidate_sha256"])
    p_panel = str(pending_eval_info.get("eval_panel", "dev"))
    p_base = None if not pending_eval_info.get("baseline") else str(pending_eval_info["baseline"])
    p_base_sha = (
        None if not pending_eval_info.get("baseline_sha256") else str(pending_eval_info["baseline_sha256"])
    )
    ptrs.candidate_checkpoint = p_cand
    ptrs.candidate_checkpoint_sha256 = p_sha
    if p_base is not None:
        eval_base = p_base
        eval_base_sha = p_base_sha
    else:
        eval_base = baseline_path if (plan.stage != "all" and baseline_path is not None) else ptrs.active_parent
        eval_base_sha = (
            baseline_sha256 if (plan.stage != "all" and baseline_path is not None) else ptrs.active_parent_sha
        )
    return _run_stage_promotion_eval(
        p_stage,
        p_cand,
        p_sha,
        eval_panel=p_panel,
        eval_base=eval_base,
        eval_base_sha=eval_base_sha,
        plan=plan,
        attempt_id=attempt_id,
        downstream_jobs=downstream_jobs,
        exec_impl=exec_impl,
        probe=probe,
        ledger=ledger,
        ledger_path=ledger_path,
        vol_ledger_rel=vol_ledger_rel,
        cal_rates=cal_rates,
        ptrs=ptrs,
        completed_stages=completed_stages,
        stage_verdicts=stage_verdicts,
        campaign_state=campaign_state,
        stage_outputs=stage_outputs,
        persist_campaign=persist_campaign,
        manifest_rel=manifest_rel,
        persist_pending=False,
        downstream_eval_cached=downstream_eval_cached,
        downstream_remaining_fracs=downstream_remaining_fracs,
        eval_cache_memo=eval_cache_memo,
    )


def _run_final_locked_eval(  # noqa: PLR0913
    plan: PostTrainSpec,
    pending: dict[str, object],
    *,
    attempt_id: str,
    exec_impl: StageExecutor,
    probe: VolumeProbe,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    vol_ledger_rel: str | None,
    cal_rates: ThroughputRates | None,
    ptrs: _CampaignPointers,
    campaign_state: dict[str, object],
    stage_outputs: dict[str, object],
    persist_campaign: bool,
    manifest_rel: str,
    eval_cache_memo: dict[tuple[str | None, EvalPanelKind, str], bool] | None = None,
) -> tuple[BudgetLedger, str | None]:
    """Execute the durable final locked release comparison and persist promote/revert verdict."""
    l_stage = str(pending["stage"])
    l_cand = str(pending["candidate"])
    l_cand_sha = None if not pending.get("candidate_sha256") else str(pending["candidate_sha256"])
    l_base = str(pending["baseline"])
    l_base_sha = None if not pending.get("baseline_sha256") else str(pending["baseline_sha256"])
    locked_out, ledger, locked_halt = _run_bounded_stage(
        "eval",
        plan,
        exec_impl=exec_impl,
        parent_path=l_cand,
        parent_sha256=l_cand_sha,
        attempt_dir=f"posttrain/{attempt_id}/eval_locked_{l_stage}",
        ledger=ledger,
        ledger_path=ledger_path,
        initial_resume=None,
        probe=probe,
        downstream_jobs=(),
        rates=cal_rates,
        eval_stage=l_stage,
        eval_panel_override="locked",
        baseline_path=l_base,
        baseline_sha256=l_base_sha,
        volume_ledger_relpath=vol_ledger_rel,
        eval_cache_memo=eval_cache_memo,
    )
    stage_outputs["eval_locked"] = locked_out
    if locked_halt is not None or not bool(locked_out.get("promoted", False)):
        ptrs.active_parent = l_base
        ptrs.active_parent_sha = l_base_sha
        campaign_state["accepted_parent"] = ptrs.active_parent
        campaign_state["accepted_parent_sha256"] = ptrs.active_parent_sha
        campaign_state["dev_parent"] = ptrs.active_parent
        campaign_state["dev_parent_sha256"] = ptrs.active_parent_sha
        if locked_halt is None:
            campaign_state["pending_locked_eval"] = None
            campaign_state["locked_verdict"] = "rejected"
        if persist_campaign:
            probe.write_json(manifest_rel, campaign_state)
        return ledger, locked_halt or "locked_release_not_promoted"
    ptrs.active_parent = l_cand
    ptrs.active_parent_sha = l_cand_sha or ptrs.active_parent_sha
    campaign_state["accepted_parent"] = ptrs.active_parent
    campaign_state["accepted_parent_sha256"] = ptrs.active_parent_sha
    campaign_state["dev_parent"] = ptrs.active_parent
    campaign_state["dev_parent_sha256"] = ptrs.active_parent_sha
    campaign_state["pending_locked_eval"] = None
    campaign_state["locked_verdict"] = "promoted"
    if persist_campaign:
        probe.write_json(manifest_rel, campaign_state)
    return ledger, None


def _build_remaining_jobs(  # noqa: PLR0912, PLR0913
    plan: PostTrainSpec,
    *,
    completed_stages: set[str],
    stage_verdicts: dict[str, str],
    pending_eval_info: dict[str, object] | None,
    pending_locked_eval: dict[str, object] | None,
    locked_verdict: str | None,
    res_stage: str | None,
    res_step: int,
    res_cursor: int,
    include_calibrate: bool,
) -> tuple[list[ScheduledJob], dict[str, float], str | None]:
    """Build the exact ordered remaining work list consumed by both admission and execution."""
    if plan.stage == "all" and pending_eval_info is None:
        if (
            plan.long_extension == "run"
            and ("long_extension" in completed_stages or "long_extension" in stage_verdicts)
            and stage_verdicts.get("long_extension") != "promoted"
        ):
            return [], {}, "long_extension_not_promoted"
        if (
            plan.sft_steps > 0
            and ("sft" in completed_stages or "sft" in stage_verdicts)
            and stage_verdicts.get("sft") != "promoted"
        ):
            return [], {}, "sft_not_promoted"

    base_jobs = list(planned_jobs(plan, include_calibrate=include_calibrate))
    pending_stage = None if pending_eval_info is None else str(pending_eval_info.get("stage", ""))
    remaining: list[ScheduledJob] = []
    remaining_fracs: dict[str, float] = {}

    if pending_eval_info is not None and plan.stage in {"all", pending_stage}:
        p_panel = str(pending_eval_info.get("eval_panel", "dev"))
        remaining.append(
            ScheduledJob("eval_locked" if p_panel == "locked" else "eval", "eval", eval_stage=pending_stage)
        )

    skip_before_resume = bool(
        plan.resume_from is not None and res_stage and any(j.kind == res_stage for j in base_jobs)
    )
    reached_resume = not skip_before_resume
    has_remaining_train = False

    for job in base_jobs:
        if job.kind == "calibrate":
            remaining.append(job)
            continue
        if job.kind in {"long_extension", "sft", "pref", "rl"}:
            if not reached_resume:
                if job.kind == res_stage:
                    reached_resume = True
                else:
                    continue
            if job.kind in completed_stages or job.kind == pending_stage:
                continue
            remaining.append(job)
            has_remaining_train = True
            if plan.resume_from is not None and res_stage == job.kind and job.kind in {"sft", "pref", "rl"}:
                tgt, _ = _stage_target_and_cap(job.kind, plan)
                done_u = res_cursor if job.kind == "rl" else res_step
                remaining_fracs[job.kind] = max(0.0, float(tgt - done_u) / float(max(1, tgt)))
            continue
        if job.kind == "eval":
            if job.eval_stage is not None and (
                not reached_resume or job.eval_stage in completed_stages or job.eval_stage == pending_stage
            ):
                continue
            remaining.append(job)
            continue
        if job.kind == "eval_locked":
            if plan.stage == "all":
                if (
                    not has_remaining_train
                    and pending_eval_info is None
                    and pending_locked_eval is None
                    and (locked_verdict is not None or completed_stages)
                ):
                    continue
            elif job.eval_stage is not None and (
                not reached_resume or job.eval_stage in completed_stages or job.eval_stage == pending_stage
            ):
                continue
            remaining.append(job)
    return remaining, remaining_fracs, None


@dataclass(slots=True)
class _PriorCampaignState:
    completed_stages: set[str]
    stage_verdicts: dict[str, str]
    accepted_parent: str | None
    accepted_parent_sha: str | None
    dev_parent: str | None
    dev_parent_sha: str | None
    candidate_checkpoint: str | None
    candidate_checkpoint_sha256: str | None
    pending_eval_info: dict[str, object] | None
    pending_locked_eval: dict[str, object] | None
    locked_baseline: str | None
    locked_baseline_sha: str | None
    locked_verdict: str | None


def _extract_prior_campaign_state(
    prior_campaign: dict[str, object] | None,
    plan: PostTrainSpec,
    plan_sha: str,
) -> _PriorCampaignState:
    completed_stages: set[str] = set()
    stage_verdicts: dict[str, str] = {}
    accepted_parent = plan.parent_path
    accepted_parent_sha = plan.parent_sha256
    dev_parent = plan.parent_path
    dev_parent_sha = plan.parent_sha256
    candidate_checkpoint: str | None = None
    candidate_checkpoint_sha256: str | None = None
    pending_eval_info: dict[str, object] | None = None
    pending_locked_eval: dict[str, object] | None = None
    locked_baseline: str | None = None
    locked_baseline_sha: str | None = None
    locked_verdict: str | None = None
    if prior_campaign is not None and str(prior_campaign.get("plan_sha256", "")) == plan_sha:
        completed_stages = {str(s) for s in cast("list[object]", prior_campaign.get("completed_stages", []))}
        if isinstance(prior_campaign.get("stage_verdicts"), dict):
            stage_verdicts = {
                str(k): str(v)
                for k, v in cast("dict[object, object]", prior_campaign["stage_verdicts"]).items()
            }
        if prior_campaign.get("accepted_parent"):
            accepted_parent = str(prior_campaign["accepted_parent"])
        if prior_campaign.get("accepted_parent_sha256"):
            accepted_parent_sha = str(prior_campaign["accepted_parent_sha256"])
        dev_parent = (
            str(prior_campaign.get("dev_parent") or accepted_parent)
            if (prior_campaign.get("dev_parent") or accepted_parent)
            else None
        )
        dev_parent_sha = (
            str(prior_campaign["dev_parent_sha256"])
            if prior_campaign.get("dev_parent_sha256")
            else accepted_parent_sha
        )
        if prior_campaign.get("candidate_checkpoint"):
            candidate_checkpoint = str(prior_campaign["candidate_checkpoint"])
        if prior_campaign.get("candidate_checkpoint_sha256"):
            candidate_checkpoint_sha256 = str(prior_campaign["candidate_checkpoint_sha256"])
        if isinstance(prior_campaign.get("pending_eval"), dict):
            pending_eval_info = cast("dict[str, object]", prior_campaign["pending_eval"])
        if isinstance(prior_campaign.get("pending_locked_eval"), dict):
            pending_locked_eval = cast("dict[str, object]", prior_campaign["pending_locked_eval"])
        if prior_campaign.get("locked_baseline"):
            locked_baseline = str(prior_campaign["locked_baseline"])
        if prior_campaign.get("locked_baseline_sha256"):
            locked_baseline_sha = str(prior_campaign["locked_baseline_sha256"])
        if prior_campaign.get("locked_verdict"):
            locked_verdict = str(prior_campaign["locked_verdict"])
    return _PriorCampaignState(
        completed_stages=completed_stages,
        stage_verdicts=stage_verdicts,
        accepted_parent=accepted_parent,
        accepted_parent_sha=accepted_parent_sha,
        dev_parent=dev_parent,
        dev_parent_sha=dev_parent_sha,
        candidate_checkpoint=candidate_checkpoint,
        candidate_checkpoint_sha256=candidate_checkpoint_sha256,
        pending_eval_info=pending_eval_info,
        pending_locked_eval=pending_locked_eval,
        locked_baseline=locked_baseline,
        locked_baseline_sha=locked_baseline_sha,
        locked_verdict=locked_verdict,
    )


def _compute_admit_eval_cached(  # noqa: PLR0913
    plan: PostTrainSpec,
    probe: VolumeProbe,
    remaining_jobs: Sequence[ScheduledJob],
    *,
    pending_eval_info: dict[str, object] | None,
    pending_locked_eval: dict[str, object] | None,
    locked_baseline_sha: str | None,
    baseline_path: str | None,
    baseline_sha256: str | None,
    eval_stage_override: str | None,
    dev_parent: str | None,
    dev_parent_sha: str | None,
    accepted_parent_sha: str | None,
    eval_cache_memo: dict[tuple[str | None, EvalPanelKind, str], bool] | None = None,
) -> bool:
    eval_jobs = [j for j in remaining_jobs if j.kind in {"eval", "eval_locked"}]
    if len(eval_jobs) != 1:
        return False
    ev_j = eval_jobs[0]
    ev_panel: EvalPanelKind = "locked" if ev_j.kind == "eval_locked" else "dev"
    if ev_j.kind == "eval_locked" and pending_locked_eval is not None:
        ev_b_sha = locked_baseline_sha
        ev_st = str(pending_locked_eval.get("stage") or "sft")
    elif pending_eval_info is not None and pending_eval_info.get("baseline_sha256"):
        ev_b_sha = str(pending_eval_info["baseline_sha256"])
        ev_st = ev_j.eval_stage or str(pending_eval_info.get("stage") or "sft")
    elif plan.stage == "eval":
        ev_b_sha = baseline_sha256
        ev_st = eval_stage_override or "sft"
    else:
        ev_b_sha = (
            baseline_sha256
            if (plan.stage != "all" and baseline_path is not None)
            else (dev_parent_sha if dev_parent is not None else accepted_parent_sha)
        )
        ev_st = ev_j.eval_stage or "sft"
    return _is_eval_baseline_cached(
        plan,
        probe,
        baseline_sha256=ev_b_sha,
        eval_panel=ev_panel,
        eval_stage=ev_st,
        cache=eval_cache_memo,
    )


def _validate_explicit_resume(
    plan: PostTrainSpec,
    res_stage: str | None,
    *,
    is_offline_local_dry_run: bool,
) -> None:
    if plan.resume_from is None or is_offline_local_dry_run:
        return
    if not res_stage:
        raise ValueError(f"Explicit --resume checkpoint not found or unreadable: {plan.resume_from}")
    enabled_train = {
        j.kind for j in planned_jobs(plan, include_calibrate=False) if j.kind in {"long_extension", "sft", "pref", "rl"}
    }
    valid_stages = enabled_train if plan.stage == "all" else {plan.stage}
    if res_stage not in valid_stages:
        raise ValueError(
            f"Explicit --resume checkpoint stage {res_stage!r} does not match requested stage {plan.stage!r}"
        )


def _verify_release_exclusions(
    plan: PostTrainSpec,
    remaining_jobs: Sequence[ScheduledJob],
    release_manifest: PostTrainManifest,
    *,
    probe: VolumeProbe,
    release_rel: str,
) -> None:
    eval_jobs = [j for j in remaining_jobs if j.kind in {"eval", "eval_locked"}]
    excl_raw = probe.read_json(f"{release_rel}/eval_exclusions.json")
    expected_sha = release_manifest.exclusion_sha256
    if excl_raw is None:
        if expected_sha:
            raise ValueError(
                f"Release {plan.build_id!r} missing required eval_exclusions.json (expected SHA {expected_sha[:12]})"
            )
        return
    req_eval_cases = (
        max(
            LOCKED_EVAL_CASES_PER_DOMAIN if j.kind == "eval_locked" else plan.dev_eval_cases_per_domain
            for j in eval_jobs
        )
        if eval_jobs
        else None
    )
    _ = verify_exclusion_payload(
        excl_raw,
        release_manifest,
        expected_seed=plan.seed if eval_jobs else None,
        min_cases_per_domain=req_eval_cases,
    )


def _qualify_release_capacity(
    plan: PostTrainSpec,
    remaining_jobs: Sequence[ScheduledJob],
    release_manifest: PostTrainManifest | None,
    *,
    probe: VolumeProbe,
    release_rel: str,
) -> None:
    """Validate release existence, tier, frozen exclusions, and stage capacities before GPU admission."""
    need_jobs = [
        j.kind for j in remaining_jobs if j.kind in {"sft", "pref", "rl", "eval", "eval_locked", "calibrate"}
    ]
    if not need_jobs:
        return
    if release_manifest is None:
        raise ValueError(
            f"Release {plan.build_id!r} not found; build it before admitting {', '.join(need_jobs)}"
        )
    if release_manifest.is_fixture:
        raise ValueError(f"Refusing fixture release {plan.build_id!r} for production post-training")
    if release_manifest.tier and release_manifest.tier != plan.tier:
        raise ValueError(
            f"Release {plan.build_id!r} tier={release_manifest.tier!r} != requested tier={plan.tier!r}"
        )
    _verify_release_exclusions(plan, remaining_jobs, release_manifest, probe=probe, release_rel=release_rel)
    if "sft" in need_jobs:
        _ = plan_bucket_schedule(
            release_manifest,
            total_steps=plan.sft_steps,
            batch_positions=plan.sft_batch_positions,
            world_size=plan.world_size,
            max_seq_len=plan.max_seq_len,
            long_fraction=plan.long_sft_fraction,
            allow_wrap=False,
        )
    if "pref" in need_jobs and (
        release_manifest.pref_pairs <= 0 or release_manifest.pref_pairs < plan.pref_pairs
    ):
        raise ValueError(
            f"Insufficient preference pairs in release {plan.build_id!r}: "
            + f"available={release_manifest.pref_pairs} < required={plan.pref_pairs}"
        )
    if "calibrate" in need_jobs:
        has_pref = (
            release_manifest.pref_pairs > 0
            and plan.pref_pairs > 0
            and plan.pref_method != "off"
        )
        probes = calibration_probes_for_mode(
            plan.calibrate_for,
            has_pref=has_pref,
            has_rl=plan.rl_rollouts > 0,
        )
        if not probes:
            raise ValueError(
                "No executable calibration probes for selected calibrate_for mode and release"
            )
        if "sft" in probes:
            _ = plan_bucket_schedule(
                release_manifest,
                total_steps=2,
                batch_positions=plan.sft_batch_positions,
                world_size=plan.world_size,
                max_seq_len=plan.max_seq_len,
                long_fraction=plan.long_sft_fraction,
                allow_wrap=False,
            )


def execute_orchestration(  # noqa: PLR0911, PLR0912, PLR0913, PLR0914, PLR0915
    plan: PostTrainSpec,
    *,
    dry_run: bool,
    run_name: str = "aro717_pt",
    ledger_path: Path | None = None,
    build_receipt_path: Path | None = None,
    executor: StageExecutor | None = None,
    volume_probe: VolumeProbe | None = None,
    use_remote_probe: bool = False,
    baseline_path: str | None = None,
    baseline_sha256: str | None = None,
    eval_stage_override: str | None = None,
    expected_corpus_manifest_hash: str | None = None,
    required_milestone: str | None = None,
    auto_calibrate: bool | None = None,
) -> dict[str, object]:
    """Preview (if `dry_run`) or execute admitted jobs with per-phase budgets, durable state & eval gates."""
    is_modal_prod = executor is None and not dry_run
    use_remote = is_modal_prod or use_remote_probe
    persist_campaign = is_modal_prod or volume_probe is not None
    read_remote_state = persist_campaign or use_remote
    probe: VolumeProbe = (
        volume_probe
        if volume_probe is not None
        else (ModalVolumeProbe() if use_remote else LocalVolumeProbe())
    )
    vol_ledger_rel = f"posttrain/{run_name}/campaign_ledger.json" if read_remote_state else None
    manifest_rel = f"posttrain/{run_name}/campaign_manifest.json"
    prior_campaign = (
        probe.read_json(manifest_rel)
        if (read_remote_state or plan.resume_from is not None)
        else None
    )
    is_offline_local_dry_run = dry_run and not use_remote_probe and volume_probe is None
    resume_meta = probe.read_checkpoint_meta(plan.resume_from) if plan.resume_from else None
    res_stage, res_step, res_cursor = _extract_resume_snapshot_cursor(resume_meta)
    _validate_explicit_resume(plan, res_stage, is_offline_local_dry_run=is_offline_local_dry_run)
    release_rel = f"posttrain/data/{plan.build_id}"
    want_sft_resolve = plan.sft_scored_tokens is not None and plan.sft_steps > 0
    release_info = (
        None
        if is_offline_local_dry_run
        else probe.inspect_release(
            release_rel,
            target_scored_tokens=plan.sft_scored_tokens if want_sft_resolve else None,
            batch_positions=plan.sft_batch_positions if want_sft_resolve else None,
            world_size=plan.world_size if want_sft_resolve else None,
            max_seq_len=plan.max_seq_len if want_sft_resolve else None,
            long_fraction=plan.long_sft_fraction if want_sft_resolve else None,
        )
    )
    release_manifest = None if release_info is None else release_info.manifest
    release_manifest_sha256 = None if release_info is None else release_info.manifest_sha256
    if release_info is not None and want_sft_resolve:
        if release_info.sft_resolve_error is not None:
            if plan.stage in {"all", "sft"}:
                raise ValueError(release_info.sft_resolve_error)
        elif release_info.resolved_sft_steps is not None and release_info.resolved_sft_steps != plan.sft_steps:
            plan = replace(
                plan,
                sft_steps=release_info.resolved_sft_steps,
                sft_packed_positions=release_info.resolved_sft_steps * plan.sft_batch_positions,
            )
    plan_sha = plan.canonical_sha256()
    prior_state = _extract_prior_campaign_state(prior_campaign, plan, plan_sha)

    completed_stages = prior_state.completed_stages
    stage_verdicts = prior_state.stage_verdicts
    accepted_parent = prior_state.accepted_parent
    accepted_parent_sha = prior_state.accepted_parent_sha
    dev_parent = prior_state.dev_parent
    dev_parent_sha = prior_state.dev_parent_sha
    candidate_checkpoint = prior_state.candidate_checkpoint
    candidate_checkpoint_sha256 = prior_state.candidate_checkpoint_sha256
    pending_eval_info = prior_state.pending_eval_info
    pending_locked_eval = prior_state.pending_locked_eval
    locked_baseline = prior_state.locked_baseline
    locked_baseline_sha = prior_state.locked_baseline_sha
    locked_verdict = prior_state.locked_verdict

    cal_rates = _load_calibration_rates(
        plan, probe, run_name, effective_parent_sha=accepted_parent_sha
    )
    ledger = load_ledger(
        ledger_path,
        build_receipt_path=build_receipt_path,
        probe=probe,
        build_id=plan.build_id,
        volume_ledger_relpath=vol_ledger_rel,
    )

    should_auto_cal = (is_modal_prod or dry_run) if auto_calibrate is None else auto_calibrate
    is_fresh_campaign = (
        not completed_stages
        and not stage_verdicts
        and pending_eval_info is None
        and pending_locked_eval is None
        and not (plan.resume_from is not None and res_stage)
    )
    pending_posttrain_eval = (
        pending_eval_info is not None and str(pending_eval_info.get("stage", "")) in {"sft", "pref", "rl"}
    )
    is_fresh_for_cal = (
        not ({"sft", "pref", "rl"} & completed_stages)
        and not ({"sft", "pref", "rl"} & set(stage_verdicts))
        and not pending_posttrain_eval
        and pending_locked_eval is None
        and not (plan.resume_from is not None and res_stage in {"sft", "pref", "rl"})
    )
    will_auto_cal = bool(should_auto_cal and plan.stage == "all" and cal_rates is None and is_fresh_for_cal)
    remaining_jobs, remaining_fracs, pre_halt = _build_remaining_jobs(
        plan,
        completed_stages=completed_stages,
        stage_verdicts=stage_verdicts,
        pending_eval_info=pending_eval_info,
        pending_locked_eval=pending_locked_eval,
        locked_verdict=locked_verdict,
        res_stage=res_stage,
        res_step=res_step,
        res_cursor=res_cursor,
        include_calibrate=will_auto_cal,
    )
    if pre_halt is None and any(j.kind == "long_extension" for j in remaining_jobs) and not plan.extension_resume:
        raise ValueError(
            "long_extension='run' requires --extension-resume pointing to the completed extension checkpoint"
        )
    if not is_offline_local_dry_run and pre_halt is None:
        _qualify_release_capacity(
            plan, remaining_jobs, release_manifest, probe=probe, release_rel=release_rel
        )
    attempt_id = f"{run_name}_{uuid.uuid4().hex[:8]}"
    ext_spec: ScalingJobSpec | None = None
    ext_step: int | None = None
    if pre_halt is None and any(j.kind == "long_extension" for j in remaining_jobs) and plan.extension_resume:
        ext_train_cfg, ext_step = _load_extension_resume_meta(plan.extension_resume, probe)
        ext_spec = resolve_long_extension_spec(
            plan,
            run_name=f"{attempt_id}_long_ext",
            resume_training_config=ext_train_cfg,
            require_resume_config=is_modal_prod,
            resume_step=ext_step,
        )
        if ext_step is not None:
            ext_start = ext_spec.expected_parent_step or 0
            ext_total = max(1, ext_spec.target_steps - ext_start)
            if ext_step > ext_start:
                remaining_fracs["long_extension"] = max(
                    0.0, float(ext_spec.target_steps - ext_step) / float(ext_total)
                )
    eval_cache_memo: dict[tuple[str | None, EvalPanelKind, str], bool] = {}
    admit_eval_cached = _compute_admit_eval_cached(
        plan,
        probe,
        remaining_jobs,
        pending_eval_info=pending_eval_info,
        pending_locked_eval=pending_locked_eval,
        locked_baseline_sha=locked_baseline_sha,
        baseline_path=baseline_path,
        baseline_sha256=baseline_sha256,
        eval_stage_override=eval_stage_override,
        dev_parent=dev_parent,
        dev_parent_sha=dev_parent_sha,
        accepted_parent_sha=accepted_parent_sha,
        eval_cache_memo=eval_cache_memo,
    )
    decision = admit(
        plan,
        ledger,
        rates=cal_rates,
        jobs=remaining_jobs,
        include_cpu_build=(is_fresh_campaign and plan.stage == "all" and ledger.build_receipt_usd <= 0.0),
        stage_remaining_fractions=remaining_fracs or None,
        eval_baseline_cached=admit_eval_cached,
    )
    summary: dict[str, object] = {
        "dry_run": dry_run,
        "attempt_id": attempt_id,
        "plan_sha256": plan_sha,
        "plan": asdict(plan),
        "scheduled_jobs": [asdict(j) for j in remaining_jobs],
        "estimate": asdict(decision.estimate),
        "admitted": decision.admitted,
        "projected_total_usd": round(decision.projected_total_usd, 4),
        "phase_projected_usd": {k: round(v, 4) for k, v in decision.phase_projected_usd.items()},
        "reason": decision.reason,
        "suggested_tier": None if decision.suggested_spec is None else decision.suggested_spec.tier,
        "volume_roles": {
            mt.REMOTE_DATA_MOUNT: {"volume": mt.DATA_VOLUME_NAME, "read_only": True},
            mt.REMOTE_RUNS_MOUNT: {"volume": mt.RUNS_VOLUME_NAME, "read_only": False},
        },
    }
    if pre_halt is not None:
        summary["halted_reason"] = pre_halt
    if dry_run:
        return summary
    if pre_halt is not None:
        summary["stage_outputs"] = {}
        summary["final_parent"] = dev_parent if dev_parent is not None else accepted_parent
        summary["final_parent_sha256"] = dev_parent_sha if dev_parent is not None else accepted_parent_sha
        summary["candidate_checkpoint"] = candidate_checkpoint
        summary["candidate_checkpoint_sha256"] = candidate_checkpoint_sha256
        summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
        summary["phase_spent_usd"] = {k: round(v, 4) for k, v in ledger.spent_by_phase.items()}
        return summary
    if not decision.admitted:
        raise ValueError(
            f"Budget admission failed: {decision.reason}"
            + (
                f" (affordable suggestion: tier={decision.suggested_spec.tier})"
                if decision.suggested_spec is not None
                else ""
            )
        )
    if accepted_parent is None:
        raise ValueError("Non-dry-run post-training requires --parent checkpoint path")
    eval_target_sha_check = (
        plan.parent_sha256
        if (plan.stage == "eval" and plan.parent_path is not None)
        else accepted_parent_sha
    )
    if is_modal_prod and not eval_target_sha_check:
        raise ValueError("Production Modal post-training requires explicit --parent-sha256 before dispatch")
    if is_modal_prod and baseline_path and not baseline_sha256:
        raise ValueError("Production Modal comparative eval requires explicit --baseline-sha256 before dispatch")
    exec_impl: StageExecutor = (
        ModalStageExecutor(
            run_name=run_name,
            expected_corpus_manifest_hash=expected_corpus_manifest_hash,
            required_milestone=required_milestone,
        )
        if executor is None
        else executor
    )

    ptrs = _CampaignPointers(
        active_parent=dev_parent if dev_parent is not None else accepted_parent,
        active_parent_sha=dev_parent_sha if dev_parent is not None else accepted_parent_sha,
        candidate_checkpoint=candidate_checkpoint,
        candidate_checkpoint_sha256=candidate_checkpoint_sha256,
        locked_baseline=locked_baseline,
        locked_baseline_sha=locked_baseline_sha,
        pending_locked_eval=pending_locked_eval,
        locked_verdict=locked_verdict,
    )
    stage_outputs: dict[str, object] = {}
    campaign_state: dict[str, object] = {
        "run_name": run_name,
        "attempt_id": attempt_id,
        "plan_sha256": plan_sha,
        "initial_parent": plan.parent_path,
        "accepted_parent": accepted_parent,
        "accepted_parent_sha256": accepted_parent_sha,
        "dev_parent": ptrs.active_parent,
        "dev_parent_sha256": ptrs.active_parent_sha,
        "candidate_checkpoint": ptrs.candidate_checkpoint,
        "candidate_checkpoint_sha256": ptrs.candidate_checkpoint_sha256,
        "completed_stages": sorted(completed_stages),
        "stage_verdicts": dict(stage_verdicts),
        "pending_eval": pending_eval_info,
        "pending_locked_eval": ptrs.pending_locked_eval,
        "locked_baseline": ptrs.locked_baseline,
        "locked_baseline_sha256": ptrs.locked_baseline_sha,
        "locked_verdict": ptrs.locked_verdict,
    }
    if persist_campaign and plan.stage != "eval":
        probe.write_json(manifest_rel, campaign_state)

    def _finish(
        halt: str | None = None,
        *,
        score_only: bool = False,
        evaluated_checkpoint: str | None = None,
    ) -> dict[str, object]:
        summary["stage_outputs"] = stage_outputs
        if evaluated_checkpoint is not None:
            summary["evaluated_checkpoint"] = evaluated_checkpoint
        if score_only:
            summary["score_only"] = True
            summary["final_parent"] = None
            summary["final_parent_sha256"] = None
        else:
            summary["final_parent"] = ptrs.active_parent
            summary["final_parent_sha256"] = ptrs.active_parent_sha
        summary["candidate_checkpoint"] = ptrs.candidate_checkpoint
        summary["candidate_checkpoint_sha256"] = ptrs.candidate_checkpoint_sha256
        summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
        summary["phase_spent_usd"] = {k: round(v, 4) for k, v in ledger.spent_by_phase.items()}
        if halt is not None or score_only:
            summary["halted_reason"] = halt
        return summary

    idx = 0
    while idx < len(remaining_jobs):
        job = remaining_jobs[idx]
        downstream = remaining_jobs[idx + 1 :]

        # 1. Calibration (standalone or auto-calibrate in `--stage all`)
        if job.kind == "calibrate":
            cal_out, ledger, cal_halt = _run_bounded_stage(
                "calibrate",
                plan,
                exec_impl=exec_impl,
                parent_path=ptrs.active_parent,
                parent_sha256=ptrs.active_parent_sha,
                attempt_dir=f"posttrain/{attempt_id}/calibrate",
                ledger=ledger,
                ledger_path=ledger_path,
                initial_resume=None,
                probe=probe,
                downstream_jobs=downstream,
                rates=None,
                volume_ledger_relpath=vol_ledger_rel,
                downstream_eval_cached=admit_eval_cached,
                downstream_remaining_fracs=remaining_fracs or None,
            )
            stage_outputs["calibrate"] = cal_out
            if cal_halt is not None:
                return _finish(cal_halt)
            if plan.stage == "all":
                cal_rates = _load_calibration_rates(
                    plan, probe, run_name, effective_parent_sha=ptrs.active_parent_sha
                )
                re_decision = admit(
                    plan,
                    ledger,
                    rates=cal_rates,
                    jobs=downstream,
                    include_cpu_build=False,
                    stage_remaining_fractions=remaining_fracs or None,
                    eval_baseline_cached=admit_eval_cached,
                )
                if not re_decision.admitted:
                    return _finish(f"post_calibration_admission_failed:{re_decision.reason}")
            idx += 1
            continue

        # 2. Pending interrupted dev evaluation recovery in `--stage all`
        if (
            pending_eval_info is not None
            and idx == 0
            and job.kind in {"eval", "eval_locked"}
            and job.eval_stage == str(pending_eval_info.get("stage", ""))
        ):
            ledger, eval_halt = _run_pending_dev_eval(
                pending_eval_info,
                plan,
                attempt_id=attempt_id,
                downstream_jobs=downstream,
                exec_impl=exec_impl,
                probe=probe,
                ledger=ledger,
                ledger_path=ledger_path,
                vol_ledger_rel=vol_ledger_rel,
                cal_rates=cal_rates,
                ptrs=ptrs,
                completed_stages=completed_stages,
                stage_verdicts=stage_verdicts,
                campaign_state=campaign_state,
                stage_outputs=stage_outputs,
                persist_campaign=persist_campaign,
                manifest_rel=manifest_rel,
                baseline_path=baseline_path,
                baseline_sha256=baseline_sha256,
                downstream_eval_cached=admit_eval_cached,
                downstream_remaining_fracs=remaining_fracs or None,
                eval_cache_memo=eval_cache_memo,
            )
            pending_eval_info = None
            if eval_halt is not None:
                return _finish(eval_halt)
            idx += 1
            continue

        # 3. Protected `long_extension` branch (standalone or chained in `--stage all`)
        if job.kind == "long_extension":
            has_paired_eval = (
                idx + 1 < len(remaining_jobs)
                and remaining_jobs[idx + 1].kind in {"eval", "eval_locked"}
                and remaining_jobs[idx + 1].eval_stage == "long_extension"
            )
            ext_eval_panel: EvalPanelKind | None = (
                ("locked" if remaining_jobs[idx + 1].kind == "eval_locked" else "dev")
                if has_paired_eval
                else None
            )
            if ext_spec is None:
                raise ValueError("long_extension job scheduled without resolved ScalingJobSpec")
            ledger, ext_halt = _run_long_extension_branch(
                plan,
                ext_spec=ext_spec,
                ext_step=ext_step,
                attempt_id=attempt_id,
                downstream_after_train=downstream,
                exec_impl=exec_impl,
                probe=probe,
                ledger=ledger,
                ledger_path=ledger_path,
                vol_ledger_rel=vol_ledger_rel,
                cal_rates=cal_rates,
                ptrs=ptrs,
                completed_stages=completed_stages,
                stage_verdicts=stage_verdicts,
                campaign_state=campaign_state,
                stage_outputs=stage_outputs,
                persist_campaign=persist_campaign,
                manifest_rel=manifest_rel,
                run_eval_panel=ext_eval_panel,
                baseline_path=baseline_path,
                baseline_sha256=baseline_sha256,
                downstream_eval_cached=admit_eval_cached,
                downstream_remaining_fracs=remaining_fracs or None,
                eval_cache_memo=eval_cache_memo,
            )
            if ext_halt is not None:
                return _finish(ext_halt)
            idx += 2 if has_paired_eval else 1
            continue

        # 4. Training stages (`sft`, `pref`, `rl`) + optional paired promotion evaluation
        if job.kind in {"sft", "pref", "rl"}:
            st_name = job.kind
            is_resume_stage = plan.resume_from is not None and res_stage == st_name
            init_res = plan.resume_from if is_resume_stage else None
            init_done = (res_cursor if st_name == "rl" else res_step) if is_resume_stage else 0
            out, ledger, halt = _run_bounded_stage(
                st_name,
                plan,
                exec_impl=exec_impl,
                parent_path=ptrs.active_parent,
                parent_sha256=ptrs.active_parent_sha,
                attempt_dir=f"posttrain/{attempt_id}/{st_name}",
                ledger=ledger,
                ledger_path=ledger_path,
                initial_resume=init_res,
                probe=probe,
                initial_done=init_done,
                downstream_jobs=downstream,
                rates=cal_rates,
                volume_ledger_relpath=vol_ledger_rel,
                downstream_eval_cached=admit_eval_cached,
                downstream_remaining_fracs=remaining_fracs or None,
                initial_resume_meta=resume_meta if is_resume_stage else None,
                release_manifest_sha256=release_manifest_sha256,
            )
            stage_outputs[st_name] = out
            if halt is not None:
                return _finish(halt)

            cand_ckpt = None if not out.get("checkpoint") else str(out["checkpoint"])
            cand_sha = None if not out.get("checkpoint_sha256") else str(out["checkpoint_sha256"])
            if cand_ckpt is None:
                raise ValueError(f"Training stage {st_name!r} completed without producing a candidate checkpoint")
            ptrs.candidate_checkpoint = cand_ckpt
            ptrs.candidate_checkpoint_sha256 = cand_sha
            campaign_state["candidate_checkpoint"] = cand_ckpt
            campaign_state["candidate_checkpoint_sha256"] = cand_sha

            has_paired_eval = (
                idx + 1 < len(remaining_jobs)
                and remaining_jobs[idx + 1].kind in {"eval", "eval_locked"}
                and remaining_jobs[idx + 1].eval_stage == st_name
            )
            if not has_paired_eval:
                if persist_campaign:
                    probe.write_json(manifest_rel, campaign_state)
                idx += 1
                continue

            eval_job = remaining_jobs[idx + 1]
            eval_panel_for_stage: EvalPanelKind = "locked" if eval_job.kind == "eval_locked" else "dev"
            eval_base = baseline_path if (plan.stage != "all" and baseline_path is not None) else ptrs.active_parent
            eval_base_sha = (
                baseline_sha256 if (plan.stage != "all" and baseline_path is not None) else ptrs.active_parent_sha
            )
            ledger, eval_halt = _run_stage_promotion_eval(
                st_name,
                cand_ckpt,
                cand_sha,
                eval_panel=eval_panel_for_stage,
                eval_base=eval_base,
                eval_base_sha=eval_base_sha,
                plan=plan,
                attempt_id=attempt_id,
                downstream_jobs=remaining_jobs[idx + 2 :],
                exec_impl=exec_impl,
                probe=probe,
                ledger=ledger,
                ledger_path=ledger_path,
                vol_ledger_rel=vol_ledger_rel,
                cal_rates=cal_rates,
                ptrs=ptrs,
                completed_stages=completed_stages,
                stage_verdicts=stage_verdicts,
                campaign_state=campaign_state,
                stage_outputs=stage_outputs,
                persist_campaign=persist_campaign,
                manifest_rel=manifest_rel,
                persist_pending=True,
                downstream_eval_cached=admit_eval_cached,
                downstream_remaining_fracs=remaining_fracs or None,
                eval_cache_memo=eval_cache_memo,
            )
            if eval_halt is not None:
                return _finish(eval_halt)
            idx += 2
            continue

        # 5. Final locked release comparison in `--stage all --eval-panel locked`
        if job.kind == "eval_locked" and plan.stage == "all":
            if ptrs.pending_locked_eval is not None:
                ledger, locked_halt = _run_final_locked_eval(
                    plan,
                    ptrs.pending_locked_eval,
                    attempt_id=attempt_id,
                    exec_impl=exec_impl,
                    probe=probe,
                    ledger=ledger,
                    ledger_path=ledger_path,
                    vol_ledger_rel=vol_ledger_rel,
                    cal_rates=cal_rates,
                    ptrs=ptrs,
                    campaign_state=campaign_state,
                    stage_outputs=stage_outputs,
                    persist_campaign=persist_campaign,
                    manifest_rel=manifest_rel,
                    eval_cache_memo=eval_cache_memo,
                )
                if locked_halt is not None:
                    return _finish(locked_halt)
            idx += 1
            continue

        # 6. Standalone `--stage eval`
        eval_target = plan.parent_path if plan.parent_path is not None else ptrs.active_parent
        eval_target_sha = plan.parent_sha256 if plan.parent_path is not None else ptrs.active_parent_sha
        eval_out, ledger, eval_halt = _run_bounded_stage(
            "eval",
            plan,
            exec_impl=exec_impl,
            parent_path=eval_target,
            parent_sha256=eval_target_sha,
            attempt_dir=f"posttrain/{attempt_id}/eval",
            ledger=ledger,
            ledger_path=ledger_path,
            initial_resume=None,
            probe=probe,
            downstream_jobs=downstream,
            rates=cal_rates,
            eval_stage=eval_stage_override or "sft",
            eval_panel_override="locked" if job.kind == "eval_locked" else "dev",
            baseline_path=baseline_path,
            baseline_sha256=baseline_sha256,
            volume_ledger_relpath=vol_ledger_rel,
            eval_cache_memo=eval_cache_memo,
        )
        stage_outputs["eval"] = eval_out
        if eval_halt is not None:
            return _finish(eval_halt, evaluated_checkpoint=eval_target)
        if baseline_path is None:
            return _finish(None, score_only=True, evaluated_checkpoint=eval_target)
        if bool(eval_out.get("promoted", False)) and eval_out.get("checkpoint"):
            ptrs.active_parent = str(eval_out["checkpoint"])
            ptrs.active_parent_sha = (
                str(eval_out["checkpoint_sha256"]) if eval_out.get("checkpoint_sha256") else eval_target_sha
            )
        else:
            ptrs.active_parent = baseline_path
            ptrs.active_parent_sha = baseline_sha256
        return _finish(None, evaluated_checkpoint=eval_target)

    return _finish(None)


def _inspect_release_dir(
    build_dir: Path,
    payload: dict[str, object] | None = None,
) -> dict[str, object] | None:
    insp = _inspect_release_local(
        build_dir,
        target_scored_tokens=(
            int(str(payload["target_scored_tokens"]))
            if payload is not None and payload.get("target_scored_tokens") is not None
            else None
        ),
        batch_positions=int(str(payload["batch_positions"])) if payload is not None else None,
        world_size=int(str(payload["world_size"])) if payload is not None else None,
        max_seq_len=int(str(payload["max_seq_len"])) if payload is not None else None,
        long_fraction=float(str(payload["long_fraction"])) if payload is not None else None,
    )
    if insp is None:
        return None
    manifest = insp.manifest
    return {
        "build_id": manifest.build_id,
        "manifest_sha256": insp.manifest_sha256,
        "resolved_sft_steps": insp.resolved_sft_steps,
        "sft_resolve_error": insp.sft_resolve_error,
        "tokenizer_sha256": manifest.tokenizer_sha256,
        "is_fixture": manifest.is_fixture,
        "tier": manifest.tier,
        "seed": manifest.seed,
        "exclusion_sha256": manifest.exclusion_sha256,
        "exclusion_cases_per_domain": manifest.exclusion_cases_per_domain,
        "pref_pairs": manifest.pref_pairs,
        "pref_slot_len": manifest.pref_slot_len,
        "buckets": {
            str(b_len): {
                "bucket_len": st.bucket_len,
                "num_windows": st.num_windows,
                "used_positions": st.used_positions,
                "total_positions": st.total_positions,
                "utilization": st.utilization,
                "scored_tokens": st.scored_tokens,
            }
            for b_len, st in manifest.buckets.items()
        },
    }


@app.function(
    image=_cpu_probe_image,
    cpu=1.0,
    memory=2048,
    timeout=120,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={mt.REMOTE_RUNS_MOUNT: _runs_vol},
)
def modal_probe_runs_volume(  # pragma: no cover - Modal remote CPU helper
    action: str,
    rel_or_abs_path: str,
    payload: dict[str, object] | None,
) -> dict[str, object] | None:
    """Inspect or persist campaign manifests, ledgers, build receipts, and resume metadata on `aro-runs`."""
    _runs_vol.reload()
    raw_p = Path(rel_or_abs_path)
    p = raw_p if raw_p.is_absolute() else Path(mt.REMOTE_RUNS_MOUNT) / raw_p
    result: dict[str, object] | None = None
    if action == "read_json":
        if p.is_file():
            result = cast("dict[str, object]", json.loads(p.read_text(encoding="utf-8")))
    elif action == "write_json":
        if payload is not None:
            _ = atomic_write_json(p, payload)
            _runs_vol.commit()
        result = {"ok": True}
    elif action == "read_ckpt_meta":
        if p.is_file():
            result = _extract_checkpoint_meta_file(p)
    elif action == "file_sha256":
        if p.is_file():
            result = {"sha256": sha256_file(p)}
    elif action == "inspect_release":
        result = _inspect_release_dir(p, payload)
    else:
        raise ValueError(f"Unsupported probe action {action!r}")
    return result


@app.function(
    image=_gpu_image,
    gpu=mt.DEFAULT_MODAL_GPU,
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=SEGMENT_TIMEOUT_SECONDS,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_long_extension_segment(  # pragma: no cover - Modal remote GPU dispatch
    spec_payload: dict[str, object],
) -> dict[str, object]:
    """Run one protected `717M c8` `long_extension` segment registered directly on `aro-posttrain`."""
    _runs_vol.reload()
    out = mt.run_modal_scaling_segment.local(
        spec_payload,
        data_root=mt.REMOTE_DATA_MOUNT,
        output_root=mt.REMOTE_RUNS_MOUNT,
        device="cuda",
        commit_volume=False,
    )
    _runs_vol.commit()
    if bool(out.get("completed", False)):
        milestones = cast("list[object]", out.get("saved_milestones") or [])
        final_rel = str(milestones[-1]) if milestones else str(out.get("resume_checkpoint_path") or "")
        if final_rel:
            final_p = Path(mt.REMOTE_RUNS_MOUNT) / final_rel
            if final_p.is_file():
                out["final_checkpoint_path"] = final_rel
                out["final_checkpoint_sha256"] = sha256_file(final_p)
    return out


@app.function(
    image=_gpu_image,
    gpu=mt.DEFAULT_MODAL_GPU,
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=SEGMENT_TIMEOUT_SECONDS,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_posttrain_worker(  # pragma: no cover - Modal remote GPU dispatch
    payload: dict[str, object],
    world_size: int = 1,
) -> dict[str, object]:
    """Run one post-training stage inside an ephemeral Modal GPU container with mid-segment volume commits."""
    import threading  # noqa: PLC0415

    _runs_vol.reload()
    attempt_dir = Path(mt.REMOTE_RUNS_MOUNT) / str(payload["attempt_relpath"])
    stop_evt = threading.Event()

    def _periodic_commit() -> None:
        last_mtime = 0.0
        marker = attempt_dir / "latest_boundary.json"
        while not stop_evt.wait(15.0):
            if marker.is_file():
                mtime = marker.stat().st_mtime
                if mtime > last_mtime:
                    last_mtime = mtime
                    _runs_vol.commit()

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()
    try:
        out = mt.launch_torchrun_worker(
            "aro.train.posttrain_worker",
            payload,
            world_size=world_size,
            data_root=mt.REMOTE_RUNS_MOUNT,
            output_root=mt.REMOTE_RUNS_MOUNT,
            device_type="cuda",
        )
    finally:
        stop_evt.set()
        committer.join(timeout=5.0)
        _runs_vol.commit()
    return out


def build_rl_pilot_payload(  # noqa: PLR0913
    *,
    parent_checkpoint: str,
    parent_sha256: str,
    build_id: str,
    run_name: str,
    num_rollout_batches: int = 14,
    prompts_per_batch: int = 16,
    group_size: int = 4,
    max_new_tokens: int = 1024,
    min_mixed_frac: float = 0.25,
    seed: int = 42,
    expected_max_seq_len: int = 2048,
    expected_corpus_manifest_hash: str | None = None,
    tokenizer_relpath: str = "scaling_v5/sota_v5_21b/b01/tokenizer.json",
    gpu: str = "H100:4",
    world_size: int = 4,
) -> dict[str, object]:
    """Construct the worker payload for a zero-update frozen-policy RL sampling pilot."""
    return {
        "stage": "rl_pilot",
        "parent_checkpoint": parent_checkpoint,
        "parent_sha256": parent_sha256,
        "attempt_relpath": f"posttrain/{run_name}/rl_pilot",
        "build_relpath": f"posttrain/data/{build_id}",
        "tokenizer_path": f"{mt.REMOTE_DATA_MOUNT}/{tokenizer_relpath}",
        "expected_max_seq_len": expected_max_seq_len,
        "expected_corpus_manifest_hash": expected_corpus_manifest_hash,
        "seed": seed,
        "num_rollout_batches": num_rollout_batches,
        "prompts_per_batch": prompts_per_batch,
        "group_size": group_size,
        "max_new_tokens": max_new_tokens,
        "min_mixed_frac": min_mixed_frac,
        "sandbox_backend": "modal",
        "gpu": gpu,
        "world_size": world_size,
        "hourly_usd_rate": gpu_hourly_rate_usd(gpu) * world_size,
    }


@app.local_entrypoint()
def modal_main(  # noqa: PLR0913, PLR0917  # pragma: no cover - Modal local CLI entrypoint
    tier: str = "standard",
    build_id: str = "pt01",
    parent: str | None = None,
    parent_sha256: str | None = None,
    baseline: str | None = None,
    baseline_sha256: str | None = None,
    stage: str | None = None,
    gpu: str | None = None,
    long_extension: str | None = None,
    extension_resume: str | None = None,
    long_extension_tokens: int | None = None,
    long_extension_steps: int | None = None,
    sft_tokens: int | None = None,
    sft_scored_tokens: int | None = None,
    sft_steps: int | None = None,
    sft_batch_positions: int | None = None,
    sft_fp8: str | None = None,
    pref: str | None = None,
    pref_pairs: int | None = None,
    pref_steps: int | None = None,
    pref_batch_pairs: int | None = None,
    rl_prompts: int | None = None,
    rl_steps: int | None = None,
    rl_prompts_per_batch: int | None = None,
    group_size: int | None = None,
    rollouts: int | None = None,
    max_new_tokens: int | None = None,
    kl: float | None = None,
    sft_lr: float | None = None,
    pref_lr: float | None = None,
    rl_lr: float | None = None,
    emb_lr_scale: float | None = None,
    radial_lr_scale: float | None = None,
    res_alpha_lr_scale: float | None = None,
    role_pairs_lr_scale: float | None = None,
    seed: int | None = None,
    resume: str | None = None,
    eval_panel: str | None = None,
    eval_after: str | None = None,
    eval_max_new_tokens: int | None = None,
    eval_cases_per_domain: int | None = None,
    eval_public_examples: int | None = None,
    eval_stage: str | None = None,
    calibrate_for: str | None = None,
    budget_usd: float | None = None,
    sft_budget_usd: float | None = None,
    pref_budget_usd: float | None = None,
    rl_budget_usd: float | None = None,
    long_extension_budget_usd: float | None = None,
    eval_budget_usd: float | None = None,
    calibration_budget_usd: float | None = None,
    expected_corpus_hash: str | None = None,
    milestone: str | None = None,
    pilot_batches: int = 14,
    pilot_min_mixed_frac: float = 0.25,
    dry_run: bool = False,  # noqa: FBT001, FBT002
    ledger_path: str | None = None,
    build_receipt_path: str | None = None,
    run_name: str = "aro717_pt",
) -> None:
    """Typed Modal local entrypoint invoked by `modal run tools/modal_posttrain.py ...`."""
    if stage == "rl_pilot":
        if not parent or not parent_sha256:
            raise ValueError("--stage rl_pilot requires --parent and --parent-sha256")
        use_gpu = gpu or "H100:4"
        world_size = parse_modal_gpu_count(use_gpu)
        pilot_payload = build_rl_pilot_payload(
            parent_checkpoint=parent,
            parent_sha256=parent_sha256,
            build_id=build_id,
            run_name=run_name,
            num_rollout_batches=pilot_batches,
            prompts_per_batch=rl_prompts_per_batch or 16,
            group_size=group_size or 4,
            max_new_tokens=max_new_tokens or 1024,
            min_mixed_frac=pilot_min_mixed_frac,
            seed=42 if seed is None else seed,
            expected_corpus_manifest_hash=expected_corpus_hash,
            gpu=use_gpu,
            world_size=world_size,
        )
        res_p = run_modal_posttrain_worker.with_options(
            gpu=use_gpu,
            timeout=SEGMENT_TIMEOUT_SECONDS,
        ).remote(pilot_payload, world_size=world_size)
        print(json.dumps(res_p, indent=2, sort_keys=True))  # noqa: T201
        return
    ov = PostTrainOverrides(
        stage=cast("PostTrainStage | None", stage),
        gpu=gpu,
        long_extension=cast("LongExtensionMode | None", long_extension),
        extension_resume=extension_resume,
        long_extension_tokens=long_extension_tokens,
        long_extension_steps=long_extension_steps,
        sft_tokens=sft_tokens,
        sft_scored_tokens=sft_scored_tokens,
        sft_steps=sft_steps,
        sft_batch_positions=sft_batch_positions,
        sft_fp8=cast("SftFp8Mode | None", sft_fp8),
        pref=cast("PrefMethod | None", pref),
        pref_pairs=pref_pairs,
        pref_steps=pref_steps,
        pref_batch_pairs=pref_batch_pairs,
        rl_prompts=rl_prompts,
        rl_steps=rl_steps,
        rl_prompts_per_batch=rl_prompts_per_batch,
        group_size=group_size,
        rollouts=rollouts,
        max_new_tokens=max_new_tokens,
        kl=kl,
        sft_lr=sft_lr,
        pref_lr=pref_lr,
        rl_lr=rl_lr,
        emb_lr_scale=emb_lr_scale,
        radial_lr_scale=radial_lr_scale,
        res_alpha_lr_scale=res_alpha_lr_scale,
        role_pairs_lr_scale=role_pairs_lr_scale,
        seed=seed,
        resume=resume,
        eval_panel=cast("EvalPanelKind | None", eval_panel),
        eval_after=cast("EvalAfterMode | None", eval_after),
        eval_max_new_tokens=eval_max_new_tokens,
        eval_cases_per_domain=eval_cases_per_domain,
        eval_public_examples=eval_public_examples,
        calibrate_for=cast("CalibrateForMode | None", calibrate_for),
        budget_usd=budget_usd,
        sft_budget_usd=sft_budget_usd,
        pref_budget_usd=pref_budget_usd,
        rl_budget_usd=rl_budget_usd,
        long_extension_budget_usd=long_extension_budget_usd,
        eval_budget_usd=eval_budget_usd,
        calibration_budget_usd=calibration_budget_usd,
        build_id=build_id,
        parent=parent,
        parent_sha256=parent_sha256,
    )
    plan = resolve_plan(cast("PostTrainTier", tier), ov)
    res = execute_orchestration(
        plan,
        dry_run=dry_run,
        run_name=run_name,
        ledger_path=None if ledger_path is None else Path(ledger_path),
        build_receipt_path=None if build_receipt_path is None else Path(build_receipt_path),
        use_remote_probe=True,
        baseline_path=baseline,
        baseline_sha256=baseline_sha256,
        eval_stage_override=eval_stage,
        expected_corpus_manifest_hash=expected_corpus_hash,
        required_milestone=milestone,
    )
    print(json.dumps(res, indent=2, sort_keys=True))  # noqa: T201


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run local `--dry-run` or Modal post-training orchestration."""
    ns = build_arg_parser().parse_args(argv)
    d = cast("dict[str, object]", vars(ns))
    plan = plan_from_cli_args(ns)
    res = execute_orchestration(
        plan,
        dry_run=bool(d["dry_run"]),
        run_name=str(d["run_name"]),
        ledger_path=cast("Path | None", d["ledger_path"]),
        build_receipt_path=cast("Path | None", d["build_receipt_path"]),
        baseline_path=cast("str | None", d["baseline"]),
        baseline_sha256=cast("str | None", d["baseline_sha256"]),
        eval_stage_override=cast("str | None", d["eval_stage"]),
        expected_corpus_manifest_hash=cast("str | None", d["expected_corpus_hash"]),
        required_milestone=cast("str | None", d["milestone"]),
    )
    print(json.dumps(res, indent=2, sort_keys=True))  # noqa: T201
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
