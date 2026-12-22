"""Local CLI and Modal orchestrator for ARO 717M c8 post-training (`POST_TRAINING.md` §1, §7).

Supports both `modal run tools/modal_posttrain.py ...` (via typed `@app.local_entrypoint()`) and
direct Python CLI invocation (`--dry-run` preview with zero GPU allocation), preset tiers
(`lite`/`standard`/`max`), dynamic Modal GPU/CPU/RAM sizing via `.with_options(...)`, single-GPU
evaluation dispatch, durable campaign manifests + authoritative volume ledgers, automatic build-receipt
folding, worst-case authorized-liability budget reservation (including eval/RL sandboxes), absolute
worker stop deadlines with orderly segment continuation, volume-aware resume/extension metadata
probing, and durable dev-screen + final-locked promotion gates.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import modal

from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train import modal_train as mt
from aro.train.posttrain_config import (
    DEFAULT_SHUTDOWN_MARGIN_SECONDS,
    DEV_EVAL_SANDBOX_USD,
    LOCKED_EVAL_CASES_PER_DOMAIN,
    LOCKED_EVAL_SANDBOX_USD,
    LOCKED_GROUNDED_EVAL_CASES,
    BudgetLedger,
    PostTrainOverrides,
    ThroughputRates,
    admit,
    affordable_timeout_seconds,
    default_rates_for_tier,
    estimate,
    gpu_hourly_rate_usd,
    resolve_long_extension_spec,
    resolve_plan,
    segment_authorized_liability_usd,
    single_gpu_spec,
)

if TYPE_CHECKING:
    from aro.train.posttrain_config import (
        EvalPanelKind,
        LongExtensionMode,
        PostTrainSpec,
        PostTrainStage,
        PostTrainTier,
        PrefMethod,
    )

SEGMENT_TIMEOUT_SECONDS = 3_600
MIN_SEGMENT_TIMEOUT_SECONDS = 60
WORKER_STOP_HEADROOM_SECONDS = 90
CHECKPOINT_INTERVAL_SECONDS = 600
MAX_SFT_STEPS_PER_SEGMENT = 128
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


def _extract_checkpoint_meta_file(path: Path) -> dict[str, object]:
    import torch  # noqa: PLC0415

    raw = cast("dict[str, object]", torch.load(path, map_location="cpu", weights_only=True))
    out: dict[str, object] = {"sha256": sha256_file(path)}
    if isinstance(raw.get("snapshot"), dict):
        out["snapshot"] = cast("dict[str, object]", raw["snapshot"])
    if isinstance(raw.get("training_config"), dict):
        out["training_config"] = cast("dict[str, object]", raw["training_config"])
    if isinstance(raw.get("summary"), dict):
        out["summary"] = cast("dict[str, object]", raw["summary"])
    if raw.get("step") is not None:
        out["step"] = int(str(raw["step"]))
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
    stop_deadline_unix: float | None = None,
    checkpoint_interval_s: int = CHECKPOINT_INTERVAL_SECONDS,
    tokenizer_relpath: str = "scaling_v5/sota_v5_21b/b01/tokenizer.json",
    expected_corpus_manifest_hash: str | None = None,
    required_milestone: str | None = None,
    calibration_receipt_relpath: str | None = None,
    base_report_path: str | None = None,
) -> dict[str, object]:
    """Translate a resolved `PostTrainSpec` + stage name into a `posttrain_worker` payload."""
    eval_gpu = single_gpu_spec(plan.gpu) if stage == "eval" else plan.gpu
    eff_deadline_unix = (
        stop_deadline_unix
        if stop_deadline_unix is not None
        else (time.time() + float(stop_deadline_s) if stop_deadline_s is not None else None)
    )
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
        "lineage_sha256": plan.canonical_sha256(),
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
                "long_sft_fraction": plan.long_sft_fraction,
                "peak_lr": plan.sft_lr,
                "emb_lr_scale": plan.emb_lr_scale,
                "radial_lr_scale": plan.radial_lr_scale,
                "save_every": min(64, max(1, plan.sft_steps)),
            }
        )
    elif stage == "calibrate":
        base.update(
            {
                "total_steps": plan.sft_steps,
                "segment_end_step": plan.sft_steps if segment_end is None else segment_end,
                "batch_positions": plan.sft_batch_positions,
                "long_sft_fraction": plan.long_sft_fraction,
                "peak_lr": plan.sft_lr,
                "emb_lr_scale": plan.emb_lr_scale,
                "radial_lr_scale": plan.radial_lr_scale,
                "rl_max_new_tokens": plan.rl_max_new_tokens,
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
    elif stage == "eval":
        eff_panel = eval_panel_override or plan.eval_panel
        is_locked = eff_panel == "locked"
        eval_cases = LOCKED_EVAL_CASES_PER_DOMAIN if is_locked else plan.dev_eval_cases_per_domain
        base.update(
            {
                "eval_stage": eval_stage or "sft",
                "eval_panel": eff_panel,
                "eval_cases_per_domain": eval_cases,
                "eval_grounded_cases": LOCKED_GROUNDED_EVAL_CASES if is_locked else eval_cases,
                "eval_max_new_tokens": min(512, plan.rl_max_new_tokens),
                "public_eval_max_examples": 0 if is_locked else 128,
                "rl_rollout_batches": plan.rl_rollout_batches,
                "rl_prompts_per_batch": plan.rl_prompts_per_batch,
                "baseline_checkpoint": baseline_path,
                "baseline_sha256": baseline_sha256,
                "base_report_path": base_report_path,
                "sandbox_backend": "modal",
            }
        )
    else:
        raise ValueError(f"Unsupported post-training stage {stage!r}")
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


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the full `POST_TRAINING.md` §1 CLI parser."""
    p = argparse.ArgumentParser(description="ARO 717M c8 post-training orchestrator")
    _ = p.add_argument("--tier", choices=("lite", "standard", "max"), default="standard")
    _ = p.add_argument("--build-id", default="pt01")
    _ = p.add_argument("--parent", default=None)
    _ = p.add_argument("--parent-sha256", default=None)
    _ = p.add_argument("--baseline", default=None)
    _ = p.add_argument("--baseline-sha256", default=None)
    _ = p.add_argument("--stage", choices=("calibrate", "sft", "pref", "rl", "eval", "all"), default=None)
    _ = p.add_argument("--gpu", default=None)
    _ = p.add_argument("--long-extension", choices=("off", "run", "reuse"), default=None)
    _ = p.add_argument("--extension-resume", default=None)
    _ = p.add_argument("--sft-tokens", type=int, default=None)
    _ = p.add_argument("--sft-steps", type=int, default=None)
    _ = p.add_argument("--pref", choices=("simpo", "dpo", "dpo-mean", "off"), default=None)
    _ = p.add_argument("--pref-pairs", type=int, default=None)
    _ = p.add_argument("--pref-steps", type=int, default=None)
    _ = p.add_argument("--rl-prompts", type=int, default=None)
    _ = p.add_argument("--rl-steps", type=int, default=None)
    _ = p.add_argument("--group-size", type=int, default=None)
    _ = p.add_argument("--rollouts", type=int, default=None)
    _ = p.add_argument("--max-new-tokens", type=int, default=None)
    _ = p.add_argument("--kl", type=float, default=None)
    _ = p.add_argument("--seed", type=int, default=None)
    _ = p.add_argument("--resume", default=None)
    _ = p.add_argument("--eval-panel", choices=("dev", "locked"), default=None)
    _ = p.add_argument("--eval-stage", choices=("long_extension", "sft", "pref", "rl"), default=None)
    _ = p.add_argument("--budget-usd", type=float, default=None)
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
        sft_tokens=cast("int | None", d["sft_tokens"]),
        sft_steps=cast("int | None", d["sft_steps"]),
        pref=cast("PrefMethod | None", d["pref"]),
        pref_pairs=cast("int | None", d["pref_pairs"]),
        pref_steps=cast("int | None", d["pref_steps"]),
        rl_prompts=cast("int | None", d["rl_prompts"]),
        rl_steps=cast("int | None", d["rl_steps"]),
        group_size=cast("int | None", d["group_size"]),
        rollouts=cast("int | None", d["rollouts"]),
        max_new_tokens=cast("int | None", d["max_new_tokens"]),
        kl=cast("float | None", d["kl"]),
        seed=cast("int | None", d["seed"]),
        resume=cast("str | None", d["resume"]),
        eval_panel=cast("EvalPanelKind | None", d["eval_panel"]),
        budget_usd=cast("float | None", d["budget_usd"]),
        build_id=cast("str | None", d["build_id"]),
        parent=cast("str | None", d["parent"]),
        parent_sha256=cast("str | None", d["parent_sha256"]),
    )
    return resolve_plan(cast("PostTrainTier", str(d["tier"])), ov)


def _ledger_from_raw(raw: dict[str, object]) -> BudgetLedger:
    return BudgetLedger(
        spent_usd=float(str(raw.get("spent_usd", 0.0))),
        running_usd=float(str(raw.get("running_usd", 0.0))),
        build_receipt_usd=float(str(raw.get("build_receipt_usd", 0.0))),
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
        # Prefer volume ledger when equal or newer; never allow a stale local copy to understate spend!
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
    return BudgetLedger(spent_usd=base_led.spent_usd, running_usd=base_led.running_usd, build_receipt_usd=build_usd)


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


def _planned_stages(plan: PostTrainSpec) -> list[str]:
    if plan.stage != "all":
        return [plan.stage]
    stages: list[str] = ["sft"]
    if plan.pref_method != "off":
        stages.append("pref")
    stages.append("rl")
    return stages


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


def _total_calib_eval_slots(plan: PostTrainSpec, planned_stages: list[str]) -> int:
    """Count shared calibration + dev-screen slots splitting `plan.calibration_gpu_hours`."""
    n_dev_evals = sum(1 for s in planned_stages if s in {"sft", "pref", "rl"})
    if plan.long_extension == "run":
        n_dev_evals += 1
    return 1 + n_dev_evals


def _calib_eval_fraction(slots_remaining: int, total_slots: int) -> float:
    return float(max(0, slots_remaining)) / float(max(1, total_slots))


def _load_calibration_rates(
    plan: PostTrainSpec,
    probe: VolumeProbe,
    run_name: str,
) -> ThroughputRates | None:
    rec = probe.read_json(f"posttrain/{run_name}/calibration_receipt.json")
    if rec is None or bool(rec.get("truncated_by_deadline")):
        return None
    base = default_rates_for_tier(plan.tier, gpu=plan.gpu)
    short_sft = float(str(rec.get("short_sft_pos_per_s", base.short_sft_pos_per_s)))
    long_sft = float(str(rec.get("long_sft_pos_per_s", base.long_sft_pos_per_s)))
    pref_rate = float(str(rec.get("pref_pos_per_s", base.pref_pos_per_s)))
    rl_rate = float(str(rec.get("rl_action_tok_per_s", base.rl_action_tok_per_s)))
    obs_gen_raw = rec.get("observed_mean_gen_tokens")
    obs_gen = float(str(obs_gen_raw)) if obs_gen_raw is not None else None
    rl_mean_gen = obs_gen if (obs_gen is not None and obs_gen > 0.0) else None
    if short_sft > 0.0 and long_sft > 0.0 and pref_rate > 0.0 and rl_rate > 0.0:
        return ThroughputRates(
            long_ext_pos_per_s=base.long_ext_pos_per_s,
            short_sft_pos_per_s=short_sft,
            long_sft_pos_per_s=long_sft,
            pref_pos_per_s=pref_rate,
            rl_action_tok_per_s=rl_rate,
            gpu_usd_per_hour=base.gpu_usd_per_hour,
            rl_mean_gen_tokens=rl_mean_gen,
        )
    return None


def _read_resume_snapshot_cursor(
    resume_from: str | None,
    probe: VolumeProbe,
) -> tuple[str | None, int, int]:
    """Read `(stage, step, data_cursor)` from a committed boundary checkpoint via `probe`."""
    if not resume_from:
        return None, 0, 0
    meta = probe.read_checkpoint_meta(resume_from)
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


def _recover_completed_boundary_checkpoint(
    stage: str,
    resume_cursor: str,
    plan_sha: str,
    probe: VolumeProbe,
) -> tuple[str, str]:
    """Recover and validate the committed inference checkpoint at a completed stage boundary."""
    meta = probe.read_checkpoint_meta(resume_cursor)
    if not meta or not isinstance(meta.get("snapshot"), dict):
        raise ValueError(f"Completed boundary resume missing readable snapshot metadata at {resume_cursor}")
    snap = cast("dict[str, object]", meta["snapshot"])
    snap_stage = str(snap.get("stage") or "")
    if snap_stage != stage:
        raise ValueError(f"Completed boundary stage {snap_stage!r} != expected {stage!r}")
    snap_lin = str(snap.get("lineage_sha256") or "")
    if snap_lin and snap_lin != plan_sha:
        raise ValueError(f"Completed boundary lineage {snap_lin[:12]} != plan {plan_sha[:12]}")
    snap_step = int(str(snap.get("step", 0)))
    infer_path = str(Path(resume_cursor).with_name(f"checkpoint_step_{snap_step:06d}.pt"))
    infer_meta = probe.read_checkpoint_meta(infer_path)
    if not infer_meta or not infer_meta.get("sha256"):
        raise ValueError(f"Completed boundary inference checkpoint missing at {infer_path}")
    return infer_path, str(infer_meta["sha256"])


def _compute_segment_timeout_and_liability(  # noqa: PLR0913
    *,
    seg_est_usd: float,
    avail_usd: float,
    downstream_reserved_usd: float,
    gpu: str,
    world_size: int,
    sandbox_allowance_usd: float = 0.0,
) -> tuple[int, float]:
    """Derive a segment-scoped timeout and exact maximum authorized liability strictly <= avail_usd."""
    headroom_after_downstream = max(0.0, avail_usd - downstream_reserved_usd)
    rate_per_s = (gpu_hourly_rate_usd(gpu) * world_size) / 3600.0
    min_viable_usd = (MIN_SEGMENT_TIMEOUT_SECONDS + DEFAULT_SHUTDOWN_MARGIN_SECONDS) * rate_per_s + sandbox_allowance_usd
    preferred_floor_usd = (300 + DEFAULT_SHUTDOWN_MARGIN_SECONDS) * rate_per_s + sandbox_allowance_usd
    target_alloc = max(
        preferred_floor_usd,
        seg_est_usd * 2.00 + DEFAULT_SHUTDOWN_MARGIN_SECONDS * rate_per_s + sandbox_allowance_usd,
    )
    seg_alloc = min(avail_usd, max(min_viable_usd, min(headroom_after_downstream, target_alloc)))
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
    if liability > avail_usd + 1e-6:
        return 0, 0.0
    return timeout_s, liability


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
    plan_sha: str,
    initial_done: int = 0,
    downstream_est_usd: float = 0.0,
    rates: ThroughputRates | None = None,
    eval_stage: str | None = None,
    eval_panel_override: str | None = None,
    baseline_path: str | None = None,
    baseline_sha256: str | None = None,
    volume_ledger_relpath: str | None = None,
    stage_fraction: float | None = None,
) -> tuple[dict[str, object], BudgetLedger, str | None]:
    """Execute a stage in bounded segments, reserving exact worst-case authorized liability per call."""
    target, seg_cap = _stage_target_and_cap(stage, plan)
    eff_eval_panel = (eval_panel_override or plan.eval_panel) if stage == "eval" else None
    est_stage_key = "eval_locked" if (stage == "eval" and eff_eval_panel == "locked") else stage
    stage_fracs = {est_stage_key: stage_fraction} if stage_fraction is not None else None
    stage_est = estimate(
        plan,
        rates,
        stages_subset=[est_stage_key],
        include_cpu_build=False,
        stage_remaining_fractions=stage_fracs,
    )
    stage_est_usd = stage_est.expected_compute_usd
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
            else 0.0
        )
        rem_total = stage_est_usd + downstream_est_usd
        if ledger.total_committed_usd + ledger.running_usd + 1.20 * rem_total > plan.budget_ceiling_usd:
            return last_res, ledger, f"budget_exhausted_before_{stage}"
        avail_usd = plan.budget_ceiling_usd - (ledger.total_committed_usd + ledger.running_usd)
        timeout_s, liability = _compute_segment_timeout_and_liability(
            seg_est_usd=stage_est_usd,
            avail_usd=avail_usd,
            downstream_reserved_usd=1.20 * downstream_est_usd,
            gpu=eff_gpu,
            world_size=eff_world,
            sandbox_allowance_usd=eval_sandbox,
        )
        if timeout_s < MIN_SEGMENT_TIMEOUT_SECONDS:
            return last_res, ledger, f"budget_insufficient_for_{stage}_timeout"
        stop_dl = max(30, timeout_s - WORKER_STOP_HEADROOM_SECONDS)
        ledger = BudgetLedger(ledger.spent_usd, ledger.running_usd + liability, ledger.build_receipt_usd)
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
        ledger = BudgetLedger(
            ledger.spent_usd + seg_spend,
            max(0.0, ledger.running_usd - liability),
            ledger.build_receipt_usd,
        )
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=volume_ledger_relpath)
        if last_res.get("stopped_early_reason") is not None:
            return last_res, ledger, str(last_res["stopped_early_reason"])
        return last_res, ledger, None

    # P1-8: Resuming at an already-completed stage boundary (`done >= target`) recovers its committed inference checkpoint!
    if done >= target and resume_cursor is not None:
        rec_ckpt, rec_sha = _recover_completed_boundary_checkpoint(stage, resume_cursor, plan_sha, probe)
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
        total_rem_est = observed_usd_per_unit * float(rem_units) + downstream_est_usd
        if ledger.total_committed_usd + ledger.running_usd + 1.20 * total_rem_est > plan.budget_ceiling_usd:
            last_res["spend_usd"] = round(total_spend, 4)
            return last_res, ledger, f"budget_exhausted_before_{stage}_seg_{seg_end}"
        avail_usd = plan.budget_ceiling_usd - (ledger.total_committed_usd + ledger.running_usd)
        rem_after_seg_est = observed_usd_per_unit * float(max(0, rem_units - seg_units)) + downstream_est_usd
        timeout_s, liability = _compute_segment_timeout_and_liability(
            seg_est_usd=seg_est,
            avail_usd=avail_usd,
            downstream_reserved_usd=1.20 * rem_after_seg_est,
            gpu=eff_gpu,
            world_size=eff_world,
            sandbox_allowance_usd=seg_sandbox,
        )
        if timeout_s < MIN_SEGMENT_TIMEOUT_SECONDS:
            last_res["spend_usd"] = round(total_spend, 4)
            return last_res, ledger, f"budget_insufficient_for_{stage}_timeout"
        stop_dl = max(30, timeout_s - WORKER_STOP_HEADROOM_SECONDS)
        ledger = BudgetLedger(ledger.spent_usd, ledger.running_usd + liability, ledger.build_receipt_usd)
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
        ledger = BudgetLedger(
            ledger.spent_usd + seg_spend,
            max(0.0, ledger.running_usd - liability),
            ledger.build_receipt_usd,
        )
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=volume_ledger_relpath)

        default_steps = seg_end * 2 if stage == "rl" else seg_end
        steps_now = int(str(last_res.get("steps_completed", default_steps)))
        new_done = steps_now // 2 if stage == "rl" else steps_now
        actual_units = max(1, new_done - done)
        observed_usd_per_unit = max(observed_usd_per_unit, seg_spend / float(actual_units))

        stopped_early = last_res.get("stopped_early_reason")
        if stopped_early is not None:
            # P1-11: Orderly wall-clock deadline with a resumable checkpoint continues cleanly to next segment!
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
    locked_baseline: str | None = None
    locked_baseline_sha: str | None = None
    pending_locked_eval: dict[str, object] | None = None
    locked_verdict: str | None = None


def _run_long_extension_branch(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    plan: PostTrainSpec,
    *,
    attempt_id: str,
    plan_sha: str,
    planned_stages: list[str],
    exec_impl: StageExecutor,
    probe: VolumeProbe,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    vol_ledger_rel: str | None,
    cal_rates: ThroughputRates | None,
    is_modal_prod: bool,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    campaign_state: dict[str, object],
    stage_outputs: dict[str, object],
    persist_campaign: bool,
    manifest_rel: str,
) -> tuple[BudgetLedger, str | None]:
    """Execute the protected multi-segment `long_extension` branch and its dev promotion gate."""
    ext_train_cfg, ext_step = _load_extension_resume_meta(plan.extension_resume, probe)
    ext_spec = resolve_long_extension_spec(
        plan,
        run_name=f"{attempt_id}_long_ext",
        resume_training_config=ext_train_cfg,
        require_resume_config=is_modal_prod,
        resume_step=ext_step,
    )
    ext_payload = ext_spec.to_payload()
    ext_segments: list[dict[str, object]] = []
    ext_ckpt: str | None = None
    ext_ckpt_sha: str | None = None
    ext_est_total = estimate(
        plan, cal_rates, stages_subset=["long_extension"], include_cpu_build=False
    ).expected_compute_usd
    ext_seg_est = ext_est_total / 2.0
    total_slots = _total_calib_eval_slots(plan, planned_stages)
    post_ext_stages = [*planned_stages, "eval"]
    if plan.eval_panel == "locked":
        post_ext_stages.append("eval_locked")
    post_ext_downstream = estimate(
        plan,
        cal_rates,
        stages_subset=post_ext_stages,
        include_cpu_build=False,
        stage_remaining_fractions={"eval": _calib_eval_fraction(1 + len(planned_stages), total_slots)},
    ).expected_compute_usd
    for seg_idx in range(8):
        rem_ext_est = max(ext_seg_est, ext_est_total - seg_idx * ext_seg_est)
        if (
            ledger.total_committed_usd + ledger.running_usd + 1.20 * (rem_ext_est + post_ext_downstream)
            > plan.budget_ceiling_usd
        ):
            return ledger, f"budget_exhausted_before_long_extension_seg_{seg_idx}"
        avail_usd = plan.budget_ceiling_usd - (ledger.total_committed_usd + ledger.running_usd)
        timeout_s, liability = _compute_segment_timeout_and_liability(
            seg_est_usd=ext_seg_est,
            avail_usd=avail_usd,
            downstream_reserved_usd=1.20 * post_ext_downstream,
            gpu=plan.gpu,
            world_size=plan.world_size,
        )
        if timeout_s < MIN_SEGMENT_TIMEOUT_SECONDS:
            return ledger, f"budget_exhausted_before_long_extension_seg_{seg_idx}"
        if seg_idx > 0:
            ext_payload["reset_data_cursor"] = False
        ledger = BudgetLedger(ledger.spent_usd, ledger.running_usd + liability, ledger.build_receipt_usd)
        save_ledger(ledger_path, ledger, probe=probe, volume_ledger_relpath=vol_ledger_rel)
        t_ext = time.monotonic()
        ext_res = exec_impl.run_long_extension_segment(ext_payload, plan, timeout_s=timeout_s)
        ext_segments.append(ext_res)
        ext_spend = _result_spend_usd(
            ext_res, plan, stage="long_extension", wall_elapsed_s=time.monotonic() - t_ext
        )
        ledger = BudgetLedger(
            ledger.spent_usd + ext_spend,
            max(0.0, ledger.running_usd - liability),
            ledger.build_receipt_usd,
        )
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
        ext_payload["resume_from"] = str(next_resume)
    stage_outputs["long_extension"] = ext_segments[-1] if ext_segments else {}
    if not ext_ckpt:
        return ledger, "long_extension_not_completed"
    campaign_state["pending_eval"] = {
        "stage": "long_extension",
        "candidate": ext_ckpt,
        "candidate_sha256": ext_ckpt_sha,
        "eval_panel": "dev",
    }
    if persist_campaign:
        probe.write_json(manifest_rel, campaign_state)
    ext_eval_ds_stages = [*planned_stages, "eval"] if planned_stages else []
    if plan.eval_panel == "locked":
        ext_eval_ds_stages.append("eval_locked")
    ext_eval_downstream = (
        estimate(
            plan,
            cal_rates,
            stages_subset=ext_eval_ds_stages,
            include_cpu_build=False,
            stage_remaining_fractions={"eval": _calib_eval_fraction(len(planned_stages), total_slots)},
        ).expected_compute_usd
        if ext_eval_ds_stages
        else 0.0
    )
    ext_eval, ledger, halt = _run_bounded_stage(
        "eval",
        plan,
        exec_impl=exec_impl,
        parent_path=ext_ckpt,
        parent_sha256=ext_ckpt_sha,
        attempt_dir=f"posttrain/{attempt_id}/eval_long_extension",
        ledger=ledger,
        ledger_path=ledger_path,
        initial_resume=None,
        probe=probe,
        plan_sha=plan_sha,
        downstream_est_usd=ext_eval_downstream,
        rates=cal_rates,
        eval_stage="long_extension",
        eval_panel_override="dev",
        baseline_path=ptrs.active_parent,
        baseline_sha256=ptrs.active_parent_sha,
        volume_ledger_relpath=vol_ledger_rel,
        stage_fraction=_calib_eval_fraction(1, total_slots),
    )
    stage_outputs["eval_long_extension"] = ext_eval
    if halt is not None or not bool(ext_eval.get("promoted", False)):
        if halt is None:
            campaign_state["pending_eval"] = None
            if persist_campaign:
                probe.write_json(manifest_rel, campaign_state)
        return ledger, halt or "long_extension_not_promoted"
    ptrs.active_parent = ext_ckpt
    ptrs.active_parent_sha = (
        str(ext_eval["checkpoint_sha256"]) if ext_eval.get("checkpoint_sha256") else ext_ckpt_sha
    )
    completed_stages.add("long_extension")
    campaign_state["accepted_parent"] = ptrs.active_parent
    campaign_state["accepted_parent_sha256"] = ptrs.active_parent_sha
    campaign_state["dev_parent"] = ptrs.active_parent
    campaign_state["dev_parent_sha256"] = ptrs.active_parent_sha
    campaign_state["completed_stages"] = sorted(completed_stages)
    campaign_state["pending_eval"] = None
    if persist_campaign:
        probe.write_json(manifest_rel, campaign_state)
    return ledger, None


def _record_dev_eval_verdict(  # noqa: PLR0913
    stage: str,
    cand_ckpt: str,
    cand_sha: str | None,
    *,
    promoted: bool,
    plan: PostTrainSpec,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    campaign_state: dict[str, object],
) -> None:
    """Apply a dev promotion verdict and update campaign pointers/state without promoting unverified locked releases."""
    if promoted:
        prev_parent = ptrs.active_parent
        prev_parent_sha = ptrs.active_parent_sha
        ptrs.active_parent = cand_ckpt
        ptrs.active_parent_sha = cand_sha or ptrs.active_parent_sha
        if plan.eval_panel == "locked" and stage in {"sft", "pref", "rl"}:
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
    completed_stages.add(stage)
    hold_for_locked = plan.eval_panel == "locked" and ptrs.pending_locked_eval is not None
    campaign_state["accepted_parent"] = ptrs.locked_baseline if hold_for_locked else ptrs.active_parent
    campaign_state["accepted_parent_sha256"] = ptrs.locked_baseline_sha if hold_for_locked else ptrs.active_parent_sha
    campaign_state["dev_parent"] = ptrs.active_parent
    campaign_state["dev_parent_sha256"] = ptrs.active_parent_sha
    campaign_state["completed_stages"] = sorted(completed_stages)
    campaign_state["pending_eval"] = None
    campaign_state["pending_locked_eval"] = ptrs.pending_locked_eval
    campaign_state["locked_baseline"] = ptrs.locked_baseline
    campaign_state["locked_baseline_sha256"] = ptrs.locked_baseline_sha
    campaign_state["locked_verdict"] = ptrs.locked_verdict


def _run_pending_dev_eval(  # noqa: PLR0913
    pending_eval_info: dict[str, object],
    plan: PostTrainSpec,
    *,
    attempt_id: str,
    plan_sha: str,
    planned_stages: list[str],
    exec_impl: StageExecutor,
    probe: VolumeProbe,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    vol_ledger_rel: str | None,
    cal_rates: ThroughputRates | None,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    campaign_state: dict[str, object],
    stage_outputs: dict[str, object],
    persist_campaign: bool,
    manifest_rel: str,
) -> tuple[BudgetLedger, str | None]:
    """Resume an interrupted pending dev promotion evaluation before starting new training."""
    p_stage = str(pending_eval_info["stage"])
    p_cand = str(pending_eval_info["candidate"])
    p_sha = None if not pending_eval_info.get("candidate_sha256") else str(pending_eval_info["candidate_sha256"])
    p_panel = str(pending_eval_info.get("eval_panel", "dev"))
    total_slots = _total_calib_eval_slots(plan, planned_stages)
    rem_after = [s for s in planned_stages if s not in completed_stages and s != p_stage]
    if plan.long_extension == "run" and "long_extension" not in completed_stages and p_stage != "long_extension":
        rem_after = ["long_extension", *rem_after]
    ds_stages = [*rem_after, "eval"] if rem_after else []
    if plan.eval_panel == "locked":
        ds_stages.append("eval_locked")
    ds_usd = (
        estimate(
            plan,
            cal_rates,
            stages_subset=ds_stages,
            include_cpu_build=False,
            stage_remaining_fractions={"eval": _calib_eval_fraction(len(rem_after), total_slots)},
        ).expected_compute_usd
        if ds_stages
        else 0.0
    )
    eval_out, ledger, eval_halt = _run_bounded_stage(
        "eval",
        plan,
        exec_impl=exec_impl,
        parent_path=p_cand,
        parent_sha256=p_sha,
        attempt_dir=f"posttrain/{attempt_id}/eval_{p_stage}",
        ledger=ledger,
        ledger_path=ledger_path,
        initial_resume=None,
        probe=probe,
        plan_sha=plan_sha,
        downstream_est_usd=ds_usd,
        rates=cal_rates,
        eval_stage=p_stage,
        eval_panel_override=p_panel,
        baseline_path=ptrs.active_parent,
        baseline_sha256=ptrs.active_parent_sha,
        volume_ledger_relpath=vol_ledger_rel,
        stage_fraction=_calib_eval_fraction(1, total_slots) if p_panel == "dev" else None,
    )
    stage_outputs[f"eval_{p_stage}"] = eval_out
    if eval_halt is not None:
        return ledger, eval_halt
    promoted = bool(eval_out.get("promoted", False))
    # P0-2: Rejected `long_extension` MUST NEVER be marked complete or allow 8K training against unextended parent!
    if p_stage == "long_extension" and not promoted:
        campaign_state["pending_eval"] = None
        if persist_campaign:
            probe.write_json(manifest_rel, campaign_state)
        return ledger, "long_extension_not_promoted"
    _record_dev_eval_verdict(
        p_stage,
        p_cand,
        p_sha,
        promoted=promoted,
        plan=plan,
        ptrs=ptrs,
        completed_stages=completed_stages,
        campaign_state=campaign_state,
    )
    if persist_campaign:
        probe.write_json(manifest_rel, campaign_state)
    return ledger, None


def _run_training_stages(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    plan: PostTrainSpec,
    *,
    attempt_id: str,
    plan_sha: str,
    planned_stages: list[str],
    resume_idx: int,
    res_step: int,
    res_cursor: int,
    exec_impl: StageExecutor,
    probe: VolumeProbe,
    ledger: BudgetLedger,
    ledger_path: Path | None,
    vol_ledger_rel: str | None,
    cal_rates: ThroughputRates | None,
    eval_stage_override: str | None,
    baseline_path: str | None,
    baseline_sha256: str | None,
    ptrs: _CampaignPointers,
    completed_stages: set[str],
    campaign_state: dict[str, object],
    stage_outputs: dict[str, object],
    persist_campaign: bool,
    manifest_rel: str,
) -> tuple[BudgetLedger, str | None, bool]:
    """Execute planned training/eval stages and per-stage dev selection. Returns `(ledger, halt, score_only)`."""
    total_slots = _total_calib_eval_slots(plan, planned_stages)
    for idx in range(resume_idx, len(planned_stages)):
        st_name = planned_stages[idx]
        if st_name in completed_stages:
            continue
        is_resume_stage = plan.resume_from is not None and idx == resume_idx
        init_res = plan.resume_from if is_resume_stage else None
        init_done = (res_cursor if st_name == "rl" else res_step) if is_resume_stage else 0
        downstream = [s for s in planned_stages[idx + 1 :] if s not in completed_stages]
        if plan.stage == "all" and st_name in {"sft", "pref", "rl"}:
            downstream_with_eval = [*downstream, "eval"]
            if plan.eval_panel == "locked":
                downstream_with_eval.append("eval_locked")
            ds_fracs: dict[str, float] | None = {
                "eval": _calib_eval_fraction(1 + len(downstream), total_slots)
            }
        else:
            downstream_with_eval = downstream
            ds_fracs = None
        downstream_usd = (
            estimate(
                plan,
                cal_rates,
                stages_subset=downstream_with_eval,
                include_cpu_build=False,
                stage_remaining_fractions=ds_fracs,
            ).expected_compute_usd
            if downstream_with_eval
            else 0.0
        )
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
            plan_sha=plan_sha,
            initial_done=init_done,
            downstream_est_usd=downstream_usd,
            rates=cal_rates,
            eval_stage=(eval_stage_override or "sft") if st_name == "eval" else None,
            baseline_path=baseline_path if st_name == "eval" else None,
            baseline_sha256=baseline_sha256 if st_name == "eval" else None,
            volume_ledger_relpath=vol_ledger_rel,
        )
        stage_outputs[st_name] = out
        if halt is not None:
            return ledger, halt, False

        if st_name in {"sft", "pref", "rl"} and plan.stage == "all":
            cand_ckpt = out.get("checkpoint")
            cand_sha = None if not out.get("checkpoint_sha256") else str(out["checkpoint_sha256"])
            if not cand_ckpt:
                completed_stages.add(st_name)
                campaign_state["completed_stages"] = sorted(completed_stages)
                if persist_campaign:
                    probe.write_json(manifest_rel, campaign_state)
                continue
            campaign_state["pending_eval"] = {
                "stage": st_name,
                "candidate": str(cand_ckpt),
                "candidate_sha256": cand_sha,
                "eval_panel": "dev",
            }
            if persist_campaign:
                probe.write_json(manifest_rel, campaign_state)
            eval_downstream = [*downstream, "eval"] if downstream else []
            if plan.eval_panel == "locked":
                eval_downstream.append("eval_locked")
            eval_ds_fracs: dict[str, float] | None = (
                {"eval": _calib_eval_fraction(len(downstream), total_slots)} if downstream else None
            )
            eval_downstream_usd = (
                estimate(
                    plan,
                    cal_rates,
                    stages_subset=eval_downstream,
                    include_cpu_build=False,
                    stage_remaining_fractions=eval_ds_fracs,
                ).expected_compute_usd
                if eval_downstream
                else 0.0
            )
            eval_out, ledger, eval_halt = _run_bounded_stage(
                "eval",
                plan,
                exec_impl=exec_impl,
                parent_path=str(cand_ckpt),
                parent_sha256=cand_sha,
                attempt_dir=f"posttrain/{attempt_id}/eval_{st_name}",
                ledger=ledger,
                ledger_path=ledger_path,
                initial_resume=None,
                probe=probe,
                plan_sha=plan_sha,
                downstream_est_usd=eval_downstream_usd,
                rates=cal_rates,
                eval_stage=st_name,
                eval_panel_override="dev",
                baseline_path=ptrs.active_parent,
                baseline_sha256=ptrs.active_parent_sha,
                volume_ledger_relpath=vol_ledger_rel,
                stage_fraction=_calib_eval_fraction(1, total_slots),
            )
            stage_outputs[f"eval_{st_name}"] = eval_out
            if eval_halt is not None:
                return ledger, eval_halt, False
            _record_dev_eval_verdict(
                st_name,
                str(cand_ckpt),
                cand_sha,
                promoted=bool(eval_out.get("promoted", False)),
                plan=plan,
                ptrs=ptrs,
                completed_stages=completed_stages,
                campaign_state=campaign_state,
            )
            if persist_campaign:
                probe.write_json(manifest_rel, campaign_state)
        elif st_name == "eval":
            if baseline_path is None:
                return ledger, None, True
            if bool(out.get("promoted", False)) and out.get("checkpoint"):
                ptrs.active_parent = str(out["checkpoint"])
                ptrs.active_parent_sha = (
                    str(out["checkpoint_sha256"]) if out.get("checkpoint_sha256") else plan.parent_sha256
                )
            else:
                ptrs.active_parent = baseline_path
                ptrs.active_parent_sha = baseline_sha256
    return ledger, None, False


def _run_final_locked_eval(  # noqa: PLR0913
    plan: PostTrainSpec,
    *,
    attempt_id: str,
    plan_sha: str,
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
) -> tuple[BudgetLedger, str | None]:
    """Execute the durable final locked release comparison and persist promote/revert verdict."""
    pending = ptrs.pending_locked_eval
    if pending is None:
        return ledger, None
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
        plan_sha=plan_sha,
        downstream_est_usd=0.0,
        rates=cal_rates,
        eval_stage=l_stage,
        eval_panel_override="locked",
        baseline_path=l_base,
        baseline_sha256=l_base_sha,
        volume_ledger_relpath=vol_ledger_rel,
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


def execute_orchestration(  # noqa: PLR0911, PLR0912, PLR0913, PLR0914, PLR0915
    plan: PostTrainSpec,
    *,
    dry_run: bool,
    run_name: str = "aro717_pt",
    ledger_path: Path | None = None,
    build_receipt_path: Path | None = None,
    executor: StageExecutor | None = None,
    volume_probe: VolumeProbe | None = None,
    baseline_path: str | None = None,
    baseline_sha256: str | None = None,
    eval_stage_override: str | None = None,
    expected_corpus_manifest_hash: str | None = None,
    required_milestone: str | None = None,
    auto_calibrate: bool | None = None,
) -> dict[str, object]:
    """Preview (if `dry_run`) or execute admitted stages with durable campaign state, liability guards & eval gates."""
    is_modal_prod = executor is None and not dry_run
    persist_campaign = is_modal_prod or volume_probe is not None
    probe: VolumeProbe = (
        volume_probe
        if volume_probe is not None
        else (ModalVolumeProbe() if is_modal_prod else LocalVolumeProbe())
    )
    vol_ledger_rel = f"posttrain/{run_name}/campaign_ledger.json" if persist_campaign else None
    manifest_rel = f"posttrain/{run_name}/campaign_manifest.json"
    plan_sha = plan.canonical_sha256()

    # Load prior campaign state whenever durable state exists (supports restart even without `--resume`!).
    prior_campaign = (
        probe.read_json(manifest_rel)
        if (persist_campaign or plan.resume_from is not None)
        else None
    )
    completed_stages: set[str] = set()
    accepted_parent = plan.parent_path
    accepted_parent_sha = plan.parent_sha256
    dev_parent = plan.parent_path
    dev_parent_sha = plan.parent_sha256
    pending_eval_info: dict[str, object] | None = None
    pending_locked_eval: dict[str, object] | None = None
    locked_baseline: str | None = None
    locked_baseline_sha: str | None = None
    locked_verdict: str | None = None
    if prior_campaign is not None and str(prior_campaign.get("plan_sha256", "")) == plan_sha:
        completed_stages = {str(s) for s in cast("list[object]", prior_campaign.get("completed_stages", []))}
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

    cal_rates = _load_calibration_rates(plan, probe, run_name)
    ledger = load_ledger(
        ledger_path,
        build_receipt_path=build_receipt_path,
        probe=probe,
        build_id=plan.build_id,
        volume_ledger_relpath=vol_ledger_rel,
    )

    # Read resume cursor BEFORE admission so completed work is NEVER re-priced!
    res_stage, res_step, res_cursor = _read_resume_snapshot_cursor(plan.resume_from, probe)
    planned_stages = _planned_stages(plan)
    pending_eval_stage = None if pending_eval_info is None else str(pending_eval_info.get("stage", ""))
    remaining_stages_for_admission: list[str] = []
    remaining_fracs: dict[str, float] = {}
    if (
        plan.stage == "all"
        and plan.long_extension == "run"
        and "long_extension" not in completed_stages
        and pending_eval_stage != "long_extension"
    ):
        remaining_stages_for_admission.append("long_extension")
    resume_idx = planned_stages.index(res_stage) if (res_stage and res_stage in planned_stages) else 0
    for idx, st_n in enumerate(planned_stages):
        if st_n in completed_stages or st_n == pending_eval_stage or idx < resume_idx:
            continue
        remaining_stages_for_admission.append(st_n)
        if plan.resume_from is not None and idx == resume_idx and res_stage == st_n:
            tgt, _ = _stage_target_and_cap(st_n, plan)
            done_u = res_cursor if st_n == "rl" else res_step
            remaining_fracs[st_n] = max(0.0, float(tgt - done_u) / float(max(1, tgt)))
    total_slots = _total_calib_eval_slots(plan, planned_stages)
    is_resumed_admission = bool(
        completed_stages
        or pending_eval_info is not None
        or pending_locked_eval is not None
        or (plan.resume_from is not None and res_stage)
    )
    if plan.stage == "all" and (remaining_stages_for_admission or pending_eval_info is not None):
        rem_dev_evals = len(remaining_stages_for_admission) + (1 if pending_eval_info is not None else 0)
        remaining_stages_for_admission.append("eval")
        if is_resumed_admission or cal_rates is not None:
            remaining_fracs["eval"] = _calib_eval_fraction(rem_dev_evals, total_slots)
    if plan.stage == "all" and plan.eval_panel == "locked" and (
        remaining_stages_for_admission or pending_locked_eval is not None
    ):
        remaining_stages_for_admission.append("eval_locked")

    use_subset = remaining_stages_for_admission if is_resumed_admission else None
    decision = admit(
        plan,
        ledger,
        rates=cal_rates,
        stages_subset=use_subset,
        stage_remaining_fractions=remaining_fracs or None,
    )
    attempt_id = f"{run_name}_{uuid.uuid4().hex[:8]}"
    summary: dict[str, object] = {
        "dry_run": dry_run,
        "attempt_id": attempt_id,
        "plan_sha256": plan_sha,
        "plan": asdict(plan),
        "estimate": asdict(decision.estimate),
        "admitted": decision.admitted,
        "projected_total_usd": round(decision.projected_total_usd, 4),
        "reason": decision.reason,
        "suggested_tier": None if decision.suggested_spec is None else decision.suggested_spec.tier,
        "volume_roles": {
            mt.REMOTE_DATA_MOUNT: {"volume": mt.DATA_VOLUME_NAME, "read_only": True},
            mt.REMOTE_RUNS_MOUNT: {"volume": mt.RUNS_VOLUME_NAME, "read_only": False},
        },
    }
    if dry_run:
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
    if is_modal_prod and not accepted_parent_sha:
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
        "completed_stages": sorted(completed_stages),
        "pending_eval": pending_eval_info,
        "pending_locked_eval": ptrs.pending_locked_eval,
        "locked_baseline": ptrs.locked_baseline,
        "locked_baseline_sha256": ptrs.locked_baseline_sha,
        "locked_verdict": ptrs.locked_verdict,
    }

    def _persist_manifest() -> None:
        if persist_campaign:
            probe.write_json(manifest_rel, campaign_state)

    _persist_manifest()

    # Auto-calibrate in `--stage all` when enabled and no campaign calibration receipt exists yet (`P1-10`).
    should_auto_cal = is_modal_prod if auto_calibrate is None else auto_calibrate
    is_fresh_campaign = not completed_stages and pending_eval_info is None and ptrs.pending_locked_eval is None
    if should_auto_cal and plan.stage == "all" and cal_rates is None and is_fresh_campaign:
        rem_dev_evals = total_slots - 1
        post_cal_subset = (["long_extension"] if plan.long_extension == "run" else []) + [*planned_stages, "eval"]
        if plan.eval_panel == "locked":
            post_cal_subset.append("eval_locked")
        post_cal_fracs = dict(remaining_fracs)
        post_cal_fracs["eval"] = _calib_eval_fraction(rem_dev_evals, total_slots)
        cal_ds_usd = estimate(
            plan,
            None,
            stages_subset=post_cal_subset,
            include_cpu_build=False,
            stage_remaining_fractions=post_cal_fracs,
        ).expected_compute_usd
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
            plan_sha=plan_sha,
            downstream_est_usd=cal_ds_usd,
            rates=None,
            volume_ledger_relpath=vol_ledger_rel,
            stage_fraction=_calib_eval_fraction(1, total_slots),
        )
        stage_outputs["calibrate"] = cal_out
        if cal_halt is not None:
            summary["stage_outputs"] = stage_outputs
            summary["final_parent"] = ptrs.active_parent
            summary["final_parent_sha256"] = ptrs.active_parent_sha
            summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
            summary["halted_reason"] = cal_halt
            return summary
        cal_rates = _load_calibration_rates(plan, probe, run_name)
        re_decision = admit(
            plan,
            ledger,
            rates=cal_rates,
            stages_subset=post_cal_subset,
            stage_remaining_fractions=post_cal_fracs,
        )
        if not re_decision.admitted:
            summary["stage_outputs"] = stage_outputs
            summary["final_parent"] = ptrs.active_parent
            summary["final_parent_sha256"] = ptrs.active_parent_sha
            summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
            summary["halted_reason"] = f"post_calibration_admission_failed:{re_decision.reason}"
            return summary

    # 0. Resume pending promotion evaluation from a prior interrupted campaign before launching new training!
    if pending_eval_info is not None and plan.stage == "all":
        ledger, eval_halt = _run_pending_dev_eval(
            pending_eval_info,
            plan,
            attempt_id=attempt_id,
            plan_sha=plan_sha,
            planned_stages=planned_stages,
            exec_impl=exec_impl,
            probe=probe,
            ledger=ledger,
            ledger_path=ledger_path,
            vol_ledger_rel=vol_ledger_rel,
            cal_rates=cal_rates,
            ptrs=ptrs,
            completed_stages=completed_stages,
            campaign_state=campaign_state,
            stage_outputs=stage_outputs,
            persist_campaign=persist_campaign,
            manifest_rel=manifest_rel,
        )
        if eval_halt is not None:
            summary["stage_outputs"] = stage_outputs
            summary["final_parent"] = ptrs.active_parent
            summary["final_parent_sha256"] = ptrs.active_parent_sha
            summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
            summary["halted_reason"] = eval_halt
            return summary

    # 1. Protected 717M c8 multi-segment `long_extension` loop + liability metering + eval promotion gate.
    if (
        plan.stage == "all"
        and plan.long_extension == "run"
        and "long_extension" not in completed_stages
        and not (res_stage and res_stage in planned_stages)
    ):
        ledger, ext_halt = _run_long_extension_branch(
            plan,
            attempt_id=attempt_id,
            plan_sha=plan_sha,
            planned_stages=planned_stages,
            exec_impl=exec_impl,
            probe=probe,
            ledger=ledger,
            ledger_path=ledger_path,
            vol_ledger_rel=vol_ledger_rel,
            cal_rates=cal_rates,
            is_modal_prod=is_modal_prod,
            ptrs=ptrs,
            completed_stages=completed_stages,
            campaign_state=campaign_state,
            stage_outputs=stage_outputs,
            persist_campaign=persist_campaign,
            manifest_rel=manifest_rel,
        )
        if ext_halt is not None:
            summary["stage_outputs"] = stage_outputs
            summary["final_parent"] = ptrs.active_parent
            summary["final_parent_sha256"] = ptrs.active_parent_sha
            summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
            summary["halted_reason"] = ext_halt
            return summary

    # 2. Training stages + per-stage DEV selection + durable pending locked eval state when requested!
    ledger, stage_halt, is_score_only = _run_training_stages(
        plan,
        attempt_id=attempt_id,
        plan_sha=plan_sha,
        planned_stages=planned_stages,
        resume_idx=resume_idx,
        res_step=res_step,
        res_cursor=res_cursor,
        exec_impl=exec_impl,
        probe=probe,
        ledger=ledger,
        ledger_path=ledger_path,
        vol_ledger_rel=vol_ledger_rel,
        cal_rates=cal_rates,
        eval_stage_override=eval_stage_override,
        baseline_path=baseline_path,
        baseline_sha256=baseline_sha256,
        ptrs=ptrs,
        completed_stages=completed_stages,
        campaign_state=campaign_state,
        stage_outputs=stage_outputs,
        persist_campaign=persist_campaign,
        manifest_rel=manifest_rel,
    )
    if stage_halt is not None:
        summary["stage_outputs"] = stage_outputs
        summary["final_parent"] = ptrs.active_parent
        summary["final_parent_sha256"] = ptrs.active_parent_sha
        summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
        summary["halted_reason"] = stage_halt
        return summary
    if is_score_only:
        summary["score_only"] = True
        summary["evaluated_checkpoint"] = plan.parent_path
        summary["stage_outputs"] = stage_outputs
        summary["final_parent"] = None
        summary["final_parent_sha256"] = None
        summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
        summary["halted_reason"] = None
        return summary

    # 3. Durable final LOCKED release comparison (executes on initial run AND on restart if interrupted before completion!).
    if plan.stage == "all" and plan.eval_panel == "locked" and ptrs.pending_locked_eval is not None:
        ledger, locked_halt = _run_final_locked_eval(
            plan,
            attempt_id=attempt_id,
            plan_sha=plan_sha,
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
        )
        if locked_halt is not None:
            summary["stage_outputs"] = stage_outputs
            summary["final_parent"] = ptrs.active_parent
            summary["final_parent_sha256"] = ptrs.active_parent_sha
            summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
            summary["halted_reason"] = locked_halt
            return summary

    summary["stage_outputs"] = stage_outputs
    summary["final_parent"] = ptrs.active_parent
    summary["final_parent_sha256"] = ptrs.active_parent_sha
    summary["final_spent_usd"] = round(ledger.total_committed_usd, 4)
    return summary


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
    if action == "read_json":
        if not p.is_file():
            return None
        return cast("dict[str, object]", json.loads(p.read_text(encoding="utf-8")))
    if action == "write_json":
        if payload is not None:
            _ = atomic_write_json(p, payload)
            _runs_vol.commit()
        return {"ok": True}
    if action == "read_ckpt_meta":
        if not p.is_file():
            return None
        return _extract_checkpoint_meta_file(p)
    raise ValueError(f"Unsupported probe action {action!r}")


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
        # Watch for newly published boundary markers during segment execution and commit durably!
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
    sft_tokens: int | None = None,
    sft_steps: int | None = None,
    pref: str | None = None,
    pref_pairs: int | None = None,
    pref_steps: int | None = None,
    rl_prompts: int | None = None,
    rl_steps: int | None = None,
    group_size: int | None = None,
    rollouts: int | None = None,
    max_new_tokens: int | None = None,
    kl: float | None = None,
    seed: int | None = None,
    resume: str | None = None,
    eval_panel: str | None = None,
    eval_stage: str | None = None,
    budget_usd: float | None = None,
    expected_corpus_hash: str | None = None,
    milestone: str | None = None,
    dry_run: bool = False,  # noqa: FBT001, FBT002
    ledger_path: str | None = None,
    build_receipt_path: str | None = None,
    run_name: str = "aro717_pt",
) -> None:
    """Typed Modal local entrypoint invoked by `modal run tools/modal_posttrain.py ...`."""
    ov = PostTrainOverrides(
        stage=cast("PostTrainStage | None", stage),
        gpu=gpu,
        long_extension=cast("LongExtensionMode | None", long_extension),
        extension_resume=extension_resume,
        sft_tokens=sft_tokens,
        sft_steps=sft_steps,
        pref=cast("PrefMethod | None", pref),
        pref_pairs=pref_pairs,
        pref_steps=pref_steps,
        rl_prompts=rl_prompts,
        rl_steps=rl_steps,
        group_size=group_size,
        rollouts=rollouts,
        max_new_tokens=max_new_tokens,
        kl=kl,
        seed=seed,
        resume=resume,
        eval_panel=cast("EvalPanelKind | None", eval_panel),
        budget_usd=budget_usd,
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
