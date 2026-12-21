"""Durable two-phase SOTA Modal GPU trainer for 717M ARO Arm C on `scaling_v5` sharded corpora.

Executes resumable Warmup-Stable-Decay (WSD) training directly on Modal H100 GPUs (`aro-data` RO,
`aro-runs` RW) using the shared 717M architecture & token-invariant schedule factory in
`aro.train.sota_717m`:
  - Phase 1 (`main`): `L=512`, `q=16,384` microbatch (`B_micro=32`, `GA=4` -> `65,536` tok/step,
    or `GA=8` -> `131,072` tok/step with identical scored token exposure).
  - Phase 2 (`extension`): `L=2,048`, `q=16,384` microbatch (`B_micro=8`), resumes Phase 1's
    exact completed boundary checkpoint with `reset_data_cursor=True` on `extension/blocks.json`.

Any 717M pilot winner (`--arch c6|c8|14l`) can be promoted directly to `717m_7b` or `717m_21b`.

Usage:
  uv run modal run tools/modal_train_sota.py --preset 717m_pilot_c6 --dry-run
  uv run modal run tools/modal_train_sota.py --preset 717m_pilot_c8 --run-name aro717_pilot_c8
  uv run modal run tools/modal_train_sota.py --preset 717m_21b --arch c8 --run-name aro717_c8_21b
"""

from __future__ import annotations

import json
import operator
import pickle  # noqa: S403 - only used to catch pickle.UnpicklingError on corrupt checkpoints
import re
import sys
import uuid
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import modal
import torch

from aro.data.scaling_corpus import sha256_file, verify_corpus_manifest
from aro.train import modal_train as mt
from aro.train.distributed import parse_modal_gpu_count
from aro.train.scaling_runner import ScalingJobSpec, compute_run_lineage_sha256
from aro.train.sota_717m import (
    DEFAULT_MICROBATCH_TOKENS,
    MODAL_H100_USD_PER_HOUR,
    V5_READER_UPDATE_TOKENS,
    build_717m_aro_cfg,
    lr_sweep_run_name,
    make_717m_phase_spec,
    resolve_717m_preset,
)

if TYPE_CHECKING:
    from aro.kernels import FP8Mode
    from aro.train.sota_717m import Arch717MSpec, Schedule717MSpec

app = modal.App("aro-train-sota")
_image = mt.build_modal_image()
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=False)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)


_RESUME_STEP_RE = re.compile(r"^resume_step_(\d+)\.pt$")


def _dir_has_existing_run_artifacts(run_dir: Path) -> bool:
    if not run_dir.is_dir():
        return False
    return any(
        p.suffix in {".pt", ".json"} or p.name in {"failures", "evals"}
        for p in run_dir.iterdir()
    )


def _read_ckpt_meta(path: Path) -> tuple[int, str, str | None] | None:
    try:
        raw = cast(
            "dict[str, object]",
            torch.load(path, map_location="cpu", weights_only=True, mmap=True),
        )
        step = int(str(raw.get("global_step", -1)))
        if step < 0:
            return None
        origin = raw.get("phase_origin_checkpoint_sha256")
        return step, str(raw.get("lineage_sha256", "")), (None if origin is None else str(origin))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile):
        return None


def _select_newest_valid_resume(
    run_dir: Path,
    *,
    output_root: Path | None = None,
    expected_lineage_sha256: str | None = None,
    expected_origin_sha256: str | None = None,
) -> str | None:
    """Return the newest readable `resume_step_<N>.pt` (or `resume_latest.pt`) under `run_dir`."""
    if not run_dir.is_dir():
        return None
    rel_prefix = (
        run_dir.relative_to(output_root).as_posix()
        if output_root is not None
        else run_dir.name
    )
    candidates: list[tuple[int, int, Path]] = []
    for p in run_dir.iterdir():
        m = _RESUME_STEP_RE.match(p.name)
        if m is not None and p.is_file():
            candidates.append((int(m.group(1)), 1, p))
    latest = run_dir / "resume_latest.pt"
    if latest.is_file():
        meta = _read_ckpt_meta(latest)
        if meta is not None:
            candidates.append((meta[0], 0, latest))
    if not candidates:
        return None
    candidates.sort(key=operator.itemgetter(0, 1), reverse=True)
    for _, _, cand in candidates:
        meta = _read_ckpt_meta(cand)
        if meta is None:
            continue
        if expected_lineage_sha256 is not None and meta[1] != expected_lineage_sha256:
            continue
        if expected_origin_sha256 is not None and meta[2] != expected_origin_sha256:
            continue
        return f"{rel_prefix}/{cand.name}"
    return None


def _container_cpu(gpu: str) -> float:
    return float(max(mt.DEFAULT_CPU_CORES, 4.0 * parse_modal_gpu_count(gpu)))


def _container_memory_mib(gpu: str) -> int:
    return int(max(mt.DEFAULT_MEMORY_GIB, 16.0 * parse_modal_gpu_count(gpu)) * 1024)


def _expected_lineage_for_payload(spec_payload: dict[str, object], data_root: Path) -> str:
    spec_obj = ScalingJobSpec.from_payload(spec_payload)
    manifest = verify_corpus_manifest(
        data_root / spec_obj.corpus_subdir,
        phase=spec_obj.corpus_phase,
        verify_train=False,
    )
    return compute_run_lineage_sha256(spec_obj, manifest)


def _read_launch_id(run_dir: Path) -> str | None:
    p = run_dir / ".launch_id"
    if not p.is_file():
        return None
    try:
        return p.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _write_launch_id(run_dir: Path, launch_id: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / ".launch_id.tmp"
    _ = tmp.write_text(f"{launch_id}\n", encoding="utf-8")
    _ = tmp.replace(run_dir / ".launch_id")


@app.function(
    image=_image,
    gpu="H100!",
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=14400,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_sota_segment(  # noqa: PLR0912
    spec_payload: dict[str, object],
    *,
    auto_resume: bool = False,
    launch_id: str | None = None,
) -> dict[str, object]:
    """Run one resumable Hopper BF16/Safe-FP8 Muon scaling segment on Modal and commit `aro-runs`."""
    _runs_vol.reload()
    run_name = str(spec_payload["run_name"])
    runs_root = Path(mt.REMOTE_RUNS_MOUNT)
    data_root = Path(mt.REMOTE_DATA_MOUNT)
    run_dir = runs_root / run_name
    resume_from = spec_payload.get("resume_from")
    is_same_run_resume = isinstance(resume_from, str) and resume_from.startswith(f"{run_name}/")
    expected_origin: str | None = None
    if isinstance(resume_from, str) and not is_same_run_resume:
        parent_path = runs_root / resume_from
        if parent_path.is_file():
            expected_origin = sha256_file(parent_path)
    if auto_resume:
        expected_lineage = _expected_lineage_for_payload(spec_payload, data_root)
        chosen = _select_newest_valid_resume(
            run_dir,
            output_root=runs_root,
            expected_lineage_sha256=expected_lineage,
            expected_origin_sha256=expected_origin,
        )
        if chosen is not None:
            spec_payload = {
                **spec_payload,
                "resume_from": chosen,
                "reset_data_cursor": False,
            }
        elif _dir_has_existing_run_artifacts(run_dir):
            if launch_id is not None and _read_launch_id(run_dir) == launch_id:
                pass
            else:
                raise RuntimeError(
                    f"Run directory {run_dir} contains existing artifacts with no matching resumable checkpoint; "
                    + "inspect failures/ or use a new --run-name"
                )
    elif not is_same_run_resume and _dir_has_existing_run_artifacts(run_dir):
        # Allow seamless Modal preemption restart ONLY for the exact same launch_id.
        if launch_id is not None and _read_launch_id(run_dir) == launch_id:
            expected_lineage = _expected_lineage_for_payload(spec_payload, data_root)
            same_lineage = _select_newest_valid_resume(
                run_dir,
                output_root=runs_root,
                expected_lineage_sha256=expected_lineage,
                expected_origin_sha256=expected_origin,
            )
            if same_lineage is not None:
                spec_payload = {
                    **spec_payload,
                    "resume_from": same_lineage,
                    "reset_data_cursor": False,
                }
        else:
            raise RuntimeError(
                f"Refusing overwrite of already-occupied run directory {run_dir}; pass a new --run-name"
            )
    if launch_id is not None and _read_launch_id(run_dir) is None:
        _write_launch_id(run_dir, launch_id)
    world_size = int(str(spec_payload.get("world_size", 1)))
    try:
        if world_size > 1:
            out = mt.launch_torchrun_segment(
                spec_payload,
                world_size=world_size,
                data_root=mt.REMOTE_DATA_MOUNT,
                output_root=mt.REMOTE_RUNS_MOUNT,
                device_type="cuda",
            )
        else:
            out = mt.run_modal_scaling_segment.local(
                spec_payload,
                data_root=mt.REMOTE_DATA_MOUNT,
                output_root=mt.REMOTE_RUNS_MOUNT,
                device="cuda",
                commit_volume=False,
            )
    finally:
        # Always commit volume even on failure so immutable failure receipts persist.
        _runs_vol.commit()
    return out


def _run_phase_loop(  # noqa: PLR0913, PLR0914
    arch: Arch717MSpec,
    sched: Schedule717MSpec,
    *,
    phase_run_name: str,
    corpus_subdir: str,
    phase: Literal["main", "extension", "long_extension"],
    optimizer: Literal["muon_adamw", "adamw"],
    fp8_mode: FP8Mode,
    adamw_lr_scale: float,
    gpu: str,
    segment_steps_override: int,
    initial_resume: str | None,
    initial_reset_cursor: bool,
    auto_resume: bool = True,
    peak_lr: float = 0.0,
    global_batch_tokens: int = V5_READER_UPDATE_TOKENS,
    target_updates_override: int = 0,
    cooldown_updates_override: int = 0,
) -> dict[str, object]:
    runner = run_sota_segment.with_options(
        gpu=gpu, cpu=_container_cpu(gpu), memory=_container_memory_mib(gpu)
    )
    resume_rel = initial_resume
    reset_cursor = initial_reset_cursor
    use_auto = auto_resume
    launch_id = uuid.uuid4().hex[:16]
    last_res: dict[str, object] = {}
    prev_end_step = -1
    while True:
        spec = make_717m_phase_spec(
            arch,
            sched,
            run_name=phase_run_name,
            corpus_subdir=corpus_subdir,
            phase=phase,
            optimizer=optimizer,
            fp8_mode=fp8_mode,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            global_batch_tokens=global_batch_tokens,
            segment_steps_override=segment_steps_override,
            resume_from=resume_rel,
            reset_data_cursor=reset_cursor,
            peak_lr=peak_lr,
            target_updates_override=target_updates_override,
            cooldown_updates_override=cooldown_updates_override,
        )
        res = runner.remote(spec.to_payload(), auto_resume=use_auto, launch_id=launch_id)
        last_res = res
        end_step = int(cast("int", res["end_step"]))
        target_steps = int(cast("int", res["target_steps"]))
        tps = float(cast("float", res["tokens_per_sec"]))
        bpb = float(cast("float", res["final_dev_bpb"]))
        nll = float(cast("float", res["final_dev_nll"]))
        vram = float(cast("float", res["peak_vram_mib"]))
        _ = sys.stdout.write(
            f"[{phase}] step={end_step:,}/{target_steps:,} dev_nll={nll:.4f} "
            + f"dev_bpb={bpb:.4f} tok/s={tps:,.0f} peak_mib={vram:,.0f} gpu={res['gpu_actual']}\n"
        )
        _ = sys.stdout.flush()
        prog_path = Path("tmp") / f"{phase_run_name}_progress.jsonl"
        prog_path.parent.mkdir(parents=True, exist_ok=True)
        with prog_path.open("a", encoding="utf-8") as pf:
            _ = pf.write(
                json.dumps(
                    {
                        "phase": phase,
                        "run_name": phase_run_name,
                        "step": end_step,
                        "target_steps": target_steps,
                        "tokens_seen": res.get("tokens_seen"),
                        "dev_nll": round(nll, 5),
                        "dev_bpb": round(bpb, 5),
                        "tokens_per_sec": round(tps, 1),
                        "peak_vram_mib": round(vram, 1),
                        "completed": bool(res["completed"]),
                        "history": res.get("history", []),
                    }
                )
                + "\n"
            )
        if bool(res["completed"]):
            return last_res
        # Guard against infinite resubmission loops on non-progressing checkpoints (`P0-17`).
        if end_step <= prev_end_step:
            raise RuntimeError(
                f"Phase {phase!r} made no forward progress (end_step={end_step} <= prev={prev_end_step}) "
                + f"without completing (target_steps={target_steps}); aborting loop"
            )
        prev_end_step = end_step
        resume_rel = f"{phase_run_name}/resume_step_{end_step:06d}.pt"
        reset_cursor = False
        use_auto = True


def _plan_lr_sweep(  # noqa: PLR0913
    arch: Arch717MSpec,
    sched: Schedule717MSpec,
    *,
    base_name: str,
    corpus_subdir: str,
    optimizer: Literal["muon_adamw", "adamw"],
    fp8_mode: FP8Mode,
    adamw_lr_scale: float,
    gpu: str,
    lrs: list[float],
    pilot_updates: int,
    global_batch_tokens: int,
) -> list[tuple[float, dict[str, object]]]:
    planned_specs: list[tuple[float, dict[str, object]]] = []
    seen_run_names: set[str] = set()
    for lr in lrs:
        if lr <= 0.0:
            raise ValueError(f"LR sweep values must be positive, got {lr}")
        probe_spec = make_717m_phase_spec(
            arch,
            sched,
            run_name=base_name,
            corpus_subdir=corpus_subdir,
            phase="main",
            optimizer=optimizer,
            fp8_mode=fp8_mode,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            global_batch_tokens=global_batch_tokens,
            segment_steps_override=pilot_updates // (global_batch_tokens // V5_READER_UPDATE_TOKENS),
            peak_lr=lr,
            target_updates_override=pilot_updates,
        )
        rname = lr_sweep_run_name(base_name, probe_spec.peak_lr, probe_spec.to_payload())
        if rname in seen_run_names:
            raise ValueError(f"Duplicate LR sweep run_name detected before spawn: {rname!r}")
        seen_run_names.add(rname)
        payload = {**probe_spec.to_payload(), "run_name": rname}
        planned_specs.append((probe_spec.peak_lr, payload))
    return planned_specs


def _run_lr_sweep(
    planned_specs: list[tuple[float, dict[str, object]]],
    *,
    base_name: str,
    gpu: str,
) -> None:
    runner = run_sota_segment.with_options(
        gpu=gpu, cpu=_container_cpu(gpu), memory=_container_memory_mib(gpu)
    )
    sweep_launch_id = uuid.uuid4().hex[:16]
    handles: list[tuple[float, modal.FunctionCall[dict[str, object]]]] = [
        (lr, runner.spawn(payload, launch_id=sweep_launch_id)) for lr, payload in planned_specs
    ]
    results: list[dict[str, object]] = []
    for lr, handle in handles:
        res = handle.get()
        nll = float(cast("float", res["final_dev_nll"]))
        bpb = float(cast("float", res["final_dev_bpb"]))
        tps = float(cast("float", res["tokens_per_sec"]))
        vram = float(cast("float", res["peak_vram_mib"]))
        hist = cast("list[dict[str, object]]", res.get("history", []))
        max_gn = max((float(cast("float", h.get("max_grad_norm_interval", 0.0))) for h in hist), default=0.0)
        clips = sum(int(cast("int", h.get("clipped_steps_interval", 0))) for h in hist)
        row: dict[str, object] = {
            "peak_lr": lr,
            "run_name": res["run_name"],
            "dev_nll": round(nll, 5),
            "dev_bpb": round(bpb, 5),
            "tok_per_s": round(tps, 1),
            "peak_vram_mib": round(vram, 1),
            "max_grad_norm": round(max_gn, 4),
            "clipped_steps": clips,
            "gpu_actual": res["gpu_actual"],
        }
        results.append(row)
        _ = sys.stdout.write(f"[lr_sweep] {json.dumps(row)}\n")
    out_path = Path("tmp") / f"{base_name}_lr_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _ = out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _ = sys.stdout.write(f"[lr_sweep] saved -> {out_path}\n")


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0914, PLR0915
    *,
    preset: str = "717m_pilot_c6",
    arch: str = "",
    run_name: str = "",
    corpus_subdir: str = "",
    optimizer: str = "muon_adamw",
    fp8_mode: str = "off",
    adamw_lr_scale: float = 1.0,
    global_batch_tokens: int = V5_READER_UPDATE_TOKENS,
    gpu: str = "H100!",
    peak_lr: float = 0.0,
    lr_sweep: str = "",
    pilot_updates: int = 500,
    target_updates: int = 0,
    cooldown_updates: int = 0,
    segment_steps: int = 0,
    resume_main_step: int = 0,
    skip_main: bool = False,
    enable_long_extension: bool = False,
    fresh: bool = False,
    dry_run: bool = False,
) -> None:
    """Launch or resume a 717M Arm C WSD run (`L=512` main -> `L=2,048` ext -> optional `L=8,192` long_ext)."""
    arch_spec, sched_spec = resolve_717m_preset(preset, arch_override=arch)
    if optimizer not in {"muon_adamw", "adamw"}:
        raise ValueError(f"Unsupported optimizer {optimizer!r}; expected 'muon_adamw' or 'adamw'")
    if fp8_mode not in {"off", "safe"}:
        raise ValueError(f"Unsupported fp8_mode {fp8_mode!r}; expected 'off' or 'safe'")
    opt_mode: Literal["muon_adamw", "adamw"] = "muon_adamw" if optimizer == "muon_adamw" else "adamw"
    fp8_typed: FP8Mode = "safe" if fp8_mode == "safe" else "off"

    # Derive default corpus_subdir from the selected schedule (`smoke_v5` vs `sota_v5_21b`) (`P0-I`).
    resolved_corpus = corpus_subdir or sched_spec.default_corpus_subdir
    parts = [p for p in Path(resolved_corpus).parts if p]
    if parts and parts[0] == "scaling_v5" and len(parts) < 3:
        raise ValueError(
            f"corpus_subdir={resolved_corpus!r} must include the immutable build ID "
            + "(e.g. 'scaling_v5/sota_v5_21b/b01' or 'scaling_v5/smoke_v5/b01')"
        )

    base_name = run_name or f"aro_{preset}_{arch_spec.name}_v5"
    if lr_sweep:
        lrs = [float(x.strip()) for x in lr_sweep.split(",") if x.strip()]
        planned_specs = _plan_lr_sweep(
            arch_spec,
            sched_spec,
            base_name=base_name,
            corpus_subdir=resolved_corpus,
            optimizer=opt_mode,
            fp8_mode=fp8_typed,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            lrs=lrs,
            pilot_updates=pilot_updates,
            global_batch_tokens=global_batch_tokens,
        )
        _ = sys.stdout.write(
            f"[modal_train_sota] LR sweep preset={preset} arch={arch_spec.name} lrs={[lr for lr, _ in planned_specs]} "
            + f"updates={pilot_updates} ({pilot_updates * V5_READER_UPDATE_TOKENS:,} tok each)\n"
        )
        if not dry_run:
            _run_lr_sweep(planned_specs, base_name=base_name, gpu=gpu)
        return

    # Construct and validate exact phase specs BEFORE printing plan or launching Modal jobs!
    orig_main_run = f"{base_name}_main"
    if resume_main_step > 0:
        # Fork ALL phases into dedicated rewind directories so original checkpoints are NEVER mutated (`P0-J`).
        fork_prefix = f"{base_name}_rewind_{resume_main_step:06d}"
        main_run = f"{fork_prefix}_main"
        ext_run = f"{fork_prefix}_ext"
        long_ext_run = f"{fork_prefix}_long_ext"
    else:
        main_run = orig_main_run
        ext_run = f"{base_name}_ext"
        long_ext_run = f"{base_name}_long_ext"

    main_spec = make_717m_phase_spec(
        arch_spec,
        sched_spec,
        run_name=main_run,
        corpus_subdir=resolved_corpus,
        phase="main",
        optimizer=opt_mode,
        fp8_mode=fp8_typed,
        adamw_lr_scale=adamw_lr_scale,
        gpu=gpu,
        global_batch_tokens=global_batch_tokens,
        segment_steps_override=segment_steps,
        peak_lr=peak_lr,
        target_updates_override=target_updates,
        cooldown_updates_override=cooldown_updates,
    )
    ext_spec = (
        make_717m_phase_spec(
            arch_spec,
            sched_spec,
            run_name=ext_run,
            corpus_subdir=resolved_corpus,
            phase="extension",
            optimizer=opt_mode,
            fp8_mode=fp8_typed,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            global_batch_tokens=global_batch_tokens,
            segment_steps_override=segment_steps,
            peak_lr=peak_lr,
        )
        if sched_spec.ext_updates > 0
        else None
    )
    long_ext_spec = (
        make_717m_phase_spec(
            arch_spec,
            sched_spec,
            run_name=long_ext_run,
            corpus_subdir=resolved_corpus,
            phase="long_extension",
            optimizer=opt_mode,
            fp8_mode=fp8_typed,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            global_batch_tokens=global_batch_tokens,
            segment_steps_override=segment_steps,
            peak_lr=peak_lr,
        )
        if (enable_long_extension and sched_spec.long_ext_updates > 0)
        else None
    )
    main_updates_eff = target_updates if target_updates > 0 else sched_spec.main_updates
    long_toks = (sched_spec.long_ext_updates * V5_READER_UPDATE_TOKENS) if long_ext_spec is not None else 0
    total_toks = (main_updates_eff + sched_spec.ext_updates) * V5_READER_UPDATE_TOKENS + long_toks
    world_size = parse_modal_gpu_count(gpu)
    scale_eff = 1.0 if world_size == 1 else (0.80 if world_size <= 4 else 0.75)
    est_tps = arch_spec.est_tok_per_s * world_size * scale_eff
    est_hours = total_toks / est_tps / 3600.0
    est_usd = est_hours * MODAL_H100_USD_PER_HOUR * world_size
    plan = {
        "preset": preset,
        "arch": arch_spec.name,
        "run_name": base_name,
        "main_run": main_run,
        "ext_run": ext_run if ext_spec is not None else None,
        "long_ext_run": long_ext_run if long_ext_spec is not None else None,
        "corpus_subdir": resolved_corpus,
        "optimizer": opt_mode,
        "fp8_mode": fp8_typed,
        "adamw_lr_scale": adamw_lr_scale,
        "global_batch_tokens": global_batch_tokens,
        "microbatch_tokens": DEFAULT_MICROBATCH_TOKENS,
        "gpu": gpu,
        "peak_lr": main_spec.peak_lr,
        "main_steps": main_spec.target_steps,
        "ext_steps": 0 if ext_spec is None else (ext_spec.target_steps - main_spec.target_steps),
        "long_ext_steps": 0 if long_ext_spec is None else (long_ext_spec.target_steps - (ext_spec.target_steps if ext_spec is not None else main_spec.target_steps)),
        "enable_long_extension": enable_long_extension,
        "segment_steps": main_spec.segment_steps,
        "eval_tokens": main_spec.eval_tokens,
        "total_tokens": total_toks,
        "est_h100_hours": round(est_hours, 2),
        "est_h100_usd": round(est_usd, 2),
        "model_cfg_layers": build_717m_aro_cfg(arch_spec, max_seq_len=8192 if enable_long_extension else 2048).n_layers,
    }
    _ = sys.stdout.write(f"[modal_train_sota] plan={json.dumps(plan)}\n")
    if dry_run:
        return

    final_res: dict[str, object] = {}
    if not skip_main:
        init_main_resume = (
            f"{orig_main_run}/resume_step_{resume_main_step:06d}.pt" if resume_main_step > 0 else None
        )
        final_res = _run_phase_loop(
            arch_spec,
            sched_spec,
            phase_run_name=main_run,
            corpus_subdir=resolved_corpus,
            phase="main",
            optimizer=opt_mode,
            fp8_mode=fp8_typed,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            segment_steps_override=segment_steps,
            initial_resume=init_main_resume,
            initial_reset_cursor=False,
            auto_resume=not fresh,
            peak_lr=peak_lr,
            global_batch_tokens=global_batch_tokens,
            target_updates_override=target_updates,
            cooldown_updates_override=cooldown_updates,
        )

    if ext_spec is not None:
        final_res = _run_phase_loop(
            arch_spec,
            sched_spec,
            phase_run_name=ext_run,
            corpus_subdir=resolved_corpus,
            phase="extension",
            optimizer=opt_mode,
            fp8_mode=fp8_typed,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            segment_steps_override=segment_steps,
            initial_resume=f"{main_run}/resume_step_{main_spec.target_steps:06d}.pt",
            initial_reset_cursor=True,
            auto_resume=not fresh,
            peak_lr=peak_lr,
            global_batch_tokens=global_batch_tokens,
            target_updates_override=target_updates,
            cooldown_updates_override=cooldown_updates,
        )

    if long_ext_spec is not None:
        parent_le_run = ext_run if ext_spec is not None else main_run
        parent_le_step = ext_spec.target_steps if ext_spec is not None else main_spec.target_steps
        final_res = _run_phase_loop(
            arch_spec,
            sched_spec,
            phase_run_name=long_ext_run,
            corpus_subdir=resolved_corpus,
            phase="long_extension",
            optimizer=opt_mode,
            fp8_mode=fp8_typed,
            adamw_lr_scale=adamw_lr_scale,
            gpu=gpu,
            segment_steps_override=segment_steps,
            initial_resume=f"{parent_le_run}/resume_step_{parent_le_step:06d}.pt",
            initial_reset_cursor=True,
            auto_resume=not fresh,
            peak_lr=peak_lr,
            global_batch_tokens=global_batch_tokens,
            target_updates_override=target_updates,
            cooldown_updates_override=cooldown_updates,
        )
    out_path = Path("tmp") / f"{base_name}_final_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _ = out_path.write_text(json.dumps(final_res, indent=2), encoding="utf-8")
    _ = sys.stdout.write(f"[modal_train_sota] DONE -> {out_path}\n")
