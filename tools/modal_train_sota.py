"""Durable two-phase SOTA Modal GPU trainer for ARO on `scaling_v4` sharded corpora.

Executes resumable Warmup-Stable-Decay (WSD) training directly on Modal GPUs (`aro-data` RO,
`aro-runs` RW) across two phases:
  - Phase 1 (`main`): `L=512`, `B=128` (`65,536` tok/step), constant LR after warmup.
  - Phase 2 (`extension`): `L=2,048`, `B=32` (`65,536` tok/step), resumes Phase 1 weights &
    optimizer with `reset_data_cursor=True` on `extension/blocks.json` and runs linear WSD
    cooldown to `0.1 * peak_lr`.

Usage:
  uv run modal run tools/modal_train_sota.py --preset 150m --dry-run
  uv run modal run tools/modal_train_sota.py --preset 150m --run-name aro_sota_150m_v4
  uv run modal run tools/modal_train_sota.py --preset 350m --run-name aro_sota_350m_v4
  uv run modal run tools/modal_train_sota.py --preset smoke --corpus-subdir scaling_v4/sota_v4_21b
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import modal

from aro.models.aro_lm import AROLMConfig
from aro.train import modal_train as mt
from aro.train.scaling_runner import ScalingJobSpec

app = modal.App("aro-train-sota")
_image = mt.build_modal_image()
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=False)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)


@dataclass(frozen=True, slots=True)
class SotaTrainPreset:
    """Two-phase WSD training preset aligned to `65,536`-token updates."""

    name: str
    size_m: int
    main_steps: int
    ext_steps: int
    segment_steps: int
    warmup_steps: int
    peak_lr: float
    weight_decay: float
    emb_weight_decay: float
    beta2: float
    eval_every: int
    eval_batches: int
    est_tok_per_s: float


_PRESETS: dict[str, SotaTrainPreset] = {
    "smoke": SotaTrainPreset(
        name="smoke",
        size_m=150,
        main_steps=40,
        ext_steps=16,
        segment_steps=40,
        warmup_steps=4,
        peak_lr=1.5e-3,
        weight_decay=0.05,
        emb_weight_decay=0.0,
        beta2=0.95,
        eval_every=20,
        eval_batches=2,
        est_tok_per_s=193_500.0,
    ),
    "150m_3b": SotaTrainPreset(
        name="150m_3b",
        size_m=150,
        main_steps=41_200,  # 2.700B main tokens at 65,536 tok/step
        ext_steps=4_600,  # 301.5M ext tokens at 65,536 tok/step (total 3.002B, Chinchilla 20x)
        segment_steps=10_300,  # 4 main segments (~675M tok / ~1h each) + 1 ext segment (~26m)
        warmup_steps=1_000,
        peak_lr=5.0e-3,
        weight_decay=0.05,
        emb_weight_decay=0.0,
        beta2=0.95,
        eval_every=1_000,
        eval_batches=8,
        est_tok_per_s=185_000.0,
    ),
    "150m": SotaTrainPreset(
        name="150m",
        size_m=150,
        main_steps=144_000,  # 9.437B main tokens at 65,536 tok/step
        ext_steps=16_000,  # 1.049B ext tokens at 65,536 tok/step (10% WSD cooldown)
        segment_steps=16_000,  # ~1.5h/segment on H100
        warmup_steps=1_000,
        peak_lr=5.0e-3,
        weight_decay=0.05,
        emb_weight_decay=0.0,
        beta2=0.95,
        eval_every=1_000,
        eval_batches=8,
        est_tok_per_s=185_000.0,
    ),
    "350m": SotaTrainPreset(
        name="350m",
        size_m=350,
        main_steps=288_000,  # 18.874B main tokens at 65,536 tok/step
        ext_steps=32_000,  # 2.097B ext tokens at 65,536 tok/step (10% WSD cooldown)
        segment_steps=10_000,  # ~1.6h/segment on H100
        warmup_steps=2_000,
        peak_lr=1.0e-3,
        weight_decay=0.05,
        emb_weight_decay=0.0,
        beta2=0.95,
        eval_every=1_000,
        eval_batches=8,
        est_tok_per_s=115_600.0,
    ),
}


def build_sota_aro_cfg(size_m: int, *, vocab_size: int = 49_152, eod_token_id: int = 0) -> AROLMConfig:
    """Build the Round 4 Hopper-aligned pure-geometric 150M or 350M ARO config."""
    depth, width, hidden = (14, 768, 3072) if size_m == 150 else (20, 1024, 4224)
    return AROLMConfig(
        vocab_size=vocab_size,
        eod_token_id=eod_token_id,
        max_seq_len=2048,
        num_channels=8,
        spatial_dim=64,
        n_layers=depth,
        n_heads=4,
        scalar_dim=width,
        scalar_ffn_hidden_dims=(hidden,) * depth,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_weight_norm="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
        readout_mode="alg_gap",
        readout_log2_power=7,
        scalar_separate_qk=True,
        scalar_metric_head_dims=(width // 8,) * depth,
        emergent_frame_dim=64,
        emergent_frame_method="qr",
    )


@app.function(
    image=_image,
    gpu="H100",
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=10800,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_sota_segment(
    spec_payload: dict[str, object],
    *,
    auto_resume: bool = False,
) -> dict[str, object]:
    """Run one resumable Hopper BF16/Muon scaling segment on Modal and commit `aro-runs`."""
    _runs_vol.reload()
    if auto_resume:
        run_name = str(spec_payload["run_name"])
        cand = Path(mt.REMOTE_RUNS_MOUNT) / run_name / "resume_latest.pt"
        if cand.is_file():
            spec_payload = {
                **spec_payload,
                "resume_from": f"{run_name}/resume_latest.pt",
                "reset_data_cursor": False,
            }
    out = mt.run_modal_scaling_segment.local(
        spec_payload,
        data_root=mt.REMOTE_DATA_MOUNT,
        output_root=mt.REMOTE_RUNS_MOUNT,
        device="cuda",
        commit_volume=False,
    )
    _runs_vol.commit()
    return out


def _make_phase_spec(  # noqa: PLR0913
    preset: SotaTrainPreset,
    *,
    run_name: str,
    corpus_subdir: str,
    phase: Literal["main", "extension"],
    optimizer: Literal["muon_adamw", "adamw"],
    gpu: str,
    segment_steps: int,
    resume_from: str | None,
    reset_data_cursor: bool,
    peak_lr: float = 0.0,
    target_steps_override: int = 0,
) -> ScalingJobSpec:
    model_cfg = asdict(build_sota_aro_cfg(preset.size_m))
    is_main = phase == "main"
    seq_len = 512 if is_main else 2048
    grad_accum = 2 if preset.size_m >= 350 else 1
    microbatch = (128 if is_main else 32) // grad_accum
    lr = peak_lr if peak_lr > 0.0 else preset.peak_lr
    target_steps = (
        target_steps_override
        if target_steps_override > 0
        else (preset.main_steps if is_main else preset.main_steps + preset.ext_steps)
    )
    cooldown_start = None if is_main else preset.main_steps
    cooldown_steps = 0 if is_main else preset.ext_steps
    milestones = (
        tuple(range(segment_steps, target_steps + 1, segment_steps))
        if preset.name != "smoke" and target_steps_override <= 0
        else (target_steps,)
    )
    return ScalingJobSpec(
        run_name=run_name,
        model_kind="aro",
        model_cfg=model_cfg,
        corpus_subdir=corpus_subdir,
        corpus_phase=phase,
        target_steps=target_steps,
        segment_steps=segment_steps,
        microbatch_size=microbatch,
        grad_accum_steps=grad_accum,
        seq_len=seq_len,
        peak_lr=lr,
        min_lr=0.1 * lr,
        warmup_steps=min(preset.warmup_steps, max(10, target_steps // 10)),
        cooldown_start_step=cooldown_start,
        cooldown_steps=cooldown_steps,
        weight_decay=preset.weight_decay,
        emb_weight_decay=preset.emb_weight_decay,
        optimizer_mode=optimizer,
        beta2=preset.beta2,
        grad_clip=1.0,
        precision="fp32",
        seed=42,
        batch_reader_mode="strided",
        resume_from=resume_from,
        reset_data_cursor=reset_data_cursor,
        milestone_steps=milestones,
        eval_every=min(preset.eval_every, max(1, target_steps // 4)),
        eval_batches=preset.eval_batches,
        use_cuda_graph=True,
        use_compile=False,
        fast_hopper=True,
        gpu=gpu,
    )


def _run_phase_loop(  # noqa: PLR0913
    preset: SotaTrainPreset,
    *,
    phase_run_name: str,
    corpus_subdir: str,
    phase: Literal["main", "extension"],
    optimizer: Literal["muon_adamw", "adamw"],
    gpu: str,
    segment_steps: int,
    initial_resume: str | None,
    initial_reset_cursor: bool,
    auto_resume: bool = True,
    peak_lr: float = 0.0,
) -> dict[str, object]:
    runner = run_sota_segment.with_options(gpu=gpu)
    resume_rel = initial_resume
    reset_cursor = initial_reset_cursor
    use_auto = auto_resume
    last_res: dict[str, object] = {}
    while True:
        spec = _make_phase_spec(
            preset,
            run_name=phase_run_name,
            corpus_subdir=corpus_subdir,
            phase=phase,
            optimizer=optimizer,
            gpu=gpu,
            segment_steps=segment_steps,
            resume_from=resume_rel,
            reset_data_cursor=reset_cursor,
            peak_lr=peak_lr,
        )
        res = runner.remote(spec.to_payload(), auto_resume=use_auto)
        last_res = res
        end_step = int(cast("int", res["end_step"]))
        target_steps = int(cast("int", res["target_steps"]))
        tps = float(cast("float", res["tokens_per_sec"]))
        bpb = float(cast("float", res["final_dev_bpb"]))
        nll = float(cast("float", res["final_dev_nll"]))
        _ = sys.stdout.write(
            f"[{phase}] step={end_step:,}/{target_steps:,} dev_nll={nll:.4f} "
            + f"dev_bpb={bpb:.4f} tok/s={tps:,.0f} gpu={res['gpu_actual']}\n"
        )
        if bool(res["completed"]):
            return last_res
        resume_rel = f"{phase_run_name}/resume_latest.pt"
        reset_cursor = False
        use_auto = False


def _run_lr_sweep(  # noqa: PLR0913
    preset: SotaTrainPreset,
    *,
    base_name: str,
    corpus_subdir: str,
    optimizer: Literal["muon_adamw", "adamw"],
    gpu: str,
    lrs: list[float],
    pilot_steps: int,
) -> None:
    runner = run_sota_segment.with_options(gpu=gpu)
    handles: list[tuple[float, modal.FunctionCall[dict[str, object]]]] = []
    for lr in lrs:
        tag = f"{lr:.0e}".replace("-", "m").replace("+", "p")
        spec = _make_phase_spec(
            preset,
            run_name=f"{base_name}_lr_{tag}",
            corpus_subdir=corpus_subdir,
            phase="main",
            optimizer=optimizer,
            gpu=gpu,
            segment_steps=pilot_steps,
            resume_from=None,
            reset_data_cursor=False,
            peak_lr=lr,
            target_steps_override=pilot_steps,
        )
        handles.append((lr, runner.spawn(spec.to_payload())))
    results: list[dict[str, object]] = []
    for lr, handle in handles:
        res = handle.get()
        nll = float(cast("float", res["final_dev_nll"]))
        bpb = float(cast("float", res["final_dev_bpb"]))
        tps = float(cast("float", res["tokens_per_sec"]))
        hist = cast("list[dict[str, object]]", res.get("history", []))
        max_gn = max((float(cast("float", h.get("max_grad_norm_interval", 0.0))) for h in hist), default=0.0)
        clips = sum(int(cast("int", h.get("clipped_steps_interval", 0))) for h in hist)
        row: dict[str, object] = {
            "peak_lr": lr,
            "dev_nll": round(nll, 5),
            "dev_bpb": round(bpb, 5),
            "tok_per_s": round(tps, 1),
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
def main(  # noqa: PLR0913
    *,
    preset: str = "150m",
    run_name: str = "",
    corpus_subdir: str = "scaling_v4/sota_v4_21b",
    optimizer: str = "muon_adamw",
    gpu: str = "H100",
    peak_lr: float = 0.0,
    lr_sweep: str = "",
    pilot_steps: int = 2000,
    segment_steps: int = 0,
    resume_main_step: int = 0,
    skip_main: bool = False,
    fresh: bool = False,
    dry_run: bool = False,
) -> None:
    """Launch or resume a full two-phase (`L=512` main -> `L=2,048` ext) SOTA ARO training run."""
    if preset not in _PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected {tuple(_PRESETS)}")
    if optimizer not in {"muon_adamw", "adamw"}:
        raise ValueError(f"Unsupported optimizer {optimizer!r}; expected 'muon_adamw' or 'adamw'")
    opt_mode: Literal["muon_adamw", "adamw"] = "muon_adamw" if optimizer == "muon_adamw" else "adamw"
    cfg = _PRESETS[preset]
    seg_steps = segment_steps if segment_steps > 0 else cfg.segment_steps
    base_name = run_name or f"aro_sota_{cfg.name}_v4"
    if lr_sweep:
        lrs = [float(x.strip()) for x in lr_sweep.split(",") if x.strip()]
        _ = sys.stdout.write(
            f"[modal_train_sota] LR sweep preset={cfg.name} lrs={lrs} steps={pilot_steps} "
            + f"({pilot_steps * 65_536:,} tok each)\n"
        )
        if not dry_run:
            _run_lr_sweep(
                cfg,
                base_name=base_name,
                corpus_subdir=corpus_subdir,
                optimizer=opt_mode,
                gpu=gpu,
                lrs=lrs,
                pilot_steps=pilot_steps,
            )
        return
    main_run = f"{base_name}_main"
    ext_run = f"{base_name}_ext"
    total_toks = (cfg.main_steps + cfg.ext_steps) * 65_536
    est_hours = total_toks / cfg.est_tok_per_s / 3600.0
    est_usd = est_hours * 3.95
    plan = {
        "preset": cfg.name,
        "run_name": base_name,
        "corpus_subdir": corpus_subdir,
        "optimizer": opt_mode,
        "gpu": gpu,
        "peak_lr": peak_lr if peak_lr > 0.0 else cfg.peak_lr,
        "main_steps": cfg.main_steps,
        "ext_steps": cfg.ext_steps,
        "segment_steps": seg_steps,
        "total_tokens": total_toks,
        "est_h100_hours": round(est_hours, 2),
        "est_h100_usd": round(est_usd, 2),
    }
    _ = sys.stdout.write(f"[modal_train_sota] plan={json.dumps(plan)}\n")
    if dry_run:
        return

    if not skip_main:
        init_main_resume = (
            f"{main_run}/resume_step_{resume_main_step:06d}.pt" if resume_main_step > 0 else None
        )
        _ = _run_phase_loop(
            cfg,
            phase_run_name=main_run,
            corpus_subdir=corpus_subdir,
            phase="main",
            optimizer=opt_mode,
            gpu=gpu,
            segment_steps=seg_steps,
            initial_resume=init_main_resume,
            initial_reset_cursor=False,
            auto_resume=not fresh and resume_main_step <= 0,
            peak_lr=peak_lr,
        )

    final_res = _run_phase_loop(
        cfg,
        phase_run_name=ext_run,
        corpus_subdir=corpus_subdir,
        phase="extension",
        optimizer=opt_mode,
        gpu=gpu,
        segment_steps=seg_steps,
        initial_resume=f"{main_run}/resume_latest.pt",
        initial_reset_cursor=True,
        auto_resume=not fresh,
        peak_lr=peak_lr,
    )
    out_path = Path("tmp") / f"{base_name}_final_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _ = out_path.write_text(json.dumps(final_res, indent=2), encoding="utf-8")
    _ = sys.stdout.write(f"[modal_train_sota] DONE -> {out_path}\n")
