"""Parallel ARO-only dimension sweep on Modal H100 (`scaling_v4/sota_v4_21b`, ~150M matched params).

Implements the Codex-audited ~150M dimension-sweep family (baseline arms A-E plus hybrid 6x128
arms H8, H10, H11) using identical `sota_v4_21b` `T=512` batches, Muon+AdamW, 500-step warmup +
4,000-step constant LR + 500-step linear WSD cooldown (`5,000` steps = `327.68M` tokens/arm),
and logs DEV BPB, throughput, per-segment peak VRAM, grad stability, and embedding PR.

Usage:
  uv run python tools/modal_dim_sweep.py --verify-local
  uv run modal run tools/modal_dim_sweep.py --bench-fused
  uv run modal run tools/modal_dim_sweep.py --run-name aro_dim_sweep_v2_hybrid --arms H8,H10,H11
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import cast

import modal
import torch

from aro import kernels
from aro.data.scaling_corpus import atomic_write_json
from aro.kernels import (
    aro_runtime_mode,
    fast_hopper_mode,
    geom_block_fusion_mode,
    get_triton_launch_counts,
    reset_triton_launch_counts,
)
from aro.layers import AROLayerConfig, GeometricEquivariantBlock
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import backward_loss, peak_vram_mib, reset_peak_vram, seed_all
from aro.train import modal_train as mt
from aro.train.scaling_runner import ScalingJobSpec
from aro.train.train_lm import measure_lm_sim_invariance

app = modal.App("aro-dim-sweep")
_image = mt.build_modal_image()
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=False)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)


_EXPECTED_ARM_PARAMS: dict[str, int] = {
    "A": 150_627_833,
    "B": 150_273_593,
    "C": 151_039_301,
    "D": 150_449_477,
    "E": 149_518_945,
    "H8": 149_907_365,
    "H10": 150_026_885,
    "H11": 150_283_253,
}


def build_sweep_arms(*, vocab_size: int = 49_152, eod_token_id: int = 0) -> dict[str, tuple[str, AROLMConfig]]:
    """Return the 8 Codex-audited ~150M ARO-only dimension-sweep configurations (A-E, H8/H10/H11)."""

    def _cfg(  # noqa: PLR0913
        *,
        c: int,
        n: int,
        k: int,
        layers: int,
        scalar: int,
        ffn: int,
        m_head: int,
    ) -> AROLMConfig:
        return AROLMConfig(
            vocab_size=vocab_size,
            eod_token_id=eod_token_id,
            max_seq_len=2048,
            num_channels=c,
            spatial_dim=n,
            emergent_frame_dim=k,
            n_layers=layers,
            n_heads=4,
            scalar_dim=scalar,
            scalar_ffn_hidden_dims=(ffn,) * layers,
            scalar_metric_head_dims=(m_head,) * layers,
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
            emergent_frame_method="qr",
        )

    return {
        "A": (
            "ctrl_8x64_14L",
            _cfg(c=8, n=64, k=64, layers=14, scalar=768, ffn=3072, m_head=96),
        ),
        "B": (
            "spatial_4x128_14L",
            _cfg(c=4, n=128, k=128, layers=14, scalar=768, ffn=3072, m_head=96),
        ),
        "C": (
            "wide_6x128_k128_14L",
            _cfg(c=6, n=128, k=128, layers=14, scalar=768, ffn=2688, m_head=96),
        ),
        "D": (
            "wide_6x128_k64_14L",
            _cfg(c=6, n=128, k=64, layers=14, scalar=768, ffn=2688, m_head=96),
        ),
        "E": (
            "scalar1024_8x64_8L",
            _cfg(c=8, n=64, k=64, layers=8, scalar=1024, ffn=3968, m_head=128),
        ),
        "H8": (
            "hybrid_6x128_d1024_8L",
            _cfg(c=6, n=128, k=128, layers=8, scalar=1024, ffn=3456, m_head=128),
        ),
        "H10": (
            "hybrid_6x128_d1024_10L",
            _cfg(c=6, n=128, k=128, layers=10, scalar=1024, ffn=2560, m_head=128),
        ),
        "H11": (
            "hybrid_6x128_d1024_11L",
            _cfg(c=6, n=128, k=128, layers=11, scalar=1024, ffn=2240, m_head=128),
        ),
    }


def _participation_ratio(x: torch.Tensor) -> float:
    xf = x.float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    cov = xc.T @ xc
    denom = float(cov.pow(2).sum().item())
    if denom <= 0.0:
        return 0.0
    trace_val = float(cov.diagonal().sum().item())
    return (trace_val * trace_val) / denom


def _embedding_spectra(ckpt_path: Path) -> dict[str, float]:
    loaded = load_checkpoint(ckpt_path, kind="aro").model
    assert isinstance(loaded, AROLanguageModel)  # noqa: S101
    emb = loaded.token_emb.detach().cpu()  # (V, C, N)
    return {
        "pr_ch0": round(_participation_ratio(emb[:, 0, :]), 2),
        "pr_mean_ch": round(_participation_ratio(emb.mean(dim=1)), 2),
        "pr_flat": round(_participation_ratio(emb.reshape(emb.shape[0], -1)), 2),
    }


def _sweep_segment_spec(  # noqa: PLR0913
    *,
    run_name: str,
    model_cfg_dict: dict[str, object],
    corpus_subdir: str,
    target_steps: int,
    segment_steps: int,
    peak_lr: float,
    warmup_steps: int,
    cooldown_start_step: int | None,
    cooldown_steps: int,
    resume_from: str | None,
    milestone_steps: tuple[int, ...],
    eval_every: int,
) -> ScalingJobSpec:
    return ScalingJobSpec(
        run_name=run_name,
        model_kind="aro",
        model_cfg=model_cfg_dict,
        corpus_subdir=corpus_subdir,
        corpus_phase="main",
        target_steps=target_steps,
        segment_steps=segment_steps,
        microbatch_size=64,
        grad_accum_steps=2,
        seq_len=512,
        peak_lr=peak_lr,
        min_lr=0.1 * peak_lr,
        warmup_steps=warmup_steps,
        cooldown_start_step=cooldown_start_step,
        cooldown_steps=cooldown_steps,
        weight_decay=0.05,
        emb_weight_decay=0.0,
        optimizer_mode="muon_adamw",
        beta2=0.95,
        grad_clip=1.0,
        precision="fp32",
        seed=42,
        batch_reader_mode="strided",
        resume_from=resume_from,
        reset_data_cursor=False,
        milestone_steps=milestone_steps,
        eval_every=eval_every,
        eval_batches=8,
        use_cuda_graph=True,
        use_compile=False,
        fast_hopper=True,
        gpu="H100!",
    )


@app.function(
    image=_image,
    gpu="H100!",
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_sweep_arm(  # noqa: PLR0913, PLR0914
    arm_key: str,
    label: str,
    run_name: str,
    corpus_subdir: str,
    model_cfg_dict: dict[str, object],
    *,
    main_steps: int = 4500,
    cooldown_steps: int = 500,
    peak_lr: float = 5.0e-3,
    warmup_steps: int = 500,
    eval_every: int = 500,
    allow_resume: bool = False,
    cooldown_only: bool = False,
) -> dict[str, object]:
    """Run one matched 5,000-step (4,500 main + 500 WSD cooldown) arm on Modal H100."""
    _runs_vol.reload()
    dev = torch.device("cuda")
    gpu_actual = torch.cuda.get_device_name(dev)
    total_steps = main_steps + cooldown_steps
    main_run = f"{run_name}_{arm_key}_{label}_main"
    cool_run = f"{run_name}_{arm_key}_{label}_cool"
    runs_root = Path(mt.REMOTE_RUNS_MOUNT)
    main_dir = runs_root / main_run
    cool_dir = runs_root / cool_run
    main_milestone_resume = f"{main_run}/resume_step_{main_steps:06d}.pt"

    if not allow_resume and not cooldown_only and (main_dir.exists() or cool_dir.exists()):
        raise RuntimeError(
            f"Refusing to overwrite existing remote run dirs ({main_dir}, {cool_dir}); "
            + "pick a fresh --run-name or pass --allow-resume / --cooldown-only."
        )
    if cooldown_only and not (runs_root / main_milestone_resume).is_file():
        raise RuntimeError(f"--cooldown-only requested but {main_milestone_resume} does not exist.")
    if not allow_resume and cooldown_only and cool_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing {cool_dir}; pass --allow-resume.")

    if cooldown_only:
        r_main = cast(
            "dict[str, object]",
            json.loads((main_dir / "segment_result.json").read_text(encoding="utf-8")),
        )
    else:
        main_spec = _sweep_segment_spec(
            run_name=main_run,
            model_cfg_dict=model_cfg_dict,
            corpus_subdir=corpus_subdir,
            target_steps=main_steps,
            segment_steps=main_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            cooldown_start_step=None,
            cooldown_steps=0,
            resume_from=None,
            milestone_steps=(main_steps,),
            eval_every=eval_every,
        )
        r_main = mt.run_modal_scaling_segment.local(
            asdict(main_spec),
            data_root=mt.REMOTE_DATA_MOUNT,
            output_root=mt.REMOTE_RUNS_MOUNT,
            device="cuda",
            commit_volume=False,
        )
        _runs_vol.commit()

    if int(cast("int", r_main.get("end_step", -1))) != main_steps:
        raise RuntimeError(f"Main segment ended at {r_main.get('end_step')}, expected {main_steps}")

    # Release main-segment Python/CUDA graph state before capturing cooldown graphs.
    torch.cuda.synchronize(dev)
    _ = gc.collect()
    torch.cuda.empty_cache()
    pre_cool_alloc_mib = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 1)
    pre_cool_reserved_mib = round(torch.cuda.memory_reserved(dev) / (1024.0 * 1024.0), 1)
    _ = reset_peak_vram(dev)

    cool_spec = _sweep_segment_spec(
        run_name=cool_run,
        model_cfg_dict=model_cfg_dict,
        corpus_subdir=corpus_subdir,
        target_steps=total_steps,
        segment_steps=cooldown_steps,
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        cooldown_start_step=main_steps,
        cooldown_steps=cooldown_steps,
        resume_from=main_milestone_resume,
        milestone_steps=(total_steps,),
        eval_every=eval_every,
    )
    r_cool = mt.run_modal_scaling_segment.local(
        asdict(cool_spec),
        data_root=mt.REMOTE_DATA_MOUNT,
        output_root=mt.REMOTE_RUNS_MOUNT,
        device="cuda",
        commit_volume=False,
    )
    _runs_vol.commit()
    if int(cast("int", r_cool.get("end_step", -1))) != total_steps:
        raise RuntimeError(f"Cooldown segment ended at {r_cool.get('end_step')}, expected {total_steps}")

    ckpt_path = cool_dir / f"step_{total_steps:06d}.pt"
    spectra = _embedding_spectra(ckpt_path) if ckpt_path.is_file() else {}
    hist = cast("list[dict[str, object]]", r_cool.get("history", []))
    post_w = [h for h in hist if int(cast("int", h.get("step", 0))) > warmup_steps]
    max_gn = max((float(cast("float", h.get("max_grad_norm_interval", 0.0))) for h in post_w), default=0.0)
    clips = sum(int(cast("int", h.get("clipped_steps_interval", 0))) for h in post_w)
    return {
        "arm": arm_key,
        "label": label,
        "gpu_actual": gpu_actual,
        "num_params": r_cool["num_params"],
        "num_embedding_params": r_cool["num_embedding_params"],
        "num_body_params": r_cool["num_body_params"],
        "main_dev_nll": round(float(cast("float", r_main["final_dev_nll"])), 5),
        "main_dev_bpb": round(float(cast("float", r_main["final_dev_bpb"])), 5),
        "cool_dev_nll": round(float(cast("float", r_cool["final_dev_nll"])), 5),
        "cool_dev_bpb": round(float(cast("float", r_cool["final_dev_bpb"])), 5),
        "main_tok_per_s": round(float(cast("float", r_main["tokens_per_sec"])), 1),
        "cool_tok_per_s": round(float(cast("float", r_cool["tokens_per_sec"])), 1),
        "main_peak_vram_mib": round(float(cast("float", r_main["peak_vram_mib"])), 1),
        "cool_peak_vram_mib": round(float(cast("float", r_cool["peak_vram_mib"])), 1),
        "pre_cool_allocated_mib": pre_cool_alloc_mib,
        "pre_cool_reserved_mib": pre_cool_reserved_mib,
        "max_grad_norm_post_warmup": round(max_gn, 4),
        "clipped_steps_post_warmup": clips,
        "spectra": spectra,
        "main_elapsed_s": round(float(cast("float", r_main["elapsed_seconds"])), 1),
        "cool_elapsed_s": round(float(cast("float", r_cool["elapsed_seconds"])), 1),
        "history": hist,
    }


def _verify_local() -> None:
    """Verify exact param counts and FP32 Sim(N) equivariance/invariance for all 8 arms on CPU."""
    arms = build_sweep_arms()
    small_arms = build_sweep_arms(vocab_size=256)
    ids = torch.randint(1, 256, (2, 16), generator=torch.Generator().manual_seed(7))
    for key, (label, cfg) in arms.items():
        m_full = AROLanguageModel(cfg)
        n_tot = sum(p.numel() for p in m_full.parameters())
        n_emb = m_full.token_emb.numel()
        del m_full
        expected = _EXPECTED_ARM_PARAMS[key]
        if n_tot != expected:
            raise RuntimeError(f"Arm {key} ({label}) param mismatch: got {n_tot:,}, expected {expected:,}")
        _, small_cfg = small_arms[key]
        m_small = AROLanguageModel(small_cfg).float().eval()
        max_err = measure_lm_sim_invariance(m_small, ids)
        if max_err > 1e-4:
            raise RuntimeError(f"Sim(N) check failed for arm {key} ({label}): {max_err}")
        _ = sys.stdout.write(
            f"[verify] {key:3s} ({label:22s}): total={n_tot:,} emb={n_emb:,} body={n_tot - n_emb:,} "
            + f"C={cfg.num_channels} N={cfg.spatial_dim} K={cfg.resolved_frame_dim} L={cfg.n_layers} "
            + f"d={cfg.scalar_dim} sim_err={max_err:.2e}\n"
        )


def _run_geom_mode(  # noqa: PLR0913
    blk: GeometricEquivariantBlock,
    x0: torch.Tensor,
    s0: torch.Tensor,
    gx: torch.Tensor,
    gs: torch.Tensor,
    *,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, int]]:
    x = x0.clone().requires_grad_()
    s = s0.clone().requires_grad_()
    reset_triton_launch_counts()
    if mode == "ref":
        with aro_runtime_mode("reference"):
            xo, so = blk.forward(x, s)
            assert so is not None  # noqa: S101
            backward_loss((xo * gx).sum() + (so * gs).sum())
    elif mode == "fallback":
        with fast_hopper_mode(), geom_block_fusion_mode(enabled=False):
            xo, so = blk.forward(x, s)
            assert so is not None  # noqa: S101
            backward_loss((xo * gx).sum() + (so * gs).sum())
    else:
        with fast_hopper_mode(), geom_block_fusion_mode(enabled=True):
            xo, so = blk.forward(x, s)
            assert so is not None  # noqa: S101
            backward_loss((xo * gx).sum() + (so * gs).sum())
    grads: dict[str, torch.Tensor] = {"x": cast("torch.Tensor", x.grad), "s": cast("torch.Tensor", s.grad)}
    for name, p in blk.named_parameters():
        grads[name] = cast("torch.Tensor", p.grad)
    return xo.detach(), so.detach(), grads, get_triton_launch_counts()


def _grad_error_summary(
    g_a: dict[str, torch.Tensor], g_b: dict[str, torch.Tensor]
) -> tuple[float, float, float, str]:
    """Return (max_abs, max_rel_l2, min_cos, worst_abs_key) across matching gradient dicts."""
    max_abs, max_rel_l2, min_cos, worst_key = 0.0, 0.0, 1.0, ""
    for k, a in g_a.items():
        af, bf = a.float(), g_b[k].float()
        diff = af - bf
        abs_e = float(diff.abs().max().item())
        if abs_e >= max_abs:
            max_abs, worst_key = abs_e, k
        bn = float(bf.pow(2).sum().sqrt().item())
        if bn > 1e-8:
            max_rel_l2 = max(max_rel_l2, float(diff.pow(2).sum().sqrt().item()) / bn)
            an = float(af.pow(2).sum().sqrt().item())
            if an > 1e-8:
                min_cos = min(min_cos, float((af * bf).sum().item()) / (an * bn))
    return max_abs, max_rel_l2, min_cos, worst_key


def _verify_geom_shape_parity(num_ch: int, hid_ch: int, dim: int, dev: torch.device) -> dict[str, object]:  # noqa: PLR0914
    seed_all(404 + num_ch * 17 + dim)
    cfg = AROLayerConfig(
        num_channels=num_ch,
        n_heads=2,
        head_channels=max(1, num_ch // 2),
        hidden_channels=hid_ch,
        scalar_dim=32,
        scalar_mult=2,
        causal=True,
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
    )
    blk_ref = GeometricEquivariantBlock(cfg).to(dev)
    blk_fb = GeometricEquivariantBlock(cfg).to(dev)
    blk_tri = GeometricEquivariantBlock(cfg).to(dev)
    _ = blk_fb.load_state_dict(blk_ref.state_dict())
    _ = blk_tri.load_state_dict(blk_ref.state_dict())

    x0 = torch.randn(4, 32, num_ch, dim, device=dev) * 0.5
    _ = x0[(0, 0)].zero_()
    x0[(0, 1)] = x0[(0, 2)]
    s0 = torch.randn(4, 32, 32, device=dev)
    gx = torch.randn_like(x0)
    gs = torch.randn_like(s0)

    xo_r, so_r, g_r, _ = _run_geom_mode(blk_ref, x0, s0, gx, gs, mode="ref")
    xo_fb, so_fb, g_fb, c_fb = _run_geom_mode(blk_fb, x0, s0, gx, gs, mode="fallback")
    xo_t, so_t, g_t, c_t = _run_geom_mode(blk_tri, x0, s0, gx, gs, mode="triton")
    if c_t["geom_block_fwd"] != 1 or c_t["geom_block_bwd"] != 1 or c_fb["geom_block_fwd"] != 0:
        raise RuntimeError(f"Unexpected launch counts for {(num_ch, hid_ch, dim)}: tri={c_t}, fb={c_fb}")
    all_finite = all(
        bool(torch.isfinite(v).all())
        for v in (xo_r, so_r, xo_fb, so_fb, xo_t, so_t, *g_r.values(), *g_fb.values(), *g_t.values())
    )
    if not all_finite:
        raise RuntimeError(f"Non-finite values in geom block for {(num_ch, hid_ch, dim)}")
    max_out_ref = float(max((xo_t - xo_r).abs().max().item(), (so_t.float() - so_r).abs().max().item()))
    max_out_fb = float(max((xo_t - xo_fb).abs().max().item(), (so_t.float() - so_fb.float()).abs().max().item()))
    max_g_ref, rel_g_ref, cos_g_ref, worst_ref = _grad_error_summary(g_t, g_r)
    max_g_fb, rel_g_fb, cos_g_fb, worst_fb = _grad_error_summary(g_t, g_fb)
    if max_out_fb > 5e-3 or max_g_fb > 1e-2 or rel_g_fb > 2e-2 or cos_g_fb < 0.999:
        raise RuntimeError(
            f"BF16 fallback parity failed for {(num_ch, hid_ch, dim)}: "
            + f"out={max_out_fb:.6f}, grad={max_g_fb:.6f} ({worst_fb}), rel_l2={rel_g_fb:.6f}, cos={cos_g_fb:.6f}"
        )
    if max_out_ref > 3e-2 or cos_g_ref < 0.99:
        raise RuntimeError(
            f"FP32 ref parity failed for {(num_ch, hid_ch, dim)}: "
            + f"out={max_out_ref:.6f}, grad={max_g_ref:.6f} ({worst_ref}), rel_l2={rel_g_ref:.6f}, cos={cos_g_ref:.6f}"
        )
    return {
        "shape": f"{num_ch}x{hid_ch}x{dim}",
        "launches_fwd_bwd": [c_t["geom_block_fwd"], c_t["geom_block_bwd"]],
        "max_out_vs_ref": round(max_out_ref, 6),
        "max_out_vs_fb": round(max_out_fb, 6),
        "max_grad_vs_ref": round(max_g_ref, 6),
        "rel_l2_grad_vs_ref": round(rel_g_ref, 6),
        "min_cos_grad_vs_ref": round(cos_g_ref, 6),
        "worst_grad_vs_ref": worst_ref,
        "max_grad_vs_fb": round(max_g_fb, 6),
        "rel_l2_grad_vs_fb": round(rel_g_fb, 6),
        "min_cos_grad_vs_fb": round(cos_g_fb, 6),
        "worst_grad_vs_fb": worst_fb,
        "all_finite": all_finite,
    }


@app.function(
    image=_image,
    gpu="H100!",
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=1800,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def verify_and_bench_geom_ffn(corpus_subdir: str) -> dict[str, object]:  # noqa: PLR0914
    """Verify (8,16,64)/(6,12,128)/(4,8,128) fused geom FFN parity and benchmark C/H10/H8 on H100."""
    dev = torch.device("cuda")
    parity_rows = [
        _verify_geom_shape_parity(num_ch, hid_ch, dim, dev)
        for num_ch, hid_ch, dim in ((8, 16, 64), (6, 12, 128), (4, 8, 128))
    ]

    # Benchmark full training step throughput & peak VRAM on real sota_v4_21b T=512 batches.
    all_arms = build_sweep_arms()
    bench_cases: tuple[tuple[str, bool], ...] = (
        ("C", False),
        ("C", True),
        ("H10", True),
        ("H8", True),
        ("H11", True),
    )
    orig_dims = kernels._HOPPER_GEOM_BLOCK_DIMS  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
    bench_rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as tmp_out:
        for arm_key, fused_flag in bench_cases:
            label, cfg = all_arms[arm_key]
            tag = "fused" if fused_flag else "unfused"
            torch.cuda.empty_cache()
            _ = reset_peak_vram(dev)
            reset_triton_launch_counts()
            t0 = time.perf_counter()
            spec = ScalingJobSpec(
                run_name=f"bench_geom_{arm_key}_{tag}",
                model_kind="aro",
                model_cfg=asdict(cfg),
                corpus_subdir=corpus_subdir,
                corpus_phase="main",
                target_steps=40,
                segment_steps=40,
                microbatch_size=64,
                grad_accum_steps=2,
                seq_len=512,
                peak_lr=5.0e-3,
                min_lr=5.0e-4,
                warmup_steps=10,
                cooldown_start_step=None,
                cooldown_steps=0,
                weight_decay=0.05,
                emb_weight_decay=0.0,
                optimizer_mode="muon_adamw",
                beta2=0.95,
                grad_clip=1.0,
                precision="fp32",
                seed=42,
                batch_reader_mode="strided",
                resume_from=None,
                reset_data_cursor=False,
                milestone_steps=(),
                eval_every=40,
                eval_batches=2,
                use_cuda_graph=True,
                use_compile=False,
                fast_hopper=True,
                gpu="H100!",
            )
            kernels._HOPPER_GEOM_BLOCK_DIMS = orig_dims if fused_flag else frozenset({(8, 16, 64)})  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
            try:
                res = mt.run_modal_scaling_segment.local(
                    asdict(spec),
                    data_root=mt.REMOTE_DATA_MOUNT,
                    output_root=tmp_out,
                    device="cuda",
                    commit_volume=False,
                )
            finally:
                kernels._HOPPER_GEOM_BLOCK_DIMS = orig_dims  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
            counts = get_triton_launch_counts()
            hist = cast("list[dict[str, object]]", res.get("history", []))
            steady_tps = float(cast("float", hist[-1].get("tokens_per_sec", res["tokens_per_sec"]))) if hist else 0.0
            bench_rows.append(
                {
                    "arm": arm_key,
                    "label": label,
                    "geom_fused": fused_flag,
                    "num_params": res["num_params"],
                    "steady_tok_per_s": round(steady_tps, 1),
                    "amort_tok_per_s": round(float(cast("float", res["tokens_per_sec"])), 1),
                    "peak_vram_gib": round(float(cast("float", res["peak_vram_mib"])) / 1024.0, 2),
                    "dev_bpb_40": round(float(cast("float", res["final_dev_bpb"])), 5),
                    "geom_fwd_launches": counts["geom_block_fwd"],
                    "geom_bwd_launches": counts["geom_block_bwd"],
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
            )
    return {
        "gpu": torch.cuda.get_device_name(dev),
        "peak_vram_mib_end": round(peak_vram_mib(dev), 1),
        "parity": parity_rows,
        "bench": bench_rows,
    }


@app.local_entrypoint()
def main(  # noqa: PLR0913
    *,
    run_name: str = "",
    corpus_subdir: str = "scaling_v4/sota_v4_21b",
    arms: str = "H8,H10,H11",
    main_steps: int = 4500,
    cooldown_steps: int = 500,
    peak_lr: float = 5.0e-3,
    warmup_steps: int = 500,
    bench_fused: bool = False,
    allow_overwrite: bool = False,
    allow_resume: bool = False,
    cooldown_only: bool = False,
) -> None:
    """Launch all selected ARO dimension-sweep arms in parallel on Modal H100."""
    if bench_fused:
        rep = verify_and_bench_geom_ffn.remote(corpus_subdir)
        out_path = Path("tmp/geom_ffn_6x128_bench.json")
        _ = atomic_write_json(out_path, rep)
        _ = sys.stdout.write(f"[bench_fused] {json.dumps(rep, indent=2)}\n")
        return
    if not run_name.strip():
        raise ValueError("Pass an explicit unique --run-name (e.g. --run-name aro_dim_sweep_v2_hybrid).")
    out_path = Path("tmp") / f"{run_name}_results.json"
    if out_path.exists() and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite existing {out_path}; pass a new --run-name or --allow-overwrite.")
    all_arms = build_sweep_arms()
    chosen = [a.strip().upper() for a in arms.split(",") if a.strip()]
    if not chosen:
        raise ValueError("No arms specified.")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"Duplicate arms in --arms={arms!r}; every arm must be unique.")
    for key in chosen:
        if key not in all_arms:
            raise ValueError(f"Unknown arm {key!r}; expected subset of {sorted(all_arms)}")

    handles: list[tuple[str, modal.FunctionCall[dict[str, object]]]] = []
    for key in chosen:
        label, cfg = all_arms[key]
        handles.append(
            (
                key,
                run_sweep_arm.spawn(
                    key,
                    label,
                    run_name,
                    corpus_subdir,
                    asdict(cfg),
                    main_steps=main_steps,
                    cooldown_steps=cooldown_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    allow_resume=allow_resume,
                    cooldown_only=cooldown_only,
                ),
            )
        )
    _ = sys.stdout.write(
        f"[dim_sweep] Launched {len(handles)} parallel H100! arms ({','.join(chosen)}), "
        + f"{main_steps}+{cooldown_steps}={main_steps + cooldown_steps} steps each -> {out_path}\n"
    )
    _ = sys.stdout.flush()

    rows: list[dict[str, object]] = []
    for _, h in handles:
        res = h.get()
        rows.append(res)
        rows.sort(key=lambda r: float(cast("float", r["cool_dev_bpb"])))
        _ = atomic_write_json(out_path, {"run_name": run_name, "rows": rows})
        summary = {k: v for k, v in res.items() if k != "history"}
        _ = sys.stdout.write(f"[dim_sweep/done] {json.dumps(summary)}\n")
        _ = sys.stdout.flush()

    _ = sys.stdout.write(f"[dim_sweep] COMPLETE (sorted by cool_dev_bpb) -> {out_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--verify-local", action="store_true")
    ns = parser.parse_args()
    if cast("bool", ns.verify_local):
        _verify_local()
