"""Shared 717M ARO Arm C architecture factory and token-invariant WSD schedule builder.

Single source of truth used by `tools/modal_train_sota.py`, `tools/modal_benchmark.py`, and
CPU schedule/resume regression tests so architecture dimensions, global-batch scaling,
fixed-token dev evaluation, and milestone boundaries can never drift between trainer and bench.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

from aro.models.aro_lm import AROLMConfig
from aro.spec_parsing import parse_choice
from aro.train.distributed import parse_modal_gpu_count
from aro.train.scaling_runner import ScalingJobSpec

if TYPE_CHECKING:
    from aro.kernels import FP8Mode
    from aro.train.train_lm import CooldownCurve

type Arch717MName = Literal["c6", "c8", "14l"]
type Schedule717MName = Literal["smoke", "pilot", "7b", "21b"]

MODAL_H100_USD_PER_HOUR = 4.2912
DEFAULT_MICROBATCH_TOKENS = 16_384
V5_READER_UPDATE_TOKENS = 65_536


@dataclass(frozen=True, slots=True)
class Arch717MSpec:
    """Immutable 717M-class ARO Arm C architecture geometry."""

    name: Arch717MName
    num_channels: int
    n_layers: int
    scalar_dim: int
    ffn_dim: int
    n_heads: int
    metric_head_dim: int
    est_tok_per_s: float


ARCH_717M_SPECS: dict[Arch717MName, Arch717MSpec] = {
    "c6": Arch717MSpec(
        name="c6",
        num_channels=6,
        n_layers=22,
        scalar_dim=1536,
        ffn_dim=5120,
        n_heads=6,
        metric_head_dim=128,
        est_tok_per_s=46_000.0,
    ),
    "c8": Arch717MSpec(
        name="c8",
        num_channels=8,
        n_layers=22,
        scalar_dim=1536,
        ffn_dim=4992,
        n_heads=6,
        metric_head_dim=128,
        est_tok_per_s=44_000.0,
    ),
    "14l": Arch717MSpec(
        name="14l",
        num_channels=6,
        n_layers=14,
        scalar_dim=2048,
        ffn_dim=5760,
        n_heads=8,
        metric_head_dim=128,
        est_tok_per_s=52_000.0,
    ),
}


@dataclass(frozen=True, slots=True)
class Schedule717MSpec:
    """Token-invariant WSD schedule defined in 65,536-token reader updates (`V5_READER_UPDATE_TOKENS`)."""

    name: Schedule717MName
    main_updates: int
    ext_updates: int
    long_ext_updates: int
    segment_updates: int
    warmup_updates: int
    main_cooldown_updates: int
    eval_every_updates: int
    eval_tokens: int
    default_corpus_subdir: str = "scaling_v5/sota_v5_21b/b01"
    peak_lr: float = 3.0e-3
    weight_decay: float = 0.05
    emb_weight_decay: float = 0.0
    beta2: float = 0.95


SCHEDULE_717M_SPECS: dict[Schedule717MName, Schedule717MSpec] = {
    "smoke": Schedule717MSpec(
        name="smoke",
        main_updates=40,  # 2.62M tokens (matches smoke_v5 40 main updates!)
        ext_updates=16,  # 1.05M tokens (matches smoke_v5 16 ext updates!)
        long_ext_updates=4,  # 262K L=8,192 tokens (matches smoke_v5 4 long_ext updates!)
        segment_updates=40,
        warmup_updates=4,
        main_cooldown_updates=0,
        eval_every_updates=20,
        eval_tokens=131_072,  # Matches smoke_v5 dev_raw_targets=131,072!
        default_corpus_subdir="scaling_v5/smoke_v5/b01",
    ),
    "pilot": Schedule717MSpec(
        name="pilot",
        main_updates=500,  # 32.77M tokens: 50 warmup + 400 stable + 50 cooldown
        ext_updates=0,
        long_ext_updates=0,
        segment_updates=500,
        warmup_updates=50,
        main_cooldown_updates=50,
        eval_every_updates=100,
        eval_tokens=524_288,
    ),
    "7b": Schedule717MSpec(
        name="7b",
        main_updates=96_000,  # 6.291B main tokens (24 full v5 blocks)
        ext_updates=10_800,  # 707.8M ext tokens (total 6.999B)
        long_ext_updates=8_000,  # optional 524.29M L=8,192 long_ext tokens (2 full blocks)
        segment_updates=4_000,  # 262.14M tok/segment (~1.4-1.8h on H100; safe under 4h timeout)
        warmup_updates=1_000,
        main_cooldown_updates=0,
        eval_every_updates=1_000,
        eval_tokens=524_288,
    ),
    "21b": Schedule717MSpec(
        name="21b",
        main_updates=288_000,  # 18.874B main tokens (exact 72 full v5 blocks)
        ext_updates=32_000,  # 2.097B ext tokens (exact 8 full v5 blocks; total 20.972B)
        long_ext_updates=8_000,  # optional 524.29M L=8,192 long_ext tokens (total 21.496B / 82 blocks)
        segment_updates=4_000,  # 262.14M tok/segment (~1.4-1.8h on H100; safe under 4h timeout)
        warmup_updates=1_000,
        main_cooldown_updates=0,
        eval_every_updates=1_000,
        eval_tokens=524_288,
    ),
}

PRESET_TO_ARCH_SCHED: dict[str, tuple[Arch717MName, Schedule717MName]] = {
    "717m_smoke": ("c6", "smoke"),
    "717m_pilot_c6": ("c6", "pilot"),
    "717m_pilot_c8": ("c8", "pilot"),
    "717m_pilot_14l": ("14l", "pilot"),
    "717m_7b": ("c6", "7b"),
    "717m_21b": ("c6", "21b"),
}


def build_717m_aro_cfg(
    arch: Arch717MName | Arch717MSpec,
    *,
    vocab_size: int = 49_152,
    eod_token_id: int = 0,
    max_seq_len: int = 2048,
) -> AROLMConfig:
    """Build an explicit 717M-class ARO Arm C config with `scalar_metric_head_dims=(128,)*L`."""
    spec = ARCH_717M_SPECS[arch] if isinstance(arch, str) else arch
    return AROLMConfig(
        vocab_size=vocab_size,
        eod_token_id=eod_token_id,
        max_seq_len=max_seq_len,
        num_channels=spec.num_channels,
        spatial_dim=128,
        emergent_frame_dim=128,
        n_layers=spec.n_layers,
        n_heads=spec.n_heads,
        scalar_dim=spec.scalar_dim,
        scalar_ffn_hidden_dims=(spec.ffn_dim,) * spec.n_layers,
        scalar_metric_head_dims=(spec.metric_head_dim,) * spec.n_layers,
        attn_log2_power=4,
        readout_log2_power=7,
    )


def resolve_717m_preset(
    preset: str,
    *,
    arch_override: str = "",
) -> tuple[Arch717MSpec, Schedule717MSpec]:
    """Resolve a named preset plus optional `--arch c6|c8|14l` promotion override."""
    if preset not in PRESET_TO_ARCH_SCHED:
        raise ValueError(f"Unsupported preset {preset!r}; expected {tuple(PRESET_TO_ARCH_SCHED)}")
    default_arch, sched_name = PRESET_TO_ARCH_SCHED[preset]
    arch_name: Arch717MName = (
        parse_choice("arch", arch_override, tuple(ARCH_717M_SPECS))
        if arch_override
        else default_arch
    )
    return ARCH_717M_SPECS[arch_name], SCHEDULE_717M_SPECS[sched_name]


def _div_exact(value: int, divisor: int, label: str) -> int:
    if value % divisor != 0:
        raise ValueError(
            f"{label}={value} must be divisible by reads_per_step={divisor} "
            + f"(global_batch_tokens={divisor * V5_READER_UPDATE_TOKENS}) for exact exposure invariance"
        )
    return value // divisor


def make_717m_phase_spec(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    arch: Arch717MSpec,
    sched: Schedule717MSpec,
    *,
    run_name: str,
    corpus_subdir: str,
    phase: Literal["main", "extension", "long_extension"],
    optimizer: Literal["muon_adamw", "adamw"] = "muon_adamw",
    fp8_mode: FP8Mode = "off",
    adamw_lr_scale: float = 1.0,
    gpu: str = "H100!",
    global_batch_tokens: int = V5_READER_UPDATE_TOKENS,
    microbatch_tokens: int = DEFAULT_MICROBATCH_TOKENS,
    segment_steps_override: int = 0,
    resume_from: str | None = None,
    reset_data_cursor: bool = False,
    peak_lr: float = 0.0,
    min_lr_override: float | None = None,
    cooldown_curve: CooldownCurve = "linear",
    extra_milestone_steps: tuple[int, ...] = (),
    target_updates_override: int = 0,
    cooldown_updates_override: int = 0,
) -> ScalingJobSpec:
    """Derive an exposure-invariant `ScalingJobSpec` from 65,536-token reader updates.

    Supports all three v5 phases:
      - `main` (`L=512`, `streams=128`, `microbatch=32` at `q=16,384`)
      - `extension` (`L=2,048`, `streams=32`, `microbatch=8` at `q=16,384`)
      - `long_extension` (`L=8,192`, `streams=8`, `microbatch=2` at `q=16,384`, post-cooldown
        long-horizon adaptation phase with `max_seq_len=8192`).

    For any valid `global_batch_tokens` multiple of `65,536` (e.g. `65,536` at GA4 or `131,072`
    at GA8), total scored tokens, warmup tokens, cooldown boundary tokens, segment tokens, and
    frozen dev `eval_tokens` remain identically preserved.
    """
    if global_batch_tokens <= 0 or global_batch_tokens % V5_READER_UPDATE_TOKENS != 0:
        raise ValueError(
            f"global_batch_tokens ({global_batch_tokens}) must be a positive multiple of "
            + f"{V5_READER_UPDATE_TOKENS} (v5 block update size)"
        )
    if microbatch_tokens <= 0 or global_batch_tokens % microbatch_tokens != 0:
        raise ValueError(
            f"global_batch_tokens ({global_batch_tokens}) must be divisible by microbatch_tokens ({microbatch_tokens})"
        )
    if phase == "main":
        seq_len = 512
    elif phase == "extension":
        seq_len = 2048
    else:
        seq_len = 8192
    if microbatch_tokens % seq_len != 0:
        raise ValueError(f"microbatch_tokens ({microbatch_tokens}) must be divisible by seq_len ({seq_len})")

    reads_per_step = global_batch_tokens // V5_READER_UPDATE_TOKENS
    grad_accum = global_batch_tokens // microbatch_tokens
    world_size = parse_modal_gpu_count(gpu)
    if grad_accum % world_size != 0:
        raise ValueError(
            f"grad_accum={grad_accum} (global_batch_tokens={global_batch_tokens} // microbatch_tokens={microbatch_tokens}) "
            + f"must be divisible by world_size={world_size} (gpu={gpu!r})"
        )
    microbatch = microbatch_tokens // seq_len
    lr = peak_lr if peak_lr > 0.0 else sched.peak_lr

    main_steps = _div_exact(
        target_updates_override if (phase == "main" and target_updates_override > 0) else sched.main_updates,
        reads_per_step,
        "main_updates",
    )
    ext_steps = _div_exact(sched.ext_updates, reads_per_step, "ext_updates")
    long_ext_steps = _div_exact(sched.long_ext_updates, reads_per_step, "long_ext_updates")
    if phase == "extension" and ext_steps <= 0:
        raise ValueError(f"Schedule {sched.name!r} has ext_updates=0; cannot build extension phase")
    if phase == "long_extension" and long_ext_steps <= 0:
        raise ValueError(f"Schedule {sched.name!r} has long_ext_updates=0; cannot build long_extension phase")

    if phase == "main":
        target_steps = main_steps
        phase_start = 0
        expected_parent_step: int | None = None
        expected_parent_phase: str | None = None
    elif phase == "extension":
        target_steps = main_steps + ext_steps
        phase_start = main_steps
        expected_parent_step = main_steps
        expected_parent_phase = "main"
    else:
        target_steps = main_steps + ext_steps + long_ext_steps
        phase_start = main_steps + ext_steps
        expected_parent_step = main_steps + ext_steps
        expected_parent_phase = "extension"

    target_updates = target_steps * reads_per_step
    warmup_updates_eff = min(sched.warmup_updates, max(reads_per_step, target_updates // 5))
    warmup_steps = max(1, _div_exact(warmup_updates_eff, reads_per_step, "warmup_updates"))
    seg_steps = (
        segment_steps_override
        if segment_steps_override > 0
        else max(1, _div_exact(sched.segment_updates, reads_per_step, "segment_updates"))
    )
    eval_gran = max(reads_per_step, 2) if target_updates >= 8 else reads_per_step
    eval_cap = max(reads_per_step, (target_updates // 4 // eval_gran) * eval_gran)
    eval_every_updates_eff = min(sched.eval_every_updates, eval_cap)
    eval_every = max(1, _div_exact(eval_every_updates_eff, reads_per_step, "eval_every_updates"))

    if phase == "main" and cooldown_updates_override > 0:
        cooldown_steps = _div_exact(cooldown_updates_override, reads_per_step, "cooldown_updates_override")
        cooldown_start: int | None = target_steps - cooldown_steps
    elif phase == "main" and sched.main_cooldown_updates > 0 and target_updates_override <= 0:
        cooldown_steps = _div_exact(sched.main_cooldown_updates, reads_per_step, "main_cooldown_updates")
        cooldown_start = target_steps - cooldown_steps
    elif phase == "extension":
        cooldown_start = main_steps
        cooldown_steps = ext_steps
    elif phase == "long_extension":
        # Post-cooldown long-horizon adaptation phase: holds min_lr (`0.1 * peak_lr`) across L=8,192.
        cooldown_start = main_steps
        cooldown_steps = ext_steps
    else:
        cooldown_start = None
        cooldown_steps = 0

    if sched.name != "smoke" and target_updates_override <= 0:
        ms_list = list(range(phase_start + seg_steps, target_steps + 1, seg_steps))
        if not ms_list or ms_list[-1] != target_steps:
            ms_list.append(target_steps)
        milestones = tuple(ms_list)
    else:
        milestones = (target_steps,)

    model_max_seq_len = 8192 if phase == "long_extension" else 2048

    return ScalingJobSpec(
        run_name=run_name,
        model_kind="aro",
        model_cfg=asdict(build_717m_aro_cfg(arch, max_seq_len=model_max_seq_len)),
        corpus_subdir=corpus_subdir,
        corpus_phase=phase,
        target_steps=target_steps,
        segment_steps=seg_steps,
        microbatch_size=microbatch,
        grad_accum_steps=grad_accum,
        seq_len=seq_len,
        peak_lr=lr,
        min_lr=min_lr_override if min_lr_override is not None else 0.1 * lr,
        warmup_steps=warmup_steps,
        cooldown_start_step=cooldown_start,
        cooldown_steps=cooldown_steps,
        cooldown_curve=cooldown_curve,
        weight_decay=sched.weight_decay,
        emb_weight_decay=sched.emb_weight_decay,
        optimizer_mode=optimizer,
        beta2=sched.beta2,
        grad_clip=1.0,
        expected_parent_step=expected_parent_step,
        expected_parent_phase=expected_parent_phase,
        precision="fp32",
        seed=42,
        batch_reader_mode="strided",
        resume_from=resume_from,
        reset_data_cursor=reset_data_cursor,
        milestone_steps=milestones,
        extra_milestone_steps=extra_milestone_steps,
        eval_every=eval_every,
        eval_batches=max(1, sched.eval_tokens // global_batch_tokens),
        eval_tokens=sched.eval_tokens,
        use_cuda_graph=True,
        use_compile=True,
        fast_hopper=True,
        fp8_mode=fp8_mode,
        adamw_lr_scale=adamw_lr_scale,
        gpu=gpu,
        world_size=world_size,
    )


def lr_sweep_run_name(base_name: str, lr: float, spec_payload: dict[str, object]) -> str:
    """Return a collision-resistant run directory name for an LR sweep trial (`P1-12`)."""
    lr_tag = f"{lr:.6g}".replace(".", "p").replace("-", "m").replace("+", "")
    canonical = {k: v for k, v in spec_payload.items() if k != "run_name"}
    h8 = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:8]
    return f"{base_name}_lr_{lr_tag}_{h8}"
