"""Post-training configuration, budget pricing, admission control, and 717M c8 parent contracts.

Single source of truth for the Lite / Standard / Max post-training presets, CLI overrides,
published Modal GPU pricing, maximum-authorized-liability admission checks, per-stage throughput
cost projections, and full-config verified `717M c8` parent & `long_extension` contracts
(`POST_TRAINING.md` §1-§2).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

from aro.train.distributed import parse_modal_gpu_count
from aro.train.scaling_runner import ScalingJobSpec, check_cost_admission
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    SCHEDULE_717M_SPECS,
    build_717m_aro_cfg,
    make_717m_phase_spec,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

type PostTrainTier = Literal["lite", "standard", "max"]
type PostTrainStage = Literal["calibrate", "sft", "pref", "rl", "eval", "all"]
type LongExtensionMode = Literal["off", "run", "reuse"]
type PrefMethod = Literal["simpo", "dpo", "dpo-mean", "off"]
type EvalPanelKind = Literal["dev", "locked"]

# Modal published GPU + 4 physical CPU cores + 16 GiB RAM hourly rates (modal.com/pricing).
MODAL_CPU_MEM_4C_16G_USD_PER_HOUR = 0.316512
MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR = 4.607712
MODAL_GPU_WITH_CPU_MEM_USD_PER_HOUR: dict[str, float] = {
    "H100": MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR,
    "H200": 5.306112,
    "B200": 7.808112,
    "B300": 9.305712,
    "A100": 3.005712,
    "A100-80GB": 3.005712,
    "L40S": 2.307312,
}


def gpu_hourly_rate_usd(gpu: str) -> float:
    """Return per-GPU hourly USD rate including 4 cores + 16 GiB host overhead."""
    base = gpu.split(":", maxsplit=1)[0].rstrip("!").strip().upper()
    if base not in MODAL_GPU_WITH_CPU_MEM_USD_PER_HOUR:
        raise ValueError(
            f"Unsupported Modal GPU type {gpu!r}; known={sorted(MODAL_GPU_WITH_CPU_MEM_USD_PER_HOUR)}"
        )
    return MODAL_GPU_WITH_CPU_MEM_USD_PER_HOUR[base]


def single_gpu_spec(gpu: str) -> str:
    """Return a single-GPU Modal spec matching the GPU family in `gpu` (e.g. `H100:4` -> `H100`)."""
    base = gpu.split(":", maxsplit=1)[0].strip()
    _ = gpu_hourly_rate_usd(base)
    return base


EXPECTED_717M_C8_PARAMS = 717_923_913
LOCKED_EVAL_CASES_PER_DOMAIN = 128
LOCKED_GROUNDED_EVAL_CASES = 256
LOCKED_EVAL_SANDBOX_USD = 0.25
DEV_EVAL_SANDBOX_USD = 0.10
DEFAULT_SFT_BATCH_POSITIONS = 65_536
DEFAULT_PREF_BATCH_PAIRS = 32
DEFAULT_PREF_SLOT_POSITIONS = 2_048
DEFAULT_RL_PROMPTS_PER_BATCH = 16
DEFAULT_RL_MINIBATCHES_PER_ROLLOUT = 2
DEFAULT_LONG_EXT_TOKENS = 524_288_000
DEFAULT_LONG_EXT_GLOBAL_BATCH = 131_072
DEFAULT_SHUTDOWN_MARGIN_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class ThroughputRates:
    """Effective per-GPU rates used to project post-training wall hours and spend."""

    long_ext_pos_per_s: float = 12_000.0
    short_sft_pos_per_s: float = 3_000.0
    long_sft_pos_per_s: float = 800.0
    pref_pos_per_s: float = 2_400.0
    rl_action_tok_per_s: float = 240.0
    gpu_usd_per_hour: float = MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR
    rl_mean_gen_tokens: float | None = None

    def __post_init__(self) -> None:
        """Ensure all throughput rates and hourly GPU pricing are strictly positive."""
        for name, val in (
            ("long_ext_pos_per_s", self.long_ext_pos_per_s),
            ("short_sft_pos_per_s", self.short_sft_pos_per_s),
            ("long_sft_pos_per_s", self.long_sft_pos_per_s),
            ("pref_pos_per_s", self.pref_pos_per_s),
            ("rl_action_tok_per_s", self.rl_action_tok_per_s),
            ("gpu_usd_per_hour", self.gpu_usd_per_hour),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.rl_mean_gen_tokens is not None and (
            not math.isfinite(self.rl_mean_gen_tokens) or self.rl_mean_gen_tokens <= 0.0
        ):
            raise ValueError("rl_mean_gen_tokens must be finite and positive")


TIER_DEFAULT_RL_RATES: dict[PostTrainTier, float] = {
    "lite": 280.0,
    "standard": 240.0,
    "max": 160.0,
}


@dataclass(frozen=True, slots=True)
class PostTrainSpec:
    """Resolved, validated specification for a complete or single-stage post-training run."""

    tier: PostTrainTier
    stage: PostTrainStage
    gpu: str
    world_size: int
    max_seq_len: int
    long_extension: LongExtensionMode
    extension_resume: str | None
    extra_pretrain_tokens: int
    sft_packed_positions: int
    sft_batch_positions: int
    sft_steps: int
    long_sft_fraction: float
    pref_method: PrefMethod
    pref_pairs: int
    pref_batch_pairs: int
    pref_steps: int
    pref_slot_positions: int
    rl_prompts: int
    group_size: int
    rl_prompts_per_batch: int
    rl_rollouts: int
    rl_rollout_batches: int
    rl_steps: int
    rl_mean_gen_tokens: int
    rl_max_new_tokens: int
    rl_kl_coeff: float
    sft_lr: float
    pref_lr: float
    rl_lr: float
    emb_lr_scale: float
    radial_lr_scale: float
    calibration_gpu_hours: float
    cpu_build_hours: float
    extra_cpu_sandbox_usd: float
    budget_ceiling_usd: float
    dev_eval_cases_per_domain: int
    eval_panel: EvalPanelKind
    seed: int
    build_id: str
    parent_path: str | None
    parent_sha256: str | None
    resume_from: str | None

    def _validate_extension_and_sft(self) -> None:
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if self.max_seq_len not in {2048, 4096, 8192}:
            raise ValueError(f"max_seq_len must be 2048, 4096, or 8192; got {self.max_seq_len}")
        if self.long_extension == "run":
            if self.extra_pretrain_tokens != DEFAULT_LONG_EXT_TOKENS:
                raise ValueError(
                    f"long_extension='run' requires extra_pretrain_tokens={DEFAULT_LONG_EXT_TOKENS}"
                )
            if self.max_seq_len != 8192:
                raise ValueError("long_extension='run' requires max_seq_len=8192")
        elif self.long_extension == "reuse":
            if self.extra_pretrain_tokens != 0 or self.max_seq_len != 8192:
                raise ValueError("long_extension='reuse' requires max_seq_len=8192 and extra_pretrain_tokens=0")
        elif self.extra_pretrain_tokens != 0:
            raise ValueError("long_extension='off' must have extra_pretrain_tokens=0")
        if self.sft_batch_positions <= 0 or self.sft_batch_positions % self.max_seq_len != 0:
            raise ValueError("sft_batch_positions must be a positive multiple of max_seq_len")
        if self.sft_packed_positions < 0 or self.sft_packed_positions % self.sft_batch_positions != 0:
            raise ValueError("sft_packed_positions must be divisible by sft_batch_positions")
        if self.sft_steps * self.sft_batch_positions != self.sft_packed_positions:
            raise ValueError("sft_steps * sft_batch_positions must equal sft_packed_positions")
        if not 0.0 <= self.long_sft_fraction <= 1.0:
            raise ValueError("long_sft_fraction must lie in [0, 1]")

    def _validate_pref(self) -> None:
        if self.pref_method == "off":
            if self.pref_pairs != 0 or self.pref_steps != 0:
                raise ValueError("pref_method='off' requires pref_pairs=0 and pref_steps=0")
            return
        if self.pref_batch_pairs <= 0 or self.pref_batch_pairs % self.world_size != 0:
            raise ValueError("pref_batch_pairs must be a positive multiple of world_size")
        if self.pref_pairs < 0 or self.pref_pairs % self.pref_batch_pairs != 0:
            raise ValueError("pref_pairs must be divisible by pref_batch_pairs")
        if self.pref_steps * self.pref_batch_pairs != self.pref_pairs:
            raise ValueError("pref_steps * pref_batch_pairs must equal pref_pairs")

    def _validate_rl(self) -> None:
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2 for relative advantages, got {self.group_size}")
        min_div = DEFAULT_RL_MINIBATCHES_PER_ROLLOUT * self.world_size
        if self.rl_prompts_per_batch <= 0 or self.rl_prompts_per_batch % min_div != 0:
            raise ValueError(
                f"rl_prompts_per_batch={self.rl_prompts_per_batch} must be a positive multiple of "
                + f"2 * world_size ({min_div}) for balanced two-minibatch RL sharding"
            )
        if self.rl_prompts < 0 or self.rl_prompts % self.rl_prompts_per_batch != 0:
            raise ValueError("rl_prompts must be divisible by rl_prompts_per_batch")
        if self.rl_rollouts != self.rl_prompts * self.group_size:
            raise ValueError("rl_rollouts must equal rl_prompts * group_size")
        if self.rl_rollout_batches != self.rl_prompts // self.rl_prompts_per_batch:
            raise ValueError("rl_rollout_batches must equal rl_prompts // rl_prompts_per_batch")
        if self.rl_steps != self.rl_rollout_batches * DEFAULT_RL_MINIBATCHES_PER_ROLLOUT:
            raise ValueError("rl_steps must equal 2 * rl_rollout_batches")

    def __post_init__(self) -> None:
        """Validate all post-training stage counts, divisibility, and budget invariants."""
        _ = gpu_hourly_rate_usd(self.gpu)
        self._validate_extension_and_sft()
        self._validate_pref()
        self._validate_rl()
        if self.rl_max_new_tokens <= 0 or self.rl_mean_gen_tokens <= 0:
            raise ValueError("RL generation token budgets must be positive")
        if self.rl_max_new_tokens > self.max_seq_len - 256:
            raise ValueError(
                f"rl_max_new_tokens={self.rl_max_new_tokens} exceeds max_seq_len - 256 ({self.max_seq_len - 256})"
            )
        if not math.isfinite(self.rl_kl_coeff) or self.rl_kl_coeff < 0.0:
            raise ValueError("rl_kl_coeff must be finite and non-negative")
        for lr_val in (self.sft_lr, self.pref_lr, self.rl_lr, self.emb_lr_scale, self.radial_lr_scale):
            if not math.isfinite(lr_val) or lr_val <= 0.0:
                raise ValueError("Learning rates and LR scales must be finite and positive")
        if not math.isfinite(self.budget_ceiling_usd) or self.budget_ceiling_usd <= 0.0:
            raise ValueError("budget_ceiling_usd must be finite and positive")
        if self.parent_sha256 is not None and not _is_hex_sha256(self.parent_sha256):
            raise ValueError(f"parent_sha256 must be 64 lowercase hex chars, got {self.parent_sha256!r}")

    @property
    def pref_positions(self) -> int:
        """Total preference training positions including both branches."""
        return self.pref_pairs * self.pref_slot_positions

    def canonical_sha256(self) -> str:
        """Return a stable SHA-256 over the resolved training plan (excluding transient routing fields)."""
        d = asdict(self)
        del d["resume_from"]
        del d["stage"]
        blob = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class PostTrainOverrides:
    """Explicit CLI/programmatic overrides applied on top of a named tier preset."""

    stage: PostTrainStage | None = None
    gpu: str | None = None
    long_extension: LongExtensionMode | None = None
    extension_resume: str | None = None
    sft_tokens: int | None = None
    sft_steps: int | None = None
    pref: PrefMethod | None = None
    pref_pairs: int | None = None
    pref_steps: int | None = None
    rl_prompts: int | None = None
    rl_steps: int | None = None
    group_size: int | None = None
    rollouts: int | None = None
    max_new_tokens: int | None = None
    kl: float | None = None
    seed: int | None = None
    resume: str | None = None
    eval_panel: EvalPanelKind | None = None
    budget_usd: float | None = None
    build_id: str | None = None
    parent: str | None = None
    parent_sha256: str | None = None
    sft_lr: float | None = None
    pref_lr: float | None = None
    rl_lr: float | None = None
    emb_lr_scale: float | None = None
    radial_lr_scale: float | None = None


@dataclass(frozen=True, slots=True)
class StageCostEstimate:
    """Projected wall hours and USD spend for one stage or allowance."""

    name: str
    wall_hours: float
    usd: float


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """Full projected wall-hour and USD breakdown for a `PostTrainSpec`."""

    extension: StageCostEstimate
    sft: StageCostEstimate
    pref: StageCostEstimate
    rl: StageCostEstimate
    calibration_eval: StageCostEstimate
    cpu_sandbox: StageCostEstimate
    serial_hours: float
    expected_compute_usd: float
    reserved_usd: float
    budget_ceiling_usd: float


@dataclass(frozen=True, slots=True)
class BudgetLedger:
    """Actual spend already incurred or currently in flight for a post-training campaign."""

    spent_usd: float = 0.0
    running_usd: float = 0.0
    build_receipt_usd: float = 0.0

    def __post_init__(self) -> None:
        """Reject non-finite or negative ledger balances before budget admission."""
        for name, val in (
            ("spent_usd", self.spent_usd),
            ("running_usd", self.running_usd),
            ("build_receipt_usd", self.build_receipt_usd),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"BudgetLedger.{name} must be finite and non-negative, got {val!r}")

    @property
    def total_committed_usd(self) -> float:
        """Total non-reversible spend including data build receipts."""
        return self.spent_usd + self.build_receipt_usd


def segment_authorized_liability_usd(
    timeout_s: int,
    gpu: str,
    world_size: int,
    *,
    shutdown_margin_s: float = DEFAULT_SHUTDOWN_MARGIN_SECONDS,
    sandbox_allowance_usd: float = 0.0,
) -> float:
    """Return the exact worst-case USD liability authorized for a container with `timeout_s`."""
    if timeout_s <= 0:
        return 0.0
    usd_per_sec = (gpu_hourly_rate_usd(gpu) * world_size) / 3600.0
    return (float(timeout_s) + shutdown_margin_s) * usd_per_sec + max(0.0, sandbox_allowance_usd)


def affordable_timeout_seconds(  # noqa: PLR0913
    remaining_usd: float,
    gpu: str,
    world_size: int,
    *,
    shutdown_margin_s: float = DEFAULT_SHUTDOWN_MARGIN_SECONDS,
    max_timeout_s: int = 3_600,
    sandbox_allowance_usd: float = 0.0,
) -> int:
    """Derive a hard Modal container timeout from segment budget allocation (returns 0 if unaffordable)."""
    usable = remaining_usd - max(0.0, sandbox_allowance_usd)
    if not math.isfinite(usable) or usable <= 0.0:
        return 0
    usd_per_sec = (gpu_hourly_rate_usd(gpu) * world_size) / 3600.0
    raw_s = (usable / usd_per_sec) - shutdown_margin_s
    if raw_s < 1.0:
        return 0
    return min(max_timeout_s, int(raw_s))


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    """Cost admission verdict with an affordable fallback suggestion when rejected."""

    admitted: bool
    estimate: CostEstimate
    projected_total_usd: float
    reason: str
    suggested_spec: PostTrainSpec | None = None


def _is_hex_sha256(val: str) -> bool:
    return len(val) == 64 and all(ch in "0123456789abcdef" for ch in val)


def _base_preset(tier: PostTrainTier) -> PostTrainSpec:
    if tier == "lite":
        return PostTrainSpec(
            tier="lite",
            stage="all",
            gpu="H100!",
            world_size=1,
            max_seq_len=2048,
            long_extension="off",
            extension_resume=None,
            extra_pretrain_tokens=0,
            sft_packed_positions=16_777_216,
            sft_batch_positions=DEFAULT_SFT_BATCH_POSITIONS,
            sft_steps=256,
            long_sft_fraction=0.0,
            pref_method="simpo",
            pref_pairs=2_048,
            pref_batch_pairs=DEFAULT_PREF_BATCH_PAIRS,
            pref_steps=64,
            pref_slot_positions=DEFAULT_PREF_SLOT_POSITIONS,
            rl_prompts=512,
            group_size=4,
            rl_prompts_per_batch=DEFAULT_RL_PROMPTS_PER_BATCH,
            rl_rollouts=2_048,
            rl_rollout_batches=32,
            rl_steps=64,
            rl_mean_gen_tokens=256,
            rl_max_new_tokens=1_024,
            rl_kl_coeff=0.0,
            sft_lr=2.0e-5,
            pref_lr=3.0e-6,
            rl_lr=1.0e-6,
            emb_lr_scale=1.0,
            radial_lr_scale=1.0,
            calibration_gpu_hours=1.25,
            cpu_build_hours=0.50,
            extra_cpu_sandbox_usd=1.50,
            budget_ceiling_usd=25.0,
            dev_eval_cases_per_domain=32,
            eval_panel="dev",
            seed=42,
            build_id="pt01",
            parent_path=None,
            parent_sha256=None,
            resume_from=None,
        )
    if tier == "standard":
        return PostTrainSpec(
            tier="standard",
            stage="all",
            gpu="H100:4",
            world_size=4,
            max_seq_len=2048,
            long_extension="off",
            extension_resume=None,
            extra_pretrain_tokens=0,
            sft_packed_positions=67_108_864,
            sft_batch_positions=DEFAULT_SFT_BATCH_POSITIONS,
            sft_steps=1_024,
            long_sft_fraction=0.0,
            pref_method="simpo",
            pref_pairs=8_192,
            pref_batch_pairs=DEFAULT_PREF_BATCH_PAIRS,
            pref_steps=256,
            pref_slot_positions=DEFAULT_PREF_SLOT_POSITIONS,
            rl_prompts=4_096,
            group_size=4,
            rl_prompts_per_batch=DEFAULT_RL_PROMPTS_PER_BATCH,
            rl_rollouts=16_384,
            rl_rollout_batches=256,
            rl_steps=512,
            rl_mean_gen_tokens=320,
            rl_max_new_tokens=1_536,
            rl_kl_coeff=0.0,
            sft_lr=2.0e-5,
            pref_lr=3.0e-6,
            rl_lr=1.0e-6,
            emb_lr_scale=1.0,
            radial_lr_scale=1.0,
            calibration_gpu_hours=0.625,
            cpu_build_hours=1.00,
            extra_cpu_sandbox_usd=4.00,
            budget_ceiling_usd=100.0,
            dev_eval_cases_per_domain=64,
            eval_panel="dev",
            seed=42,
            build_id="pt01",
            parent_path=None,
            parent_sha256=None,
            resume_from=None,
        )
    return PostTrainSpec(
        tier="max",
        stage="all",
        gpu="H100:8",
        world_size=8,
        max_seq_len=8192,
        long_extension="run",
        extension_resume=None,
        extra_pretrain_tokens=DEFAULT_LONG_EXT_TOKENS,
        sft_packed_positions=100_663_296,
        sft_batch_positions=DEFAULT_SFT_BATCH_POSITIONS,
        sft_steps=1_536,
        long_sft_fraction=0.125,
        pref_method="simpo",
        pref_pairs=12_288,
        pref_batch_pairs=DEFAULT_PREF_BATCH_PAIRS,
        pref_steps=384,
        pref_slot_positions=DEFAULT_PREF_SLOT_POSITIONS,
        rl_prompts=6_144,
        group_size=4,
        rl_prompts_per_batch=DEFAULT_RL_PROMPTS_PER_BATCH,
        rl_rollouts=24_576,
        rl_rollout_batches=384,
        rl_steps=768,
        rl_mean_gen_tokens=384,
        rl_max_new_tokens=3_072,
        rl_kl_coeff=0.0,
        sft_lr=2.0e-5,
        pref_lr=3.0e-6,
        rl_lr=1.0e-6,
        emb_lr_scale=1.0,
        radial_lr_scale=1.0,
        calibration_gpu_hours=0.625,
        cpu_build_hours=1.50,
        extra_cpu_sandbox_usd=7.00,
        budget_ceiling_usd=300.0,
        dev_eval_cases_per_domain=128,
        eval_panel="dev",
        seed=42,
        build_id="pt01",
        parent_path=None,
        parent_sha256=None,
        resume_from=None,
    )


def _resolve_sft_counts(
    base: PostTrainSpec, ov: PostTrainOverrides
) -> tuple[int, int]:
    batch = base.sft_batch_positions
    if ov.sft_tokens is not None and ov.sft_steps is not None:
        if ov.sft_tokens != ov.sft_steps * batch:
            raise ValueError(
                f"Inconsistent SFT overrides: sft_tokens={ov.sft_tokens} != "
                + f"sft_steps({ov.sft_steps}) * batch({batch})"
            )
        return ov.sft_tokens, ov.sft_steps
    if ov.sft_tokens is not None:
        if ov.sft_tokens < 0 or ov.sft_tokens % batch != 0:
            raise ValueError(f"sft_tokens={ov.sft_tokens} must be a non-negative multiple of {batch}")
        return ov.sft_tokens, ov.sft_tokens // batch
    if ov.sft_steps is not None:
        if ov.sft_steps < 0:
            raise ValueError(f"sft_steps must be non-negative, got {ov.sft_steps}")
        return ov.sft_steps * batch, ov.sft_steps
    return base.sft_packed_positions, base.sft_steps


def _resolve_pref_counts(
    base: PostTrainSpec, ov: PostTrainOverrides
) -> tuple[PrefMethod, int, int]:
    method = base.pref_method if ov.pref is None else ov.pref
    if method == "off":
        if ov.pref_pairs not in {None, 0} or ov.pref_steps not in {None, 0}:
            raise ValueError("pref='off' cannot be combined with nonzero pref_pairs or pref_steps")
        return "off", 0, 0
    batch = base.pref_batch_pairs
    if ov.pref_pairs is not None and ov.pref_steps is not None:
        if ov.pref_pairs != ov.pref_steps * batch:
            raise ValueError(
                f"Inconsistent preference overrides: pref_pairs={ov.pref_pairs} != "
                + f"pref_steps({ov.pref_steps}) * batch({batch})"
            )
        return method, ov.pref_pairs, ov.pref_steps
    if ov.pref_pairs is not None:
        if ov.pref_pairs < 0 or ov.pref_pairs % batch != 0:
            raise ValueError(f"pref_pairs={ov.pref_pairs} must be a non-negative multiple of {batch}")
        return method, ov.pref_pairs, ov.pref_pairs // batch
    if ov.pref_steps is not None:
        if ov.pref_steps < 0:
            raise ValueError(f"pref_steps must be non-negative, got {ov.pref_steps}")
        return method, ov.pref_steps * batch, ov.pref_steps
    return method, base.pref_pairs, base.pref_steps


def _resolve_rl_counts(
    base: PostTrainSpec, ov: PostTrainOverrides
) -> tuple[int, int, int, int, int]:
    group = base.group_size if ov.group_size is None else ov.group_size
    if group < 2:
        raise ValueError(f"group_size must be >= 2, got {group}")
    ppb = base.rl_prompts_per_batch
    mpr = DEFAULT_RL_MINIBATCHES_PER_ROLLOUT
    prompts_from_steps: int | None = None
    if ov.rl_steps is not None:
        if ov.rl_steps < 0 or ov.rl_steps % mpr != 0:
            raise ValueError(f"rl_steps={ov.rl_steps} must be an even non-negative integer")
        prompts_from_steps = (ov.rl_steps // mpr) * ppb
    prompts_from_rollouts: int | None = None
    if ov.rollouts is not None:
        if ov.rollouts < 0 or ov.rollouts % group != 0:
            raise ValueError(f"rollouts={ov.rollouts} must be divisible by group_size={group}")
        prompts_from_rollouts = ov.rollouts // group
    candidates = [x for x in (ov.rl_prompts, prompts_from_steps, prompts_from_rollouts) if x is not None]
    if candidates and len(set(candidates)) > 1:
        raise ValueError(
            "Inconsistent RL overrides: "
            + f"rl_prompts={ov.rl_prompts}, rl_steps={ov.rl_steps}, rollouts={ov.rollouts}, group_size={group}"
        )
    prompts = candidates[0] if candidates else base.rl_prompts
    if prompts < 0 or prompts % ppb != 0:
        raise ValueError(f"rl_prompts={prompts} must be divisible by rl_prompts_per_batch={ppb}")
    rollout_batches = prompts // ppb
    return prompts, group, prompts * group, rollout_batches, rollout_batches * mpr


def resolve_plan(  # noqa: PLR0914
    tier: PostTrainTier,
    overrides: PostTrainOverrides | None = None,
) -> PostTrainSpec:
    """Resolve a named tier plus explicit overrides into a validated `PostTrainSpec`."""
    base = _base_preset(tier)
    ov = PostTrainOverrides() if overrides is None else overrides

    stage = base.stage if ov.stage is None else ov.stage
    eval_panel = base.eval_panel if ov.eval_panel is None else ov.eval_panel

    gpu = base.gpu if ov.gpu is None else ov.gpu
    world_size = parse_modal_gpu_count(gpu)
    long_ext = base.long_extension if ov.long_extension is None else ov.long_extension
    if long_ext == "run":
        max_seq_len = 8192
        extra_pretrain = DEFAULT_LONG_EXT_TOKENS
        long_sft_frac = base.long_sft_fraction if base.long_sft_fraction > 0.0 else 0.125
    elif long_ext == "reuse":
        max_seq_len = 8192
        extra_pretrain = 0
        long_sft_frac = base.long_sft_fraction if base.long_sft_fraction > 0.0 else 0.125
    else:
        max_seq_len = 2048
        extra_pretrain = 0
        long_sft_frac = 0.0

    sft_pos, sft_steps = _resolve_sft_counts(base, ov)
    pref_method, pref_pairs, pref_steps = _resolve_pref_counts(base, ov)
    rl_prompts, group_size, rl_rollouts, rl_batches, rl_steps = _resolve_rl_counts(base, ov)

    # Preserve Standard's configured H=1536! Only reduce if a long-context tier (e.g. Max H=3072) is explicitly overridden to 2K.
    default_max_new = (
        min(base.rl_max_new_tokens, max_seq_len - 512)
        if base.rl_max_new_tokens > max_seq_len - 256
        else base.rl_max_new_tokens
    )
    resolved_max_new = default_max_new if ov.max_new_tokens is None else ov.max_new_tokens
    parent_sha = ov.parent_sha256.lower() if ov.parent_sha256 is not None else base.parent_sha256
    return PostTrainSpec(
        tier=tier,
        stage=stage,
        gpu=gpu,
        world_size=world_size,
        max_seq_len=max_seq_len,
        long_extension=long_ext,
        extension_resume=base.extension_resume if ov.extension_resume is None else ov.extension_resume,
        extra_pretrain_tokens=extra_pretrain,
        sft_packed_positions=sft_pos,
        sft_batch_positions=base.sft_batch_positions,
        sft_steps=sft_steps,
        long_sft_fraction=long_sft_frac,
        pref_method=pref_method,
        pref_pairs=pref_pairs,
        pref_batch_pairs=base.pref_batch_pairs,
        pref_steps=pref_steps,
        pref_slot_positions=base.pref_slot_positions,
        rl_prompts=rl_prompts,
        group_size=group_size,
        rl_prompts_per_batch=base.rl_prompts_per_batch,
        rl_rollouts=rl_rollouts,
        rl_rollout_batches=rl_batches,
        rl_steps=rl_steps,
        rl_mean_gen_tokens=base.rl_mean_gen_tokens,
        rl_max_new_tokens=resolved_max_new,
        rl_kl_coeff=base.rl_kl_coeff if ov.kl is None else ov.kl,
        sft_lr=base.sft_lr if ov.sft_lr is None else ov.sft_lr,
        pref_lr=base.pref_lr if ov.pref_lr is None else ov.pref_lr,
        rl_lr=base.rl_lr if ov.rl_lr is None else ov.rl_lr,
        emb_lr_scale=base.emb_lr_scale if ov.emb_lr_scale is None else ov.emb_lr_scale,
        radial_lr_scale=base.radial_lr_scale if ov.radial_lr_scale is None else ov.radial_lr_scale,
        calibration_gpu_hours=base.calibration_gpu_hours,
        cpu_build_hours=base.cpu_build_hours,
        extra_cpu_sandbox_usd=base.extra_cpu_sandbox_usd,
        budget_ceiling_usd=base.budget_ceiling_usd if ov.budget_usd is None else ov.budget_usd,
        dev_eval_cases_per_domain=base.dev_eval_cases_per_domain,
        eval_panel=eval_panel,
        seed=base.seed if ov.seed is None else ov.seed,
        build_id=base.build_id if ov.build_id is None else ov.build_id,
        parent_path=base.parent_path if ov.parent is None else ov.parent,
        parent_sha256=parent_sha,
        resume_from=base.resume_from if ov.resume is None else ov.resume,
    )


def default_rates_for_tier(tier: PostTrainTier, gpu: str = "H100!") -> ThroughputRates:
    """Return the `POST_TRAINING.md` §1 baseline per-GPU throughput rates and GPU hourly rate."""
    return ThroughputRates(
        rl_action_tok_per_s=TIER_DEFAULT_RL_RATES[tier],
        gpu_usd_per_hour=gpu_hourly_rate_usd(gpu),
    )


def estimate(  # noqa: PLR0912, PLR0914, PLR0915
    plan: PostTrainSpec,
    rates: ThroughputRates | None = None,
    *,
    stages_subset: Sequence[str] | None = None,
    include_cpu_build: bool = True,
    stage_remaining_fractions: Mapping[str, float] | None = None,
) -> CostEstimate:
    """Project wall hours and USD spend for `plan` (or `stages_subset`) using per-GPU rates."""
    r = default_rates_for_tier(plan.tier, gpu=plan.gpu) if rates is None else rates
    agg_usd_per_h = plan.world_size * r.gpu_usd_per_hour
    fracs: Mapping[str, float] = {} if stage_remaining_fractions is None else stage_remaining_fractions

    def _frac(name: str) -> float:
        return max(0.0, min(1.0, float(fracs.get(name, 1.0))))

    ss: set[str] = set() if stages_subset is None else set(stages_subset)
    if stages_subset is not None:
        run_ext = "long_extension" in ss and plan.long_extension == "run"
        run_sft = "sft" in ss
        run_pref = "pref" in ss and plan.pref_method != "off"
        run_rl = "rl" in ss
        run_calib = bool(ss & {"calibrate", "eval", "eval_locked"})
        run_locked = "eval_locked" in ss
        run_cpu_build = False
        run_sandbox = run_rl and plan.rl_rollouts > 0
    else:
        run_ext = plan.stage == "all" and plan.long_extension == "run"
        run_sft = plan.stage in {"all", "sft"}
        run_pref = plan.stage in {"all", "pref"} and plan.pref_method != "off"
        run_rl = plan.stage in {"all", "rl"}
        run_calib = plan.stage in {"all", "calibrate", "eval"}
        run_locked = plan.stage in {"all", "eval"} and plan.eval_panel == "locked"
        run_cpu_build = plan.stage == "all" and include_cpu_build
        run_sandbox = plan.stage in {"all", "rl"} and plan.rl_rollouts > 0

    ext_h = (
        (plan.extra_pretrain_tokens * _frac("long_extension")) / (r.long_ext_pos_per_s * plan.world_size * 3600.0)
        if run_ext
        else 0.0
    )
    if run_sft and plan.sft_packed_positions > 0:
        sft_f = _frac("sft")
        long_pos = plan.sft_packed_positions * plan.long_sft_fraction * sft_f
        short_pos = (plan.sft_packed_positions * sft_f) - long_pos
        sft_h = (
            short_pos / (r.short_sft_pos_per_s * plan.world_size)
            + long_pos / (r.long_sft_pos_per_s * plan.world_size)
        ) / 3600.0
    else:
        sft_h = 0.0

    pref_h = (
        (plan.pref_positions * _frac("pref")) / (r.pref_pos_per_s * plan.world_size * 3600.0)
        if run_pref and plan.pref_positions > 0
        else 0.0
    )
    if pref_h > 0.0 and plan.pref_method in {"dpo", "dpo-mean"}:
        # Sharded forward-only reference cache scoring adds ~1/3 of a training pass across world_size.
        pref_h *= 4.0 / 3.0
    rl_f = _frac("rl")
    eff_rl_mean_gen = float(plan.rl_mean_gen_tokens) if r.rl_mean_gen_tokens is None else r.rl_mean_gen_tokens
    rl_h = (
        (plan.rl_rollouts * eff_rl_mean_gen * rl_f)
        / (r.rl_action_tok_per_s * plan.world_size * 3600.0)
        if run_rl and plan.rl_rollouts > 0
        else 0.0
    )
    if plan.rl_kl_coeff > 0.0 and rl_h > 0.0:
        rl_h *= 1.15
    if run_calib and ss != {"eval_locked"}:
        if "calibrate" in ss and "eval" not in ss:
            calib_f = _frac("calibrate") if "calibrate" in fracs else _frac("eval")
        elif "calibrate" in ss and "eval" in ss:
            calib_f = (
                min(1.0, _frac("calibrate") + _frac("eval"))
                if ("calibrate" in fracs or "eval" in fracs)
                else 1.0
            )
        else:
            calib_f = _frac("eval")
        base_calib_h = plan.calibration_gpu_hours * calib_f
    else:
        base_calib_h = 0.0
    locked_eval_h = (1.0 if plan.max_seq_len >= 8192 else 0.5) if run_locked else 0.0
    single_gpu_eval = ss <= {"eval", "eval_locked"} and bool(ss)
    eval_wall_h = base_calib_h * float(plan.world_size) if single_gpu_eval else base_calib_h
    calib_h = eval_wall_h + locked_eval_h
    cpu_h = plan.cpu_build_hours if run_cpu_build else 0.0
    if run_cpu_build:
        cpu_usd = plan.extra_cpu_sandbox_usd
    elif run_sandbox:
        cpu_usd = (
            max(
                0.0,
                plan.extra_cpu_sandbox_usd - plan.cpu_build_hours * MODAL_CPU_MEM_4C_16G_USD_PER_HOUR,
            )
            * rl_f
        )
    else:
        cpu_usd = 0.0
    if run_locked:
        cpu_usd += LOCKED_EVAL_SANDBOX_USD
    elif ss == {"eval"} or (stages_subset is None and plan.stage == "eval"):
        cpu_usd += DEV_EVAL_SANDBOX_USD

    ext_est = StageCostEstimate("extension", ext_h, ext_h * agg_usd_per_h)
    sft_est = StageCostEstimate("sft", sft_h, sft_h * agg_usd_per_h)
    pref_est = StageCostEstimate("pref", pref_h, pref_h * agg_usd_per_h)
    rl_est = StageCostEstimate("rl", rl_h, rl_h * agg_usd_per_h)
    calib_usd = base_calib_h * agg_usd_per_h + locked_eval_h * r.gpu_usd_per_hour
    calib_est = StageCostEstimate("calibration_eval", calib_h, calib_usd)
    cpu_est = StageCostEstimate("cpu_sandbox", cpu_h, cpu_usd)

    serial_h = ext_h + sft_h + pref_h + rl_h + calib_h + cpu_h
    expected_usd = ext_est.usd + sft_est.usd + pref_est.usd + rl_est.usd + calib_est.usd + cpu_est.usd
    return CostEstimate(
        extension=ext_est,
        sft=sft_est,
        pref=pref_est,
        rl=rl_est,
        calibration_eval=calib_est,
        cpu_sandbox=cpu_est,
        serial_hours=serial_h,
        expected_compute_usd=expected_usd,
        reserved_usd=1.20 * expected_usd,
        budget_ceiling_usd=plan.budget_ceiling_usd,
    )


def _suggest_affordable_plan(
    plan: PostTrainSpec,
    ledger: BudgetLedger,
    rates: ThroughputRates | None,
) -> PostTrainSpec | None:
    """Find the largest affordable variant without silently dropping a domain."""
    candidates: list[PostTrainSpec] = []
    if plan.rl_prompts > plan.rl_prompts_per_batch:
        half_prompts = max(
            plan.rl_prompts_per_batch,
            ((plan.rl_prompts // 2) // plan.rl_prompts_per_batch) * plan.rl_prompts_per_batch,
        )
        candidates.append(
            resolve_plan(
                plan.tier,
                PostTrainOverrides(
                    stage=plan.stage,
                    gpu=plan.gpu,
                    long_extension=plan.long_extension,
                    rl_prompts=half_prompts,
                    group_size=plan.group_size,
                    budget_usd=plan.budget_ceiling_usd,
                ),
            )
        )
    if plan.tier == "max":
        candidates.append(
            resolve_plan("standard", PostTrainOverrides(budget_usd=plan.budget_ceiling_usd))
        )
    if plan.tier in {"max", "standard"}:
        candidates.append(
            resolve_plan("lite", PostTrainOverrides(budget_usd=plan.budget_ceiling_usd))
        )
    for cand in candidates:
        est = estimate(cand, rates)
        if ledger.total_committed_usd + ledger.running_usd + est.reserved_usd <= plan.budget_ceiling_usd:
            return cand
    return None


def admit(
    plan: PostTrainSpec,
    ledger: BudgetLedger | None = None,
    rates: ThroughputRates | None = None,
    *,
    stages_subset: Sequence[str] | None = None,
    stage_remaining_fractions: Mapping[str, float] | None = None,
) -> AdmissionResult:
    """Enforce `spent + build_receipt + running + 1.20 * remaining <= budget_ceiling_usd`."""
    led = BudgetLedger() if ledger is None else ledger
    est = estimate(
        plan,
        rates,
        stages_subset=stages_subset,
        include_cpu_build=led.build_receipt_usd <= 0.0,
        stage_remaining_fractions=stage_remaining_fractions,
    )
    projected = led.total_committed_usd + led.running_usd + est.reserved_usd
    try:
        _ = check_cost_admission(
            spent_usd=led.total_committed_usd,
            running_usd=led.running_usd,
            est_compute_usd=est.expected_compute_usd,
            budget_ceiling_usd=plan.budget_ceiling_usd,
        )
    except ValueError as exc:
        return AdmissionResult(
            admitted=False,
            estimate=est,
            projected_total_usd=projected,
            reason=str(exc),
            suggested_spec=_suggest_affordable_plan(plan, led, rates),
        )
    return AdmissionResult(
        admitted=True,
        estimate=est,
        projected_total_usd=projected,
        reason="admitted",
    )


def resolve_long_extension_spec(
    plan: PostTrainSpec,
    *,
    run_name: str,
    resume_training_config: Mapping[str, object] | None = None,
    require_resume_config: bool = False,
    resume_step: int | None = None,
) -> ScalingJobSpec:
    """Build the exact `717M c8` `long_extension` `ScalingJobSpec` from `sota_717m` (`POST_TRAINING.md` §2.1).

    In production (`require_resume_config=True`), requires real saved `resume_training_config` from the
    completed `extension` checkpoint on the mounted volume — never falling back to guessed defaults!
    """
    if plan.long_extension != "run":
        raise ValueError(f"resolve_long_extension_spec requires long_extension='run', got {plan.long_extension!r}")
    if not plan.extension_resume:
        raise ValueError("long_extension='run' requires extension_resume pointing to the completed extension checkpoint")
    if require_resume_config and resume_training_config is None:
        raise ValueError(
            "Production long_extension requires real saved training_config loaded from the extension resume checkpoint"
        )

    if resume_training_config is not None:
        saved = ScalingJobSpec.from_payload(dict(resume_training_config))
        if saved.corpus_phase != "extension":
            raise ValueError(
                f"long_extension must resume from completed 'extension' phase, got {saved.corpus_phase!r}"
            )
        if resume_step is not None and saved.target_steps > 0 and resume_step < saved.target_steps:
            raise ValueError(
                f"extension_resume is incomplete: step={resume_step} < extension target_steps={saved.target_steps}"
            )
        validate_v5_c8_parent_contract(
            saved.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            expected_max_seq_len=None,
        )
        c8 = ARCH_717M_SPECS["c8"]
        eff_batch = saved.microbatch_size * saved.grad_accum_steps * saved.seq_len
        base_spec = make_717m_phase_spec(
            c8,
            SCHEDULE_717M_SPECS["21b"],
            run_name=run_name,
            corpus_subdir=saved.corpus_subdir,
            phase="long_extension",
            optimizer=saved.optimizer_mode,
            fp8_mode=saved.fp8_mode,
            gpu=plan.gpu,
            global_batch_tokens=eff_batch,
            resume_from=plan.extension_resume,
            reset_data_cursor=True,
            peak_lr=saved.peak_lr,
        )
        return replace(
            base_spec,
            precision=saved.precision,
            weight_decay=saved.weight_decay,
            emb_weight_decay=saved.emb_weight_decay,
            beta2=saved.beta2,
            eval_tokens=saved.eval_tokens,
            min_lr=saved.min_lr,
            adamw_lr_scale=saved.adamw_lr_scale,
            grad_clip=saved.grad_clip,
            warmup_steps=saved.warmup_steps,
            fast_hopper=saved.fast_hopper,
            freeze_embeddings=saved.freeze_embeddings,
            seed=saved.seed,
            emb_seed=saved.emb_seed,
            body_seed=saved.body_seed,
        )

    return make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name=run_name,
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="long_extension",
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu=plan.gpu,
        global_batch_tokens=DEFAULT_LONG_EXT_GLOBAL_BATCH,
        resume_from=plan.extension_resume,
        reset_data_cursor=True,
        peak_lr=0.0,
    )


def validate_v5_c8_parent_contract(  # noqa: PLR0912, PLR0913
    model_cfg: Mapping[str, object],
    *,
    num_params: int,
    expected_max_seq_len: int | None = None,
    parent_summary: Mapping[str, object] | None = None,
    expected_corpus_manifest_hash: str | None = None,
    expected_tokenizer_sha256: str | None = None,
    required_milestone: Literal["21b", "7b_qual", "long_extension"] | None = None,
) -> None:
    """Verify complete probability- & geometry-affecting fields + lineage against canonical 717M c8 contract."""
    if num_params != EXPECTED_717M_C8_PARAMS:
        raise ValueError(
            f"Expected {EXPECTED_717M_C8_PARAMS} params for 717M c8 parent, got {num_params}"
        )
    canon = build_717m_aro_cfg("c8", max_seq_len=expected_max_seq_len or 2048)
    expected: dict[str, object] = {
        "vocab_size": canon.vocab_size,
        "eod_token_id": canon.eod_token_id,
        "num_channels": canon.num_channels,
        "spatial_dim": canon.spatial_dim,
        "emergent_frame_dim": canon.emergent_frame_dim,
        "n_layers": canon.n_layers,
        "n_heads": canon.n_heads,
        "scalar_dim": canon.scalar_dim,
        "scalar_mult": canon.scalar_mult,
        "scalar_ffn_hidden_dims": canon.scalar_ffn_hidden_dims,
        "scalar_metric_head_dims": canon.scalar_metric_head_dims,
        "attn_log2_power": canon.attn_log2_power,
        "readout_log2_power": canon.readout_log2_power,
    }
    for key, want in expected.items():
        got: object = model_cfg.get(key)
        # Allow JSON-loaded list vs tuple comparison for per-layer dimension sequences.
        if isinstance(want, tuple) and isinstance(got, list):
            got = tuple(cast("list[object]", got))
        if got != want:
            raise ValueError(f"717M c8 parent contract mismatch on {key}: got {got!r}, expected {want!r}")
    if expected_max_seq_len is not None and model_cfg.get("max_seq_len") != expected_max_seq_len:
        raise ValueError(
            f"Parent max_seq_len={model_cfg.get('max_seq_len')!r} != required {expected_max_seq_len}"
        )
    if parent_summary is not None:
        if expected_corpus_manifest_hash:
            got_corpus = str(parent_summary.get("corpus_manifest_hash") or "")
            if got_corpus != expected_corpus_manifest_hash:
                raise ValueError(
                    f"Parent corpus_manifest_hash={got_corpus[:12]} != required {expected_corpus_manifest_hash[:12]}"
                )
        if expected_tokenizer_sha256:
            got_tok = str(parent_summary.get("tokenizer_hash") or "")
            if got_tok != expected_tokenizer_sha256:
                raise ValueError(
                    f"Parent tokenizer_hash={got_tok[:12]} != required {expected_tokenizer_sha256[:12]}"
                )
        if required_milestone is not None:
            phase = str(parent_summary.get("phase") or parent_summary.get("stage") or "")
            tokens_seen = int(str(parent_summary.get("tokens_seen", 0)))
            if required_milestone == "long_extension":
                max_len = int(str(model_cfg.get("max_seq_len", 0)))
                if phase not in {"long_extension", "sft", "pref", "rl"} or max_len < 8192 or tokens_seen <= 0:
                    raise ValueError(
                        "long_extension='reuse' requires completed 8K long_extension checkpoint, "
                        + f"got phase={phase!r}, max_seq_len={max_len}, tokens_seen={tokens_seen}"
                    )
            elif required_milestone == "21b" and (
                phase not in {"main", "extension", "long_extension", "sft", "pref", "rl"}
                or (phase in {"main", "extension"} and tokens_seen < 20_000_000_000)
            ):
                raise ValueError(
                    f"Production 21B post-training requires >=20B tokens_seen, got phase={phase!r}, tokens_seen={tokens_seen}"
                )
            elif required_milestone == "7b_qual" and (
                phase not in {"main", "extension", "long_extension", "sft", "pref", "rl"}
                or (phase in {"main", "extension"} and tokens_seen < 6_000_000_000)
            ):
                raise ValueError(
                    f"7B qualification requires >=6B tokens_seen, got phase={phase!r}, tokens_seen={tokens_seen}"
                )
