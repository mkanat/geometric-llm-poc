"""Post-training configuration, per-phase budget pricing, admission control, and 717M c8 parent contracts.

Single source of truth for the Lite / Standard / Max post-training presets, CLI overrides,
published Modal GPU pricing, per-phase and campaign admission checks, explicit per-job cost
projections, phase-scoped checkpoint lineage hashes, and `717M c8` parent & `long_extension`
contracts (`POST_TRAINING.md` §1-§2).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Literal, cast

from aro.train.distributed import parse_modal_gpu_count
from aro.train.scaling_runner import ScalingJobSpec as ScalingJobSpec  # noqa: PLC0414
from aro.train.scaling_runner import check_cost_admission
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    SCHEDULE_717M_SPECS,
    V5_READER_UPDATE_TOKENS,
    build_717m_aro_cfg,
    make_717m_phase_spec,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

type PostTrainTier = Literal["lite", "standard", "max"]
type PostTrainStage = Literal["calibrate", "long_extension", "sft", "pref", "rl", "eval", "all"]
type LongExtensionMode = Literal["off", "run", "reuse"]
type PrefMethod = Literal["simpo", "dpo", "dpo-mean", "off"]
type EvalPanelKind = Literal["dev", "locked"]
type EvalAfterMode = Literal["off", "dev", "locked"]
type SftFp8Mode = Literal["safe", "off"]
type CalibrateForMode = Literal["all", "sft", "pref", "rl", "eval"]
type BudgetPhase = Literal["sft", "pref", "rl", "long_extension", "eval", "calibration"]
type ScheduledJobKind = Literal["calibrate", "long_extension", "sft", "pref", "rl", "eval", "eval_locked"]

PHASE_BUDGET_FIELDS: tuple[BudgetPhase, ...] = (
    "sft",
    "pref",
    "rl",
    "long_extension",
    "eval",
    "calibration",
)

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


def normalize_budget_phase(phase: str) -> BudgetPhase:
    """Normalize a stage or job identifier to its canonical budget phase key."""
    if phase in {"calibrate", "calibration"}:
        return "calibration"
    if phase in {"eval", "eval_locked"}:
        return "eval"
    if phase in {"extension", "long_extension"}:
        return "long_extension"
    if phase == "sft":
        return "sft"
    if phase == "pref":
        return "pref"
    if phase == "rl":
        return "rl"
    raise ValueError(f"Unknown budget phase {phase!r}; expected one of {PHASE_BUDGET_FIELDS}")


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
CALIBRATION_RL_SANDBOX_USD = 0.05
DEFAULT_SFT_BATCH_POSITIONS = 65_536
DEFAULT_SFT_SCORED_DENSITY = 0.5
DEFAULT_PREF_BATCH_PAIRS = 32
DEFAULT_PREF_SLOT_POSITIONS = 2_048
DEFAULT_RL_PROMPTS_PER_BATCH = 16
DEFAULT_RL_MINIBATCHES_PER_ROLLOUT = 2
DEFAULT_LONG_EXT_TOKENS = 524_288_000
DEFAULT_LONG_EXT_GLOBAL_BATCH = 131_072
DEFAULT_EVAL_MAX_NEW_TOKENS = 1_024
DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES = 128
DEFAULT_SHUTDOWN_MARGIN_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class PhaseBudgets:
    """Optional per-phase USD spending ceilings (`None` means no phase-specific cap)."""

    sft: float | None = None
    pref: float | None = None
    rl: float | None = None
    long_extension: float | None = None
    eval: float | None = None
    calibration: float | None = None

    def __post_init__(self) -> None:
        """Ensure every configured phase ceiling is finite and strictly positive."""
        for name in PHASE_BUDGET_FIELDS:
            val = cast("float | None", getattr(self, name))
            if val is not None and (not math.isfinite(val) or val <= 0.0):
                raise ValueError(f"PhaseBudgets.{name} must be finite and positive, got {val!r}")

    def for_phase(self, phase: str) -> float | None:
        """Return the configured USD ceiling for `phase` (or `None` if unset)."""
        key = normalize_budget_phase(phase)
        return cast("float | None", getattr(self, key))


@dataclass(frozen=True, slots=True)
class ThroughputRates:
    """Effective per-GPU rates used to project post-training wall hours and spend."""

    long_ext_pos_per_s: float = 12_000.0
    short_sft_pos_per_s: float = 3_000.0
    long_sft_pos_per_s: float = 800.0
    pref_pos_per_s: float = 2_400.0
    rl_action_tok_per_s: float = 240.0
    eval_tok_per_s: float = 280.0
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
            ("eval_tok_per_s", self.eval_tok_per_s),
            ("gpu_usd_per_hour", self.gpu_usd_per_hour),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.rl_mean_gen_tokens is not None and (
            not math.isfinite(self.rl_mean_gen_tokens) or self.rl_mean_gen_tokens <= 0.0
        ):
            raise ValueError("rl_mean_gen_tokens must be finite and positive")


TIER_DEFAULT_RL_RATES: dict[PostTrainTier, float] = {
    "lite": 1_600.0,
    "standard": 1_200.0,
    "max": 800.0,
}


@dataclass(frozen=True, slots=True)
class ScheduledJob:
    """One explicit job in a post-training plan, shared by cost admission and orchestration."""

    kind: ScheduledJobKind
    phase: BudgetPhase
    eval_stage: str | None = None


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
    sft_scored_tokens: int | None = None
    sft_fp8: SftFp8Mode = "off"
    eval_max_new_tokens: int = DEFAULT_EVAL_MAX_NEW_TOKENS
    eval_after: EvalAfterMode = "off"
    eval_public_examples: int | None = None
    calibrate_for: CalibrateForMode = "all"
    res_alpha_lr_scale: float = 1.0
    role_pairs_lr_scale: float = 1.0
    phase_budgets: PhaseBudgets = field(default_factory=PhaseBudgets)

    def _validate_extension_and_sft(self) -> None:  # noqa: PLR0912
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if self.max_seq_len not in {2048, 4096, 8192}:
            raise ValueError(f"max_seq_len must be 2048, 4096, or 8192; got {self.max_seq_len}")
        if self.stage == "long_extension" and self.long_extension != "run":
            raise ValueError("stage='long_extension' requires long_extension='run'")
        if self.long_extension == "run":
            if self.extra_pretrain_tokens <= 0 or self.extra_pretrain_tokens % DEFAULT_LONG_EXT_GLOBAL_BATCH != 0:
                raise ValueError(
                    "long_extension='run' requires extra_pretrain_tokens to be a positive multiple of "
                    + f"{DEFAULT_LONG_EXT_GLOBAL_BATCH}, got {self.extra_pretrain_tokens}"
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
        if self.sft_scored_tokens is not None and self.sft_scored_tokens < 0:
            raise ValueError(f"sft_scored_tokens must be non-negative, got {self.sft_scored_tokens}")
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
        if self.eval_max_new_tokens <= 0 or self.eval_max_new_tokens > self.max_seq_len - 256:
            raise ValueError(
                f"eval_max_new_tokens={self.eval_max_new_tokens} must lie in [1, {self.max_seq_len - 256}]"
            )
        if self.dev_eval_cases_per_domain <= 0:
            raise ValueError(f"dev_eval_cases_per_domain must be positive, got {self.dev_eval_cases_per_domain}")
        if self.eval_public_examples is not None and self.eval_public_examples < 0:
            raise ValueError(f"eval_public_examples must be non-negative, got {self.eval_public_examples}")
        if self.stage in {"calibrate", "eval"} and self.eval_after != "off":
            raise ValueError(f"eval_after={self.eval_after!r} cannot be combined with stage={self.stage!r}")
        if not math.isfinite(self.rl_kl_coeff) or self.rl_kl_coeff < 0.0:
            raise ValueError("rl_kl_coeff must be finite and non-negative")
        for lr_val in (
            self.sft_lr,
            self.pref_lr,
            self.rl_lr,
            self.emb_lr_scale,
            self.radial_lr_scale,
            self.res_alpha_lr_scale,
            self.role_pairs_lr_scale,
        ):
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

    @property
    def long_extension_steps(self) -> int:
        """Total optimizer updates in the `long_extension` phase at `DEFAULT_LONG_EXT_GLOBAL_BATCH`."""
        return self.extra_pretrain_tokens // DEFAULT_LONG_EXT_GLOBAL_BATCH

    def canonical_sha256(self) -> str:
        """Return a stable SHA-256 over the campaign plan (excluding routing and spending ceilings)."""
        d = asdict(self)
        for key in (
            "resume_from",
            "stage",
            "budget_ceiling_usd",
            "phase_budgets",
            "eval_after",
            "calibrate_for",
        ):
            del d[key]
        blob = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def phase_canonical_sha256(self, phase: str, *, effective_parent_sha: str | None = None) -> str:
        """Return a phase-scoped SHA-256 excluding spending ceilings, eval sizes, and unrelated stages."""
        norm = normalize_budget_phase(phase)
        eff_parent_sha = self.parent_sha256 if effective_parent_sha is None else effective_parent_sha
        payload: dict[str, object] = {
            "phase": norm,
            "tier": self.tier,
            "world_size": self.world_size,
            "max_seq_len": self.max_seq_len,
            "long_extension": self.long_extension,
            "seed": self.seed,
            "build_id": self.build_id,
            "parent_path": self.parent_path,
            "parent_sha256": eff_parent_sha,
        }
        if norm == "sft":
            payload.update(
                {
                    "sft_packed_positions": self.sft_packed_positions,
                    "sft_batch_positions": self.sft_batch_positions,
                    "sft_steps": self.sft_steps,
                    "sft_scored_tokens": self.sft_scored_tokens,
                    "long_sft_fraction": self.long_sft_fraction,
                    "sft_lr": self.sft_lr,
                    "sft_fp8": self.sft_fp8,
                    "emb_lr_scale": self.emb_lr_scale,
                    "radial_lr_scale": self.radial_lr_scale,
                    "res_alpha_lr_scale": self.res_alpha_lr_scale,
                    "role_pairs_lr_scale": self.role_pairs_lr_scale,
                }
            )
        elif norm == "pref":
            payload.update(
                {
                    "pref_method": self.pref_method,
                    "pref_pairs": self.pref_pairs,
                    "pref_batch_pairs": self.pref_batch_pairs,
                    "pref_steps": self.pref_steps,
                    "pref_slot_positions": self.pref_slot_positions,
                    "pref_lr": self.pref_lr,
                    "emb_lr_scale": self.emb_lr_scale,
                    "radial_lr_scale": self.radial_lr_scale,
                    "res_alpha_lr_scale": self.res_alpha_lr_scale,
                    "role_pairs_lr_scale": self.role_pairs_lr_scale,
                }
            )
        elif norm == "rl":
            payload.update(
                {
                    "rl_prompts": self.rl_prompts,
                    "group_size": self.group_size,
                    "rl_prompts_per_batch": self.rl_prompts_per_batch,
                    "rl_rollouts": self.rl_rollouts,
                    "rl_rollout_batches": self.rl_rollout_batches,
                    "rl_steps": self.rl_steps,
                    "rl_max_new_tokens": self.rl_max_new_tokens,
                    "rl_kl_coeff": self.rl_kl_coeff,
                    "rl_lr": self.rl_lr,
                }
            )
        elif norm == "long_extension":
            payload.update(
                {
                    "extension_resume": self.extension_resume,
                    "extra_pretrain_tokens": self.extra_pretrain_tokens,
                }
            )
        elif norm == "eval":
            payload.update(
                {
                    "eval_panel": self.eval_panel,
                    "dev_eval_cases_per_domain": self.dev_eval_cases_per_domain,
                    "eval_max_new_tokens": self.eval_max_new_tokens,
                    "eval_public_examples": self.eval_public_examples,
                }
            )
        elif norm == "calibration":
            payload.update(
                {
                    "sft_batch_positions": self.sft_batch_positions,
                    "long_sft_fraction": self.long_sft_fraction,
                    "sft_lr": self.sft_lr,
                    "sft_fp8": self.sft_fp8,
                    "pref_method": self.pref_method,
                    "pref_batch_pairs": self.pref_batch_pairs,
                    "rl_prompts_per_batch": self.rl_prompts_per_batch,
                    "group_size": self.group_size,
                    "rl_max_new_tokens": self.rl_max_new_tokens,
                    "eval_max_new_tokens": self.eval_max_new_tokens,
                }
            )
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class PostTrainOverrides:
    """Explicit CLI/programmatic overrides applied on top of a named tier preset."""

    stage: PostTrainStage | None = None
    gpu: str | None = None
    long_extension: LongExtensionMode | None = None
    extension_resume: str | None = None
    long_extension_tokens: int | None = None
    long_extension_steps: int | None = None
    sft_tokens: int | None = None
    sft_scored_tokens: int | None = None
    sft_steps: int | None = None
    sft_batch_positions: int | None = None
    sft_fp8: SftFp8Mode | None = None
    pref: PrefMethod | None = None
    pref_pairs: int | None = None
    pref_steps: int | None = None
    pref_batch_pairs: int | None = None
    rl_prompts: int | None = None
    rl_steps: int | None = None
    rl_prompts_per_batch: int | None = None
    group_size: int | None = None
    rollouts: int | None = None
    max_new_tokens: int | None = None
    kl: float | None = None
    seed: int | None = None
    resume: str | None = None
    eval_panel: EvalPanelKind | None = None
    eval_after: EvalAfterMode | None = None
    eval_max_new_tokens: int | None = None
    eval_cases_per_domain: int | None = None
    eval_public_examples: int | None = None
    calibrate_for: CalibrateForMode | None = None
    budget_usd: float | None = None
    sft_budget_usd: float | None = None
    pref_budget_usd: float | None = None
    rl_budget_usd: float | None = None
    long_extension_budget_usd: float | None = None
    eval_budget_usd: float | None = None
    calibration_budget_usd: float | None = None
    build_id: str | None = None
    parent: str | None = None
    parent_sha256: str | None = None
    sft_lr: float | None = None
    pref_lr: float | None = None
    rl_lr: float | None = None
    emb_lr_scale: float | None = None
    radial_lr_scale: float | None = None
    res_alpha_lr_scale: float | None = None
    role_pairs_lr_scale: float | None = None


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
    calibration: StageCostEstimate
    eval: StageCostEstimate
    cpu_sandbox: StageCostEstimate
    serial_hours: float
    expected_compute_usd: float
    reserved_usd: float
    budget_ceiling_usd: float
    phase_usd: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BudgetLedger:
    """Actual spend already incurred or currently in flight, tracked globally and by phase."""

    spent_usd: float = 0.0
    running_usd: float = 0.0
    build_receipt_usd: float = 0.0
    spent_by_phase: Mapping[str, float] = field(default_factory=lambda: cast("dict[str, float]", {}))
    running_by_phase: Mapping[str, float] = field(default_factory=lambda: cast("dict[str, float]", {}))

    def __post_init__(self) -> None:
        """Validate non-negative finite balances and synchronize phase maps with totals."""
        for name, val in (
            ("spent_usd", self.spent_usd),
            ("running_usd", self.running_usd),
            ("build_receipt_usd", self.build_receipt_usd),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"BudgetLedger.{name} must be finite and non-negative, got {val!r}")
        norm_spent: dict[str, float] = {}
        for k, v in self.spent_by_phase.items():
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"BudgetLedger.spent_by_phase[{k!r}] must be finite and non-negative, got {v!r}")
            pk = normalize_budget_phase(k)
            norm_spent[pk] = norm_spent.get(pk, 0.0) + float(v)
        norm_running: dict[str, float] = {}
        for k, v in self.running_by_phase.items():
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"BudgetLedger.running_by_phase[{k!r}] must be finite and non-negative, got {v!r}")
            pk = normalize_budget_phase(k)
            norm_running[pk] = norm_running.get(pk, 0.0) + float(v)
        object.__setattr__(self, "spent_by_phase", norm_spent)
        object.__setattr__(self, "running_by_phase", norm_running)
        object.__setattr__(self, "spent_usd", max(float(self.spent_usd), sum(norm_spent.values())))
        object.__setattr__(self, "running_usd", max(float(self.running_usd), sum(norm_running.values())))

    @property
    def total_committed_usd(self) -> float:
        """Total non-reversible spend including data build receipts."""
        return self.spent_usd + self.build_receipt_usd

    def phase_spent(self, phase: str) -> float:
        """Return actual spend committed to `phase`."""
        return self.spent_by_phase.get(normalize_budget_phase(phase), 0.0)

    def phase_running(self, phase: str) -> float:
        """Return authorized in-flight liability currently reserved for `phase`."""
        return self.running_by_phase.get(normalize_budget_phase(phase), 0.0)

    def add_running(self, phase: str, delta: float) -> BudgetLedger:
        """Return a new ledger with `delta` USD reserved as in-flight liability for `phase`."""
        if not math.isfinite(delta) or delta < 0.0:
            raise ValueError(f"add_running delta must be finite and non-negative, got {delta!r}")
        key = normalize_budget_phase(phase)
        next_running = dict(self.running_by_phase)
        next_running[key] = next_running.get(key, 0.0) + delta
        return BudgetLedger(
            spent_usd=self.spent_usd,
            running_usd=self.running_usd + delta,
            build_receipt_usd=self.build_receipt_usd,
            spent_by_phase=self.spent_by_phase,
            running_by_phase=next_running,
        )

    def commit_spend(self, phase: str, spend: float, release_running: float = 0.0) -> BudgetLedger:
        """Return a new ledger recording `spend` for `phase` and releasing `release_running`."""
        if not math.isfinite(spend) or spend < 0.0:
            raise ValueError(f"commit_spend spend must be finite and non-negative, got {spend!r}")
        if not math.isfinite(release_running) or release_running < 0.0:
            raise ValueError(
                f"commit_spend release_running must be finite and non-negative, got {release_running!r}"
            )
        key = normalize_budget_phase(phase)
        next_spent = dict(self.spent_by_phase)
        next_spent[key] = next_spent.get(key, 0.0) + spend
        next_running = dict(self.running_by_phase)
        rem_phase = max(0.0, next_running.get(key, 0.0) - release_running)
        if rem_phase > 0.0:
            next_running[key] = rem_phase
        else:
            _ = next_running.pop(key, None)
        return BudgetLedger(
            spent_usd=self.spent_usd + spend,
            running_usd=max(0.0, self.running_usd - release_running),
            build_receipt_usd=self.build_receipt_usd,
            spent_by_phase=next_spent,
            running_by_phase=next_running,
        )

    def with_build_receipt(self, build_receipt_usd: float) -> BudgetLedger:
        """Return a new ledger preserving all phase balances with updated `build_receipt_usd`."""
        return BudgetLedger(
            spent_usd=self.spent_usd,
            running_usd=self.running_usd,
            build_receipt_usd=build_receipt_usd,
            spent_by_phase=self.spent_by_phase,
            running_by_phase=self.running_by_phase,
        )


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
    """Cost admission verdict with per-phase projections and an affordable fallback suggestion."""

    admitted: bool
    estimate: CostEstimate
    projected_total_usd: float
    reason: str
    suggested_spec: PostTrainSpec | None = None
    phase_projected_usd: dict[str, float] = field(default_factory=dict)


def _is_hex_sha256(val: str) -> bool:
    return len(val) == 64 and all(ch in "0123456789abcdef" for ch in val)


def _base_preset(tier: PostTrainTier) -> PostTrainSpec:
    if tier == "lite":
        return PostTrainSpec(
            tier="lite",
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
            sft_scored_tokens=33_554_432,
            sft_fp8="off",
            long_sft_fraction=0.0,
            pref_method="simpo",
            pref_pairs=2_048,
            pref_batch_pairs=DEFAULT_PREF_BATCH_PAIRS,
            pref_steps=64,
            pref_slot_positions=DEFAULT_PREF_SLOT_POSITIONS,
            rl_prompts=1_024,
            group_size=4,
            rl_prompts_per_batch=DEFAULT_RL_PROMPTS_PER_BATCH,
            rl_rollouts=4_096,
            rl_rollout_batches=64,
            rl_steps=128,
            rl_mean_gen_tokens=256,
            rl_max_new_tokens=1_024,
            rl_kl_coeff=0.0,
            sft_lr=2.0e-5,
            pref_lr=3.0e-6,
            rl_lr=3.0e-6,
            emb_lr_scale=1.0,
            radial_lr_scale=1.0,
            res_alpha_lr_scale=1.0,
            role_pairs_lr_scale=1.0,
            cpu_build_hours=0.50,
            extra_cpu_sandbox_usd=1.50,
            budget_ceiling_usd=60.0,
            phase_budgets=PhaseBudgets(sft=40.0, pref=10.0, rl=15.0, eval=15.0, calibration=5.0),
            dev_eval_cases_per_domain=32,
            eval_panel="dev",
            eval_max_new_tokens=DEFAULT_EVAL_MAX_NEW_TOKENS,
            eval_after="off",
            calibrate_for="all",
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
            sft_packed_positions=134_217_728,
            sft_batch_positions=DEFAULT_SFT_BATCH_POSITIONS,
            sft_steps=2_048,
            sft_scored_tokens=67_108_864,
            sft_fp8="off",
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
            rl_lr=3.0e-6,
            emb_lr_scale=1.0,
            radial_lr_scale=1.0,
            res_alpha_lr_scale=1.0,
            role_pairs_lr_scale=1.0,
            cpu_build_hours=1.00,
            extra_cpu_sandbox_usd=4.00,
            budget_ceiling_usd=160.0,
            phase_budgets=PhaseBudgets(sft=75.0, pref=15.0, rl=50.0, eval=25.0, calibration=10.0),
            dev_eval_cases_per_domain=64,
            eval_panel="dev",
            eval_max_new_tokens=DEFAULT_EVAL_MAX_NEW_TOKENS,
            eval_after="off",
            calibrate_for="all",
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
        sft_packed_positions=268_435_456,
        sft_batch_positions=DEFAULT_SFT_BATCH_POSITIONS,
        sft_steps=4_096,
        sft_scored_tokens=134_217_728,
        sft_fp8="off",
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
        rl_lr=3.0e-6,
        emb_lr_scale=1.0,
        radial_lr_scale=1.0,
        res_alpha_lr_scale=1.0,
        role_pairs_lr_scale=1.0,
        cpu_build_hours=1.50,
        extra_cpu_sandbox_usd=7.00,
        budget_ceiling_usd=450.0,
        phase_budgets=PhaseBudgets(
            sft=200.0, pref=20.0, rl=110.0, long_extension=75.0, eval=35.0, calibration=15.0
        ),
        dev_eval_cases_per_domain=128,
        eval_panel="dev",
        eval_max_new_tokens=DEFAULT_EVAL_MAX_NEW_TOKENS,
        eval_after="off",
        calibrate_for="all",
        seed=42,
        build_id="pt01",
        parent_path=None,
        parent_sha256=None,
        resume_from=None,
    )


def _nominal_steps_for_scored_tokens(scored_tokens: int, batch_positions: int) -> int:
    if scored_tokens < 0:
        raise ValueError(f"sft_scored_tokens must be non-negative, got {scored_tokens}")
    if scored_tokens == 0:
        return 0
    return math.ceil(float(scored_tokens) / (float(batch_positions) * DEFAULT_SFT_SCORED_DENSITY))


def _resolve_sft_counts(
    base: PostTrainSpec, ov: PostTrainOverrides
) -> tuple[int, int, int, int | None]:
    batch = base.sft_batch_positions if ov.sft_batch_positions is None else ov.sft_batch_positions
    if batch <= 0:
        raise ValueError(f"sft_batch_positions must be positive, got {batch}")
    if ov.sft_scored_tokens is not None and (ov.sft_tokens is not None or ov.sft_steps is not None):
        raise ValueError("Pass either sft_scored_tokens or sft_steps/sft_tokens, not both")
    if ov.sft_tokens is not None and ov.sft_steps is not None:
        if ov.sft_tokens != ov.sft_steps * batch:
            raise ValueError(
                f"Inconsistent SFT overrides: sft_tokens={ov.sft_tokens} != "
                + f"sft_steps({ov.sft_steps}) * batch({batch})"
            )
        return ov.sft_tokens, batch, ov.sft_steps, None
    if ov.sft_tokens is not None:
        if ov.sft_tokens < 0 or ov.sft_tokens % batch != 0:
            raise ValueError(f"sft_tokens={ov.sft_tokens} must be a non-negative multiple of {batch}")
        return ov.sft_tokens, batch, ov.sft_tokens // batch, None
    if ov.sft_steps is not None:
        if ov.sft_steps < 0:
            raise ValueError(f"sft_steps must be non-negative, got {ov.sft_steps}")
        return ov.sft_steps * batch, batch, ov.sft_steps, None
    if ov.sft_scored_tokens is not None:
        steps = _nominal_steps_for_scored_tokens(ov.sft_scored_tokens, batch)
        return steps * batch, batch, steps, ov.sft_scored_tokens
    if batch != base.sft_batch_positions and base.sft_scored_tokens is not None:
        steps = _nominal_steps_for_scored_tokens(base.sft_scored_tokens, batch)
        return steps * batch, batch, steps, base.sft_scored_tokens
    return base.sft_packed_positions, batch, base.sft_steps, base.sft_scored_tokens


def _resolve_pref_counts(
    base: PostTrainSpec, ov: PostTrainOverrides
) -> tuple[PrefMethod, int, int, int]:
    method = base.pref_method if ov.pref is None else ov.pref
    batch = base.pref_batch_pairs if ov.pref_batch_pairs is None else ov.pref_batch_pairs
    if method == "off":
        if ov.pref_pairs not in {None, 0} or ov.pref_steps not in {None, 0}:
            raise ValueError("pref='off' cannot be combined with nonzero pref_pairs or pref_steps")
        return "off", 0, batch, 0
    if batch <= 0:
        raise ValueError(f"pref_batch_pairs must be positive, got {batch}")
    if ov.pref_pairs is not None and ov.pref_steps is not None:
        if ov.pref_pairs != ov.pref_steps * batch:
            raise ValueError(
                f"Inconsistent preference overrides: pref_pairs={ov.pref_pairs} != "
                + f"pref_steps({ov.pref_steps}) * batch({batch})"
            )
        return method, ov.pref_pairs, batch, ov.pref_steps
    if ov.pref_pairs is not None:
        if ov.pref_pairs < 0 or ov.pref_pairs % batch != 0:
            raise ValueError(f"pref_pairs={ov.pref_pairs} must be a non-negative multiple of {batch}")
        return method, ov.pref_pairs, batch, ov.pref_pairs // batch
    if ov.pref_steps is not None:
        if ov.pref_steps < 0:
            raise ValueError(f"pref_steps must be non-negative, got {ov.pref_steps}")
        return method, ov.pref_steps * batch, batch, ov.pref_steps
    if batch != base.pref_batch_pairs:
        if base.pref_pairs % batch != 0:
            raise ValueError(f"preset pref_pairs={base.pref_pairs} is not divisible by pref_batch_pairs={batch}")
        return method, base.pref_pairs, batch, base.pref_pairs // batch
    return method, base.pref_pairs, batch, base.pref_steps


def _resolve_rl_counts(
    base: PostTrainSpec, ov: PostTrainOverrides
) -> tuple[int, int, int, int, int, int]:
    group = base.group_size if ov.group_size is None else ov.group_size
    if group < 2:
        raise ValueError(f"group_size must be >= 2, got {group}")
    ppb = base.rl_prompts_per_batch if ov.rl_prompts_per_batch is None else ov.rl_prompts_per_batch
    if ppb <= 0:
        raise ValueError(f"rl_prompts_per_batch must be positive, got {ppb}")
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
    return prompts, group, ppb, prompts * group, rollout_batches, rollout_batches * mpr


def _resolve_long_extension_tokens(
    long_ext: LongExtensionMode, ov: PostTrainOverrides
) -> int:
    if long_ext != "run":
        if ov.long_extension_tokens not in {None, 0} or ov.long_extension_steps not in {None, 0}:
            raise ValueError(
                f"long_extension={long_ext!r} cannot be combined with nonzero long_extension_tokens/steps"
            )
        return 0
    batch = DEFAULT_LONG_EXT_GLOBAL_BATCH
    if ov.long_extension_tokens is not None and ov.long_extension_steps is not None:
        if ov.long_extension_tokens != ov.long_extension_steps * batch:
            raise ValueError(
                f"Inconsistent long_extension overrides: tokens={ov.long_extension_tokens} != "
                + f"steps({ov.long_extension_steps}) * {batch}"
            )
        return ov.long_extension_tokens
    if ov.long_extension_tokens is not None:
        if ov.long_extension_tokens <= 0 or ov.long_extension_tokens % batch != 0:
            raise ValueError(
                f"long_extension_tokens={ov.long_extension_tokens} must be a positive multiple of {batch}"
            )
        return ov.long_extension_tokens
    if ov.long_extension_steps is not None:
        if ov.long_extension_steps <= 0:
            raise ValueError(f"long_extension_steps must be positive, got {ov.long_extension_steps}")
        return ov.long_extension_steps * batch
    return DEFAULT_LONG_EXT_TOKENS


def _resolve_budgets(
    base: PostTrainSpec,
    ov: PostTrainOverrides,
    *,
    long_ext: LongExtensionMode,
) -> tuple[float, PhaseBudgets]:
    phase_budgets = PhaseBudgets(
        sft=base.phase_budgets.sft if ov.sft_budget_usd is None else ov.sft_budget_usd,
        pref=base.phase_budgets.pref if ov.pref_budget_usd is None else ov.pref_budget_usd,
        rl=base.phase_budgets.rl if ov.rl_budget_usd is None else ov.rl_budget_usd,
        long_extension=(
            ov.long_extension_budget_usd
            if ov.long_extension_budget_usd is not None
            else (base.phase_budgets.long_extension if long_ext == "run" else None)
        ),
        eval=base.phase_budgets.eval if ov.eval_budget_usd is None else ov.eval_budget_usd,
        calibration=(
            base.phase_budgets.calibration
            if ov.calibration_budget_usd is None
            else ov.calibration_budget_usd
        ),
    )
    budget_ceiling = base.budget_ceiling_usd if ov.budget_usd is None else ov.budget_usd
    return budget_ceiling, phase_budgets


def resolve_plan(  # noqa: PLR0914
    tier: PostTrainTier,
    overrides: PostTrainOverrides | None = None,
) -> PostTrainSpec:
    """Resolve a named tier plus explicit overrides into a validated `PostTrainSpec`."""
    base = _base_preset(tier)
    ov = PostTrainOverrides() if overrides is None else overrides

    stage = base.stage if ov.stage is None else ov.stage
    eval_panel = base.eval_panel if ov.eval_panel is None else ov.eval_panel
    eval_after = base.eval_after if ov.eval_after is None else ov.eval_after

    gpu = base.gpu if ov.gpu is None else ov.gpu
    world_size = parse_modal_gpu_count(gpu)
    if ov.long_extension is not None:
        long_ext = ov.long_extension
    elif stage == "long_extension":
        long_ext = "run"
    else:
        long_ext = base.long_extension
    extra_pretrain = _resolve_long_extension_tokens(long_ext, ov)
    if long_ext in {"run", "reuse"}:
        max_seq_len = 8192
        long_sft_frac = base.long_sft_fraction if base.long_sft_fraction > 0.0 else 0.125
    else:
        max_seq_len = 2048
        long_sft_frac = 0.0

    sft_pos, sft_batch, sft_steps, sft_scored = _resolve_sft_counts(base, ov)
    pref_method, pref_pairs, pref_batch, pref_steps = _resolve_pref_counts(base, ov)
    rl_prompts, group_size, rl_ppb, rl_rollouts, rl_batches, rl_steps = _resolve_rl_counts(base, ov)

    # Preserve Standard's configured H=1536; only reduce if a long-context tier is explicitly overridden to 2K.
    default_max_new = (
        min(base.rl_max_new_tokens, max_seq_len - 512)
        if base.rl_max_new_tokens > max_seq_len - 256
        else base.rl_max_new_tokens
    )
    resolved_max_new = default_max_new if ov.max_new_tokens is None else ov.max_new_tokens
    resolved_eval_max_new = (
        base.eval_max_new_tokens if ov.eval_max_new_tokens is None else ov.eval_max_new_tokens
    )
    budget_ceiling, phase_budgets = _resolve_budgets(base, ov, long_ext=long_ext)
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
        sft_batch_positions=sft_batch,
        sft_steps=sft_steps,
        sft_scored_tokens=sft_scored,
        sft_fp8=base.sft_fp8 if ov.sft_fp8 is None else ov.sft_fp8,
        long_sft_fraction=long_sft_frac,
        pref_method=pref_method,
        pref_pairs=pref_pairs,
        pref_batch_pairs=pref_batch,
        pref_steps=pref_steps,
        pref_slot_positions=base.pref_slot_positions,
        rl_prompts=rl_prompts,
        group_size=group_size,
        rl_prompts_per_batch=rl_ppb,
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
        res_alpha_lr_scale=base.res_alpha_lr_scale if ov.res_alpha_lr_scale is None else ov.res_alpha_lr_scale,
        role_pairs_lr_scale=base.role_pairs_lr_scale if ov.role_pairs_lr_scale is None else ov.role_pairs_lr_scale,
        cpu_build_hours=base.cpu_build_hours,
        extra_cpu_sandbox_usd=base.extra_cpu_sandbox_usd,
        budget_ceiling_usd=budget_ceiling,
        phase_budgets=phase_budgets,
        dev_eval_cases_per_domain=(
            base.dev_eval_cases_per_domain if ov.eval_cases_per_domain is None else ov.eval_cases_per_domain
        ),
        eval_panel=eval_panel,
        eval_max_new_tokens=resolved_eval_max_new,
        eval_after=eval_after,
        eval_public_examples=ov.eval_public_examples,
        calibrate_for=base.calibrate_for if ov.calibrate_for is None else ov.calibrate_for,
        seed=base.seed if ov.seed is None else ov.seed,
        build_id=base.build_id if ov.build_id is None else ov.build_id,
        parent_path=base.parent_path if ov.parent is None else ov.parent,
        parent_sha256=parent_sha,
        resume_from=base.resume_from if ov.resume is None else ov.resume,
    )


def default_rates_for_tier(tier: PostTrainTier, gpu: str = "H100!") -> ThroughputRates:
    """Return the baseline per-GPU throughput rates and GPU hourly rate for `tier`."""
    return ThroughputRates(
        rl_action_tok_per_s=TIER_DEFAULT_RL_RATES[tier],
        gpu_usd_per_hour=gpu_hourly_rate_usd(gpu),
    )


def planned_jobs(  # noqa: PLR0912
    plan: PostTrainSpec,
    *,
    include_calibrate: bool = False,
) -> tuple[ScheduledJob, ...]:
    """Return the exact ordered jobs selected by `plan`, skipping disabled and zero-sized phases."""
    jobs: list[ScheduledJob] = []
    if plan.stage == "calibrate":
        return (ScheduledJob("calibrate", "calibration"),)
    if plan.stage == "eval":
        kind: ScheduledJobKind = "eval_locked" if plan.eval_panel == "locked" else "eval"
        return (ScheduledJob(kind, "eval"),)

    if plan.stage == "all":
        if plan.long_extension == "run" and plan.extra_pretrain_tokens > 0:
            jobs.extend(
                (ScheduledJob("long_extension", "long_extension"), ScheduledJob("eval", "eval", eval_stage="long_extension"))
            )
        if include_calibrate:
            jobs.append(ScheduledJob("calibrate", "calibration"))
        has_posttrain_stage = False
        if plan.sft_steps > 0:
            jobs.extend((ScheduledJob("sft", "sft"), ScheduledJob("eval", "eval", eval_stage="sft")))
            has_posttrain_stage = True
        if plan.pref_method != "off" and plan.pref_steps > 0:
            jobs.extend((ScheduledJob("pref", "pref"), ScheduledJob("eval", "eval", eval_stage="pref")))
            has_posttrain_stage = True
        if plan.rl_rollout_batches > 0:
            jobs.extend((ScheduledJob("rl", "rl"), ScheduledJob("eval", "eval", eval_stage="rl")))
            has_posttrain_stage = True
        if plan.eval_panel == "locked" and has_posttrain_stage:
            jobs.append(ScheduledJob("eval_locked", "eval"))
        return tuple(jobs)

    if plan.stage == "long_extension" and plan.long_extension == "run" and plan.extra_pretrain_tokens > 0:
        jobs.append(ScheduledJob("long_extension", "long_extension"))
    elif plan.stage == "sft" and plan.sft_steps > 0:
        jobs.append(ScheduledJob("sft", "sft"))
    elif plan.stage == "pref" and plan.pref_method != "off" and plan.pref_steps > 0:
        jobs.append(ScheduledJob("pref", "pref"))
    elif plan.stage == "rl" and plan.rl_rollout_batches > 0:
        jobs.append(ScheduledJob("rl", "rl"))

    if jobs and plan.eval_after != "off":
        eval_kind: ScheduledJobKind = "eval_locked" if plan.eval_after == "locked" else "eval"
        jobs.append(ScheduledJob(eval_kind, "eval", eval_stage=plan.stage))
    return tuple(jobs)


def calibration_probes_for_mode(
    calibrate_for: CalibrateForMode,
    *,
    has_pref: bool = True,
    has_rl: bool = True,
) -> frozenset[Literal["sft", "pref", "rl", "eval"]]:
    """Return the exact calibration probe set shared by cost pricing and worker execution."""
    if calibrate_for == "sft":
        return frozenset({"sft"})
    if calibrate_for == "pref":
        return frozenset({"pref"}) if has_pref else frozenset()
    if calibrate_for == "rl":
        return frozenset({"rl"})
    if calibrate_for == "eval":
        return frozenset({"eval"})
    out: set[Literal["sft", "pref", "rl", "eval"]] = {"sft", "eval"}
    if has_pref:
        out.add("pref")
    if has_rl:
        out.add("rl")
    return frozenset(out)


def eval_baseline_cache_index_relpath(  # noqa: PLR0913
    *,
    baseline_sha256: str,
    eval_panel: EvalPanelKind,
    eval_stage: str,
    cases_per_domain: int,
    grounded_cases: int,
    eval_max_new_tokens: int,
    max_seq_len: int,
    seed: int,
    public_eval_max_examples: int,
) -> str:
    """Return deterministic `/runs`-relative index path for a cached baseline eval report."""
    blob = json.dumps(
        {
            "baseline_sha256": baseline_sha256,
            "eval_panel": eval_panel,
            "eval_stage": eval_stage,
            "cases_per_domain": cases_per_domain,
            "grounded_cases": grounded_cases,
            "eval_max_new_tokens": eval_max_new_tokens,
            "max_seq_len": max_seq_len,
            "seed": seed,
            "public_eval_max_examples": public_eval_max_examples,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"posttrain/eval_cache/index_{hashlib.sha256(blob).hexdigest()[:24]}.json"


def _calibration_job_hours_and_sandbox(plan: PostTrainSpec) -> tuple[float, float]:
    """Estimate cluster wall hours and sandbox USD for requested `calibrate_for` probes."""
    probes = calibration_probes_for_mode(
        plan.calibrate_for,
        has_pref=(plan.pref_method != "off" and plan.pref_pairs > 0),
        has_rl=(plan.rl_rollouts > 0),
    )
    if not probes:
        raise ValueError("No executable calibration probes for selected calibrate_for mode")
    wall_h = 0.0
    sandbox_usd = 0.0
    if "sft" in probes:
        wall_h += 0.05 if plan.long_sft_fraction > 0.0 else 0.03
    if "pref" in probes:
        wall_h += 0.02
    if "rl" in probes:
        wall_h += 0.05
        sandbox_usd += CALIBRATION_RL_SANDBOX_USD
    if "eval" in probes:
        wall_h += 0.03
    return wall_h, sandbox_usd


def _eval_job_hours_and_sandbox(
    plan: PostTrainSpec,
    rates: ThroughputRates,
    *,
    is_locked: bool,
    baseline_cached: bool,
) -> tuple[float, float]:
    """Estimate single-GPU wall hours and sandbox USD for one explicit dev or locked evaluation job."""
    seq_mult = 2.0 if plan.max_seq_len >= 8192 else 1.0
    if is_locked:
        cases_per_domain = LOCKED_EVAL_CASES_PER_DOMAIN
        grounded_cases = LOCKED_GROUNDED_EVAL_CASES
        pub_h = 0.15 * seq_mult
        sandbox_usd = LOCKED_EVAL_SANDBOX_USD
    else:
        cases_per_domain = plan.dev_eval_cases_per_domain
        grounded_cases = cases_per_domain
        eff_pub = (
            DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES if plan.eval_public_examples is None else plan.eval_public_examples
        )
        pub_h = (0.15 if eff_pub == 0 else 0.05 * (float(eff_pub) / float(DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES))) * seq_mult
        sandbox_usd = DEV_EVAL_SANDBOX_USD
    # 8 per-domain buckets (math, code, tools, python_tool, chat, preference, code_broad, chat_broad) + grounding = 9 domains.
    total_cases = 8 * cases_per_domain + grounded_cases
    mean_gen_tokens = 0.25 * float(plan.eval_max_new_tokens)
    gen_h = (float(total_cases) * mean_gen_tokens * seq_mult) / (rates.eval_tok_per_s * 3600.0)
    models_mult = 1.0 if baseline_cached else 2.0
    return (gen_h + pub_h) * models_mult, sandbox_usd


def estimate(  # noqa: PLR0913, PLR0914, PLR0915
    plan: PostTrainSpec,
    rates: ThroughputRates | None = None,
    *,
    jobs: Sequence[ScheduledJob] | None = None,
    include_cpu_build: bool = True,
    include_calibrate: bool | None = None,
    stage_remaining_fractions: Mapping[str, float] | None = None,
    eval_baseline_cached: bool = False,
) -> CostEstimate:
    """Project wall hours and USD spend for explicit scheduled jobs using per-GPU rates."""
    r = default_rates_for_tier(plan.tier, gpu=plan.gpu) if rates is None else rates
    agg_usd_per_h = plan.world_size * r.gpu_usd_per_hour
    fracs: Mapping[str, float] = {} if stage_remaining_fractions is None else stage_remaining_fractions

    def _frac(name: str) -> float:
        return max(0.0, min(1.0, float(fracs.get(name, 1.0))))

    if jobs is not None:
        active_jobs = tuple(jobs)
    else:
        eff_include_cal = (plan.stage == "all") if include_calibrate is None else include_calibrate
        active_jobs = planned_jobs(plan, include_calibrate=eff_include_cal)
    run_cpu_build = plan.stage == "all" and include_cpu_build

    ext_h = 0.0
    sft_h = 0.0
    pref_h = 0.0
    rl_h = 0.0
    rl_sandbox_usd = 0.0
    calib_h = 0.0
    calib_sandbox_usd = 0.0
    eval_h = 0.0
    eval_sandbox_usd = 0.0

    for job in active_jobs:
        if job.kind == "long_extension":
            ext_h += (plan.extra_pretrain_tokens * _frac("long_extension")) / (
                r.long_ext_pos_per_s * plan.world_size * 3600.0
            )
        elif job.kind == "sft":
            sft_f = _frac("sft")
            long_pos = plan.sft_packed_positions * plan.long_sft_fraction * sft_f
            short_pos = (plan.sft_packed_positions * sft_f) - long_pos
            sft_h += (
                short_pos / (r.short_sft_pos_per_s * plan.world_size)
                + long_pos / (r.long_sft_pos_per_s * plan.world_size)
            ) / 3600.0
        elif job.kind == "pref":
            p_h = (plan.pref_positions * _frac("pref")) / (r.pref_pos_per_s * plan.world_size * 3600.0)
            if plan.pref_method in {"dpo", "dpo-mean"}:
                p_h *= 4.0 / 3.0
            pref_h += p_h
        elif job.kind == "rl":
            rl_f = _frac("rl")
            eff_rl_mean_gen = float(plan.rl_mean_gen_tokens) if r.rl_mean_gen_tokens is None else r.rl_mean_gen_tokens
            r_h = (plan.rl_rollouts * eff_rl_mean_gen * rl_f) / (r.rl_action_tok_per_s * plan.world_size * 3600.0)
            if plan.rl_kl_coeff > 0.0:
                r_h *= 1.15
            rl_h += r_h
            rl_sandbox_usd += (
                max(
                    0.0,
                    plan.extra_cpu_sandbox_usd - plan.cpu_build_hours * MODAL_CPU_MEM_4C_16G_USD_PER_HOUR,
                )
                * rl_f
            )
        elif job.kind == "calibrate":
            cal_f = _frac("calibrate")
            c_h, c_sb = _calibration_job_hours_and_sandbox(plan)
            calib_h += c_h * cal_f
            calib_sandbox_usd += c_sb * cal_f
        elif job.kind in {"eval", "eval_locked"}:
            ev_f = _frac(job.kind)
            e_h, e_sb = _eval_job_hours_and_sandbox(
                plan,
                r,
                is_locked=(job.kind == "eval_locked"),
                baseline_cached=eval_baseline_cached,
            )
            eval_h += e_h * ev_f
            eval_sandbox_usd += e_sb * ev_f

    cpu_build_h = plan.cpu_build_hours if run_cpu_build else 0.0
    cpu_build_usd = cpu_build_h * MODAL_CPU_MEM_4C_16G_USD_PER_HOUR

    ext_est = StageCostEstimate("extension", ext_h, ext_h * agg_usd_per_h)
    sft_est = StageCostEstimate("sft", sft_h, sft_h * agg_usd_per_h)
    pref_est = StageCostEstimate("pref", pref_h, pref_h * agg_usd_per_h)
    rl_est = StageCostEstimate("rl", rl_h, rl_h * agg_usd_per_h)
    calib_est = StageCostEstimate("calibration", calib_h, calib_h * agg_usd_per_h)
    # Evaluation runs on a single GPU matching the plan's GPU family.
    eval_est = StageCostEstimate("eval", eval_h, eval_h * r.gpu_usd_per_hour)
    total_cpu_sandbox_usd = cpu_build_usd + rl_sandbox_usd + calib_sandbox_usd + eval_sandbox_usd
    cpu_est = StageCostEstimate("cpu_sandbox", cpu_build_h, total_cpu_sandbox_usd)

    phase_usd: dict[str, float] = {
        p_name: p_cost
        for p_name, p_cost in (
            ("long_extension", ext_est.usd),
            ("sft", sft_est.usd),
            ("pref", pref_est.usd),
            ("rl", rl_est.usd + rl_sandbox_usd),
            ("eval", eval_est.usd + eval_sandbox_usd),
            ("calibration", calib_est.usd + calib_sandbox_usd),
        )
        if p_cost > 0.0
    }

    serial_h = ext_h + sft_h + pref_h + rl_h + calib_h + eval_h + cpu_build_h
    expected_usd = ext_est.usd + sft_est.usd + pref_est.usd + rl_est.usd + calib_est.usd + eval_est.usd + cpu_est.usd
    return CostEstimate(
        extension=ext_est,
        sft=sft_est,
        pref=pref_est,
        rl=rl_est,
        calibration=calib_est,
        eval=eval_est,
        cpu_sandbox=cpu_est,
        serial_hours=serial_h,
        expected_compute_usd=expected_usd,
        reserved_usd=1.20 * expected_usd,
        budget_ceiling_usd=plan.budget_ceiling_usd,
        phase_usd=phase_usd,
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
        est = estimate(cand, rates, include_cpu_build=ledger.build_receipt_usd <= 0.0)
        if ledger.total_committed_usd + ledger.running_usd + est.reserved_usd > plan.budget_ceiling_usd:
            continue
        phase_ok = True
        for p_name, p_est in est.phase_usd.items():
            p_cap = cand.phase_budgets.for_phase(p_name)
            if p_cap is not None and ledger.phase_spent(p_name) + ledger.phase_running(p_name) + 1.20 * p_est > p_cap:
                phase_ok = False
                break
        if phase_ok:
            return cand
    return None


def admit(  # noqa: PLR0913
    plan: PostTrainSpec,
    ledger: BudgetLedger | None = None,
    rates: ThroughputRates | None = None,
    *,
    jobs: Sequence[ScheduledJob] | None = None,
    include_cpu_build: bool | None = None,
    include_calibrate: bool | None = None,
    stage_remaining_fractions: Mapping[str, float] | None = None,
    eval_baseline_cached: bool = False,
) -> AdmissionResult:
    """Enforce per-phase ceilings AND campaign `spent + build_receipt + running + 1.20 * remaining <= ceiling`."""
    led = BudgetLedger() if ledger is None else ledger
    eff_cpu_build = (led.build_receipt_usd <= 0.0) if include_cpu_build is None else include_cpu_build
    est = estimate(
        plan,
        rates,
        jobs=jobs,
        include_cpu_build=eff_cpu_build,
        include_calibrate=include_calibrate,
        stage_remaining_fractions=stage_remaining_fractions,
        eval_baseline_cached=eval_baseline_cached,
    )
    projected = led.total_committed_usd + led.running_usd + est.reserved_usd
    phase_projected: dict[str, float] = {}
    phase_failure: str | None = None
    for p_name, p_est in est.phase_usd.items():
        p_spent = led.phase_spent(p_name)
        p_running = led.phase_running(p_name)
        p_reserved = 1.20 * p_est
        p_proj = p_spent + p_running + p_reserved
        phase_projected[p_name] = p_proj
        p_cap = plan.phase_budgets.for_phase(p_name)
        if phase_failure is None and p_cap is not None and p_proj > p_cap:
            phase_failure = (
                f"Phase {p_name!r} cost admission rejected: spent=${p_spent:.4f} + running=${p_running:.4f} + "
                + f"reserved(1.2x)=${p_reserved:.4f} = ${p_proj:.4f} > phase_budget=${p_cap:.4f}"
            )
    if phase_failure is not None:
        return AdmissionResult(
            admitted=False,
            estimate=est,
            projected_total_usd=projected,
            reason=phase_failure,
            suggested_spec=_suggest_affordable_plan(plan, led, rates),
            phase_projected_usd=phase_projected,
        )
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
            phase_projected_usd=phase_projected,
        )
    return AdmissionResult(
        admitted=True,
        estimate=est,
        projected_total_usd=projected,
        reason="admitted",
        phase_projected_usd=phase_projected,
    )


def resolve_long_extension_spec(
    plan: PostTrainSpec,
    *,
    run_name: str,
    resume_training_config: Mapping[str, object] | None = None,
    require_resume_config: bool = False,
    resume_step: int | None = None,
) -> ScalingJobSpec:
    """Build the `717M c8` `long_extension` `ScalingJobSpec` from `sota_717m` (`POST_TRAINING.md` §2.1).

    Supports configurable `extra_pretrain_tokens` by constructing a matching `Schedule717MSpec`
    when `plan.extra_pretrain_tokens != DEFAULT_LONG_EXT_TOKENS`. In production
    (`require_resume_config=True`), requires real saved `resume_training_config` from the
    completed `extension` checkpoint on the mounted volume.
    """
    if plan.long_extension != "run":
        raise ValueError(f"resolve_long_extension_spec requires long_extension='run', got {plan.long_extension!r}")
    if not plan.extension_resume:
        raise ValueError("long_extension='run' requires extension_resume pointing to the completed extension checkpoint")
    if require_resume_config and resume_training_config is None:
        raise ValueError(
            "Production long_extension requires real saved training_config loaded from the extension resume checkpoint"
        )

    base_sched = SCHEDULE_717M_SPECS["21b"]
    if plan.extra_pretrain_tokens == DEFAULT_LONG_EXT_TOKENS:
        sched = base_sched
    else:
        long_ext_updates = plan.extra_pretrain_tokens // V5_READER_UPDATE_TOKENS
        sched = replace(
            base_sched,
            long_ext_updates=long_ext_updates,
            segment_updates=min(base_sched.segment_updates, long_ext_updates),
        )

    if resume_training_config is not None:
        saved = ScalingJobSpec.from_payload(dict(resume_training_config))
        if saved.corpus_phase == "extension":
            if resume_step is not None and saved.target_steps > 0 and resume_step < saved.target_steps:
                raise ValueError(
                    f"extension_resume is incomplete: step={resume_step} < extension target_steps={saved.target_steps}"
                )
            reset_cursor = True
        elif saved.corpus_phase == "long_extension":
            reset_cursor = False
        else:
            raise ValueError(
                "long_extension must resume from completed 'extension' phase or partial 'long_extension' phase, "
                + f"got {saved.corpus_phase!r}"
            )
        validate_v5_c8_parent_contract(
            saved.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            expected_max_seq_len=None,
        )
        c8 = ARCH_717M_SPECS["c8"]
        eff_batch = saved.microbatch_size * saved.grad_accum_steps * saved.seq_len
        if plan.extra_pretrain_tokens % eff_batch != 0:
            raise ValueError(
                f"extra_pretrain_tokens={plan.extra_pretrain_tokens} must be divisible by inherited "
                + f"global_batch_tokens={eff_batch}"
            )
        base_spec = make_717m_phase_spec(
            c8,
            sched,
            run_name=run_name,
            corpus_subdir=saved.corpus_subdir,
            phase="long_extension",
            optimizer=saved.optimizer_mode,
            fp8_mode=saved.fp8_mode,
            gpu=plan.gpu,
            global_batch_tokens=eff_batch,
            resume_from=plan.extension_resume,
            reset_data_cursor=reset_cursor,
            peak_lr=saved.peak_lr,
        )
        return replace(
            base_spec,
            batch_reader_mode=saved.batch_reader_mode,
            precision=saved.precision,
            weight_decay=saved.weight_decay,
            emb_weight_decay=saved.emb_weight_decay,
            beta2=saved.beta2,
            eval_tokens=saved.eval_tokens,
            min_lr=saved.min_lr,
            cooldown_curve=saved.cooldown_curve,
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
        sched,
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
